//! BM25 over one tenant's live object set and unflushed rows.
use super::*;
use crate::cache::CacheRef;
use crate::text::ranked_index::{CorpusStats, FieldPostings, Index, Query, RowTerms};
use log_object::vector_index::{
    BYOV_COLUMN, QuantizedQuery, VectorDirectory, VectorFieldRange, VectorIndex, chunk_spans,
    quantize_f32_i8, score_row_byov,
};
use std::cmp::Ordering;

/// Reciprocal rank fusion: a row at 1-based rank `r` of a selector's list earns `weight / (60 + r)`.
const FUSION_RANK_CONSTANT: f64 = 60.0;

/// Several fields ranked over one snapshot and fused by reciprocal rank.
pub struct FusedQuery<'a> {
    pub fields: &'a [Bm25Field<'a>],
    pub time: (i64, i64),
    /// Hits each field contributes.
    pub depth: usize,
    pub limit: usize,
    /// Return each hit's labels and whole entry.
    pub rows: bool,
    /// `(count, chars)`: per field, the windows of each hit that best cover the query.
    pub passages: Option<(usize, usize)>,
}

/// One ranked selector in a hybrid fused log search.
#[derive(Clone, Copy)]
pub enum FusedSelector<'a> {
    Bm25 {
        /// `None` ranks the aggregate index (message plus all logical fields).
        field: Option<Bm25Field<'a>>,
        query: &'a str,
        weight: f64,
    },
    Semantic {
        field: Bm25Field<'a>,
        query: &'a str,
        weight: f64,
    },
    Vector {
        field: Bm25Field<'a>,
        query: &'a [f32],
        weight: f64,
    },
}

impl<'a> FusedSelector<'a> {
    pub fn field(&self) -> Option<Bm25Field<'a>> {
        match *self {
            Self::Bm25 { field, .. } => field,
            Self::Semantic { field, .. } | Self::Vector { field, .. } => Some(field),
        }
    }

    pub fn weight(&self) -> f64 {
        match *self {
            Self::Bm25 { weight, .. } | Self::Semantic { weight, .. } | Self::Vector { weight, .. } => weight,
        }
    }
}

/// Lexical, semantic and BYOV selectors ranked over one snapshot and fused by weighted reciprocal rank.
pub struct HybridFusedQuery<'a> {
    pub selectors: &'a [FusedSelector<'a>],
    pub time: (i64, i64),
    /// Hits each selector contributes.
    pub depth: usize,
    pub limit: usize,
    /// Return each hit's labels and whole entry.
    pub rows: bool,
    /// `(count, chars)`: per selector, best covering windows (lexical) or winning chunk spans (semantic).
    pub passages: Option<(usize, usize)>,
}

pub struct FusedLogHit {
    pub id: [u8; 32],
    pub t: i64,
    pub score: f64,
    pub row: Option<(Labels, LogEntry)>,
    /// One list per queried field in request order, each best first.
    pub passages: Vec<Vec<(String, f64)>>,
}

struct Block {
    first: usize,
    labels: Labels,
}

#[derive(Default)]
struct Layout {
    blocks: Vec<Block>,
    times: Vec<i64>,
}

impl Layout {
    fn block(&self, row: usize) -> usize {
        self.blocks.partition_point(|block| block.first <= row) - 1
    }
    fn labels(&self, row: usize) -> &Labels {
        &self.blocks[self.block(row)].labels
    }
    fn end(&self, block: usize) -> usize {
        self.blocks
            .get(block + 1)
            .map_or(self.times.len(), |b| b.first)
    }
}

struct DiskLayout {
    layout: Layout,
    index: Option<FieldPostings>,
    fields: BTreeMap<String, FieldPostings>,
    vectors: VectorDirectory,
    line_equals_aggregate: bool,
    has_byov_col: bool,
    ids: Vec<u8>,
    duplicates: HashSet<usize>,
}

impl DiskLayout {
    fn key(om: &ObjMeta) -> String {
        format!("ranked-layout:{}:{}", om.size, om.key)
    }

    fn logical_id(&self, row: usize) -> Option<&[u8; 32]> {
        self.ids.chunks_exact(32).nth(row)?.try_into().ok()
    }
    fn postings(&self, field: Option<Bm25Field<'_>>) -> Option<FieldPostings> {
        match field {
            None => self.index,
            Some(Bm25Field::Line) => self
                .fields
                .get("")
                .copied()
                .or_else(|| self.line_equals_aggregate.then_some(self.index).flatten()),
            Some(Bm25Field::Field(name)) if !name.is_empty() => self.fields.get(name).copied(),
            Some(_) => None,
        }
    }
    fn vector_field(&self, field: Bm25Field<'_>) -> Option<VectorFieldRange> {
        match field {
            Bm25Field::Line => self.vectors.fields.get("").copied(),
            Bm25Field::Field(name) if !name.is_empty() => self.vectors.fields.get(name).copied(),
            Bm25Field::Field(_) => None,
        }
    }
}

enum Source {
    Disk(ObjMeta, CacheRef<DiskLayout>),
    Head(Layout, Vec<LogEntry>),
}

impl Source {
    fn layout(&self) -> &Layout {
        match self {
            Self::Head(layout, _) => layout,
            Self::Disk(_, disk) => &disk.layout,
        }
    }
    fn read(&self, store: &LogsStore, rows: &[usize]) -> Result<Vec<LogEntry>, String> {
        match self {
            Self::Head(_, entries) => Ok(rows.iter().map(|&i| entries[i].clone()).collect()),
            Self::Disk(om, disk) => store.read_ranked_rows(om, &disk.layout, rows),
        }
    }
}

struct Segment {
    source: Source,
    excluded: HashSet<usize>,
}

/// One field's view of a segment: its postings, or the query-term counts of each row.
struct Scorer {
    index: Option<CacheRef<Vec<u8>>>,
    // Fallback rows carry query-term frequencies only. Text stays in its original location.
    terms: Vec<RowTerms>,
    _terms_charge: crate::resources::Reservation,
}

impl Scorer {
    fn index(&self) -> Result<Option<Index<'_>>, String> {
        self.index
            .as_ref()
            .map(|bytes| Index::open(bytes))
            .transpose()
    }
}

fn field_text<'a>(entry: &'a LogEntry, field: Bm25Field<'_>) -> &'a str {
    match field {
        Bm25Field::Line => entry.line.as_str(),
        Bm25Field::Field(name) => entry.fields.get(name).unwrap_or(""),
    }
}

fn trim_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => &text[..idx],
        None => text,
    }
}

fn score_entry_chunks(
    entry: &LogEntry,
    field: Bm25Field<'_>,
    chunk_chars: usize,
    model: &crate::text::Model2VecWeights,
    query: &QuantizedQuery,
    embed_buf: &mut [f32],
    q_scratch: &mut Vec<i8>,
) -> Option<(f64, (u32, u32))> {
    let text = field_text(entry, field);
    if text.is_empty() {
        return None;
    }
    let mut best = f32::NEG_INFINITY;
    let mut best_span = (0u32, 0u32);
    for (start, len) in chunk_spans(text, chunk_chars) {
        if !model.embed_str(&text[start..start + len], embed_buf) {
            continue;
        }
        q_scratch.clear();
        let (min_val, scale, sum_x) = quantize_f32_i8(embed_buf, q_scratch);
        let raw_q: &[u8] = unsafe {
            std::slice::from_raw_parts(q_scratch.as_ptr() as *const u8, q_scratch.len())
        };
        let sim = query.cosine(min_val, scale, sum_x, raw_q);
        if sim > best {
            best = sim;
            if let (Ok(s), Ok(l)) = (u32::try_from(start), u32::try_from(len)) {
                best_span = (s, l);
            }
        }
    }
    (best.is_finite() && best > 0.0).then_some((best as f64, best_span))
}

fn analyze(query: &Query, entry: &LogEntry, field: Option<Bm25Field<'_>>) -> RowTerms {
    match field {
        Some(Bm25Field::Line) => return query.analyze_row(entry.line.as_bytes()),
        Some(Bm25Field::Field(name)) => {
            return entry
                .fields
                .get(name)
                .filter(|v| !name.is_empty() && !v.is_empty())
                .map_or_else(RowTerms::absent, |v| query.analyze_row(v.as_bytes()));
        }
        None => {}
    }
    query.analyze_parts(
        std::iter::once(entry.line.as_bytes()).chain(
            entry
                .fields
                .iter()
                .filter(|(k, v)| !k.is_empty() && !v.is_empty())
                .map(|(_, v)| v.as_bytes()),
        ),
    )
}

/// Only entries with the same stream and timestamp can be replays of one another.
fn local_collisions(layout: &Layout) -> Vec<usize> {
    if layout.times.windows(2).all(|t| t[0] < t[1]) {
        return Vec::new();
    }
    let mut by_time = HashMap::new();
    let mut collisions = HashSet::new();
    for (block, info) in layout.blocks.iter().enumerate() {
        for i in info.first..layout.end(block) {
            if let Some(prev) = by_time.insert((&info.labels, layout.times[i]), i) {
                collisions.insert(prev);
                collisions.insert(i);
            }
        }
    }
    let mut rows: Vec<_> = collisions.into_iter().collect();
    rows.sort_unstable();
    rows
}

fn local_duplicates(layout: &Layout, rows: &[usize], entries: Vec<LogEntry>) -> HashSet<usize> {
    let mut seen = HashSet::new();
    rows.iter()
        .copied()
        .zip(entries)
        .filter_map(|(i, e)| (!seen.insert((layout.labels(i), e))).then_some(i))
        .collect()
}

impl LogsStore {
    /// Requests must be unique and sorted by physical ordinal.
    fn read_ranked_rows(
        &self,
        om: &ObjMeta,
        layout: &Layout,
        rows: &[usize],
    ) -> Result<Vec<LogEntry>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut view = self.open_object(om)?;
        let mut blocks = Vec::new();
        for &row in rows {
            let b = layout.block(row);
            if blocks.last() != Some(&b) {
                blocks.push(b);
            }
            view.narrowed
                .entry(b)
                .or_default()
                .push(row - layout.blocks[b].first);
        }
        let mut entries = Vec::with_capacity(rows.len());
        self.read_blocks(om, &mut view, &blocks, None, None, &mut |_, block, _| {
            entries.extend(block);
            true
        })?;
        if entries.len() != rows.len() {
            return Err("ranked row read returned the wrong number of entries".into());
        }
        Ok(entries)
    }

    /// Own indexed bytes so the typed cache entry never pins an uncharged, evicted range.
    fn ranked_bytes(&self, om: &ObjMeta, off: usize, len: usize) -> Result<Vec<u8>, String> {
        let off = off as u64;
        let bytes = match self
            .cache
            .pieces(&om.key, off, len as u64)
            .into_iter()
            .find(|(start, buf)| *start <= off && start + buf.len() as u64 >= off + len as u64)
        {
            Some((start, buf)) => {
                buf[(off - start) as usize..(off - start) as usize + len].to_vec()
            }
            None => self
                .engine
                .bucket()
                .get_range(&om.key, off, len as u64)
                .map_err(|e| e.to_string())?,
        };
        if bytes.len() != len {
            return Err("incomplete ranked index range".into());
        }
        Ok(bytes)
    }

    /// A preceding ranked query already loaded the timestamp table. When the object
    /// also stores logical IDs, a shared timestamp need not materialize unrelated lines.
    pub(super) fn cached_ranked_selection(
        &self,
        om: &ObjMeta,
        view: &mut NativeView,
        wanted: &super::SourceRefs,
    ) -> Option<Vec<usize>> {
        let disk = self.cache.get_typed::<DiskLayout>(&DiskLayout::key(om))?;
        let mut blocks = Vec::new();
        for (b, info) in view.blocks.iter().enumerate() {
            if wanted.range(info.min_t..=info.max_t).next().is_none() {
                continue;
            }
            let first = disk.layout.blocks[b].first;
            let times = &disk.layout.times[first..disk.layout.end(b)];
            let rows: Vec<_> = times
                .iter()
                .enumerate()
                .filter_map(|(i, t)| {
                    let ids = wanted.get(t)?;
                    disk.logical_id(first + i)
                        .is_none_or(|id| ids.contains(id))
                        .then_some(i)
                })
                .collect();
            if !rows.is_empty() {
                blocks.push(b);
                view.narrowed.insert(b, rows);
            }
        }
        Some(blocks)
    }

    fn ranked_disk_layout(&self, om: &ObjMeta) -> Result<CacheRef<DiskLayout>, String> {
        let key = DiskLayout::key(om);
        self.cache
            .load_typed_accounted(&key, 0, |charge| {
                let mut view = self.open_object(om)?;
                let directory = view.ranked_fields()?;
                let vectors = view.vector_fields()?;
                let line_equals_aggregate = view.logical_fields_empty()?;
                let has_byov_col = view.has_stored_column(BYOV_COLUMN);
                let index = match directory.aggregate {
                    Some(aggregate) => Some(aggregate),
                    None => view
                        .ranked_section()?
                        .map(|(off, len)| FieldPostings::raw(off, len)),
                };
                let rows = view
                    .blocks
                    .iter()
                    .try_fold(0usize, |n, b| n.checked_add(b.rows))
                    .ok_or("ranked row count overflow")?;
                let label_size = view
                    .blocks
                    .iter()
                    .flat_map(|b| &b.labels)
                    .map(|(k, v)| k.len() + v.len() + std::mem::size_of::<(String, String)>())
                    .sum::<usize>();
                let size = rows
                    .saturating_mul(8)
                    .saturating_add(label_size)
                    .saturating_add(
                        view.blocks
                            .len()
                            .saturating_mul(std::mem::size_of::<Block>()),
                    )
                    .saturating_add(std::mem::size_of::<DiskLayout>());
                let fields_size = directory
                    .fields
                    .keys()
                    .map(|k| k.capacity() + 2 * std::mem::size_of::<(String, FieldPostings)>())
                    .sum::<usize>()
                    .saturating_add(
                        vectors
                            .fields
                            .keys()
                            .map(|k| {
                                k.capacity() + 2 * std::mem::size_of::<(String, VectorFieldRange)>()
                            })
                            .sum::<usize>(),
                    );
                let size = size.saturating_add(fields_size);
                self.cache.reserve_construction(
                    charge,
                    size.saturating_add(directory.ids.map_or(0, |(_, len, _)| len)),
                )?;
                let ids = if let Some((off, len, crc)) = directory.ids {
                    if rows.checked_mul(32) != Some(len) {
                        return Err("ranked id count does not match rows".into());
                    }
                    let ids = self.ranked_bytes(om, off, len)?;
                    if !crate::text::ranked_index::FieldDirectory::valid_ids(&ids, crc) {
                        return Err("corrupt ranked row IDs".into());
                    }
                    ids
                } else {
                    Vec::new()
                };
                let ts_ranges = view.timestamp_ranges()?;
                let mut layout = Layout {
                    blocks: Vec::with_capacity(view.blocks.len()),
                    times: Vec::with_capacity(rows),
                };
                let mut reads = Vec::new();
                let mut missing = Vec::new();
                for (b, (info, &(off, len))) in view.blocks.iter().zip(&ts_ranges).enumerate() {
                    let first = layout.times.len();
                    layout.blocks.push(Block {
                        first,
                        labels: info.labels.clone(),
                    });
                    let end = first
                        .checked_add(info.rows)
                        .ok_or("ranked row count overflow")?;
                    layout
                        .times
                        .try_reserve(info.rows)
                        .map_err(|e| e.to_string())?;
                    layout.times.resize(end, info.min_t);
                    if info.min_t != info.max_t {
                        if len == 0 {
                            missing.push(b);
                        } else {
                            reads.push((off as u64, len as u64, b));
                        }
                    }
                }
                reads.sort_unstable_by_key(|r| r.0);
                let ranges: Vec<_> = reads.iter().map(|&(off, len, _)| (off, len)).collect();
                for ((_, _, b), piece) in reads.into_iter().zip(self.fetch_ranges(om, &ranges)?) {
                    let span = layout.blocks[b].first..layout.end(b);
                    let times = crate::text::decode_timestamps(
                        &piece,
                        span.len(),
                        &mut crate::text::BlockDecoder::new(),
                    )?;
                    layout.times[span].copy_from_slice(&times);
                }
                // Earlier object versions can lack a timestamp-column directory.
                if !missing.is_empty() {
                    let mut blocks = missing.iter();
                    self.read_blocks(om, &mut view, &missing, None, None, &mut |_, entries, _| {
                        let first = layout.blocks[*blocks.next().unwrap()].first;
                        for (slot, e) in layout.times[first..].iter_mut().zip(entries) {
                            *slot = e.t;
                        }
                        true
                    })?;
                }
                let collisions = local_collisions(&layout);
                let duplicates = if ids.is_empty() {
                    local_duplicates(
                        &layout,
                        &collisions,
                        self.read_ranked_rows(om, &layout, &collisions)?,
                    )
                } else {
                    let mut seen = HashSet::new();
                    collisions
                        .into_iter()
                        .filter(|i| !seen.insert(&ids[i * 32..i * 32 + 32]))
                        .collect()
                };
                let size = size
                    + ids.capacity()
                    + duplicates.capacity() * (std::mem::size_of::<usize>() + 1);
                Ok((
                    DiskLayout {
                        layout,
                        index,
                        fields: directory.fields,
                        vectors,
                        line_equals_aggregate,
                        has_byov_col,
                        ids,
                        duplicates,
                    },
                    size,
                ))
            })
            .map(|(cached, _)| cached)
    }

    fn ranked_reserve(&self, bytes: usize) -> Result<crate::resources::Reservation, String> {
        self.engine
            .config()
            .resources
            .requests()
            .reserve_reclaiming(bytes as u64)
            .map_err(|e| format!("resource exhausted: ranked query memory: {e}"))
    }

    fn fallback_terms(
        &self,
        query: &Query,
        entries: &[LogEntry],
        field: Option<Bm25Field<'_>>,
        terms: &mut Vec<RowTerms>,
        retained: &mut crate::resources::Reservation,
    ) -> Result<(), String> {
        let mut spare = None;
        for entry in entries {
            // A matching row allocates one counter per query term. Reuse the admission
            // for the next row when the analyzer found no matches and allocated nothing.
            let mut charge = match spare.take() {
                Some(charge) => charge,
                None => self.ranked_reserve(query.row_heap_bound())?,
            };
            let terms_for_row = analyze(query, entry, field);
            if terms_for_row.heap_bytes() == 0 {
                spare = Some(charge);
            } else {
                charge.shrink_to(terms_for_row.heap_bytes() as u64);
                retained.absorb(charge);
            }
            terms.push(terms_for_row);
        }
        Ok(())
    }

    fn disk_scorer(
        &self,
        om: &ObjMeta,
        disk: &DiskLayout,
        query: &Query,
        field: Option<Bm25Field<'_>>,
    ) -> Result<Scorer, String> {
        let index = if let Some(postings) = disk.postings(field) {
            let (off, len) = (postings.offset, postings.stored);
            let key = format!("ranked-postings:{}:{off}:{len}:{}", om.size, om.key);
            let admission = postings.read_budget();
            let (bytes, _) = self
                .cache
                .load_typed_accounted(&key, admission as u64, |_| {
                    let bytes = postings.unpack(self.ranked_bytes(om, off, len)?)?;
                    if Index::admit(&bytes)?.rows() != disk.layout.times.len() {
                        return Err("ranked index and object sizes disagree".into());
                    }
                    let size = bytes.capacity();
                    Ok((bytes, size))
                })?;
            Some(bytes)
        } else {
            None
        };
        let fallback_rows = if index.is_none() {
            disk.layout.times.len()
        } else {
            0
        };
        let mut charge =
            self.ranked_reserve(fallback_rows.saturating_mul(std::mem::size_of::<RowTerms>()))?;
        let mut terms = Vec::with_capacity(fallback_rows);
        if fallback_rows != 0 {
            let mut view = self.open_object(om)?;
            let blocks: Vec<_> = (0..view.blocks.len()).collect();
            for batch in blocks.chunks(16) {
                let mut analyzed = Ok(());
                self.read_blocks(om, &mut view, batch, None, None, &mut |_, entries, _| {
                    analyzed = self.fallback_terms(query, &entries, field, &mut terms, &mut charge);
                    analyzed.is_ok()
                })?;
                analyzed?;
            }
            if terms.len() != disk.layout.times.len() {
                return Err("incomplete unindexed object".into());
            }
        }
        Ok(Scorer {
            index,
            terms,
            _terms_charge: charge,
        })
    }

    pub(super) fn indexed_bm25(
        &self,
        tenant: &str,
        input: &str,
        field: Option<Bm25Field<'_>>,
        filter: &RankedLogFilter<'_>,
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        self.run_bm25(
            tenant,
            input,
            field,
            filter,
            top_k,
            |segments, candidates| {
                self.materialize_ranked_rows(segments, candidates, filter, top_k)
            },
        )
    }

    pub fn bm25_refs(
        &self,
        tenant: &str,
        input: &str,
        field: Option<Bm25Field<'_>>,
        min_t: i64,
        max_t: i64,
        top_k: usize,
    ) -> Result<Vec<RankedLogRef>, StoreError> {
        let filter = RankedLogFilter {
            time: (min_t, max_t),
            matchers: &[],
            attribute: None,
        };
        self.run_bm25(
            tenant,
            input,
            field,
            &filter,
            top_k,
            |segments, candidates| {
                let refs = self.ordered_refs(tenant, segments, candidates, top_k)?;
                Ok(refs.into_iter().map(|(c, id)| c.reference(id)).collect())
            },
        )
    }

    /// A row found by several fields sums its reciprocal ranks. Equal sums keep the order
    /// of first appearance: the earlier field's list, then rank within it.
    pub fn bm25_fused(
        &self,
        tenant: &str,
        input: &str,
        request: &FusedQuery<'_>,
    ) -> Result<Vec<FusedLogHit>, StoreError> {
        let selectors: Vec<_> = request
            .fields
            .iter()
            .map(|&field| FusedSelector::Bm25 {
                field: Some(field),
                query: input,
                weight: 1.0,
            })
            .collect();
        self.fused_search(
            tenant,
            &HybridFusedQuery {
                selectors: &selectors,
                time: request.time,
                depth: request.depth,
                limit: request.limit,
                rows: request.rows,
                passages: request.passages,
            },
        )
    }

    fn disk_vector_index(
        &self,
        om: &ObjMeta,
        disk: &DiskLayout,
        range: VectorFieldRange,
    ) -> Result<CacheRef<Vec<u8>>, String> {
        let key = format!("vector-field:{}:{}:{}:{}", om.size, range.offset, range.len, om.key);
        let (bytes, _) = self
            .cache
            .load_typed_accounted(&key, range.len as u64, |_| {
                let bytes = self.ranked_bytes(om, range.offset, range.len)?;
                let index = VectorIndex::open(&bytes)?;
                if index.rows() != disk.layout.times.len() {
                    return Err("vector index and object sizes disagree".into());
                }
                let size = bytes.capacity();
                Ok((bytes, size))
            })?;
        Ok(bytes)
    }

    /// Ranks rows by MaxSim cosine similarity over chunk vectors for one field across `segments`.
    /// Uses `VEC1` sections when present and matching, falling back to on-the-fly chunk embedding
    /// for unflushed head rows or older unindexed objects when `embedder` is provided.
    fn rank_vector(
        &self,
        segments: &[Segment],
        field: Bm25Field<'_>,
        query: &QuantizedQuery,
        embedder: Option<&crate::text::Model2VecWeights>,
        time: (i64, i64),
        top_k: usize,
    ) -> Result<(Vec<Candidate>, HashMap<(usize, usize), (u32, u32, f64)>), String> {
        let mut candidates = Vec::new();
        let mut spans: HashMap<(usize, usize), (u32, u32, f64)> = HashMap::new();
        let mut scratch = self.ranked_reserve(0)?;
        let mut floor: Option<Candidate> = None;
        let mut next_cut = top_k.saturating_mul(2).max(64);
        let fallback_chunk_chars = self.vector_chunk_chars() as usize;
        let expected_fp = embedder.map(|m| m.fingerprint);

        let mut push_candidate = |src: usize,
                                  row: usize,
                                  t: i64,
                                  score: f64,
                                  span: (u32, u32),
                                  candidates: &mut Vec<Candidate>,
                                  spans: &mut HashMap<(usize, usize), (u32, u32, f64)>,
                                  floor: &mut Option<Candidate>,
                                  next_cut: &mut usize|
         -> Result<(), String> {
            if !score.is_finite() || score <= 0.0 {
                return Ok(());
            }
            let candidate = Candidate { score, t, src, row };
            if floor.is_some_and(|f| candidate.compare(&f) == Ordering::Greater) {
                return Ok(());
            }
            if candidates.len() == candidates.capacity() {
                let more = candidates.capacity().max(4);
                scratch.absorb(
                    self.ranked_reserve(more.saturating_mul(std::mem::size_of::<Candidate>()))?,
                );
                candidates
                    .try_reserve_exact(more)
                    .map_err(|e| e.to_string())?;
            }
            candidates.push(candidate);
            spans.insert((src, row), (span.0, span.1, score));
            if candidates.len() >= *next_cut {
                *floor = Some(Candidate::cut(candidates, top_k));
                *next_cut = candidates.len().saturating_mul(2).max(64);
            }
            Ok(())
        };

        let mut embed_buf = vec![0.0f32; query.dim];
        let mut q_scratch: Vec<i8> = Vec::with_capacity(query.dim);
        let field_key = match field {
            Bm25Field::Line => "",
            Bm25Field::Field(name) => name,
        };

        for (src, segment) in segments.iter().enumerate() {
            let layout = segment.source.layout();
            match &segment.source {
                Source::Disk(om, disk) => {
                    if om.max_t < time.0 || om.min_t > time.1 {
                        continue;
                    }
                    let indexed_match = disk.vector_field(field).filter(|_| {
                        disk.vectors.dim as usize == query.dim
                            && expected_fp.is_none_or(|fp| disk.vectors.model_fingerprint == fp)
                    });
                    if let Some(range) = indexed_match {
                        let bytes = self
                            .disk_vector_index(om, disk, range)
                            .map_err(|e| format!("{}: {e}", om.key))?;
                        let index = VectorIndex::open(&bytes)?;
                        let scored = index.score_rows(query, |row| {
                            !segment.excluded.contains(&row)
                                && time.0 <= layout.times[row]
                                && layout.times[row] <= time.1
                        })?;
                        for (row, sim, span) in scored {
                            push_candidate(
                                src,
                                row,
                                layout.times[row],
                                sim as f64,
                                span,
                                &mut candidates,
                                &mut spans,
                                &mut floor,
                                &mut next_cut,
                            )?;
                        }
                    } else if embedder.is_some() || disk.has_byov_col {
                        let mut view = self.open_object(om)?;
                        let blocks: Vec<_> = (0..view.blocks.len())
                            .filter(|&b| {
                                view.blocks[b].max_t >= time.0 && view.blocks[b].min_t <= time.1
                            })
                            .collect();
                        for batch in blocks.chunks(16) {
                            let mut err = Ok(());
                            let mut block_ids = batch.iter().copied();
                            self.read_blocks(om, &mut view, batch, None, None, &mut |_, entries, _| {
                                let b = block_ids.next().unwrap();
                                let first = layout.blocks[b].first;
                                for (i, entry) in entries.iter().enumerate() {
                                    let row = first + i;
                                    let t = layout.times[row];
                                    if segment.excluded.contains(&row) || t < time.0 || t > time.1 {
                                        continue;
                                    }
                                    let scored = match embedder {
                                        Some(model) => Ok(score_entry_chunks(
                                            entry,
                                            field,
                                            fallback_chunk_chars,
                                            model,
                                            query,
                                            &mut embed_buf,
                                            &mut q_scratch,
                                        )),
                                        None => score_row_byov(
                                            entry.fields.byov_bytes(),
                                            field_key,
                                            query,
                                        ),
                                    };
                                    match scored {
                                        Ok(Some((sim, span))) => {
                                            err = push_candidate(
                                                src,
                                                row,
                                                t,
                                                sim,
                                                span,
                                                &mut candidates,
                                                &mut spans,
                                                &mut floor,
                                                &mut next_cut,
                                            );
                                            if err.is_err() {
                                                return false;
                                            }
                                        }
                                        Ok(None) => {}
                                        Err(e) => {
                                            err = Err(e);
                                            return false;
                                        }
                                    }
                                }
                                true
                            })?;
                            err?;
                        }
                    } else if disk.vector_field(field).is_some()
                        && disk.vectors.dim as usize != query.dim
                    {
                        return Err(format!(
                            "vector query dimension {} does not match index dimension {}",
                            query.dim, disk.vectors.dim
                        ));
                    }
                }
                Source::Head(_, entries) => {
                    for (row, entry) in entries.iter().enumerate() {
                        let t = layout.times[row];
                        if segment.excluded.contains(&row) || t < time.0 || t > time.1 {
                            continue;
                        }
                        let scored = match embedder {
                            Some(model) => score_entry_chunks(
                                entry,
                                field,
                                fallback_chunk_chars,
                                model,
                                query,
                                &mut embed_buf,
                                &mut q_scratch,
                            ),
                            None => score_row_byov(entry.fields.byov_bytes(), field_key, query)?,
                        };
                        if let Some((sim, span)) = scored {
                            push_candidate(
                                src,
                                row,
                                t,
                                sim,
                                span,
                                &mut candidates,
                                &mut spans,
                                &mut floor,
                                &mut next_cut,
                            )?;
                        }
                    }
                }
            }
        }

        if candidates.len() > top_k {
            Candidate::cut(&mut candidates, top_k);
        }
        candidates.sort_unstable_by(Candidate::compare);
        Ok((candidates, spans))
    }

    /// Evaluates lexical BM25, built-in semantic and BYOV selectors over one tenant snapshot,
    /// combining them by weighted reciprocal rank (`weight / (60 + rank)`).
    pub fn fused_search(
        &self,
        tenant: &str,
        request: &HybridFusedQuery<'_>,
    ) -> Result<Vec<FusedLogHit>, StoreError> {
        if request.selectors.is_empty()
            || request.limit.min(request.depth) == 0
            || request.time.0 > request.time.1
        {
            return Ok(Vec::new());
        }
        enum Prepared<'a> {
            Bm25 {
                field: Option<Bm25Field<'a>>,
                query: Query,
                weight: f64,
            },
            Vector {
                field: Bm25Field<'a>,
                query: Option<QuantizedQuery>,
                embedder: Option<Arc<crate::text::Model2VecWeights>>,
                weight: f64,
            },
        }
        let mut prepared = Vec::with_capacity(request.selectors.len());
        let mut any_active = false;
        for &selector in request.selectors {
            let weight = selector.weight();
            if !weight.is_finite() || weight <= 0.0 {
                return Err(StoreError::Corrupt(
                    "selector weight must be a positive finite number".into(),
                ));
            }
            match selector {
                FusedSelector::Bm25 { field, query, weight } => {
                    let q = Query::new(query);
                    if !q.is_empty() {
                        any_active = true;
                    }
                    prepared.push(Prepared::Bm25 {
                        field,
                        query: q,
                        weight,
                    });
                }
                FusedSelector::Semantic { field, query, weight } => {
                    let model = self.embedder().ok_or_else(|| {
                        StoreError::Corrupt(
                            "semantic search requires --embed-model-dir".into(),
                        )
                    })?;
                    let mut buf = vec![0.0f32; model.dim];
                    let q = model.embed_str(query, &mut buf).then(|| {
                        any_active = true;
                        QuantizedQuery::from_f32(&buf)
                    });
                    prepared.push(Prepared::Vector {
                        field,
                        query: q,
                        embedder: Some(model),
                        weight,
                    });
                }
                FusedSelector::Vector { field, query, weight } => {
                    if query.is_empty() || query.iter().any(|x| !x.is_finite()) {
                        return Err(StoreError::Corrupt(
                            "vector query must be a nonempty array of finite numbers".into(),
                        ));
                    }
                    any_active = true;
                    prepared.push(Prepared::Vector {
                        field,
                        query: Some(QuantizedQuery::from_f32(query)),
                        embedder: None,
                        weight,
                    });
                }
            }
        }
        if !any_active {
            return Ok(Vec::new());
        }

        let filter = RankedLogFilter {
            time: request.time,
            matchers: &[],
            attribute: None,
        };
        enum PassageSource {
            Lexical(Option<CorpusStats>),
            Vector(HashMap<(usize, usize), (u32, u32, f64)>),
        }

        self.with_snapshot(tenant, |objects, streams| {
            let segments = self.open_segments(tenant, objects, streams)?;
            let _fusion_charge = self.ranked_reserve(
                prepared
                    .len()
                    .saturating_mul(request.depth)
                    .saturating_mul(2 * std::mem::size_of::<(Candidate, [u8; 32], f64)>()),
            )?;
            let mut fused: Vec<(Candidate, [u8; 32], f64)> = Vec::new();
            let mut slot = HashMap::new();
            let mut passage_sources = Vec::with_capacity(prepared.len());

            for sel in &prepared {
                match sel {
                    Prepared::Bm25 { field, query, weight } => {
                        if query.is_empty() {
                            passage_sources.push(PassageSource::Lexical(None));
                            continue;
                        }
                        let scorers = self.scorers(&segments, query, *field)?;
                        let (candidates, corpus) =
                            self.rank(&segments, &scorers, query, &filter, request.depth)?;
                        let ordered =
                            self.ordered_refs(tenant, &segments, &candidates, request.depth)?;
                        for (rank, (c, id)) in ordered.into_iter().enumerate() {
                            let gain = *weight / (FUSION_RANK_CONSTANT + (rank + 1) as f64);
                            let at = *slot.entry((c.src, c.row)).or_insert(fused.len());
                            match fused.get_mut(at) {
                                Some(hit) => hit.2 += gain,
                                None => fused.push((c, id, gain)),
                            }
                        }
                        passage_sources.push(PassageSource::Lexical(Some(corpus)));
                    }
                    Prepared::Vector {
                        field,
                        query,
                        embedder,
                        weight,
                    } => {
                        let Some(q) = query.as_ref() else {
                            passage_sources.push(PassageSource::Vector(HashMap::new()));
                            continue;
                        };
                        let (candidates, spans) = self.rank_vector(
                            &segments,
                            *field,
                            q,
                            embedder.as_deref(),
                            request.time,
                            request.depth,
                        )?;
                        let ordered =
                            self.ordered_refs(tenant, &segments, &candidates, request.depth)?;
                        for (rank, (c, id)) in ordered.into_iter().enumerate() {
                            let gain = *weight / (FUSION_RANK_CONSTANT + (rank + 1) as f64);
                            let at = *slot.entry((c.src, c.row)).or_insert(fused.len());
                            match fused.get_mut(at) {
                                Some(hit) => hit.2 += gain,
                                None => fused.push((c, id, gain)),
                            }
                        }
                        passage_sources.push(PassageSource::Vector(spans));
                    }
                }
            }
            fused.sort_by(|a, b| b.2.total_cmp(&a.2));
            fused.truncate(request.limit);

            let mut entries: Vec<Option<LogEntry>> = vec![None; fused.len()];
            let mut _row_charge = self.ranked_reserve(0)?;
            if request.rows || request.passages.is_some() {
                let mut groups = BTreeMap::<usize, Vec<(usize, usize)>>::new();
                for (i, (c, _, _)) in fused.iter().enumerate() {
                    groups.entry(c.src).or_default().push((c.row, i));
                }
                for (src, mut group) in groups {
                    group.sort_unstable();
                    let rows: Vec<_> = group.iter().map(|&(row, _)| row).collect();
                    for (entry, (_, i)) in
                        segments[src].source.read(self, &rows)?.into_iter().zip(group)
                    {
                        _row_charge.absorb(self.ranked_reserve(
                            entry.line.capacity().saturating_add(entry.fields.heap_bytes()),
                        )?);
                        entries[i] = Some(entry);
                    }
                }
            }
            Ok(fused
                .into_iter()
                .zip(entries)
                .map(|((c, id, score), entry)| {
                    let passages = match (request.passages, &entry) {
                        (Some((count, chars)), Some(entry)) => prepared
                            .iter()
                            .zip(&passage_sources)
                            .map(|(sel, source)| match (sel, source) {
                                (
                                    Prepared::Bm25 { field, query, .. },
                                    PassageSource::Lexical(Some(corpus)),
                                ) => {
                                    let owned_all: String;
                                    let text = match *field {
                                        Some(f) => field_text(entry, f),
                                        None if entry.fields.is_empty() => entry.line.as_str(),
                                        None => {
                                            owned_all = std::iter::once(entry.line.as_str())
                                                .chain(
                                                    entry
                                                        .fields
                                                        .iter()
                                                        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
                                                        .map(|(_, v)| v),
                                                )
                                                .collect::<Vec<_>>()
                                                .join("\n");
                                            owned_all.as_str()
                                        }
                                    };
                                    query
                                        .passages(text, corpus, chars, count)
                                        .into_iter()
                                        .map(|p| (text[p.bytes].to_owned(), p.score))
                                        .collect()
                                }
                                (Prepared::Bm25 { .. }, _) => Vec::new(),
                                (Prepared::Vector { field, .. }, PassageSource::Vector(spans)) => {
                                    let text = field_text(entry, *field);
                                    if text.is_empty() {
                                        return Vec::new();
                                    }
                                    match spans.get(&(c.src, c.row)) {
                                        Some(&(start, len, sim)) => {
                                            let a = start as usize;
                                            let b = a.saturating_add(len as usize);
                                            match text.get(a..b) {
                                                Some(chunk) => {
                                                    vec![(trim_chars(chunk, chars).to_owned(), sim)]
                                                }
                                                None => Vec::new(),
                                            }
                                        }
                                        None => Vec::new(),
                                    }
                                }
                                (Prepared::Vector { .. }, _) => Vec::new(),
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    let labels = || segments[c.src].source.layout().labels(c.row).clone();
                    FusedLogHit {
                        id,
                        t: c.t,
                        score,
                        row: entry.filter(|_| request.rows).map(|entry| (labels(), entry)),
                        passages,
                    }
                })
                .collect())
        })
    }

    fn run_bm25<T>(
        &self,
        tenant: &str,
        input: &str,
        field: Option<Bm25Field<'_>>,
        filter: &RankedLogFilter<'_>,
        top_k: usize,
        finish: impl Fn(&[Segment], &[Candidate]) -> Result<Vec<T>, String>,
    ) -> Result<Vec<T>, StoreError> {
        if top_k == 0 || filter.time.0 > filter.time.1 {
            return Ok(Vec::new());
        }
        let query = Query::new(input);
        if query.is_empty() {
            return Ok(Vec::new());
        }
        self.with_snapshot(tenant, |objects, streams| {
            let segments = self.open_segments(tenant, objects, streams)?;
            let scorers = self.scorers(&segments, &query, field)?;
            let (candidates, _) = self.rank(&segments, &scorers, &query, filter, top_k)?;
            finish(&segments, &candidates)
        })
    }

    /// Runs `rank` over the tenant's live objects and unflushed rows as of one revision.
    fn with_snapshot<T>(
        &self,
        tenant: &str,
        rank: impl Fn(&[ObjMeta], Vec<StreamData>) -> Result<T, String>,
    ) -> Result<T, StoreError> {
        for attempt in 0..2 {
            let mut revision = self.engine.revision(tenant);
            let plan = || {
                self.engine
                    .plan_read_objects(tenant, i64::MIN, i64::MAX, &[])
            };
            let mut objects = plan()?;
            let (streams, _head_charge) = {
                let head = self.head.lock().unwrap();
                // Publication and removal of a flushed head are atomic under this lock.
                let current = self.engine.revision(tenant);
                if current != revision {
                    revision = current;
                    objects = plan()?;
                }
                let pending = self.pending.lock().unwrap();
                let heads = pending
                    .get(tenant)
                    .into_iter()
                    .flatten()
                    .map(Arc::as_ref)
                    .chain(head.get(tenant));
                let bytes = heads
                    .clone()
                    .map(|h| {
                        h.bytes.saturating_add(
                            h.streams
                                .values()
                                .map(|s| crate::ingestion::stream_bytes(&s.labels))
                                .sum(),
                        )
                    })
                    .fold(0u64, u64::saturating_add);
                let charge = self
                    .engine
                    .config()
                    .resources
                    .requests()
                    .reserve_reclaiming(bytes)
                    .map_err(|e| {
                        StoreError::ResourceExhausted(format!("ranked head snapshot: {e}"))
                    })?;
                (
                    heads.flat_map(|h| h.streams.values().cloned()).collect(),
                    charge,
                )
            };
            let result = rank(&objects, streams);
            // GC can remove an old object between planning and winner materialization.
            if let Err(e) = result {
                if attempt == 0 && revision != self.engine.revision(tenant) {
                    continue;
                }
                return Err(if e.contains("resource exhausted:") {
                    StoreError::ResourceExhausted(e)
                } else {
                    StoreError::Corrupt(e)
                });
            }
            return Ok(result.unwrap());
        }
        unreachable!()
    }

    /// Every field of one query ranks the same segments, with replays excluded once.
    fn open_segments(
        &self,
        tenant: &str,
        objects: &[ObjMeta],
        streams: Vec<StreamData>,
    ) -> Result<Vec<Segment>, String> {
        let mut segments = self.engine.config().fetch().each(objects, |om| {
            let disk = self
                .ranked_disk_layout(om)
                .map_err(|e| format!("{}: {e}", om.key))?;
            Ok::<_, String>(Segment {
                excluded: disk.duplicates.clone(),
                source: Source::Disk(om.clone(), disk),
            })
        })?;
        if !streams.is_empty() {
            let mut layout = Layout::default();
            let mut entries = Vec::new();
            for stream in streams {
                layout.blocks.push(Block {
                    first: entries.len(),
                    labels: stream.labels,
                });
                layout.times.extend(stream.entries.iter().map(|e| e.t));
                entries.extend(stream.entries);
            }
            // Empty and reserved field names have a different physical representation.
            // Match the row a flush would return, including any JSON-derived replacement.
            let mut derived = BTreeMap::new();
            for entry in &mut entries {
                entry.normalize_source_fields(&mut derived);
            }
            let collisions = local_collisions(&layout);
            let excluded = local_duplicates(
                &layout,
                &collisions,
                collisions.iter().map(|&r| entries[r].clone()).collect(),
            );
            segments.push(Segment {
                source: Source::Head(layout, entries),
                excluded,
            });
        }
        self.exclude_replays(tenant, &mut segments)?;
        Ok(segments)
    }

    fn scorers(
        &self,
        segments: &[Segment],
        query: &Query,
        field: Option<Bm25Field<'_>>,
    ) -> Result<Vec<Scorer>, String> {
        self.engine
            .config()
            .fetch()
            .each(segments, |segment| match &segment.source {
                Source::Disk(om, disk) => self
                    .disk_scorer(om, disk, query, field)
                    .map_err(|e| format!("{}: {e}", om.key)),
                Source::Head(_, entries) => {
                    let mut charge = self.ranked_reserve(
                        entries
                            .len()
                            .saturating_mul(std::mem::size_of::<RowTerms>()),
                    )?;
                    let mut terms = Vec::with_capacity(entries.len());
                    self.fallback_terms(query, entries, field, &mut terms, &mut charge)?;
                    Ok(Scorer {
                        index: None,
                        terms,
                        _terms_charge: charge,
                    })
                }
            })
    }

    /// The best `top_k` rows of one field, best first, and the statistics that scored them.
    fn rank(
        &self,
        segments: &[Segment],
        scorers: &[Scorer],
        query: &Query,
        filter: &RankedLogFilter<'_>,
        top_k: usize,
    ) -> Result<(Vec<Candidate>, CorpusStats), String> {
        let mut stats = query.stats();
        for (segment, scorer) in segments.iter().zip(scorers) {
            if let Some(index) = scorer.index()? {
                if segment.excluded.is_empty() {
                    index.add_stats(query, &mut stats)?;
                } else {
                    index.add_stats_where(query, &mut stats, |i| !segment.excluded.contains(&i))?;
                }
            } else {
                for (i, term) in scorer.terms.iter().enumerate() {
                    if !segment.excluded.contains(&i) {
                        term.add_stats(&mut stats);
                    }
                }
            }
        }
        let mut candidates = Vec::new();
        let mut scratch = self.ranked_reserve(0)?;
        let mut floor: Option<Candidate> = None;
        let mut next_cut = top_k.saturating_mul(2).max(64);
        for (src, (segment, scorer)) in segments.iter().zip(scorers).enumerate() {
            let layout = segment.source.layout();
            if let Source::Disk(om, _) = &segment.source
                && (om.max_t < filter.time.0 || om.min_t > filter.time.1)
            {
                continue;
            }
            let _score_charge = self.ranked_reserve(
                layout
                    .times
                    .len()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )?;
            let scores = match scorer.index()? {
                Some(index) => index.scores(query, &stats)?,
                None => scorer.terms.iter().map(|t| t.score(&stats)).collect(),
            };
            for (b, block) in layout.blocks.iter().enumerate() {
                if !filter
                    .matchers
                    .iter()
                    .all(|m| m.matches_labels(&block.labels))
                {
                    continue;
                }
                if let Some((k, v)) = filter.attribute
                    && let Some((_, label)) = block.labels.iter().find(|(key, _)| key == k)
                    && label != v
                {
                    continue;
                }
                for row in block.first..layout.end(b) {
                    let score = scores[row];
                    let t = layout.times[row];
                    if score > 0.0
                        && filter.time.0 <= t
                        && t <= filter.time.1
                        && !segment.excluded.contains(&row)
                    {
                        let candidate = Candidate { score, t, src, row };
                        if floor.is_some_and(|f| candidate.compare(&f) == Ordering::Greater) {
                            continue;
                        }
                        if candidates.len() == candidates.capacity() {
                            let more = candidates.capacity().max(4);
                            scratch.absorb(self.ranked_reserve(
                                more.saturating_mul(std::mem::size_of::<Candidate>()),
                            )?);
                            candidates
                                .try_reserve_exact(more)
                                .map_err(|e| e.to_string())?;
                        }
                        candidates.push(candidate);
                        if filter.attribute.is_none() && candidates.len() >= next_cut {
                            floor = Some(Candidate::cut(&mut candidates, top_k));
                            next_cut = candidates.len().saturating_mul(2).max(64);
                        }
                    }
                }
            }
        }
        if filter.attribute.is_none() && candidates.len() > top_k {
            Candidate::cut(&mut candidates, top_k);
        }
        candidates.sort_unstable_by(Candidate::compare);
        Ok((candidates, stats))
    }

    fn materialize_ranked_rows(
        &self,
        segments: &[Segment],
        candidates: &[Candidate],
        filter: &RankedLogFilter<'_>,
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, String> {
        let mut hits = Vec::new();
        let mut remaining = candidates;
        let mut batch_size = top_k;
        while !remaining.is_empty() && hits.len() < top_k {
            let mut n = batch_size.min(remaining.len());
            // Equal score and time require a logical tiebreak independent of physical row order.
            let cutoff = remaining[n - 1];
            n += remaining[n..].partition_point(|c| c.compare(&cutoff) == Ordering::Equal);
            let mut groups = BTreeMap::<usize, Vec<Candidate>>::new();
            for c in &remaining[..n] {
                groups.entry(c.src).or_default().push(*c);
            }
            for (src, mut group) in groups {
                let source = &segments[src].source;
                group.sort_unstable_by_key(|c| c.row);
                let rows: Vec<_> = group.iter().map(|c| c.row).collect();
                for (entry, c) in source.read(self, &rows)?.into_iter().zip(group) {
                    let labels = source.layout().labels(c.row);
                    if filter
                        .attribute
                        .is_none_or(|(k, v)| log_attribute(labels, &entry.fields, k) == Some(v))
                    {
                        hits.push((
                            c.score,
                            ScoredLogHit {
                                score: c.score as f32,
                                labels: labels.clone(),
                                entry,
                            },
                        ));
                    }
                }
            }
            remaining = &remaining[n..];
            batch_size = (top_k - hits.len().min(top_k)).max(batch_size.saturating_mul(2).min(256));
        }
        hits.sort_unstable_by(|(a, x), (b, y)| {
            b.total_cmp(a)
                .then_with(|| x.entry.t.cmp(&y.entry.t))
                .then_with(|| x.labels.cmp(&y.labels))
                .then_with(|| x.entry.line.cmp(&y.entry.line))
                .then_with(|| x.entry.fields.iter().cmp(y.entry.fields.iter()))
        });
        Ok(hits.into_iter().take(top_k).map(|(_, hit)| hit).collect())
    }

    /// The first `top_k` candidates in their final order, each with its logical row ID.
    fn ordered_refs(
        &self,
        tenant: &str,
        segments: &[Segment],
        candidates: &[Candidate],
        top_k: usize,
    ) -> Result<Vec<(Candidate, [u8; 32])>, String> {
        let source = |c: Candidate| &segments[c.src].source;
        let labels = |c: Candidate| source(c).layout().labels(c.row);
        let compare_keys =
            |a: &Candidate, b: &Candidate| a.compare(b).then_with(|| labels(*a).cmp(labels(*b)));
        let mut ordered = std::borrow::Cow::Borrowed(candidates);
        let _sort_charge;
        if candidates.windows(2).any(|w| w[0].compare(&w[1]).is_eq()) {
            _sort_charge = self.ranked_reserve(std::mem::size_of_val(candidates))?;
            // Physical order within a tied stream lets the decoder batch consecutive requests.
            ordered.to_mut().sort_unstable_by(|a, b| {
                compare_keys(a, b).then_with(|| (a.src, a.row).cmp(&(b.src, b.row)))
            });
        }

        let mut refs = Vec::with_capacity(top_k.min(candidates.len()));
        let mut legacy = BTreeMap::<usize, Vec<(usize, usize)>>::new();
        for group in ordered.chunk_by(|a, b| compare_keys(a, b).is_eq()) {
            let remaining = top_k - refs.len();
            if remaining == 0 {
                break;
            }
            if let [c] = group {
                let id = match source(*c) {
                    Source::Disk(_, disk) => disk.logical_id(c.row).copied(),
                    Source::Head(_, rows) => Some(rows[c.row].digest(tenant, labels(*c))),
                };
                if id.is_none() {
                    legacy.entry(c.src).or_default().push((c.row, refs.len()));
                }
                refs.push((*c, id.unwrap_or_default()));
                continue;
            }

            // Only an equal score, timestamp and label set requires reading text. Bound
            // both the decoder batch and the number of transcripts retained at the cutoff.
            let keep = remaining.min(group.len());
            let _heap_charge =
                self.ranked_reserve(keep.saturating_mul(std::mem::size_of::<TiedRow>()))?;
            let mut winners = std::collections::BinaryHeap::<TiedRow>::with_capacity(keep);
            for stream in group.chunk_by(|a, b| a.src == b.src) {
                for chunk in stream.chunks(keep.min(16)) {
                    let rows: Vec<_> = chunk.iter().map(|c| c.row).collect();
                    for (entry, &c) in source(chunk[0]).read(self, &rows)?.into_iter().zip(chunk) {
                        if winners.len() == keep {
                            if TiedRow::compare(&entry, &winners.peek().unwrap().entry).is_ge() {
                                continue;
                            }
                            winners.pop();
                        }
                        let bytes = entry
                            .line
                            .capacity()
                            .saturating_add(entry.fields.heap_bytes());
                        let charge = self.ranked_reserve(bytes)?;
                        winners.push(TiedRow {
                            entry,
                            candidate: c,
                            _charge: charge,
                        });
                    }
                }
            }
            for winner in winners.into_sorted_vec() {
                let c = winner.candidate;
                let stored = match source(c) {
                    Source::Disk(_, disk) => disk.logical_id(c.row).copied(),
                    Source::Head(_, _) => None,
                };
                refs.push((
                    c,
                    stored.unwrap_or_else(|| winner.entry.digest(tenant, labels(c))),
                ));
            }
        }
        for (src, mut group) in legacy {
            group.sort_unstable();
            let source = &segments[src].source;
            for chunk in group.chunks(32) {
                let rows: Vec<_> = chunk.iter().map(|&(row, _)| row).collect();
                for (entry, &(row, i)) in source.read(self, &rows)?.into_iter().zip(chunk) {
                    refs[i].1 = entry.digest(tenant, source.layout().labels(row));
                }
            }
        }
        Ok(refs)
    }

    fn exclude_replays(&self, tenant: &str, segments: &mut [Segment]) -> Result<(), String> {
        if segments.len() < 2 {
            return Ok(());
        }
        // Disjoint object intervals need no per-row comparison. Group equal timestamp/stream
        // pairs only in intersecting segments, then compare their full logical entries.
        let mut ranges: Vec<_> = segments
            .iter()
            .enumerate()
            .filter_map(|(src, segment)| match &segment.source {
                Source::Disk(om, _) => Some((om.min_t, om.max_t, src)),
                Source::Head(layout, _) => Some((
                    *layout.times.iter().min()?,
                    *layout.times.iter().max()?,
                    src,
                )),
            })
            .collect();
        ranges.sort_unstable();
        let mut overlap = HashSet::new();
        let mut farthest: Option<(i64, usize)> = None;
        for (lo, hi, src) in ranges {
            if let Some((end, other)) = farthest
                && end >= lo
            {
                overlap.extend([src, other]);
            }
            if farthest.is_none_or(|(end, _)| hi >= end) {
                farthest = Some((hi, src));
            }
        }
        let mut first = HashMap::new();
        let mut keys = HashSet::new();
        for &src in &overlap {
            let segment = &segments[src];
            let layout = segment.source.layout();
            for (b, block) in layout.blocks.iter().enumerate() {
                for row in block.first..layout.end(b) {
                    if segment.excluded.contains(&row) {
                        continue;
                    }
                    let key = (&block.labels, layout.times[row]);
                    if *first.entry(key).or_insert(src) != src {
                        keys.insert(key);
                    }
                }
            }
        }
        if keys.is_empty() {
            return Ok(());
        }
        let mut seen = HashSet::new();
        let mut excluded = Vec::new();
        for (src, segment) in segments
            .iter()
            .enumerate()
            .filter(|(src, _)| overlap.contains(src))
        {
            let layout = segment.source.layout();
            let collisions = layout.blocks.iter().enumerate().flat_map(|(b, block)| {
                (block.first..layout.end(b)).filter(|i| {
                    !segment.excluded.contains(i)
                        && keys.contains(&(&block.labels, layout.times[*i]))
                })
            });
            let mut need_text = Vec::new();
            for row in collisions {
                let digest = match &segment.source {
                    Source::Disk(_, disk) => disk.logical_id(row).copied(),
                    Source::Head(_, entries) => {
                        Some(entries[row].digest(tenant, layout.labels(row)))
                    }
                };
                match digest {
                    Some(id) if !seen.insert(id) => excluded.push((src, row)),
                    Some(_) => (),
                    None => need_text.push(row),
                }
            }
            for (&row, entry) in need_text.iter().zip(segment.source.read(self, &need_text)?) {
                if !seen.insert(entry.digest(tenant, layout.labels(row))) {
                    excluded.push((src, row));
                }
            }
        }
        for (src, row) in excluded {
            segments[src].excluded.insert(row);
        }
        Ok(())
    }
}

struct TiedRow {
    entry: LogEntry,
    candidate: Candidate,
    _charge: crate::resources::Reservation,
}

impl TiedRow {
    fn compare(a: &LogEntry, b: &LogEntry) -> Ordering {
        a.line
            .cmp(&b.line)
            .then_with(|| a.fields.iter().cmp(b.fields.iter()))
    }
}
impl PartialEq for TiedRow {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for TiedRow {}
impl PartialOrd for TiedRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TiedRow {
    fn cmp(&self, other: &Self) -> Ordering {
        Self::compare(&self.entry, &other.entry)
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    score: f64,
    t: i64,
    src: usize,
    row: usize,
}

impl Candidate {
    fn reference(self, id: [u8; 32]) -> RankedLogRef {
        RankedLogRef {
            id,
            t: self.t,
            score: self.score as f32,
        }
    }
    fn cut(candidates: &mut Vec<Self>, k: usize) -> Self {
        let cutoff = *candidates.select_nth_unstable_by(k - 1, Self::compare).1;
        candidates.retain(|c| c.compare(&cutoff) != Ordering::Greater);
        cutoff
    }
    fn compare(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.t.cmp(&other.t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{MemBucket, ObjectInfo};

    fn row(t: i64, line: &str, worker: &str) -> LogEntry {
        LogEntry {
            t,
            line: line.into(),
            fields: [("worker", worker)].into(),
        }
    }

    #[test]
    fn ranked_index_preserves_scores_across_head_flush_replay_compaction_and_reopen() {
        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);
        let enable = |s: &LogsStore| s.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        enable(&store);
        let stream = |entries| StreamData {
            labels: vec![("env".into(), "dev".into())],
            entries,
        };
        let unique = vec![
            row(1, "retries retries retries", "alpha"),
            row(1, "retries", "beta"),
            row(2, "repair", "retry"),
            row(3, "nothing", "alpha"),
        ];
        store.append("tenant", &[stream(unique.clone())]);
        let query = |s: &LogsStore, attr, k| {
            let matchers = [LabelMatcher::eq("env", "dev")];
            s.ranked_search(
                "tenant",
                "retry",
                LogRank::Bm25,
                &RankedLogFilter {
                    time: (0, 2),
                    matchers: &matchers,
                    attribute: attr,
                },
                k,
            )
            .unwrap()
            .into_iter()
            .map(|h| (h.entry, h.score.to_bits()))
            .collect::<Vec<_>>()
        };
        let expected = query(&store, None, 10);
        assert_eq!(expected.len(), 3);
        let filtered = query(&store, Some(("worker", "retry")), 1);
        assert_eq!(filtered[0].0, unique[2]);
        assert_eq!(
            filtered[0].1,
            expected.iter().find(|h| h.0 == unique[2]).unwrap().1
        );
        store.append("other", &[stream(vec![unique[2].clone(); 20])]);
        store.flush("tenant").unwrap();
        store.append(
            "tenant",
            &[stream(vec![
                unique[0].clone(),
                unique[1].clone(),
                unique[1].clone(),
            ])],
        );
        let pending = store.detach("tenant", false).unwrap();
        store.append(
            "tenant",
            &[stream(vec![unique[1].clone(), unique[2].clone()])],
        );
        assert_eq!(query(&store, None, 10), expected);
        store.persist("tenant", pending).unwrap();
        store.flush("tenant").unwrap();
        assert_eq!(query(&store, None, 10), expected);
        store.maintain("tenant", 25 * 3600 * 1_000_000_000).unwrap();
        let objects = store.engine.list_objects("tenant").unwrap();
        assert_eq!(objects.len(), 1);
        assert!(
            store
                .open_object(&objects[0])
                .unwrap()
                .ranked_section()
                .unwrap()
                .is_some()
        );
        assert_eq!(query(&store, None, 10), expected);
        store.append(
            "tenant",
            &[stream(vec![unique[0].clone(), unique[2].clone()])],
        );
        assert_eq!(query(&store, None, 10), expected);
        assert_eq!(query(&store, Some(("worker", "retry")), 1), filtered);
        let reopened = LogsStore::new(bucket, EngineConfig::default(), 8 << 20);
        enable(&reopened);
        assert_eq!(query(&reopened, None, 10), expected);
    }

    #[test]
    fn field_rankings_preserve_independent_scores_and_source_ids() {
        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);
        let configure = |s: &LogsStore| {
            s.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
            s.set_ranked_fields(vec!["user".into(), "line".into()]);
        };
        configure(&store);
        let make = |t, line: &str, user: Option<&str>| {
            let mut e = row(t, line, "worker");
            e.fields.insert("line", "named-only");
            if let Some(text) = user {
                e.fields.insert("user", text);
            }
            e
        };
        let entries = vec![
            make(1, "rare line", Some("rare rare")),
            make(2, "quiet line", Some("other")),
            make(3, "rare but no user", None),
            make(4, "busy", Some("third")),
            make(5, "busy", Some("punctuation")),
            make(6, "quiet", Some("!")),
            make(3, "another rare line", None),
        ];
        let stream = |entries| StreamData {
            labels: vec![("env".into(), "prod".into())],
            entries,
        };
        let read = |s: &LogsStore, field, query| {
            let hits = s
                .bm25_field_search("t", query, field, 0, 10, &[], 20)
                .unwrap();
            let refs = s.bm25_refs("t", query, Some(field), 0, 10, 20).unwrap();
            let result: Vec<_> = hits
                .iter()
                .map(|h| (h.entry.t, h.score.to_bits(), h.logical_id("t")))
                .collect();
            let lean: Vec<_> = refs
                .iter()
                .map(|h| (h.t, h.score.to_bits(), crate::digest::hex_encode(&h.id)))
                .collect();
            assert_eq!(lean, result);
            result
        };
        let control = LogsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        configure(&control);
        let projected = entries
            .iter()
            .filter_map(|e| {
                e.fields.get("user").map(|v| LogEntry {
                    t: e.t,
                    line: v.to_owned(),
                    fields: Fields::default(),
                })
            })
            .collect();
        control.append("t", &[stream(projected)]);
        let reference = control.bm25_search("t", "rare", 0, 10, &[], 20).unwrap();
        store.append("t", &[stream(entries.clone())]);
        let user = Bm25Field::Field("user");
        let aggregate = |s: &LogsStore| {
            s.bm25_search("t", "rare", 0, 10, &[], 20)
                .unwrap()
                .into_iter()
                .map(|h| (h.entry.t, h.score.to_bits(), h.logical_id("t")))
                .collect::<Vec<_>>()
        };
        let aggregate_expected = aggregate(&store);
        let expected = read(&store, user, "rare");
        assert_eq!(expected.len(), 1);
        assert_eq!(expected[0].1, reference[0].score.to_bits());
        let lines = read(&store, Bm25Field::Line, "rare");
        assert_eq!(lines.len(), 3);
        assert!(lines.iter().any(|(_, _, id)| *id == expected[0].2));
        assert_eq!(
            read(&store, Bm25Field::Field("line"), "named").len(),
            entries.len()
        );
        assert!(read(&store, Bm25Field::Line, "named").is_empty());
        store.flush("t").unwrap();
        // A raw object and a replay in the mutable head must contribute a row only once.
        store.append("t", &[stream(vec![entries[0].clone()])]);
        assert_eq!(read(&store, user, "rare"), expected);
        store.flush("t").unwrap();
        // Simulate an existing installation with just the aggregate postings.
        store.set_ranked_fields(vec![]);
        store.maintain("t", 25 * 3600 * 1_000_000_000).unwrap();
        let objects = store.engine.list_objects("t").unwrap();
        assert_eq!(objects.len(), 1);
        let legacy = store.ranked_disk_layout(&objects[0]).unwrap();
        assert!(legacy.index.is_some() && legacy.fields.is_empty());
        assert_eq!(read(&store, user, "rare"), expected);
        // A late write forces the compacted object to be replaced with the configured projections.
        configure(&store);
        store.append("t", &[stream(vec![entries[2].clone()])]);
        store.flush("t").unwrap();
        store.maintain("t", 26 * 3600 * 1_000_000_000).unwrap();
        let objects = store.engine.list_objects("t").unwrap();
        assert_eq!(objects.len(), 1);
        let disk = store.ranked_disk_layout(&objects[0]).unwrap();
        assert!(disk.postings(Some(user)).is_some());
        assert_eq!(disk.ids.len(), disk.layout.times.len() * 32);
        assert_eq!(aggregate(&store), aggregate_expected);
        assert_eq!(read(&store, user, "rare"), expected);
        assert_eq!(read(&store, Bm25Field::Line, "rare"), lines);
        let reopened = LogsStore::new(bucket, EngineConfig::default(), 8 << 20);
        configure(&reopened);
        assert_eq!(aggregate(&reopened), aggregate_expected);
        assert_eq!(read(&reopened, user, "rare"), expected);
        assert_eq!(read(&reopened, Bm25Field::Line, "rare"), lines);
        // Even a field absent from the allowlist can be ranked from its original values.
        assert_eq!(
            read(&reopened, Bm25Field::Field("worker"), "worker").len(),
            entries.len()
        );
    }

    #[test]
    fn reference_cutoff_uses_labels_before_text_and_charges_only_retained_ties() {
        let mut config = EngineConfig::default();
        config.resources =
            crate::resources::RuntimeResources::new(crate::resources::ResourceLimits {
                request_memory_bytes: 12 << 10,
                ..Default::default()
            });
        let store = LogsStore::new(MemBucket::new(), config, 4 << 20);
        store.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        store.set_ranked_fields(vec!["worker".into()]);
        let stream = |label: &str, entries| StreamData {
            labels: vec![("group".into(), label.into())],
            entries,
        };
        let long = "x".repeat(8 << 10);
        let ties: Vec<_> = (0..12)
            .rev()
            .map(|i| row(1, &format!("{i:02}{long}"), "wanted"))
            .collect();
        let first = ties
            .last()
            .unwrap()
            .digest("same", &vec![("group".into(), "b".into())]);
        let tied = stream("b", ties);
        store.append("same", std::slice::from_ref(&tied));
        let large = row(1, &"y".repeat(24 << 10), "wanted");
        let expected = large.digest("labels", &vec![("group".into(), "a".into())]);
        store.append("labels", &[tied, stream("a", vec![large])]);
        for tenant in ["same", "labels"] {
            store.flush(tenant).unwrap();
            store.maintain(tenant, 25 * 3600 * 1_000_000_000).unwrap();
        }
        let search = |tenant, k| {
            store.bm25_refs(tenant, "wanted", Some(Bm25Field::Field("worker")), 0, 2, k)
        };
        // The singleton "a" sorts first and its ID is sufficient even though the row exceeds the request budget.
        assert_eq!(search("labels", 1).unwrap()[0].id, expected);
        assert_eq!(search("same", 1).unwrap()[0].id, first);
        // Retaining two 8 KiB transcripts is over budget. A subsequent request can reuse the reservation.
        assert!(
            search("same", 2)
                .unwrap_err()
                .to_string()
                .contains("resource exhausted")
        );
        assert_eq!(search("same", 1).unwrap()[0].id, first);
    }

    #[test]
    fn retention_removes_cached_objects_from_ranked_corpus_statistics() {
        const DAY: i64 = 86_400_000_000_000;
        let mut cfg = EngineConfig::default();
        cfg.adaptive.fixed_windows = true;
        cfg.compact_grace = 0;
        cfg.retention
            .insert(crate::storage::LEVEL_1D.into(), 4 * 86_400_000);
        let store = LogsStore::new(MemBucket::new(), cfg, 4 << 20);
        store.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        let stream = |entries| StreamData {
            labels: vec![],
            entries,
        };
        let old = stream((1..=4).map(|i| row(DAY + i, "alpha", "blue")).collect());
        let live = stream(
            ["alpha", "beta", "gamma", "delta", "omega"]
                .into_iter()
                .enumerate()
                .map(|(i, line)| row(3 * DAY + i as i64, line, "blue"))
                .collect(),
        );
        for batch in [&old, &live] {
            store.append("t", std::slice::from_ref(batch));
            store.flush("t").unwrap();
        }
        store.maintain("t", 4 * DAY + 1).unwrap();
        let objects = store.engine.list_objects("t").unwrap();
        assert_eq!(objects.len(), 2);
        assert!(
            objects
                .iter()
                .all(|om| store.ranked_disk_layout(om).unwrap().index.is_some())
        );
        let query = |s: &LogsStore| {
            s.bm25_search("t", "alpha beta", 0, i64::MAX, &[], 10)
                .unwrap()
                .into_iter()
                .map(|h| (h.entry.t, h.score.to_bits()))
                .collect::<Vec<_>>()
        };
        let before = query(&store);
        assert_eq!(before.len(), 6);
        assert_eq!(before[0].0, 3 * DAY + 1);
        store.maintain("t", 6 * DAY).unwrap();
        assert_eq!(store.engine.list_objects("t").unwrap().len(), 1);
        let reference = LogsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        reference.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        reference.append("t", &[live]);
        let expected = query(&reference);
        assert_eq!(expected[0].0, 3 * DAY);
        assert_eq!(query(&store), expected);
    }

    #[test]
    fn ranked_head_uses_persisted_empty_field_and_json_override_semantics() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        store.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        let mut json = row(1, r#"{"job":"retries"}"#, "blue");
        json.fields.extend([("job", ""), ("empty", "")]);
        store.append(
            "t",
            &[StreamData {
                labels: vec![],
                entries: vec![json.clone()],
            }],
        );
        let read = || {
            store
                .bm25_search("t", "retry", 0, 10, &[], 10)
                .unwrap()
                .into_iter()
                .map(|h| (h.logical_id("t"), h.score.to_bits(), h.entry.fields))
                .collect::<Vec<_>>()
        };
        let expected = read();
        assert_eq!(expected[0].2.get("job"), Some("retries"));
        assert_eq!(expected[0].2.get("empty"), None);
        store.flush("t").unwrap();
        store.append(
            "t",
            &[StreamData {
                labels: vec![],
                entries: vec![json],
            }],
        );
        assert_eq!(read(), expected);
    }

    struct MissingOnce {
        inner: Arc<MemBucket>,
        read: Mutex<Option<(String, Box<dyn FnOnce() + Send>)>>,
    }
    impl ObjectStore for MissingOnce {
        fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> {
            self.inner.get(k)
        }
        fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> {
            let f = {
                let mut guard = self.read.lock().unwrap();
                if guard.as_ref().is_some_and(|(key, _)| key == k) {
                    guard.take()
                } else {
                    None
                }
            };
            if let Some((_, f)) = f {
                f();
                return Err(StoreError::NotFound(k.into()));
            }
            self.inner.get_range(k, o, n)
        }
        fn put(&self, k: &str, v: &[u8]) -> Result<(), StoreError> {
            self.inner.put(k, v)
        }
        fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> {
            self.inner.list(p)
        }
        fn delete(&self, k: &str) -> Result<(), StoreError> {
            self.inner.delete(k)
        }
        fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> {
            self.inner.stat(k)
        }
    }

    #[test]
    fn ranked_read_replans_after_a_snapshot_object_disappears() {
        let bucket = Arc::new(MissingOnce {
            inner: MemBucket::new(),
            read: Mutex::new(None),
        });
        let store = Arc::new(LogsStore::new(
            bucket.clone(),
            EngineConfig::default(),
            2 << 20,
        ));
        store.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        store.append(
            "t",
            &[StreamData {
                labels: vec![],
                entries: vec![row(1, "retry", "blue")],
            }],
        );
        store.flush("t").unwrap();
        let old = store.engine.list_objects("t").unwrap().remove(0);
        let owner = store.clone();
        *bucket.read.lock().unwrap() = Some((
            old.key.clone(),
            Box::new(move || {
                owner.append(
                    "t",
                    &[StreamData {
                        labels: vec![],
                        entries: vec![row(2, "retry", "blue")],
                    }],
                );
                owner.flush("t").unwrap();
            }),
        ));
        let hits = store.bm25_search("t", "retry", 0, 2, &[], 2).unwrap();
        assert!(bucket.read.lock().unwrap().is_none());
        assert_eq!(hits.iter().map(|h| h.entry.t).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn fieldless_object_reuses_aggregate_postings_for_line_only() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 2 << 20);
        store.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        // Deliberately do not set ranked_fields.
        store.append(
            "t",
            &[StreamData {
                labels: vec![("service".into(), "sshd".into())],
                entries: vec![
                    LogEntry {
                        t: 1_700_000_000_000_000_000,
                        line: "Failed password for invalid user admin".into(),
                        fields: Fields::default(),
                    },
                    LogEntry {
                        t: 1_700_000_001_000_000_000,
                        line: "Accepted publickey for deploy".into(),
                        fields: Fields::default(),
                    },
                ],
            }],
        );
        store.flush("t").unwrap();
        store.maintain("t", 1_700_172_800_000_000_000).unwrap();
        let objs = store.engine.list_objects("t").unwrap();
        assert_eq!(objs.len(), 1);
        let disk = store.ranked_disk_layout(&objs[0]).unwrap();
        assert!(disk.line_equals_aggregate);
        assert!(disk.fields.is_empty());
        let line_p = disk.postings(Some(Bm25Field::Line)).unwrap();
        let agg_p = disk.postings(None).unwrap();
        assert_eq!(
            (line_p.offset, line_p.stored),
            (agg_p.offset, agg_p.stored),
            "fieldless object must reuse aggregate postings for Bm25Field::Line"
        );
    }
}
