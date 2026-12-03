//! BM25 over one tenant's live object set and unflushed rows.
use super::*;
use crate::cache::CacheRef;
use crate::text::ranked_index::{Index, Query, RowTerms};
use std::cmp::Ordering;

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
    index: Option<Vec<u8>>,
    duplicates: HashSet<usize>,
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
    fn index(&self) -> Result<Option<Index<'_>>, String> {
        match self {
            Self::Disk(_, disk) => disk.index.as_deref().map(Index::open).transpose(),
            Self::Head(_, _) => Ok(None),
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
    // Fallback rows carry query-term frequencies only. Text stays in its original location.
    terms: Vec<RowTerms>,
    _terms_charge: crate::resources::Reservation,
    excluded: HashSet<usize>,
}

fn analyze(query: &Query, entry: &LogEntry) -> RowTerms {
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

    fn ranked_disk_layout(&self, om: &ObjMeta) -> Result<CacheRef<DiskLayout>, String> {
        let key = format!("ranked-layout:{}:{}", om.size, om.key);
        self.cache
            .load_typed_accounted(&key, 0, |charge| {
                let mut view = self.open_object(om)?;
                let section = view.ranked_section()?;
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
                self.cache.reserve_construction(
                    charge,
                    size.saturating_add(section.map_or(0, |(_, len)| len)),
                )?;
                // Own and charge the payload with the typed entry. A retained slice could
                // otherwise pin an evicted range outside the configured cache capacity.
                let index = section
                    .map(|(off, len)| -> Result<_, String> {
                        let off = off as u64;
                        let bytes = match self
                            .cache
                            .pieces(&om.key, off, len as u64)
                            .into_iter()
                            .find(|(start, buf)| {
                                *start <= off && start + buf.len() as u64 >= off + len as u64
                            }) {
                            Some((start, buf)) => {
                                buf[(off - start) as usize..(off - start) as usize + len].to_vec()
                            }
                            None => self
                                .engine
                                .bucket()
                                .get_range(&om.key, off, len as u64)
                                .map_err(|e| e.to_string())?,
                        };
                        if bytes.len() != len || Index::admit(&bytes)?.rows() != rows {
                            return Err("ranked index and object sizes disagree".into());
                        }
                        Ok(bytes)
                    })
                    .transpose()?;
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
                let duplicates = local_duplicates(
                    &layout,
                    &collisions,
                    self.read_ranked_rows(om, &layout, &collisions)?,
                );
                let size = size
                    + index.as_ref().map_or(0, Vec::capacity)
                    + duplicates.capacity() * (std::mem::size_of::<usize>() + 1);
                Ok((
                    DiskLayout {
                        layout,
                        index,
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
            let terms_for_row = analyze(query, entry);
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

    fn disk_segment(&self, om: &ObjMeta, query: &Query) -> Result<Segment, String> {
        let disk = self.ranked_disk_layout(om)?;
        let fallback_rows = if disk.index.is_none() {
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
                    analyzed = self.fallback_terms(query, &entries, &mut terms, &mut charge);
                    analyzed.is_ok()
                })?;
                analyzed?;
            }
            if terms.len() != disk.layout.times.len() {
                return Err("incomplete unindexed object".into());
            }
        }
        Ok(Segment {
            excluded: disk.duplicates.clone(),
            source: Source::Disk(om.clone(), disk),
            terms,
            _terms_charge: charge,
        })
    }

    pub(super) fn indexed_bm25(
        &self,
        tenant: &str,
        input: &str,
        filter: &RankedLogFilter<'_>,
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        let query = Query::new(input);
        if query.is_empty() {
            return Ok(Vec::new());
        }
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
            let result = self.rank_snapshot(&objects, streams, &query, filter, top_k);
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

    fn rank_snapshot(
        &self,
        objects: &[ObjMeta],
        streams: Vec<StreamData>,
        query: &Query,
        filter: &RankedLogFilter<'_>,
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, String> {
        let mut segments = self.engine.config().fetch().each(objects, |om| {
            self.disk_segment(om, query)
                .map_err(|e| format!("{}: {e}", om.key))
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
                if entry.fields.iter().any(|(k, v)| {
                    k.is_empty() || v.is_empty() || matches!(k, WHOLE_FIELDS | MSG_FIELD)
                }) {
                    let mut stored = Vec::new();
                    stored_fields(entry, &mut derived, &mut stored);
                    let fields = logical_fields(&entry.line, stored.into_iter(), None);
                    entry.fields = fields.into_iter().collect();
                }
            }
            let mut charge = self.ranked_reserve(
                entries
                    .len()
                    .saturating_mul(std::mem::size_of::<RowTerms>()),
            )?;
            let mut terms = Vec::with_capacity(entries.len());
            self.fallback_terms(query, &entries, &mut terms, &mut charge)?;
            let collisions = local_collisions(&layout);
            let excluded = local_duplicates(
                &layout,
                &collisions,
                collisions.iter().map(|&r| entries[r].clone()).collect(),
            );
            segments.push(Segment {
                source: Source::Head(layout, entries),
                terms,
                _terms_charge: charge,
                excluded,
            });
        }
        self.exclude_replays(&mut segments)?;

        let mut stats = query.stats();
        for segment in &segments {
            if let Some(index) = segment.source.index()? {
                if segment.excluded.is_empty() {
                    index.add_stats(query, &mut stats)?;
                } else {
                    index.add_stats_where(query, &mut stats, |i| !segment.excluded.contains(&i))?;
                }
            } else {
                for (i, term) in segment.terms.iter().enumerate() {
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
        for (src, segment) in segments.iter().enumerate() {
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
            let scores = match segment.source.index()? {
                Some(index) => index.scores(query, &stats)?,
                None => segment.terms.iter().map(|t| t.score(&stats)).collect(),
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
        let mut hits = Vec::new();
        let mut remaining = &candidates[..];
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

    fn exclude_replays(&self, segments: &mut [Segment]) -> Result<(), String> {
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
            let rows: Vec<_> = layout
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    (block.first..layout.end(b)).filter(|i| {
                        !segment.excluded.contains(i)
                            && keys.contains(&(&block.labels, layout.times[*i]))
                    })
                })
                .collect();
            for (row, entry) in rows.iter().zip(segment.source.read(self, &rows)?) {
                if !seen.insert((layout.labels(*row), entry)) {
                    excluded.push((src, *row));
                }
            }
        }
        for (src, row) in excluded {
            segments[src].excluded.insert(row);
        }
        Ok(())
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
}
