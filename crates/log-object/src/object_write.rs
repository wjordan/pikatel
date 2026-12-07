//! Database object assembly around zform message storage.

#[cfg(test)]
use super::object::TslogObject;
use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use super::ingest_raw::{
    build_bloom, build_field_bloom,
    compress_timestamps, frame_column, split_block_ranges, BlockBloom, EncodedBlock, EncodedCol, ObjectAssembler, BlockEncoder,
};
use super::lines::{LineOpts, LineSurvey, WrittenLines};
use super::spool::{columns, BlockRows, Columns, RowSpool, Spool, SpoolRow};
use super::{
    token_hash, COL_LINE_REF, COL_ZLINE,
};


pub struct BlockPart<'a> {
    pub labels: &'a [(String, String)],
    pub rows: &'a BlockRows,
}

/// Where one block's rows live, loaded for each pass.
struct BlockSpec<'a> {
    labels: &'a [(String, String)],
    rows: &'a [SpoolRow],
    cols: &'a Columns,
}

fn load_rows(spec: &BlockSpec, spool: &mut Spool) -> Result<BlockRows, String> {
    BlockRows::load(spec.rows, spec.cols, spool)
}

/// Use a bounded sample of the whole object when the first block alone would choose the
/// model for several streams. Length framing also accepts multiline and binary messages.
fn local_profile(blocks: &[BlockSpec<'_>], spool: &mut Spool) -> Result<Option<zform::Profile>, String> {
    const SAMPLE_BYTES: usize = 4 << 20;
    let block_bytes = super::ingest_raw::block_byte_limit();
    if blocks.len() < 2 || blocks.iter().flat_map(|b| b.rows).map(|r| r.len as usize).sum::<usize>() <= block_bytes {
        return Ok(None);
    }
    let train = zform::TrainOptions {
        framing: zform::FramingSpec::LengthU32Le,
        max_sample_bytes: SAMPLE_BYTES,
        ..Default::default()
    };
    let (mut sample, mut record) = (Vec::new(), Vec::new());
    let mut count = 0;
    // Spreading the byte and row budgets across time-ordered streams keeps the earlier
    // streams from consuming the entire sample. Pick at most one block per row of budget.
    let block_stride = blocks.len().div_ceil(train.max_sample_rows);
    let nblocks = blocks.len().div_ceil(block_stride);
    for (i, block) in blocks.iter().step_by(block_stride).enumerate() {
        let remaining = nblocks - i;
        let share = (train.max_sample_bytes - sample.len()) / remaining;
        let row_share = (train.max_sample_rows - count).div_ceil(remaining);
        if share < 4 || row_share == 0 { continue; }
        let bytes: usize = block.rows.iter().map(|r| r.len as usize + 4).sum();
        let stride = bytes.div_ceil(share).max(block.rows.len().div_ceil(row_share)).max(1);
        let end = sample.len() + share;
        for row in block.rows.iter().step_by(stride) {
            let Some(max) = (end - sample.len()).checked_sub(4) else { break };
            let Some(msg) = row.sample_message(spool, max, &mut record)? else { continue };
            sample.extend_from_slice(&(msg.len() as u32).to_le_bytes());
            sample.extend_from_slice(msg);
            count += 1;
        }
    }
    if count == 0 { return Ok(None); }
    zform::train(sample.as_slice(), &train, None).map(Some).map_err(|e| e.to_string())
}

/// Turns the id columns `hints` names into references to their other column where that is smaller.
fn refer_ids(blk: &mut EncodedBlock, rows: &BlockRows, hints: &FieldHints, zenc: &mut BlockEncoder) {
    for (col, refers) in &hints.id_refs {
        let (Some(c), Some(r)) = (rows.col_index(col), rows.col_index(refers)) else { continue };
        let Some(enc) = blk.cols.iter_mut().find(|e| &e.name == col) else { continue };
        let (graph, used) = zform::column::Encoder::default().encode_with_peer(&rows.col(c), &rows.col(r));
        if used {
            let mut payload = Vec::new();
            super::ingest_raw::append_str(&mut payload, refers);
            payload.extend_from_slice(&graph);
            let data = frame_column(super::COL_PEER, &payload, zenc);
            if data.len() < enc.data.len() { (enc.mode, enc.data) = (super::COL_PEER, data); }
        }
    }
}

/// A block of an object whose lines are a zform file: timestamps and field columns, each field
/// held as a reference to the line where that is smaller.
fn encode_line_block(
    part: &BlockPart,
    mut lines: Option<&mut WrittenLines>,
    spool: &mut Spool,
    first_row: u64,
    zenc: &mut BlockEncoder,
    hints: &FieldHints,
    no_text: bool,
) -> Result<EncodedBlock, String> {
    let rows = part.rows;
    let ts = compress_timestamps(&rows.ts, zenc);
    // Database-derived fields come only from JSON objects. The codec also projects logfmt,
    // so record this distinction once instead of rebuilding lines on every projection.
    let messages = rows.msgs();
    let fields_stored = super::ingest_raw::stored_only(&messages);
    let mut plain_field_paths = lines.is_some() && !fields_stored;
    let (mode, data) = if lines.is_some() {
        let mut json = zform::JsonDoc::default();
        let json_objects = !fields_stored && messages.iter().all(|m| {
            if !json.parse_root_object(m) { return false; }
            // Derived fields stop one object below the root. Escaped keys and a
            // literal dotted root key can change which path denotes that field.
            plain_field_paths = plain_field_paths && json.kid_range(0).all(|i| {
                let k = json.kids[i];
                !k.key_esc && !m[k.key_start as usize..k.key_end as usize].contains(&b'.')
                    && json.kid_range(k.node as usize).all(|j| !json.kids[j].key_esc)
            });
            true
        });
        plain_field_paths &= json_objects;
        (COL_ZLINE, vec![u8::from(json_objects)])
    } else {
        super::ingest_raw::encode_raw_column(&messages, zenc)
    };
    let mut cols = vec![EncodedCol { name: "_msg".into(), mode, data }];
    let mut blooms = vec![BlockBloom { col: "_msg".into(), tok: Vec::new(), tri: Vec::new(), num: None }];
    for (c, name) in rows.names.iter().enumerate() {
        if name == super::vector_index::BYOV_COLUMN {
            continue;
        }
        let vals = rows.col(c);
        let mut graph = || frame_column(super::COL_GRAPH, &zform::column::Encoder::default().encode(&vals), zenc);
        let mut data = if hints.message_column { super::columns::hex_or_graph(&vals, graph) } else { graph() };
        let mut mode = data[0];
        if hints.integer_fields.contains(name)
            && let Some(payload) = super::columns::integer_column(&vals)
            && payload.len() + 1 < data.len()
        {
            mode = super::COL_INTEGER;
            data = frame_column(mode, &payload, zenc);
        }
        if let Some(lines) = lines.as_mut() && let Some(r) = lines.line_ref(spool, name, &vals, first_row)? {
            let framed = frame_column(COL_LINE_REF, &r, zenc);
            if framed.len() < data.len() {
                (mode, data) = (COL_LINE_REF, framed);
            }
        }
        let (mut tok, mut tri) = if hints.unbloomed.contains(name) { (Vec::new(), Vec::new()) } else { build_field_bloom(&vals, !no_text) };
        // A filter larger than the values it covers costs more to store and read than the values.
        if mode != COL_LINE_REF && tok.len() + tri.len() > data.len() {
            (tok, tri) = (Vec::new(), Vec::new());
        }
        cols.push(EncodedCol { name: name.clone(), mode, data });
        blooms.push(BlockBloom { num: super::numeric_range(&vals), col: name.clone(), tok, tri });
    }
    Ok(EncodedBlock {
        labels: part.labels.to_vec(),
        // Clustered streams leave rows out of time order, so first/last are not the bounds.
        min_t: *rows.ts.iter().min().unwrap(),
        max_t: *rows.ts.iter().max().unwrap(),
        count: rows.len(),
        plain_field_paths,
        fields_stored,
        ts,
        cols,
        blooms,
    })
}

/// Per-field encoding hints a signal gives compaction.
#[derive(Clone, Debug, Default)]
pub struct FieldHints {
    /// Compact span operation names as a column beside their other attributes.
    pub message_column: bool,
    /// Fields whose canonical decimal integers can be queried as numeric lanes.
    pub integer_fields: Vec<String>,
    /// Columns given no per-block Bloom: values nothing looks up by equality.
    pub unbloomed: Vec<String>,
    /// (column, referenced column): id columns whose rows may point at the other column's ids
    /// in the same block, as a span's parent id is another span's id.
    pub id_refs: Vec<(String, String)>,
}

/// Row order within each stream of a planned object.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RowOrder {
    #[default]
    Time,
    /// By (field, timestamp). Blocks may overlap in time.
    Field(String),
    /// Bucket width uses the object's timestamp unit.
    BucketField(String, i64),
    /// Rows sharing the field's value kept together, groups by their earliest timestamp, rows
    /// within a group by time: blocks overlap in time only by a group's span.
    Grouped(String),
}

impl RowOrder {
    /// `field:NAME` or `field:NAME:BUCKET_TICKS`.
    pub fn parse(s: &str) -> Option<RowOrder> {
        let value = s.strip_prefix("field:")?;
        if let Some((field, width)) = value.split_once(':') {
            let width = width.parse::<i64>().ok()?;
            (!field.is_empty() && width > 0).then(|| Self::BucketField(field.to_owned(), width))
        } else {
            (!value.is_empty()).then(|| Self::Field(value.to_owned()))
        }
    }
}

/// Encodes `rows` as one object in memory. Returns the object, index length, time bounds and
/// summary bloom.
pub fn encode_object(
    rows: RowSpool,
    lines: &LineOpts,
    profile_hash: &str,
    no_text: bool,
    row_order: RowOrder,
    zstd_level: i32,
) -> Result<(Vec<u8>, usize, i64, i64, Vec<u8>), String> {
    let (out, _, idx_len, min_t, max_t, summary, _) = encode_spooled_object(
        rows, Vec::new(), profile_hash, no_text, None, row_order, &FieldHints::default(), zstd_level, lines,
    )?;
    Ok((out, idx_len, min_t, max_t, summary))
}

/// Returns the sink, object length, index length, time bounds, summary bloom and how well the message model fit the rows.
/// Where the term index spills, and the disk budget its spill file is charged to.
// Spill directory, its disk budget, and the row-offset cap K.
/// Where a term index spills, its disk and memory budgets, and its row-offset limit.
pub type TermSpill<'a> = (&'a Path, Option<std::sync::Arc<resource_budget::Budget>>, Option<std::sync::Arc<resource_budget::Budget>>, u32);

pub struct RankedRows<'a> {
    pub budget: &'a std::sync::Arc<resource_budget::Budget>,
    pub tenant: &'a str,
    pub fields: &'a [String],
    /// The caller reconstructs the same logical fields as its mutable-head reader.
    pub add: fn(&mut super::ranked_index::FieldBuilders, &str, &[(String, String)], &BlockRows, usize) -> Result<(), String>,
}

pub struct VectorRows<'a> {
    pub budget: &'a std::sync::Arc<resource_budget::Budget>,
    pub fields: &'a [String],
    pub dim: u16,
    pub chunk_chars: u32,
    pub model_fingerprint: u64,
    pub add: &'a dyn Fn(&mut super::vector_index::VectorFieldBuilders, &BlockRows, usize) -> Result<(), String>,
}

pub struct ObjectIndexes<'a> {
    pub terms: Option<TermSpill<'a>>,
    pub ranked: Option<RankedRows<'a>>,
    pub vectors: Option<VectorRows<'a>>,
}

pub fn encode_spooled_object<W: Write>(
    rows: RowSpool,
    sink: W,
    profile_hash: &str,
    no_text: bool,
    term_index: Option<TermSpill<'_>>,
    row_order: RowOrder,
    hints: &FieldHints,
    zstd_level: i32,
    lines: &LineOpts,
) -> Result<(W, usize, usize, i64, i64, Vec<u8>, PlanFit), String> {
    encode_spooled_object_with_indexes(
        rows, sink, profile_hash, no_text, ObjectIndexes { terms: term_index, ranked: None, vectors: None },
        row_order, hints, zstd_level, lines,
    )
}

pub fn encode_spooled_object_with_indexes<W: Write>(
    rows: RowSpool,
    sink: W,
    profile_hash: &str,
    no_text: bool,
    indexes: ObjectIndexes<'_>,
    row_order: RowOrder,
    hints: &FieldHints,
    zstd_level: i32,
    lines: &LineOpts,
) -> Result<(W, usize, usize, i64, i64, Vec<u8>, PlanFit), String> {
    let RowSpool { mut spool, mut streams, keys, field_names, .. } = rows;
    let field_name = match &row_order {
        RowOrder::Time => None,
        RowOrder::Field(name) | RowOrder::BucketField(name, _) | RowOrder::Grouped(name) => Some(name),
    };
    let cluster_key = field_name.and_then(|name| keys.iter().position(|k| k == name)).map(|id| id as u32);
    let mut min_t = i64::MAX;
    let mut max_t = i64::MIN;
    let mut summary_tokens = HashSet::with_capacity(32);

    for stream in streams.values_mut() {
        let entries = &mut stream.rows;
        if entries.is_empty() {
            continue;
        }
        entries.sort_by_key(|e| e.ts);
        super::spool::drop_repeats(entries, &mut spool)?;
        let s_min = entries.first().unwrap().ts;
        let s_max = entries.last().unwrap().ts;
        if s_min < min_t {
            min_t = s_min;
        }
        if s_max > max_t {
            max_t = s_max;
        }
        // After the bounds above, which read first/last of the time-sorted stream.
        if row_order != RowOrder::Time {
            let cluster = |r: &SpoolRow, spool: &mut Spool| match cluster_key {
                Some(id) => r.load_field(spool, id),
                None => Ok(Vec::new()),
            };
            let mut keyed = entries
                .iter()
                .map(|r| Ok((cluster(r, &mut spool)?, *r)))
                .collect::<Result<Vec<_>, String>>()?;
            match &row_order {
                RowOrder::Time => {}
                RowOrder::Field(_) => keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.ts.cmp(&b.1.ts))),
                RowOrder::BucketField(_, width) => keyed.sort_by(|a, b| {
                    (a.1.ts.div_euclid(*width), &a.0, a.1.ts).cmp(&(b.1.ts.div_euclid(*width), &b.0, b.1.ts))
                }),
                RowOrder::Grouped(_) => {
                    // Rows arrive time-sorted, so a group's first row holds its earliest timestamp.
                    let mut first: HashMap<&[u8], i64> = HashMap::new();
                    for (k, r) in &keyed {
                        first.entry(k.as_slice()).or_insert(r.ts);
                    }
                    let mut order: Vec<(i64, usize)> = keyed.iter().enumerate().map(|(i, (k, _))| (first[k.as_slice()], i)).collect();
                    order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| keyed[a.1].0.cmp(&keyed[b.1].0)).then(a.1.cmp(&b.1)));
                    let sorted: Vec<_> = order.into_iter().map(|(_, i)| keyed[i].1).collect();
                    keyed = sorted.into_iter().map(|r| (Vec::new(), r)).collect();
                }
            }
            *entries = keyed.into_iter().map(|k| k.1).collect();
        }
        for (k, v) in &stream.labels {
            summary_tokens.insert(token_hash(k.as_bytes(), v.as_bytes()));
        }
    }

    let stream_cols: Vec<Columns> = streams.values().map(|s| columns(&keys, s)).collect();
    let mut blocks: Vec<BlockSpec> = Vec::new();
    for (stream, cols) in streams.values().zip(&stream_cols) {
        let entries = &stream.rows;
        if entries.is_empty() {
            continue;
        }
        let ranges =
            split_block_ranges(entries.len(), |i| entries[i].ts, |i| entries[i].block_bytes());
        for range in ranges {
            blocks.push(BlockSpec { labels: &stream.labels, rows: &entries[range], cols });
        }
    }

    let mut zenc = BlockEncoder::new(zstd_level);
    let mut asm = ObjectAssembler::new(sink);
    if let Some(names) = field_names { asm.set_field_names(names); }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(TERM_THREADS);
    let mut terms = indexes.terms.map(|t| super::term_index::RowTokens::new(t.0, threads, t.1, t.2, t.3)).transpose()?;
    let mut ranked = match indexes.ranked {
        Some(r) => Some((super::ranked_index::FieldBuilders::new(r.budget, r.fields)?, r.tenant, r.add)),
        None => None,
    };
    let mut vectors = match indexes.vectors {
        Some(v) => Some((
            super::vector_index::VectorFieldBuilders::new(
                v.budget,
                v.fields,
                v.dim,
                v.chunk_chars,
                v.model_fingerprint,
            )?,
            v.add,
        )),
        None => None,
    };
    // Fields can reference the completed message file, so encode messages first.
    let mut written = if hints.message_column && lines.profile.is_none() && terms.is_none() && ranked.is_none() && vectors.is_none() {
        None
    } else {
        let local = if lines.profile.is_none() { local_profile(&blocks, &mut spool)? } else { None };
        // Top-k reads decompress only the text frames containing the winning rows. The
        // timestamp and attribute columns keep their ordinary, larger blocks.
        let block_bytes = super::ingest_raw::block_byte_limit();
        let frame_bytes = if ranked.is_some() || vectors.is_some() { block_bytes.min(8 << 10) } else { block_bytes };
        let mut survey = LineSurvey::new(lines, local, zstd_level, frame_bytes)?;
        if survey.reads() {
            for spec in &blocks {
                survey.add(&load_rows(spec, &mut spool)?.msgs());
            }
        }
        let mut lw = survey.writer();
        for spec in &blocks {
            let rows = load_rows(spec, &mut spool)?;
            if let Some((builder, tenant, add)) = &mut ranked {
                for i in 0..rows.len() { add(builder, tenant, spec.labels, &rows, i)?; }
            }
            if let Some((builder, add)) = &mut vectors {
                for i in 0..rows.len() { add(builder, &rows, i)?; }
            }
            let msgs = rows.msgs();
            let (pushed, tokenized) = std::thread::scope(|s| {
                let tok = terms.as_mut().map(|t| s.spawn(|| t.add_block(&msgs)));
                (lw.push(&msgs, &mut spool), tok.map_or(Ok(()), |h| h.join().unwrap_or_else(|_| Err("tokenizer panicked".into()))))
            });
            pushed?;
            tokenized?;
            asm.add_identifiers(&msgs);
        }
        Some(lw.finish(&mut spool)?)
    };
    let fit = written.as_ref().map_or_else(PlanFit::default, |w| w.fit);
    let mut first_row = 0u64;
    for spec in &blocks {
        let rows = load_rows(spec, &mut spool)?;
        if written.is_none() {
            let msgs = rows.msgs();
            asm.add_identifiers(&msgs);
        }
        let part = BlockPart { labels: spec.labels, rows: &rows };
        let mut blk = encode_line_block(&part, written.as_mut(), &mut spool, first_row, &mut zenc, hints, no_text)?;
        first_row += rows.len() as u64;
        refer_ids(&mut blk, &rows, hints, &mut zenc);
        asm.add_block(blk)?;
    }

    let prof_opt = if !profile_hash.is_empty() {
        Some(profile_hash)
    } else {
        None
    };

    if let Some(written) = written {
        asm.set_lines(spool, written.off, written.len, written.index);
    }
    drop(blocks);
    drop(stream_cols);
    drop(streams);
    if let Some(t) = terms {
        asm.set_term_index(t);
    }
    if let Some((builder, _, _)) = ranked {
        asm.set_ranked_index(builder);
    }
    if let Some((builder, _)) = vectors {
        asm.set_vector_index(builder);
    }
    let (sink, total, idx_len) = asm.finish(prof_opt, &mut zenc)?;
    let summary_bloom = build_bloom(&summary_tokens);
    Ok((sink, total, idx_len, min_t, max_t, summary_bloom, fit))
}

/// Tokenizer threads beside the encoder; tokenizing is cheaper per row than encoding.
const TERM_THREADS: usize = 3;

pub use super::training_policy::PlanFit;


#[cfg(test)]
mod tests {

    use super::*;
    use crate::{decode_timestamps, BlockDecoder};
    use crate::ingest_raw::build_legacy_msg_blooms;



    /// A GH-shaped row: `actor` and `repo` always, `org` when set.
    #[derive(Clone)]
    struct RawEntry {
        ts: i64,
        msg: Vec<u8>,
        actor: Vec<u8>,
        repo: Vec<u8>,
        org: Vec<u8>,
    }

    fn spool_rows(streams: &mut BTreeMap<String, Vec<RawEntry>>) -> RowSpool {
        let mut rows = RowSpool::new(Spool::memory());
        for (label, entries) in streams.iter_mut() {
            for e in std::mem::take(entries) {
                let fields: [(&str, &[u8]); 3] = [("actor", &e.actor), ("repo", &e.repo), ("org", &e.org)];
                let n = if e.org.is_empty() { 2 } else { 3 };
                rows.push(&[("type", label.as_str())], e.ts, &e.msg, &fields[..n]).unwrap();
            }
        }
        rows
    }

    fn encode_tslog_object(
        streams: &mut BTreeMap<String, Vec<RawEntry>>,
        profile_hash: &str,
        no_text: bool,
        row_order: RowOrder,
        zstd_level: i32,
    ) -> Result<(Vec<u8>, usize, i64, i64, Vec<u8>), String> {
        let rows = spool_rows(streams);
        encode_object(rows, &LineOpts::default(), profile_hash, no_text, row_order, zstd_level)
    }

    fn row(ts: i64, repo: &str) -> RawEntry {
        RawEntry {
            ts,
            msg: format!("{{\"repo\":\"{repo}\",\"ts\":{ts}}}").into_bytes(),
            actor: b"a".to_vec(),
            repo: repo.as_bytes().to_vec(),
            org: Vec::new(),
        }
    }

    #[test]
    fn field_blooms_read_back_after_streamed_blocks() {
        let rows = vec![row(1, "a/b"), row(2, "c/d")];
        let vals: Vec<&[u8]> = rows.iter().map(|r| r.repo.as_slice()).collect();
        let (want, _) = build_field_bloom(&vals, false);
        let mut streams = BTreeMap::from([("T".to_string(), rows)]);
        let (obj_bytes, ..) =
            encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1)
                .unwrap();
        let mut zdec = BlockDecoder::new();
        let obj = TslogObject::open(&obj_bytes, &mut zdec).unwrap();
        let (tok, _) = obj.bloom_dir.as_ref().unwrap().get_blooms(obj.data, 0, "repo").unwrap();
        assert_eq!(tok, &want[..]);
    }

    #[test]
    fn word_bloom_only_rejects_whole_word_needles() {
        use super::super::msg_bloom_may_match as may;
        let (tok, tri) = build_legacy_msg_blooms(&[&b"{\"k\":\"ab\"}"[..]]);
        assert!(may(&tok, &tri, b":\"ab", true));
        assert!(may(&tok, &tri, b"ab", true));
        assert!(!may(&tok, &tri, b"zzz", true));
        assert!(!may(&tok, &tri, b"zzz", false));
    }



    fn encode_and_read_ts(order: RowOrder) -> Vec<i64> {
        let rows = vec![row(200, "b"), row(300, "a"), row(50, "b"), row(100, "a")];
        let mut streams = BTreeMap::from([("T".to_string(), rows)]);
        let (obj, _, min_t, max_t, _) =
            encode_tslog_object(&mut streams, "", true, order, 1).unwrap();
        assert_eq!((min_t, max_t), (50, 300));

        let mut zdec = BlockDecoder::new();
        let tslog = TslogObject::open(&obj, &mut zdec).unwrap();
        assert_eq!(tslog.entries.len(), 1);
        let e = &tslog.entries[0];
        assert_eq!((e.min_t, e.max_t), (50, 300));
        let mut scratch = Vec::new();
        let raw = tslog.read_range(e.ts_range.0, e.ts_range.1, &mut scratch);
        decode_timestamps(raw, e.count, &mut zdec).unwrap()
    }

    #[test]
    fn repo_order_clusters_rows_and_round_trips_negative_deltas() {
        assert_eq!(encode_and_read_ts(RowOrder::Field("repo".into())), [100, 300, 50, 200]);
    }

    #[test]
    fn time_order_keeps_rows_sorted() {
        assert_eq!(encode_and_read_ts(RowOrder::Time), [50, 100, 200, 300]);
    }

    #[test]
    fn bucket_repo_order_clusters_within_buckets() {
        // Buckets of 200: {50, 100} and {200, 300}.
        assert_eq!(encode_and_read_ts(RowOrder::BucketField("repo".into(), 200)), [100, 50, 300, 200]);
        assert_eq!(RowOrder::parse("field:repo:3600000"), Some(RowOrder::BucketField("repo".into(), 3_600_000)));
        assert_eq!(RowOrder::parse("repo-10m"), None);
    }

    // Several blocks' worth of rows whose repo cycles fast relative to time.
}
