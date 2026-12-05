//! Blocked object index (IDX5). Symbols, series records, postings and chunk descriptors live in
//! independently compressed blocks behind a small directory, so a selective query decodes only
//! the blocks it touches while a full scan still reads every block once. Labels whose values are
//! sorted along the series order (the leading sort keys) need no postings: a binary search over
//! block heads finds them.
use super::{framing, encoder, payload, LabelMatcher, Labels, MatchOp, TsmChunkDescriptor, TsmSeriesEntry};
use crate::bloom::{append_uvarint, append_varint};
use crate::cache::{CacheRef, ObjectCache};
use crate::storage::{FetchPolicy, ObjectStore};
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

mod flights;

pub(super) const SYMBOLS_PER_BLOCK: usize = 4096;
pub(super) const RECORDS_PER_BLOCK: usize = 4096;
pub(super) const POSTINGS_PER_BLOCK: usize = 1024;
pub(super) const CHUNKS_PER_BLOCK: usize = 1024;
/// Indexes up to this size are decoded whole once read.
pub(super) const WHOLE_READ_LIMIT: u64 = 1 << 20;
/// Least bytes read from the end of an index to capture its directory in one request.
pub(super) const DIRECTORY_PROBE: u64 = 256 << 10;

/// Bytes to read from the end of an index of `index_len` bytes (0 when unknown) in the first
/// request: the directory, the chunk descriptors behind it, and a small index whole. Reading
/// further costs more in transfer than the posting round it would save.
pub(super) fn tail_read(index_len: u64) -> u64 {
    if index_len > 0 { DIRECTORY_PROBE.min(index_len) } else { DIRECTORY_PROBE }
}
const BLOCK_RAW_LIMIT: usize = 32 << 20;
const DIRECTORY_RAW_LIMIT: usize = 64 << 20;
const NONE: u32 = u32::MAX;

/// The values a matcher admits when it is an equality or a regex that is only an alternation
/// of literals, as PromQL clients write multi-value filters.
fn literal_values(m: &LabelMatcher) -> Option<Vec<&str>> {
    let literal = |s: &&str| !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || "_-:/ ,=@".contains(c));
    match m.op {
        MatchOp::Eq if !m.value.is_empty() => Some(vec![m.value.as_str()]),
        MatchOp::Regex => {
            let values: Vec<&str> = m.value.split('|').collect();
            (values.len() <= 1024 && values.iter().all(literal)).then_some(values)
        }
        _ => None,
    }
}

/// Record blocks `[start, stop)` where a sorted label may hold a value in `lo..=hi`, from the
/// per-block first values: the preceding block too, where the value may first appear, and a
/// block whose first value is greater cannot match.
fn sorted_span(firsts: &[u32], lo: u32, hi: u32) -> (usize, usize) {
    let start = firsts.partition_point(|&f| f == NONE || f < lo).saturating_sub(1);
    let stop = firsts.partition_point(|&f| f == NONE || f <= hi);
    (start, stop)
}
/// Admits bytes against a memory budget before they are allocated.
pub(super) type Reserve<'a> = &'a mut dyn FnMut(usize) -> Result<(), String>;

/// A decoded block: resident for an eagerly decoded index, or pinned in the shared cache.
pub(super) enum Held<T> { Eager(Arc<T>), Cached(CacheRef<T>) }
impl<T> Clone for Held<T> {
    fn clone(&self) -> Self { match self { Held::Eager(a) => Held::Eager(a.clone()), Held::Cached(c) => Held::Cached(c.clone()) } }
}
impl<T> std::ops::Deref for Held<T> {
    type Target = T;
    fn deref(&self) -> &T { match self { Held::Eager(a) => a, Held::Cached(c) => c } }
}

// ---------------------------------------------------------------------------------------------
// writer
// ---------------------------------------------------------------------------------------------

pub(super) struct IndexSeries<'a> {
    pub labels: &'a [(u32, u32)],
    pub chunk_ordinal: usize,
    pub min_t: i64,
    pub max_t: i64,
}

const INDEX_COMPRESSION_LEVEL: i32 = 6;
const IMPLICIT_COUNT: u8 = 0x80;

struct BlockWriter<'a> { zstd: &'a mut crate::compression::Encoder, scratch: Vec<u8>, out: Vec<u8> }

impl BlockWriter<'_> {
    fn push(&mut self, raw: &mut Vec<u8>) -> Result<u64, String> {
        self.zstd.compress_into(raw, INDEX_COMPRESSION_LEVEL, &mut self.scratch)?;
        self.out.extend_from_slice(&self.scratch);
        raw.clear();
        Ok(self.scratch.len() as u64)
    }
}

// A label count cannot exceed the u32 symbol space. This marker distinguishes
// column deltas from the absolute symbol ordinals in earlier record blocks.
const LABEL_DELTAS: [u8; 5] = [0x80, 0x80, 0x80, 0x80, 0x10];

fn write_records(raw: &mut Vec<u8>, block: &[IndexSeries]) {
    raw.extend_from_slice(&LABEL_DELTAS);
    for s in block { append_uvarint(raw, s.labels.len() as u64); }
    let width = block.iter().map(|s| s.labels.len()).max().unwrap_or(0);
    for column in 0..width {
        let mut previous = 0i64;
        for s in block.iter().filter(|s| s.labels.len() > column) {
            let name = i64::from(s.labels[column].0);
            append_varint(raw, name - previous);
            previous = name;
        }
        let mut previous = 0i64;
        for s in block.iter().filter(|s| s.labels.len() > column) {
            let value = i64::from(s.labels[column].1);
            append_varint(raw, value - previous);
            previous = value;
        }
    }
    let mut previous = 0i64;
    for s in block { append_varint(raw, s.chunk_ordinal as i64 - previous); previous = s.chunk_ordinal as i64; }
    for s in block { append_varint(raw, s.min_t); }
    for s in block { append_varint(raw, s.max_t); }
}

fn write_chunks(raw: &mut Vec<u8>, block: &[TsmChunkDescriptor]) {
    for c in block { append_uvarint(raw, c.len); }
    for c in block { raw.push(c.kind | if c.implicit_count { IMPLICIT_COUNT } else { 0 }); }
    for c in block.iter().filter(|c| c.kind != 0) { append_uvarint(raw, c.count as u64); }
    for c in block.iter().filter(|c| c.kind == 5) { append_uvarint(raw, c.clock as u64); }
}

/// Chunk descriptor blocks compressed as descriptors arrive, so a writer never holds
/// one descriptor per physical chunk.
#[derive(Default)]
pub(super) struct ChunkBlocks { count: usize, bytes: Vec<u8>, lens: Vec<u64>, heads: Vec<u64>, pending: Vec<TsmChunkDescriptor>, scratch: Vec<u8> }

impl ChunkBlocks {
    pub(super) fn push(&mut self, zstd: &mut crate::compression::Encoder, descriptor: TsmChunkDescriptor) -> Result<(), String> {
        if self.pending.is_empty() { self.heads.push(descriptor.off); }
        self.pending.push(descriptor);
        self.count += 1;
        if self.pending.len() == CHUNKS_PER_BLOCK { self.flush(zstd)?; }
        Ok(())
    }

    fn flush(&mut self, zstd: &mut crate::compression::Encoder) -> Result<(), String> {
        if self.pending.is_empty() { return Ok(()); }
        let mut raw = Vec::new();
        write_chunks(&mut raw, &self.pending);
        zstd.compress_into(&raw, INDEX_COMPRESSION_LEVEL, &mut self.scratch)?;
        self.bytes.extend_from_slice(&self.scratch);
        self.lens.push(self.scratch.len() as u64);
        self.pending.clear();
        Ok(())
    }

    pub(super) fn finish(mut self, zstd: &mut crate::compression::Encoder) -> Result<Self, String> {
        self.flush(zstd)?;
        Ok(self)
    }

    #[cfg(test)]
    fn of(zstd: &mut crate::compression::Encoder, descriptors: &[TsmChunkDescriptor]) -> Self {
        let mut blocks = Self::default();
        for d in descriptors { blocks.push(zstd, d.clone()).unwrap(); }
        blocks.finish(zstd).unwrap()
    }
}

/// Writes the complete index region: blocks, the compressed directory, and its 4-byte length.
pub(super) fn write_index(zstd: &mut crate::compression::Encoder, symbols: &[&str], series: &[IndexSeries],
    chunks: &ChunkBlocks, clocks: &[encoder::EncodedClock], chunk_region_len: u64) -> Result<Vec<u8>, String> {
    if !chunks.pending.is_empty() { return Err("metrics chunk blocks were not finished".into()); }
    // Label names whose values never decrease along the series order are found by search.
    let mut last = vec![NONE; symbols.len()];
    let mut monotone = vec![true; symbols.len()];
    let mut used = vec![false; symbols.len()];
    for s in series {
        for &(name, value) in s.labels {
            let name = name as usize;
            used[name] = true;
            if last[name] != NONE && value < last[name] { monotone[name] = false; }
            last[name] = value;
        }
    }
    let mut triples: Vec<(u32, u32, u32)> = Vec::new();
    for (ord, s) in series.iter().enumerate() {
        for &(name, value) in s.labels {
            if !monotone[name as usize] { triples.push((name, value, ord as u32)); }
        }
    }
    triples.sort_unstable();
    let mut keys: Vec<(u32, u32, usize, usize)> = Vec::new();
    for (i, &(name, value, _)) in triples.iter().enumerate() {
        match keys.last_mut() {
            Some(last) if (last.0, last.1) == (name, value) => last.3 = i + 1,
            _ => keys.push((name, value, i, i + 1)),
        }
    }

    let mut dir = b"IDX5".to_vec();
    for n in [symbols.len() as u64, series.len() as u64, chunks.count as u64, keys.len() as u64, chunk_region_len,
        SYMBOLS_PER_BLOCK as u64, RECORDS_PER_BLOCK as u64, POSTINGS_PER_BLOCK as u64, CHUNKS_PER_BLOCK as u64] {
        append_uvarint(&mut dir, n);
    }
    let mut w = BlockWriter { zstd, scratch: Vec::new(), out: Vec::new() };
    let mut raw = Vec::new();

    append_uvarint(&mut dir, symbols.len().div_ceil(SYMBOLS_PER_BLOCK) as u64);
    for block in symbols.chunks(SYMBOLS_PER_BLOCK) {
        // Front coding: each symbol stores the byte length shared with its predecessor and the rest.
        let mut previous = "";
        for sym in block {
            let mut shared = previous.bytes().zip(sym.bytes()).take_while(|(a, b)| a == b).count();
            while !sym.is_char_boundary(shared) { shared -= 1; }
            append_uvarint(&mut raw, shared as u64);
            append_uvarint(&mut raw, (sym.len() - shared) as u64);
            raw.extend_from_slice(&sym.as_bytes()[shared..]);
            previous = sym;
        }
        let len = w.push(&mut raw)?;
        append_uvarint(&mut dir, len);
        append_uvarint(&mut dir, block[0].len() as u64);
        dir.extend_from_slice(block[0].as_bytes());
    }

    append_uvarint(&mut dir, series.len().div_ceil(RECORDS_PER_BLOCK) as u64);
    for block in series.chunks(RECORDS_PER_BLOCK) {
        write_records(&mut raw, block);
        let len = w.push(&mut raw)?;
        append_uvarint(&mut dir, len);
    }

    append_uvarint(&mut dir, keys.len().div_ceil(POSTINGS_PER_BLOCK) as u64);
    for block in keys.chunks(POSTINGS_PER_BLOCK) {
        let (mut name, mut value) = (0u32, 0u32);
        for &(n, v, _, _) in block {
            append_uvarint(&mut raw, (n - name) as u64);
            append_uvarint(&mut raw, if n == name { (v - value) as u64 } else { v as u64 });
            name = n; value = v;
        }
        let mut first = 0i64;
        for &(_, _, start, stop) in block {
            let list = &triples[start..stop];
            append_uvarint(&mut raw, list.len() as u64);
            append_varint(&mut raw, list[0].2 as i64 - first);
            first = list[0].2 as i64;
            for pair in list.windows(2) { append_uvarint(&mut raw, (pair[1].2 - pair[0].2) as u64); }
        }
        let len = w.push(&mut raw)?;
        append_uvarint(&mut dir, len);
        append_uvarint(&mut dir, block[0].0 as u64);
        append_uvarint(&mut dir, block[0].1 as u64);
    }

    append_uvarint(&mut dir, chunks.lens.len() as u64);
    w.out.extend_from_slice(&chunks.bytes);
    for &len in &chunks.lens { append_uvarint(&mut dir, len); }
    for &head in &chunks.heads { append_uvarint(&mut dir, head); }

    let monotone_names: Vec<usize> = (0..symbols.len()).filter(|&n| used[n] && monotone[n]).collect();
    append_uvarint(&mut dir, monotone_names.len() as u64);
    for name in monotone_names {
        append_uvarint(&mut dir, name as u64);
        // A block without the label carries the last value seen, so a lookup never starts
        // past an earlier block that still holds the value.
        let mut last = None;
        for block in series.chunks(RECORDS_PER_BLOCK) {
            let value_in = |s: &IndexSeries| s.labels.iter().find(|l| l.0 as usize == name).map(|l| l.1);
            let first = block.iter().find_map(value_in).or(last);
            last = block.iter().rev().find_map(value_in).or(last);
            append_uvarint(&mut dir, first.map_or(0, |v| v as u64 + 1));
        }
    }

    append_uvarint(&mut dir, clocks.len() as u64);
    for clock in clocks {
        append_uvarint(&mut dir, clock.count as u64);
        append_uvarint(&mut dir, clock.payload.len() as u64);
        dir.extend_from_slice(&clock.payload);
    }
    let dir_len = w.push(&mut dir)?;
    let mut out = w.out;
    out.extend_from_slice(&u32::try_from(dir_len).map_err(|_| "metrics index directory exceeds format size limit")?.to_le_bytes());
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// decoded blocks
// ---------------------------------------------------------------------------------------------

struct SymbolBlock { text: String, ends: Vec<u32> }

impl SymbolBlock {
    fn get(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.text[start..self.ends[i] as usize]
    }
    fn len(&self) -> usize { self.ends.len() }
}

/// Series records with label names shared per schema and times relative to a block base, so a
/// decoded block stays small enough for the shared cache to hold a large index.
struct RecordBlock {
    schemas: Vec<Vec<u32>>,
    schema: Vec<u16>,
    label_ends: Vec<u32>,
    values: Vec<u32>,
    chunk: Vec<u32>,
    times: TimeBounds,
}

enum TimeBounds {
    Compact { base: i64, min: Vec<i32>, max: Vec<i32> },
    Wide { min: Vec<i64>, max: Vec<i64> },
}

impl TimeBounds {
    fn bytes(&self) -> usize {
        match self {
            Self::Compact { min, max, .. } => (min.capacity() + max.capacity()) * 4,
            Self::Wide { min, max } => (min.capacity() + max.capacity()) * 8,
        }
    }
    fn get(&self, i: usize) -> (i64, i64) {
        match self {
            Self::Compact { base, min, max } => (base + min[i] as i64, base + max[i] as i64),
            Self::Wide { min, max } => (min[i], max[i]),
        }
    }
}

impl RecordBlock {
    fn values(&self, i: usize) -> &[u32] {
        if self.label_ends.is_empty() {
            // Every series shares the block's single schema.
            let width = self.schemas[0].len();
            return &self.values[i * width..(i + 1) * width];
        }
        let start = if i == 0 { 0 } else { self.label_ends[i - 1] as usize };
        &self.values[start..self.label_ends[i] as usize]
    }
    fn labels(&self, i: usize) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.schemas[self.schema[i] as usize].iter().copied().zip(self.values(i).iter().copied())
    }
    fn value_of(&self, i: usize, name: u32) -> Option<u32> {
        let slot = self.schemas[self.schema[i] as usize].binary_search(&name).ok()?;
        Some(self.values(i)[slot])
    }
    fn bounds(&self, i: usize) -> (i64, i64) {
        self.times.get(i)
    }
    fn len(&self) -> usize { self.chunk.len() }
}

struct PostingBlock { keys: Vec<(u32, u32)>, ends: Vec<u32>, ords: Vec<u32> }

/// Packed descriptor, expanded into `TsmChunkDescriptor` on access.
#[derive(Clone, Copy)]
struct PackedChunk { off: u64, len: u32, count: u32, clock: u16, kind: u8, implicit_count: bool }

impl PackedChunk {
    fn descriptor(&self) -> TsmChunkDescriptor {
        TsmChunkDescriptor { off: self.off, len: self.len as u64, kind: self.kind, implicit_count: self.implicit_count, count: self.count as usize, clock: self.clock as usize }
    }
}

struct ChunkBlock { descriptors: Vec<PackedChunk> }

fn block_overhead<T>() -> usize {
    std::mem::size_of::<T>() + std::mem::size_of::<crate::resources::Reservation>() + 2 * std::mem::size_of::<usize>()
}

fn parse_symbols(raw: &[u8], count: usize, head: &str, reserve: Reserve<'_>) -> Result<(SymbolBlock, usize), String> {
    // Front coding can expand far beyond the frame size. Count bytes without materializing
    // prefixes, then allocate once so neither growth nor shrink copies escape admission.
    let mut sizes = framing::Reader::new(raw);
    let (mut previous, mut total) = (0usize, 0usize);
    for _ in 0..count {
        let shared = sizes.size(previous)?;
        previous = shared.checked_add(sizes.frame()?.len()).ok_or("metrics symbol size overflow")?;
        total = total.checked_add(previous).filter(|&n| n <= u32::MAX as usize).ok_or("metrics symbol block too large")?;
    }
    sizes.finish()?;
    reserve(total.checked_add(count * 4 + block_overhead::<SymbolBlock>()).ok_or("metrics symbol size overflow")?)?;
    let mut r = framing::Reader::new(raw);
    let mut text = Vec::with_capacity(total);
    let mut ends = Vec::with_capacity(count);
    let mut start = 0usize;
    for i in 0..count {
        let shared = r.size(text.len() - start)?;
        if i == 0 && shared != 0 { return Err("metrics symbol shares prefix with nothing".into()); }
        let rest = r.frame()?;
        let next = text.len();
        text.extend_from_within(start..start + shared);
        text.extend_from_slice(rest);
        if i > 0 && text[start..next] >= text[next..] { return Err("unsorted metrics symbols".into()); }
        start = next;
        ends.push(text.len() as u32);
    }
    r.finish()?;
    let text = String::from_utf8(text).map_err(|e| e.to_string())?;
    if ends.iter().any(|&end| !text.is_char_boundary(end as usize)) { return Err("metrics symbol splits a character".into()); }
    if ends.is_empty() || &text[..ends[0] as usize] != head { return Err("metrics symbol block disagrees with directory".into()); }
    let bytes = text.capacity() + ends.capacity() * 4 + block_overhead::<SymbolBlock>();
    Ok((SymbolBlock { text, ends }, bytes))
}

fn parse_records(raw: &[u8], count: usize, n_symbols: usize, n_chunks: usize, reserve: Reserve<'_>) -> Result<(RecordBlock, usize), String> {
    use std::mem::size_of;
    // Counts, label ends, schema IDs, sort order, chunks and wide bounds coexist.
    reserve(count * (2 * size_of::<usize>() + 4 + 2 + 4 + 16) + block_overhead::<RecordBlock>())?;
    let deltas = raw.strip_prefix(&LABEL_DELTAS);
    let mut r = framing::Reader::new(deltas.unwrap_or(raw));
    let mut counts = Vec::with_capacity(count);
    let mut total = 0usize;
    for _ in 0..count {
        let n = r.size((r.remaining() / 2).min(n_symbols))?;
        total = total.checked_add(n).ok_or("metrics label count overflow")?;
        if total > r.remaining() / 2 { return Err("metrics labels exceed index payload".into()); }
        counts.push(n);
    }
    reserve(total * 8)?;
    let mut label_ends = Vec::with_capacity(count);
    let mut end = 0u32;
    for &n in &counts { end += n as u32; label_ends.push(end); }
    let mut names = vec![0u32; total];
    let mut values = vec![0u32; total];
    let width = counts.iter().copied().max().unwrap_or(0);
    let symbol = |r: &mut framing::Reader<'_>, previous: &mut u32| -> Result<u32, String> {
        let value = if deltas.is_some() {
            i64::from(*previous).checked_add(r.int()?).and_then(|v| u32::try_from(v).ok())
        } else { u32::try_from(r.uv()?).ok() };
        let value = value.filter(|v| (*v as usize) < n_symbols).ok_or("metrics symbol ordinal out of bounds")?;
        *previous = value;
        Ok(value)
    };
    for column in 0..width {
        let mut previous = 0;
        for (i, &n) in counts.iter().enumerate().filter(|(_, n)| **n > column) {
            let slot = label_ends[i] as usize - n + column;
            let name = symbol(&mut r, &mut previous)?;
            if column > 0 && names[slot - 1] >= name { return Err("unsorted metrics label names".into()); }
            names[slot] = name;
        }
        let mut previous = 0;
        for (i, &n) in counts.iter().enumerate().filter(|(_, n)| **n > column) {
            values[label_ends[i] as usize - n + column] = symbol(&mut r, &mut previous)?;
        }
    }
    let labels = |i: usize| &names[label_ends[i] as usize - counts[i]..label_ends[i] as usize];
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_unstable_by(|&a, &b| labels(a).cmp(labels(b)));
    let unique = order.iter().enumerate().filter(|&(j, &i)| j == 0 || labels(order[j - 1]) != labels(i));
    let (mut n_schemas, mut schema_names) = (0, 0);
    for (_, &i) in unique { n_schemas += 1; schema_names += counts[i]; }
    reserve(n_schemas * size_of::<Vec<u32>>() + schema_names * 4)?;
    let mut schemas: Vec<Vec<u32>> = Vec::with_capacity(n_schemas);
    let mut schema = vec![0u16; count];
    for i in order {
        let key = labels(i);
        if schemas.last().is_none_or(|last| last != key) { schemas.push(key.to_vec()); }
        schema[i] = u16::try_from(schemas.len() - 1).map_err(|_| "too many metrics label schemas in block")?;
    }
    let mut chunk = Vec::with_capacity(count);
    let mut previous = 0i64;
    for _ in 0..count {
        previous = previous.checked_add(r.int()?).filter(|&v| v >= 0 && v < n_chunks as i64)
            .ok_or("metrics physical chunk ordinal out of bounds")?;
        chunk.push(previous as u32);
    }
    let mut wide_min = Vec::with_capacity(count);
    for _ in 0..count { wide_min.push(r.int()?); }
    let mut wide_max = Vec::with_capacity(count);
    for lo in &wide_min {
        let hi = r.int()?;
        if *lo > hi { return Err("reversed metrics series bounds".into()); }
        wide_max.push(hi);
    }
    r.finish()?;
    let base_t = wide_min.iter().copied().min().unwrap_or(0);
    let compact = wide_max.iter().all(|&t| t.checked_sub(base_t).is_some_and(|dt| dt <= i32::MAX as i64));
    let times = if compact {
        reserve(count * 8)?;
        TimeBounds::Compact { base: base_t,
            min: wide_min.iter().map(|&t| (t - base_t) as i32).collect(),
            max: wide_max.iter().map(|&t| (t - base_t) as i32).collect() }
    } else { TimeBounds::Wide { min: wide_min, max: wide_max } };
    if schemas.len() == 1 { label_ends = Vec::new(); }
    let bytes = schemas.iter().map(|s| s.capacity() * 4 + 24).sum::<usize>() + schema.capacity() * 2
        + (label_ends.capacity() + values.capacity() + chunk.capacity()) * 4 + times.bytes() + block_overhead::<RecordBlock>();
    Ok((RecordBlock { schemas, schema, label_ends, values, chunk, times }, bytes))
}

fn parse_postings(raw: &[u8], count: usize, head: (u32, u32), n_symbols: usize, n_series: usize, reserve: Reserve<'_>) -> Result<(PostingBlock, usize), String> {
    let mut sizes = framing::Reader::new(raw);
    for _ in 0..count { sizes.uv()?; sizes.uv()?; }
    let mut total = 0usize;
    for _ in 0..count {
        let n = sizes.size(n_series.min(sizes.remaining()))?;
        total = total.checked_add(n).filter(|&n| n <= u32::MAX as usize).ok_or("metrics posting block too large")?;
        for _ in 0..n { sizes.uv()?; }
    }
    sizes.finish()?;
    reserve(total.checked_mul(4).and_then(|n| n.checked_add(count * 12 + block_overhead::<PostingBlock>())).ok_or("metrics posting size overflow")?)?;
    let mut r = framing::Reader::new(raw);
    let mut keys = Vec::with_capacity(count);
    let (mut name, mut value) = (0u32, 0u32);
    for i in 0..count {
        let n = r.size(n_symbols - 1 - name as usize)? as u32 + name;
        value = if n == name { r.size(n_symbols - 1 - value as usize)? as u32 + value } else { r.size(n_symbols - 1)? as u32 };
        if i > 0 && keys[i - 1] >= (n, value) { return Err("unsorted metrics postings".into()); }
        name = n;
        keys.push((name, value));
    }
    if keys.first() != Some(&head) { return Err("metrics posting block disagrees with directory".into()); }
    let mut ends = Vec::with_capacity(count);
    let mut ords = Vec::with_capacity(total);
    let mut first = 0i64;
    for _ in 0..count {
        let n = r.size(n_series.min(r.remaining()))?;
        if n == 0 { return Err("empty metrics posting list".into()); }
        first = first.checked_add(r.int()?).filter(|&v| v >= 0 && v < n_series as i64).ok_or("metrics posting ordinal out of bounds")?;
        let mut ord = first as u64;
        ords.push(ord as u32);
        for _ in 1..n {
            ord = ord.checked_add(r.uv()?).filter(|&v| v < n_series as u64).ok_or("metrics posting ordinal out of bounds")?;
            if ord == ords.last().copied().unwrap() as u64 { return Err("repeated metrics posting ordinal".into()); }
            ords.push(ord as u32);
        }
        ends.push(ords.len() as u32);
    }
    r.finish()?;
    let bytes = (keys.capacity() * 2 + ends.capacity() + ords.capacity()) * 4 + block_overhead::<PostingBlock>();
    Ok((PostingBlock { keys, ends, ords }, bytes))
}

fn parse_chunks(raw: &[u8], count: usize, first_off: u64, end: Option<u64>, reserve: Reserve<'_>) -> Result<(ChunkBlock, usize), String> {
    reserve(count * std::mem::size_of::<PackedChunk>() + block_overhead::<ChunkBlock>())?;
    let mut r = framing::Reader::new(raw);
    let mut descriptors = Vec::with_capacity(count);
    let mut off = first_off;
    for _ in 0..count {
        let len = r.uv()?;
        if len == 0 { return Err("empty physical metrics payload".into()); }
        descriptors.push(PackedChunk { off, len: u32::try_from(len).map_err(|_| "metrics chunk exceeds packed length")?,
            count: 0, clock: 0, kind: 0, implicit_count: false });
        off = off.checked_add(len).ok_or("metrics physical chunk length overflow")?;
    }
    if end.is_some_and(|end| end != off) { return Err("metrics physical chunk lengths do not cover data region".into()); }
    for c in &mut descriptors {
        let tag = r.take(1)?[0];
        c.kind = tag & !IMPLICIT_COUNT;
        c.implicit_count = tag & IMPLICIT_COUNT != 0;
        if c.implicit_count && c.kind == 0 { return Err("standalone metrics chunk lacks value count".into()); }
        if !matches!(c.kind, 0 | 4 | 5) { return Err("unknown metrics descriptor kind".into()); }
    }
    for c in descriptors.iter_mut().filter(|c| c.kind != 0) {
        c.count = r.size(if c.kind == 5 { encoder::CLOCK_MAX_SAMPLES } else { 1 << 24 })? as u32;
        if c.count < 2 { return Err("indexed timestamp count below minimum".into()); }
    }
    for c in descriptors.iter_mut().filter(|c| c.kind == 5) { c.clock = r.size(encoder::CLOCK_MAX_ENTRIES - 1)? as u16; }
    r.finish()?;
    let bytes = descriptors.capacity() * std::mem::size_of::<PackedChunk>() + block_overhead::<ChunkBlock>();
    Ok((ChunkBlock { descriptors }, bytes))
}

#[cfg(test)]
pub(super) fn parse_clock_table(r: &mut framing::Reader<'_>) -> Result<Vec<Vec<i64>>, String> {
    parse_clocks(r, &mut |_| Ok(())).map(|(clocks, _)| clocks)
}

fn parse_clocks(r: &mut framing::Reader<'_>, reserve: Reserve<'_>) -> Result<(Vec<Vec<i64>>, Vec<encoder::EncodedClock>), String> {
    let count = r.size(encoder::CLOCK_MAX_ENTRIES)?;
    reserve(count * (std::mem::size_of::<Vec<i64>>() + std::mem::size_of::<encoder::EncodedClock>()))?;
    let mut clocks = Vec::with_capacity(count);
    let mut encoded = Vec::with_capacity(count);
    let (mut samples, mut bytes) = (0, 0);
    for _ in 0..count {
        let n = r.size(encoder::CLOCK_MAX_SAMPLES - samples)?;
        if n < 2 { return Err("shared timestamp count below minimum".into()); }
        let payload = r.frame()?;
        bytes += payload.len();
        if bytes > encoder::CLOCK_MAX_BYTES { return Err("shared timestamp table exceeds byte bound".into()); }
        reserve(payload.len())?;
        let times = payload::times_reserved(payload, n, reserve)?;
        if times.len() != n || times.windows(2).any(|w| w[0] >= w[1]) {
            return Err("invalid shared timestamp clock".into());
        }
        samples += n;
        clocks.push(times);
        encoded.push(encoder::EncodedClock { count: n, payload: payload.to_vec() });
    }
    Ok((clocks, encoded))
}

// ---------------------------------------------------------------------------------------------
// directory and index
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BlockRef { off: u64, len: usize }

/// Where an index's bytes come from: a resident copy of the index region, or ranged reads of
/// the object at `key`, whose index region starts at `base`.
struct Source { resident: Option<Arc<Vec<u8>>>, object: Option<(Arc<dyn ObjectStore>, String)>, base: u64 }

impl Source {
    fn resident_block(&self, block: BlockRef) -> Option<&[u8]> {
        let bytes = self.resident.as_ref()?;
        bytes.get(usize::try_from(block.off).ok()?..usize::try_from(block.off).ok()?.checked_add(block.len)?)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub(super) enum Section { Symbols, Records, Postings, Chunks }
impl Section {
    fn tag(self) -> &'static str { match self { Section::Symbols => "s", Section::Records => "r", Section::Postings => "p", Section::Chunks => "c" } }
}

/// A read a query already knows it needs: an index block, or a byte range of the object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Want { Block(Section, usize), Range(u64, u64) }

pub struct TsmIndex {
    n_symbols: usize,
    n_series: usize,
    n_chunks: usize,
    n_postings: usize,
    chunk_region_len: u64,
    index_len: u64,
    per: [usize; 4],
    symbols: Vec<BlockRef>,
    symbol_heads: Vec<String>,
    records: Vec<BlockRef>,
    postings: Vec<BlockRef>,
    posting_heads: Vec<(u32, u32)>,
    chunks: Vec<BlockRef>,
    chunk_heads: Vec<u64>,
    /// Sorted label names with, per record block, the first value ordinal seen so far.
    monotone: Vec<(u32, Vec<u32>)>,
    clocks: Vec<Vec<i64>>,
    #[cfg(test)]
    encoded_clocks: Vec<encoder::EncodedClock>,
    source: Source,
    fetch: FetchPolicy,
    flights: flights::Flights<Want, FetchedItem>,
    /// Weak: indexes are themselves cached here, so a strong handle would form a cycle.
    cache: std::sync::Weak<ObjectCache>,
    prefix: String,
    /// Small indexes keep every decoded block resident instead of going through the cache.
    eager: Option<Eager>,
    eager_bytes: usize,
}

struct Eager {
    symbols: Vec<Arc<SymbolBlock>>,
    records: Vec<Arc<RecordBlock>>,
    postings: Vec<Arc<PostingBlock>>,
    chunks: Vec<Arc<ChunkBlock>>,
}

impl std::fmt::Debug for TsmIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TsmIndex").field("series", &self.n_series).field("symbols", &self.n_symbols).field("chunks", &self.n_chunks).finish()
    }
}

/// Splits an index region into its block bytes length and compressed directory.
pub(super) fn split_directory(index_len: u64, tail: &[u8], tail_off: u64) -> Result<(u64, &[u8]), String> {
    if index_len < 4 || tail.len() < 4 { return Err("metrics index region too short".into()); }
    let dir_len = u32::from_le_bytes(tail[tail.len() - 4..].try_into().unwrap()) as u64;
    let blocks_len = index_len.checked_sub(dir_len + 4).ok_or("metrics index directory exceeds index region")?;
    let start = blocks_len.checked_sub(tail_off).ok_or("metrics index directory outside tail read")? as usize;
    Ok((blocks_len, &tail[start..tail.len() - 4]))
}

impl TsmIndex {
    /// Parses a complete in-memory index region.
    pub fn from_bytes(index: &[u8]) -> Result<TsmIndex, String> { Self::from_bytes_reserved(index, &mut |_| Ok(())) }

    /// Parses and decodes a complete in-memory index region, admitting allocations through `reserve`.
    pub fn from_bytes_reserved(index: &[u8], reserve: Reserve<'_>) -> Result<TsmIndex, String> {
        let (_, dir) = split_directory(index.len() as u64, index, 0)?;
        reserve(index.len())?;
        let source = Source { resident: Some(Arc::new(index.to_vec())), object: None, base: 0 };
        Self::parse(dir, index.len() as u64, source, FetchPolicy { gap: 0, parallelism: 1 }, ObjectCache::new(1), String::new(), true, reserve)
    }

    /// Opens an index whose blocks are read on demand from `bucket`. `tail` is the end of the
    /// index region as read, starting `tail_off` bytes into it, with the directory at its end.
    /// The blocks that arrived in the tail, chunk descriptors and then postings, are decoded
    /// into the cache now so they never cost a request of their own.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(tail: Vec<u8>, tail_off: u64, index_len: u64, bucket: Arc<dyn ObjectStore>, key: &str, base: u64,
        fetch: FetchPolicy, cache: Arc<ObjectCache>, reserve: Reserve<'_>) -> Result<TsmIndex, String> {
        let (_, dir) = split_directory(index_len, &tail, tail_off)?;
        let prefix = format!("metrics-index-block:{key}:{base}:{index_len}:");
        let source = Source { resident: None, object: Some((bucket, key.to_string())), base };
        let idx = Self::parse(dir, index_len, source, fetch, cache, prefix, false, reserve)?;
        for section in [Section::Chunks, Section::Postings] {
            for (i, b) in idx.refs(section).iter().enumerate() {
                let Some(lo) = b.off.checked_sub(tail_off) else { continue };
                if let Some(bytes) = tail.get(lo as usize..lo as usize + b.len) { idx.load_block(section, i, Some(bytes))?; }
            }
        }
        Ok(idx)
    }

    /// Opens an index from its complete region bytes using the shared cache for decoded blocks.
    pub(super) fn open_bytes(index: Vec<u8>, bucket: Arc<dyn ObjectStore>, key: &str, base: u64, fetch: FetchPolicy,
        cache: Arc<ObjectCache>, reserve: Reserve<'_>) -> Result<TsmIndex, String> {
        let index_len = index.len() as u64;
        let dir = split_directory(index_len, &index, 0)?.1;
        reserve(dir.len())?;
        let dir = dir.to_vec();
        let prefix = format!("metrics-index-block:{key}:{base}:{index_len}:");
        reserve(index.len())?;
        let source = Source { resident: Some(Arc::new(index)), object: Some((bucket, key.to_string())), base };
        Self::parse(&dir, index_len, source, fetch, cache, prefix, index_len <= WHOLE_READ_LIMIT, reserve)
    }

    #[allow(clippy::too_many_arguments)]
    fn parse(dir: &[u8], index_len: u64, source: Source, fetch: FetchPolicy, cache: Arc<ObjectCache>, prefix: String, eager: bool, reserve: Reserve<'_>)
        -> Result<TsmIndex, String> {
        reserve(crate::compression::decoded_size(dir, DIRECTORY_RAW_LIMIT)? + std::mem::size_of::<Self>())?;
        let raw = crate::compression::decompress_bounded(dir, DIRECTORY_RAW_LIMIT)?;
        let mut r = framing::Reader::new(&raw);
        if r.take(4)? != b"IDX5" { return Err("unsupported metrics index schema".into()); }
        let n_symbols = r.size(u32::MAX as usize)?;
        let n_series = r.size(u32::MAX as usize)?;
        let n_chunks = r.size(n_series)?;
        let n_postings = r.size(u32::MAX as usize)?;
        let chunk_region_len = r.uv()?;
        let mut per = [0usize; 4];
        for p in &mut per {
            *p = r.size(1 << 16)?;
            if *p == 0 { return Err("metrics index block size of zero".into()); }
        }
        let mut off = 0u64;
        fn blocks(r: &mut framing::Reader<'_>, off: &mut u64, total: usize, per: usize, reserve: Reserve<'_>) -> Result<Vec<BlockRef>, String> {
            let count = r.size(total.div_ceil(per))?;
            if count != total.div_ceil(per) { return Err("metrics index block count disagrees with totals".into()); }
            reserve(count * std::mem::size_of::<BlockRef>())?;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let len = r.size(u32::MAX as usize)?;
                out.push(BlockRef { off: *off, len });
                *off = off.checked_add(len as u64).ok_or("metrics index block offset overflow")?;
            }
            Ok(out)
        }
        let n_symbol_blocks = r.size(n_symbols.div_ceil(per[0]))?;
        if n_symbol_blocks != n_symbols.div_ceil(per[0]) { return Err("metrics index block count disagrees with totals".into()); }
        reserve(n_symbol_blocks * (std::mem::size_of::<BlockRef>() + std::mem::size_of::<String>()))?;
        let mut symbols = Vec::with_capacity(n_symbol_blocks);
        let mut symbol_heads = Vec::with_capacity(n_symbol_blocks);
        for _ in 0..n_symbol_blocks {
            let len = r.size(u32::MAX as usize)?;
            symbols.push(BlockRef { off, len });
            off = off.checked_add(len as u64).ok_or("metrics index block offset overflow")?;
            let head = std::str::from_utf8(r.frame()?).map_err(|e| e.to_string())?;
            if symbol_heads.last().is_some_and(|prev: &String| prev.as_str() >= head) { return Err("unsorted metrics symbol blocks".into()); }
            reserve(head.len())?;
            symbol_heads.push(head.to_string());
        }
        let records = blocks(&mut r, &mut off, n_series, per[1], reserve)?;
        let n_posting_blocks = r.size(n_postings.div_ceil(per[2]))?;
        if n_posting_blocks != n_postings.div_ceil(per[2]) { return Err("metrics index block count disagrees with totals".into()); }
        reserve(n_posting_blocks * (std::mem::size_of::<BlockRef>() + 8))?;
        let mut postings = Vec::with_capacity(n_posting_blocks);
        let mut posting_heads = Vec::with_capacity(n_posting_blocks);
        for _ in 0..n_posting_blocks {
            let len = r.size(u32::MAX as usize)?;
            postings.push(BlockRef { off, len });
            off = off.checked_add(len as u64).ok_or("metrics index block offset overflow")?;
            let head = (r.size(n_symbols.saturating_sub(1))? as u32, r.size(n_symbols.saturating_sub(1))? as u32);
            if posting_heads.last().is_some_and(|prev| *prev >= head) { return Err("unsorted metrics posting blocks".into()); }
            posting_heads.push(head);
        }
        let chunks = blocks(&mut r, &mut off, n_chunks, per[3], reserve)?;
        reserve(chunks.len() * 8)?;
        let mut chunk_heads = Vec::with_capacity(chunks.len());
        for i in 0..chunks.len() {
            let head = r.uv()?;
            if head > chunk_region_len || (i == 0 && head != 0) || chunk_heads.last().is_some_and(|prev| *prev >= head) {
                return Err("metrics chunk block offsets out of order".into());
            }
            chunk_heads.push(head);
        }
        if n_chunks == 0 && chunk_region_len != 0 { return Err("metrics physical chunk lengths do not cover data region".into()); }
        let n_monotone = r.size(n_symbols)?;
        reserve(n_monotone * std::mem::size_of::<(u32, Vec<u32>)>())?;
        let mut monotone: Vec<(u32, Vec<u32>)> = Vec::with_capacity(n_monotone);
        for _ in 0..n_monotone {
            let name = r.size(n_symbols.saturating_sub(1))? as u32;
            if monotone.last().is_some_and(|(prev, _)| *prev >= name) { return Err("unsorted monotone metrics labels".into()); }
            reserve(records.len() * 4)?;
            let mut firsts = Vec::with_capacity(records.len());
            let mut carried = NONE;
            for _ in 0..records.len() {
                let v = r.size(n_symbols)?;
                if v != 0 {
                    let v = (v - 1) as u32;
                    if carried != NONE && v < carried { return Err("monotone metrics label values decrease".into()); }
                    carried = v;
                }
                firsts.push(carried);
            }
            monotone.push((name, firsts));
        }
        let (clocks, encoded_clocks) = parse_clocks(&mut r, reserve)?;
        r.finish()?;
        if off + dir.len() as u64 + 4 != index_len { return Err("metrics index blocks do not cover index region".into()); }
        #[cfg(not(test))]
        drop(encoded_clocks);
        let mut idx = TsmIndex { n_symbols, n_series, n_chunks, n_postings, chunk_region_len, index_len, per, symbols, symbol_heads, records, postings,
            posting_heads, chunks, chunk_heads, monotone, clocks, #[cfg(test)] encoded_clocks, source, fetch, flights: flights::Flights::default(), cache: Arc::downgrade(&cache), prefix, eager: None, eager_bytes: 0 };
        if eager {
            let mut bytes = (idx.symbols.len() + idx.records.len() + idx.postings.len() + idx.chunks.len()) * std::mem::size_of::<Arc<SymbolBlock>>();
            reserve(bytes)?;
            let mut eager = Eager { symbols: Vec::with_capacity(idx.symbols.len()), records: Vec::with_capacity(idx.records.len()),
                postings: Vec::with_capacity(idx.postings.len()), chunks: Vec::with_capacity(idx.chunks.len()) };
            for i in 0..idx.symbols.len() {
                let count = idx.per[0].min(idx.n_symbols - i * idx.per[0]);
                eager.symbols.push(idx.decode(idx.symbols[i], &mut bytes, reserve, |raw, reserve| parse_symbols(raw, count, &idx.symbol_heads[i], reserve))?);
            }
            for i in 0..idx.records.len() {
                let count = idx.per[1].min(idx.n_series - i * idx.per[1]);
                eager.records.push(idx.decode(idx.records[i], &mut bytes, reserve, |raw, reserve| parse_records(raw, count, idx.n_symbols, idx.n_chunks, reserve))?);
            }
            for i in 0..idx.postings.len() {
                let count = idx.per[2].min(idx.n_postings - i * idx.per[2]);
                eager.postings.push(idx.decode(idx.postings[i], &mut bytes, reserve, |raw, reserve| parse_postings(raw, count, idx.posting_heads[i], idx.n_symbols, idx.n_series, reserve))?);
            }
            for i in 0..idx.chunks.len() {
                let count = idx.per[3].min(idx.n_chunks - i * idx.per[3]);
                let end = Some(idx.chunk_heads.get(i + 1).copied().unwrap_or(idx.chunk_region_len));
                eager.chunks.push(idx.decode(idx.chunks[i], &mut bytes, reserve, |raw, reserve| parse_chunks(raw, count, idx.chunk_heads[i], end, reserve))?);
            }
            idx.eager = Some(eager);
            idx.eager_bytes = bytes;
        }
        Ok(idx)
    }

    pub fn series_len(&self) -> usize { self.n_series }
    /// Compressed bytes per section (symbols, records, postings, chunk descriptors) and the directory.
    pub fn section_bytes(&self) -> [u64; 5] {
        let sum = |refs: &[BlockRef]| refs.iter().map(|b| b.len as u64).sum::<u64>();
        let blocks = sum(&self.symbols) + sum(&self.records) + sum(&self.postings) + sum(&self.chunks);
        [sum(&self.symbols), sum(&self.records), sum(&self.postings), sum(&self.chunks), self.index_len.saturating_sub(blocks)]
    }
    pub fn symbols_len(&self) -> usize { self.n_symbols }
    pub fn chunks_len(&self) -> usize { self.n_chunks }
    pub fn chunk_region_len(&self) -> u64 { self.chunk_region_len }
    pub fn clocks(&self) -> &[Vec<i64>] { &self.clocks }

    pub(super) fn reader_memory(&self) -> usize {
        (self.symbols.len() + self.records.len() + self.postings.len() + self.chunks.len()).saturating_mul(128)
    }

    /// Memory held by the directory and any in-memory index bytes; decoded blocks are charged
    /// to the cache separately.
    pub fn retained_bytes(&self) -> usize {
        use std::mem::size_of;
        let mut size = size_of::<Self>() + (self.symbols.len() + self.records.len() + self.postings.len() + self.chunks.len()) * size_of::<BlockRef>()
            + self.symbol_heads.iter().map(|s| s.capacity() + size_of::<String>()).sum::<usize>()
            + self.posting_heads.len() * 8 + self.chunk_heads.len() * 8 + self.prefix.capacity()
            + self.monotone.iter().map(|(_, firsts)| firsts.capacity() * 4 + 32).sum::<usize>()
            + self.clocks.iter().map(|c| c.capacity() * 8 + 24).sum::<usize>();
        if let Some(bytes) = &self.source.resident { size += bytes.capacity(); }
        size + self.eager_bytes
    }

    pub fn reader(&self) -> IndexReader<'_> {
        IndexReader { idx: self, blocks: PinnedIndex { symbol: vec![None; self.symbols.len()],
            record: vec![None; self.records.len()], posting: vec![None; self.postings.len()], chunk: vec![None; self.chunks.len()] } }
    }

    pub(super) fn reader_with(&self, blocks: &PinnedIndex) -> IndexReader<'_> {
        IndexReader { idx: self, blocks: blocks.clone() }
    }

    fn read(&self, block: BlockRef) -> Result<Vec<u8>, String> {
        if let Some(bytes) = self.source.resident_block(block) { return Ok(bytes.to_vec()); }
        if self.source.resident.is_some() { return Err("metrics index block outside region".into()); }
        // Kept bytes serve one decode; once decoded the block is cached in that form.
        if let Some(raw) = self.cache.upgrade().and_then(|c| c.take(&self.raw_key(block)?)) { return Ok(raw.to_vec()); }
        let (bucket, key) = self.source.object.as_ref().ok_or("metrics index has no object to read from")?;
        let bytes = bucket.get_range(key, self.source.base + block.off, block.len as u64).map_err(|e| e.to_string())?;
        if bytes.len() != block.len { return Err("short metrics index block read".into()); }
        Ok(bytes)
    }

    fn refs(&self, section: Section) -> &[BlockRef] {
        match section { Section::Symbols => &self.symbols, Section::Records => &self.records, Section::Postings => &self.postings, Section::Chunks => &self.chunks }
    }

    fn block_key(&self, section: Section, i: usize) -> String { format!("{}{}:{i}", self.prefix, section.tag()) }

    /// Decodes one block from already-read bytes into the cache.
    fn load_block(&self, section: Section, i: usize, pre: Option<&[u8]>) -> Result<DecodedBlock, String> {
        match section {
            Section::Symbols => self.symbol_block_from(i, pre).map(|b| DecodedBlock::Symbols(i, b)),
            Section::Records => self.record_block_from(i, pre).map(|b| DecodedBlock::Records(i, b)),
            Section::Postings => self.posting_block_from(i, pre).map(|b| DecodedBlock::Postings(i, b)),
            Section::Chunks => self.chunk_block_from(i, pre).map(|b| DecodedBlock::Chunks(i, b)),
        }
    }

    /// Issues every read in `wants` as one concurrent round, merging neighbours under the fetch
    /// policy. Decoded blocks stay pinned for the reader and `Range` bytes come back in order.
    /// Blocks already resident, cached or eager need no object-store request.
    fn fetch(&self, wants: &[Want]) -> Result<(Vec<Held<Vec<u8>>>, Vec<DecodedBlock>), String> {
        let cache = self.cache.upgrade();
        let mut blocks = Vec::new();
        let mut results: Vec<Option<Held<Vec<u8>>>> = wants.iter().map(|_| None).collect();
        let mut items: Vec<(u64, u64, usize)> = Vec::new();
        let key = self.source.object.as_ref().map(|(_, key)| key.as_str()).unwrap_or_default();
        let mut region = None;
        for (w, want) in wants.iter().enumerate() {
            match *want {
                Want::Block(section, i) => {
                    let b = self.refs(section)[i];
                    if self.eager.is_some() || self.source.resident_block(b).is_some()
                        || cache.as_ref().is_none_or(|c| c.contains(&self.block_key(section, i)) || self.raw_cached(c, b)) {
                        blocks.push(self.load_block(section, i, None)?);
                        continue;
                    }
                    items.push((self.source.base + b.off, b.len as u64, w));
                }
                Want::Range(off, len) => {
                    if let Some(hit) = cache.as_ref().and_then(|c| c.get(&format!("{key}@{off}:{len}"))) { results[w] = Some(Held::Cached(hit)); continue; }
                    // A whole read of a small object keeps its chunks as one range.
                    let all = region.get_or_insert_with(|| cache.as_ref().and_then(|c| c.get(&format!("{key}@0:{}", self.source.base))));
                    if let Some(part) = all.as_ref().and_then(|all| all.get(off as usize..(off + len) as usize)) {
                        results[w] = Some(Held::Eager(Arc::new(part.to_vec())));
                        continue;
                    }
                    items.push((off, len, w));
                }
            }
        }
        let done = |results: Vec<Option<Held<Vec<u8>>>>| results.into_iter().flatten().collect();
        if items.is_empty() { return Ok((done(results), blocks)); }
        let (bucket, key) = self.source.object.as_ref().map(|(b, k)| (b, k.as_str())).ok_or("metrics index has no object to read from")?;
        let keys: Vec<_> = items.iter().map(|&(_, _, w)| wants[w]).collect();
        let mut claims = self.flights.claim(&keys);
        let mut owned = Vec::new();
        for (i, &(off, len, w)) in items.iter().enumerate() {
            if !claims[i].is_leader() { continue; }
            // A previous batch may have finished between the initial lookup and the claim.
            let hit = match wants[w] {
                Want::Block(section, b) if cache.as_ref().is_some_and(|c| c.contains(&self.block_key(section, b)) || self.raw_cached(c, self.refs(section)[b])) =>
                    Some(self.load_block(section, b, None).map(FetchedItem::Block)),
                Want::Range(..) => cache.as_ref().and_then(|c| c.get(&format!("{key}@{off}:{len}"))).map(|v| Ok(FetchedItem::Range(Held::Cached(v)))),
                _ => None,
            };
            if let Some(hit) = hit { claims[i].publish(hit); }
            else { owned.push((off, len, i)); }
        }
        owned.sort_unstable();
        let ranges: Vec<(u64, u64)> = owned.iter().map(|&(off, len, _)| (off, len)).collect();
        let groups = self.fetch.coalesce(&ranges);
        let fetched = self.fetch.each(&groups, |&(off, len, ref span)| -> Result<Vec<(usize, FetchedItem)>, String> {
            let _charge = match &cache { Some(c) => Some(c.reserve_transient(len)?), None => None };
            let bytes = bucket.get_range(key, off, len).map_err(|e| e.to_string())?;
            if bytes.len() as u64 != len { return Err("short metrics object read".into()); }
            let mut out = Vec::with_capacity(span.len());
            for &(ioff, ilen, i) in &owned[span.clone()] {
                let slice = &bytes[(ioff - off) as usize..(ioff - off + ilen) as usize];
                let value = match keys[i] {
                    Want::Block(section, b) => FetchedItem::Block(self.load_block(section, b, Some(slice))?),
                    Want::Range(..) => FetchedItem::Range(match &cache {
                        Some(c) => Held::Cached(c.get_range(key, ioff, ilen, |_, _| Ok(slice.to_vec()))?),
                        None => Held::Eager(Arc::new(slice.to_vec())),
                    }),
                };
                out.push((i, value));
            }
            if let Some(c) = &cache { self.cache_bystanders(c, off, &bytes); }
            Ok(out)
        });
        match fetched {
            Ok(groups) => for (i, value) in groups.into_iter().flatten() { claims[i].publish(Ok(value)); },
            Err(error) => {
                for claim in &mut claims {
                    if claim.is_leader() { claim.publish(Err(error.clone())); }
                }
                return Err(error);
            }
        }
        for ((_, _, w), claim) in items.into_iter().zip(claims) {
            match claim.wait()? {
                FetchedItem::Block(block) => blocks.push(block),
                FetchedItem::Range(range) => results[w] = Some(range),
            }
        }
        Ok((done(results), blocks))
    }

    /// Keeps the compressed bytes of index blocks that arrived whole inside a merged read at
    /// `off` without being asked for, so a later round never fetches bytes already transferred;
    /// they decode only when wanted. A block the cache will not admit is simply skipped.
    fn cache_bystanders(&self, cache: &ObjectCache, off: u64, bytes: &[u8]) {
        let Some((_, key)) = &self.source.object else { return };
        let end = off + bytes.len() as u64;
        for section in [Section::Symbols, Section::Records, Section::Postings, Section::Chunks] {
            let refs = self.refs(section);
            let first = refs.partition_point(|b| self.source.base + b.off < off);
            for (i, b) in refs.iter().enumerate().skip(first) {
                let start = self.source.base + b.off;
                if start + b.len as u64 > end { break; }
                if cache.contains(&self.block_key(section, i)) { continue; }
                let _ = cache.get_range(key, start, b.len as u64, |_, _| Ok(bytes[(start - off) as usize..][..b.len].to_vec()));
            }
        }
    }

    /// Range key of a block's compressed bytes kept from an earlier merged read.
    fn raw_key(&self, block: BlockRef) -> Option<String> {
        let (_, key) = self.source.object.as_ref()?;
        Some(format!("{key}@{}:{}", self.source.base + block.off, block.len))
    }

    fn raw_cached(&self, cache: &ObjectCache, block: BlockRef) -> bool {
        self.raw_key(block).is_some_and(|k| cache.contains(&k))
    }

    fn decode<T>(&self, block: BlockRef, bytes: &mut usize, reserve: Reserve<'_>, parse: impl FnOnce(&[u8], Reserve<'_>) -> Result<(T, usize), String>)
        -> Result<Arc<T>, String> {
        reserve(block.len)?;
        let compressed = self.read(block)?;
        reserve(crate::compression::decoded_size(&compressed, BLOCK_RAW_LIMIT)?)?;
        let raw = crate::compression::decompress_bounded(&compressed, BLOCK_RAW_LIMIT)?;
        let (value, size) = parse(&raw, reserve)?;
        *bytes += size;
        Ok(Arc::new(value))
    }

    /// Loads a block through the shared cache; the decoded bytes are admitted against the
    /// cache's live-memory budget before decompression and stay charged while referenced.
    fn block<T: Any + Send + Sync>(&self, section: Section, i: usize, pre: Option<&[u8]>,
        parse: impl FnOnce(&[u8], Reserve<'_>) -> Result<(T, usize), String>) -> Result<Held<T>, String> {
        let block = self.refs(section)[i];
        let compressed = |this: &Self| -> Result<std::borrow::Cow<'_, [u8]>, String> {
            Ok(match pre { Some(bytes) => std::borrow::Cow::Borrowed(bytes), None => std::borrow::Cow::Owned(this.read(block)?) })
        };
        let Some(cache) = self.cache.upgrade() else {
            let raw = crate::compression::decompress_bounded(&compressed(self)?, BLOCK_RAW_LIMIT)?;
            return Ok(Held::Eager(Arc::new(parse(&raw, &mut |_| Ok(()))?.0)));
        };
        let (value, _) = cache.load_typed_accounted(&self.block_key(section, i), block.len as u64, |charge| {
            let compressed = compressed(self)?;
            cache.reserve_construction(charge, crate::compression::decoded_size(&compressed, BLOCK_RAW_LIMIT)?)?;
            let raw = crate::compression::decompress_bounded(&compressed, BLOCK_RAW_LIMIT)?;
            parse(&raw, &mut |bytes| cache.reserve_construction(charge, bytes))
        })?;
        Ok(Held::Cached(value))
    }

    fn symbol_block(&self, i: usize) -> Result<Held<SymbolBlock>, String> { self.symbol_block_from(i, None) }
    fn record_block(&self, i: usize) -> Result<Held<RecordBlock>, String> { self.record_block_from(i, None) }
    fn posting_block(&self, i: usize) -> Result<Held<PostingBlock>, String> { self.posting_block_from(i, None) }
    fn chunk_block(&self, i: usize) -> Result<Held<ChunkBlock>, String> { self.chunk_block_from(i, None) }

    fn symbol_block_from(&self, i: usize, pre: Option<&[u8]>) -> Result<Held<SymbolBlock>, String> {
        if let Some(eager) = &self.eager { return Ok(Held::Eager(eager.symbols[i].clone())); }
        let count = self.per[0].min(self.n_symbols - i * self.per[0]);
        self.block(Section::Symbols, i, pre, |raw, reserve| parse_symbols(raw, count, &self.symbol_heads[i], reserve))
    }

    fn record_block_from(&self, i: usize, pre: Option<&[u8]>) -> Result<Held<RecordBlock>, String> {
        if let Some(eager) = &self.eager { return Ok(Held::Eager(eager.records[i].clone())); }
        let count = self.per[1].min(self.n_series - i * self.per[1]);
        self.block(Section::Records, i, pre, |raw, reserve| parse_records(raw, count, self.n_symbols, self.n_chunks, reserve))
    }

    fn posting_block_from(&self, i: usize, pre: Option<&[u8]>) -> Result<Held<PostingBlock>, String> {
        if let Some(eager) = &self.eager { return Ok(Held::Eager(eager.postings[i].clone())); }
        let count = self.per[2].min(self.n_postings - i * self.per[2]);
        self.block(Section::Postings, i, pre, |raw, reserve| parse_postings(raw, count, self.posting_heads[i], self.n_symbols, self.n_series, reserve))
    }

    fn chunk_block_from(&self, i: usize, pre: Option<&[u8]>) -> Result<Held<ChunkBlock>, String> {
        if let Some(eager) = &self.eager { return Ok(Held::Eager(eager.chunks[i].clone())); }
        let count = self.per[3].min(self.n_chunks - i * self.per[3]);
        let end = Some(self.chunk_heads.get(i + 1).copied().unwrap_or(self.chunk_region_len));
        self.block(Section::Chunks, i, pre, |raw, reserve| parse_chunks(raw, count, self.chunk_heads[i], end, reserve))
    }

    /// Ordinal of `s` in the sorted symbol table.
    pub fn symbol_ord(&self, s: &str) -> Result<Option<u32>, String> { self.reader().symbol_ord(s) }

    /// Every distinct `(name, value)` label pair in the object, by ordinal.
    pub fn label_pairs(&self) -> Result<HashSet<(u32, u32)>, String> {
        let mut pairs = HashSet::new();
        for b in 0..self.records.len() {
            let block = self.record_block(b)?;
            for i in 0..block.len() { pairs.extend(block.labels(i)); }
        }
        Ok(pairs)
    }
}

/// Cursor over one index that keeps every block it has touched open for the query.
pub struct IndexReader<'a> {
    idx: &'a TsmIndex,
    blocks: PinnedIndex,
}

/// Pins carry their existing live-memory reservations across planning and decoding, even if
/// the shared LRU evicts them. A prefetch must not discard the only handle before its consumer.
#[derive(Clone)]
pub(super) struct PinnedIndex {
    symbol: Vec<Option<Held<SymbolBlock>>>,
    record: Vec<Option<Held<RecordBlock>>>,
    posting: Vec<Option<Held<PostingBlock>>>,
    chunk: Vec<Option<Held<ChunkBlock>>>,
}

#[derive(Clone)]
enum FetchedItem { Block(DecodedBlock), Range(Held<Vec<u8>>) }

#[derive(Clone)]
enum DecodedBlock {
    Symbols(usize, Held<SymbolBlock>), Records(usize, Held<RecordBlock>),
    Postings(usize, Held<PostingBlock>), Chunks(usize, Held<ChunkBlock>),
}

impl<'a> IndexReader<'a> {
    pub(super) fn into_blocks(self) -> PinnedIndex { self.blocks }

    pub(super) fn fetch(&mut self, wants: &[Want]) -> Result<Vec<Held<Vec<u8>>>, String> {
        let (ranges, blocks) = self.idx.fetch(wants)?;
        for block in blocks {
            match block {
                DecodedBlock::Symbols(i, b) => self.blocks.symbol[i] = Some(b),
                DecodedBlock::Records(i, b) => self.blocks.record[i] = Some(b),
                DecodedBlock::Postings(i, b) => self.blocks.posting[i] = Some(b),
                DecodedBlock::Chunks(i, b) => self.blocks.chunk[i] = Some(b),
            }
        }
        Ok(ranges)
    }

    pub fn index(&self) -> &'a TsmIndex { self.idx }

    fn symbol_at(&mut self, ord: u32) -> Result<&str, String> {
        if ord as usize >= self.idx.n_symbols { return Err("metrics symbol ordinal out of bounds".into()); }
        let (b, i) = (ord as usize / self.idx.per[0], ord as usize % self.idx.per[0]);
        if self.blocks.symbol[b].is_none() { self.blocks.symbol[b] = Some(self.idx.symbol_block(b)?); }
        Ok(self.blocks.symbol[b].as_ref().unwrap().get(i))
    }

    pub fn symbol(&mut self, ord: u32) -> Result<String, String> { self.symbol_at(ord).map(str::to_string) }

    /// Ordinal of `s` in the sorted symbol table.
    pub fn symbol_ord(&mut self, s: &str) -> Result<Option<u32>, String> {
        let b = self.idx.symbol_heads.partition_point(|head| head.as_str() <= s);
        if b == 0 { return Ok(None); }
        if self.blocks.symbol[b - 1].is_none() { self.blocks.symbol[b - 1] = Some(self.idx.symbol_block(b - 1)?); }
        let block = self.blocks.symbol[b - 1].as_ref().unwrap();
        let (mut lo, mut hi) = (0, block.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match block.get(mid).cmp(s) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(Some(((b - 1) * self.idx.per[0] + mid) as u32)),
            }
        }
        Ok(None)
    }

    /// Blocks flagged in `want` that this reader has not opened yet.
    fn wants(&self, section: Section, want: &[bool]) -> Vec<Want> {
        let open = |b: usize| match section {
            Section::Symbols => self.blocks.symbol[b].is_some(), Section::Records => self.blocks.record[b].is_some(),
            Section::Chunks => self.blocks.chunk[b].is_some(), Section::Postings => self.blocks.posting[b].is_some(),
        };
        want.iter().enumerate().filter(|&(b, &w)| w && !open(b)).map(|(b, _)| Want::Block(section, b)).collect()
    }

    /// Reads the record blocks holding `ords` in one round.
    fn prefetch_records(&mut self, ords: impl Iterator<Item = usize>) -> Result<(), String> {
        let mut want = vec![false; self.idx.records.len()];
        for ord in ords { want[ord / self.idx.per[1]] = true; }
        self.fetch(&self.wants(Section::Records, &want)).map(drop)
    }

    /// Reads the chunk descriptor blocks that `entry` will need for `ords` in one round.
    pub fn prefetch_entries(&mut self, ords: &[usize]) -> Result<(), String> {
        let mut want = vec![false; self.idx.chunks.len()];
        for &ord in ords {
            let (block, i) = self.record_at(ord)?;
            want[block.chunk[i] as usize / self.idx.per[3]] = true;
        }
        self.fetch(&self.wants(Section::Chunks, &want)).map(drop)
    }

    /// The symbol blocks `labels` will need for `ords`, to fetch alongside other reads.
    pub(super) fn label_wants(&mut self, ords: &[usize]) -> Result<Vec<Want>, String> {
        let (mut want, per) = (vec![false; self.idx.symbols.len()], self.idx.per[0]);
        for &ord in ords {
            let (block, i) = self.record_at(ord)?;
            for (name, value) in block.labels(i) { want[name as usize / per] = true; want[value as usize / per] = true; }
        }
        Ok(self.wants(Section::Symbols, &want))
    }

    fn record_at(&mut self, ord: usize) -> Result<(&RecordBlock, usize), String> {
        if ord >= self.idx.n_series { return Err("metrics series ordinal out of bounds".into()); }
        let (b, i) = (ord / self.idx.per[1], ord % self.idx.per[1]);
        if self.blocks.record[b].is_none() { self.blocks.record[b] = Some(self.idx.record_block(b)?); }
        Ok((self.blocks.record[b].as_ref().unwrap(), i))
    }

    /// Chunk descriptor by physical ordinal.
    pub fn chunk(&mut self, ordinal: usize) -> Result<TsmChunkDescriptor, String> {
        if ordinal >= self.idx.n_chunks { return Err("metrics physical chunk ordinal out of bounds".into()); }
        let (b, i) = (ordinal / self.idx.per[3], ordinal % self.idx.per[3]);
        if self.blocks.chunk[b].is_none() { self.blocks.chunk[b] = Some(self.idx.chunk_block(b)?); }
        Ok(self.blocks.chunk[b].as_ref().unwrap().descriptors[i].descriptor())
    }

    /// Series record with its chunk's byte range resolved.
    pub fn entry(&mut self, ord: usize) -> Result<TsmSeriesEntry, String> {
        let (chunk_ordinal, (min_t, max_t)) = {
            let (block, i) = self.record_at(ord)?;
            (block.chunk[i] as usize, block.bounds(i))
        };
        let c = self.chunk(chunk_ordinal)?;
        Ok(TsmSeriesEntry { chunk_ordinal, off: c.off, len: c.len, min_t, max_t })
    }

    /// Time bounds of a series without touching chunk descriptors.
    pub fn bounds(&mut self, ord: usize) -> Result<(i64, i64), String> {
        let (block, i) = self.record_at(ord)?;
        Ok(block.bounds(i))
    }

    pub fn label_ords(&mut self, ord: usize) -> Result<Vec<(u32, u32)>, String> {
        let (block, i) = self.record_at(ord)?;
        Ok(block.labels(i).collect())
    }

    pub fn labels(&mut self, ord: usize) -> Result<Labels, String> {
        self.record_at(ord)?;
        let (b, i) = (ord / self.idx.per[1], ord % self.idx.per[1]);
        // Pin the record while symbol loads mutate the reader, without allocating an ordinal
        // vector for every returned series.
        let block = self.blocks.record[b].clone().unwrap();
        let mut labels = Vec::with_capacity(block.values(i).len());
        for (name, value) in block.labels(i) {
            labels.push((self.symbol_at(name)?.to_string(), self.symbol_at(value)?.to_string()));
        }
        Ok(labels)
    }

    /// Size owned labels before copying symbol strings out of the cached blocks.
    pub(super) fn label_memory(&mut self, ord: usize) -> Result<usize, String> {
        self.record_at(ord)?;
        let block = self.blocks.record[ord / self.idx.per[1]].clone().unwrap();
        let mut bytes = 0usize;
        for (name, value) in block.labels(ord % self.idx.per[1]) {
            bytes = bytes.saturating_add(std::mem::size_of::<(String, String)>())
                .saturating_add(self.symbol_at(name)?.len()).saturating_add(self.symbol_at(value)?.len());
        }
        Ok(bytes)
    }

    pub(super) fn same_labels(&mut self, a: usize, b: usize) -> Result<bool, String> {
        self.record_at(a)?;
        self.record_at(b)?;
        let left = self.blocks.record[a / self.idx.per[1]].as_ref().unwrap();
        let right = self.blocks.record[b / self.idx.per[1]].as_ref().unwrap();
        Ok(left.labels(a % self.idx.per[1]).eq(right.labels(b % self.idx.per[1])))
    }

    pub(super) fn reserved_series_key(&mut self, ord: usize, reserve: &mut dyn FnMut(usize) -> Result<(), String>) -> Result<String, String> {
        self.record_at(ord)?;
        let block = self.blocks.record[ord / self.idx.per[1]].clone().unwrap();
        let i = ord % self.idx.per[1];
        let mut len = 0usize;
        for (name, value) in block.labels(i) {
            len = len.checked_add(self.symbol_at(name)?.len()).and_then(|n| n.checked_add(2)).ok_or("series key too large")?;
            len = len.checked_add(self.symbol_at(value)?.len()).ok_or("series key too large")?;
        }
        reserve(len)?;
        let mut key = String::with_capacity(len);
        for (name, value) in block.labels(i) {
            key.push_str(self.symbol_at(name)?); key.push('=');
            key.push_str(self.symbol_at(value)?); key.push('\0');
        }
        Ok(key)
    }

    /// Keep full identity in the sort-key arena while allocating only projected output labels.
    pub(super) fn projected_labels(&mut self, ord: usize, keep: &dyn Fn(&str) -> bool, keys: &mut String) -> Result<Labels, String> {
        self.record_at(ord)?;
        let block = self.blocks.record[ord / self.idx.per[1]].clone().unwrap();
        let mut labels = Vec::new();
        for (name, value) in block.labels(ord % self.idx.per[1]) {
            let name = self.symbol_at(name)?;
            keys.push_str(name); keys.push('=');
            let name = keep(name).then(|| name.to_string());
            let value = self.symbol_at(value)?;
            keys.push_str(value); keys.push('\0');
            if let Some(name) = name { labels.push((name, value.to_string())); }
        }
        Ok(labels)
    }

    /// Series ordinals carrying `(name, value)`, ascending.
    pub fn postings(&mut self, name: u32, value: u32) -> Result<Vec<u32>, String> {
        if let Some((_, firsts)) = self.idx.monotone.iter().find(|(n, _)| *n == name) {
            return self.monotone_postings(name, firsts, value);
        }
        Ok(match self.posting_span(name, value)? {
            Some((block, start, end)) => block.ords[start..end].to_vec(),
            None => Vec::new(),
        })
    }

    /// The posting block holding `(name, value)` and the list's bounds inside it.
    fn posting_span(&mut self, name: u32, value: u32) -> Result<Option<(Held<PostingBlock>, usize, usize)>, String> {
        let b = self.idx.posting_heads.partition_point(|head| *head <= (name, value));
        if b == 0 { return Ok(None); }
        if self.blocks.posting[b - 1].is_none() { self.blocks.posting[b - 1] = Some(self.idx.posting_block(b - 1)?); }
        let block = self.blocks.posting[b - 1].clone().unwrap();
        let Ok(i) = block.keys.binary_search(&(name, value)) else { return Ok(None); };
        let start = if i == 0 { 0 } else { block.ends[i - 1] as usize };
        let end = block.ends[i] as usize;
        Ok((end > start).then_some((block, start, end)))
    }

    fn monotone_postings(&mut self, name: u32, firsts: &[u32], value: u32) -> Result<Vec<u32>, String> {
        let (start, stop) = sorted_span(firsts, value, value);
        let mut out = Vec::new();
        for b in start..stop {
            if self.blocks.record[b].is_none() { self.blocks.record[b] = Some(self.idx.record_block(b)?); }
            let block = self.blocks.record[b].clone().unwrap();
            for i in 0..block.len() {
                let Some(v) = block.value_of(i, name) else { continue; };
                if v > value { return Ok(out); }
                if v == value { out.push((b * self.idx.per[1] + i) as u32); }
            }
        }
        Ok(out)
    }

    /// Resolves matchers, returning matching series ordinals within the bounds. The shortest
    /// posting list drives the candidate set and every other matcher is checked against the
    /// candidate's record, which beats intersecting long lists. Sorted labels drive only when no
    /// posting list exists, since their lookup scans every record block the value spans.
    pub fn matching_series(&mut self, min_t: i64, max_t: i64, matchers: &[LabelMatcher]) -> Result<Vec<usize>, String> {
        self.matching_series_with_memory(min_t, max_t, matchers, None, 0..self.idx.n_series)
    }

    pub(super) fn matching_series_accounted(&mut self, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: &crate::resources::QueryMemory) -> Result<Vec<usize>, String> {
        self.matching_series_with_memory(min_t, max_t, matchers, Some(memory), 0..self.idx.n_series)
    }

    pub(super) fn matching_series_batch(&mut self, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: &crate::resources::QueryMemory, ordinals: std::ops::Range<usize>) -> Result<Vec<usize>, String> {
        self.matching_series_with_memory(min_t, max_t, matchers, Some(memory), ordinals)
    }

    fn matching_series_with_memory(&mut self, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: Option<&crate::resources::QueryMemory>, ordinals: std::ops::Range<usize>) -> Result<Vec<usize>, String> {
        // Equalities and literal alternations resolve through symbols and posting lists;
        // only the remaining matchers need a candidate's label strings.
        let literals: Vec<Option<Vec<&str>>> = matchers.iter().map(literal_values).collect();
        let singles: Vec<(&str, &str)> = matchers.iter().zip(&literals)
            .filter_map(|(m, l)| l.as_ref().filter(|l| l.len() == 1).map(|l| (m.name.as_str(), l[0]))).collect();
        let multi: Vec<(&str, &Vec<&str>)> = matchers.iter().zip(&literals)
            .filter_map(|(m, l)| l.as_ref().filter(|l| l.len() > 1).map(|l| (m.name.as_str(), l))).collect();
        let (per_symbols, per_records) = (self.idx.per[0], self.idx.per[1]);
        // Every symbol block the matchers touch in one round. Symbols are sorted, so a value's
        // block already bounds its ordinal, and through a sorted label the record blocks it can
        // fall in: when those are few, they travel in the same round instead of a dependent one.
        let mut want = vec![false; self.idx.symbols.len()];
        let mut records = vec![false; self.idx.records.len()];
        let verified = matchers.iter().zip(&literals).filter(|(_, l)| l.is_none()).map(|(m, _)| &m.name);
        for s in multi.iter().flat_map(|(name, values)| std::iter::once(*name).chain(values.iter().copied())).chain(verified.map(String::as_str)) {
            let b = self.idx.symbol_heads.partition_point(|head| head.as_str() <= s);
            if b > 0 { want[b - 1] = true; }
        }
        for &(name, value) in &singles {
            let blocks = [name, value].map(|s| self.idx.symbol_heads.partition_point(|head| head.as_str() <= s));
            for b in blocks { if b > 0 { want[b - 1] = true; } }
            let (Some(nb), Some(vb)) = (blocks[0].checked_sub(1), blocks[1].checked_sub(1)) else { continue };
            let names = (nb * per_symbols) as u32..((nb + 1) * per_symbols) as u32;
            let (lo, hi) = ((vb * per_symbols) as u32, ((vb + 1) * per_symbols - 1) as u32);
            // The exact lookup reads one or two of these blocks. The name's block may hold
            // several sorted names, and a matcher that could span more (a metric name, say)
            // is left to the exact lookup rather than read on speculation.
            let spans: Vec<_> = self.idx.monotone.iter().filter(|(n, _)| names.contains(n)).map(|(_, f)| sorted_span(f, lo, hi)).collect();
            if spans.iter().map(|(start, stop)| stop - start).sum::<usize>() > 2 { continue; }
            for (start, stop) in spans { for r in start..stop { records[r] = true; } }
        }
        if records.iter().filter(|&&r| r).count() > 4 { records.fill(false); }
        let mut wants = self.wants(Section::Symbols, &want);
        wants.extend(self.wants(Section::Records, &records));
        self.fetch(&wants)?;
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &(name, value) in &singles {
            let (Some(name), Some(value)) = (self.symbol_ord(name)?, self.symbol_ord(value)?) else { return Ok(Vec::new()); };
            pairs.push((name, value));
        }
        // Alternatives absent from this object drop out; values stay sorted for membership tests.
        let mut sets: Vec<(u32, Vec<u32>)> = Vec::new();
        for (name, values) in &multi {
            let Some(name) = self.symbol_ord(name)? else { return Ok(Vec::new()); };
            let mut ords = Vec::with_capacity(values.len());
            for value in values.iter() { ords.extend(self.symbol_ord(value)?); }
            if ords.is_empty() { return Ok(Vec::new()); }
            ords.sort_unstable();
            sets.push((name, ords));
        }
        let mut want = vec![false; self.idx.postings.len()];
        let mut candidate_bounds = ordinals.start..ordinals.end.min(self.idx.n_series);
        for (name, values) in &sets {
            if let Some((_, firsts)) = self.idx.monotone.iter().find(|(n, _)| n == name) {
                let (start, stop) = sorted_span(firsts, values[0], *values.last().unwrap());
                candidate_bounds.start = candidate_bounds.start.max(start * per_records);
                candidate_bounds.end = candidate_bounds.end.min(stop * per_records);
                continue;
            }
            for &value in values {
                let b = self.idx.posting_heads.partition_point(|head| *head <= (*name, value));
                if b > 0 { want[b - 1] = true; }
            }
        }
        for &(name, value) in &pairs {
            if let Some((_, firsts)) = self.idx.monotone.iter().find(|(n, _)| *n == name) {
                let (start, stop) = sorted_span(firsts, value, value);
                candidate_bounds.start = candidate_bounds.start.max(start * per_records);
                candidate_bounds.end = candidate_bounds.end.min(stop * per_records);
                continue;
            }
            let b = self.idx.posting_heads.partition_point(|head| *head <= (name, value));
            if b > 0 { want[b - 1] = true; }
        }
        if candidate_bounds.is_empty() { return Ok(Vec::new()); }
        // Candidates within one record block are cheaper to scan than their posting lists
        // are to read: that block is the only remaining read before the chunks.
        let one_block = !candidate_bounds.is_empty() && candidate_bounds.start / per_records == (candidate_bounds.end - 1) / per_records;
        if one_block {
            let block = candidate_bounds.start / per_records;
            if self.blocks.record[block].is_none() { self.fetch(&[Want::Block(Section::Records, block)])?; }
        } else {
            self.fetch(&self.wants(Section::Postings, &want))?;
        }
        let mut driver: Option<(Held<PostingBlock>, usize, usize)> = None;
        let mut sorted: Option<(usize, u32, u32)> = None;
        for &(name, value) in &pairs {
            match self.idx.monotone.iter().find(|(n, _)| *n == name) {
                Some((_, firsts)) => {
                    let (start, stop) = sorted_span(firsts, value, value);
                    let span = stop - start;
                    if sorted.is_none_or(|(best, _, _)| span < best) { sorted = Some((span, name, value)); }
                }
                None if one_block => {}
                None => {
                    let Some(span) = self.posting_span(name, value)? else { return Ok(Vec::new()); };
                    if driver.as_ref().is_none_or(|(_, s, e)| span.2 - span.1 < e - s) { driver = Some(span); }
                }
            }
        }
        // The shortest union of a literal alternation's posting lists can drive as well.
        let mut union: Option<Vec<u32>> = None;
        if !one_block {
            for (name, values) in &sets {
                if self.idx.monotone.iter().any(|(n, _)| n == name) { continue; }
                let mut ords = Vec::new();
                for &value in values {
                    if let Some((block, start, end)) = self.posting_span(*name, value)? { ords.extend_from_slice(&block.ords[start..end]); }
                }
                if ords.is_empty() { return Ok(Vec::new()); }
                ords.sort_unstable();
                if union.as_ref().is_none_or(|best| ords.len() < best.len()) { union = Some(ords); }
            }
        }
        // The remaining matchers are tested once per distinct value ordinal; a label the object
        // lacks reads as the empty value.
        let mut verify = Vec::new();
        for (m, _) in matchers.iter().zip(&literals).filter(|(_, l)| l.is_none()) {
            let compiled = super::CompiledMatcher::new(m);
            verify.push((self.symbol_ord(&m.name)?, compiled.matches(""), compiled, HashMap::<u32, bool>::new()));
        }
        let mut out = Vec::new();
        let mut consider = |rd: &mut Self, ord: usize| -> Result<(), String> {
            let (block, i) = rd.record_at(ord)?;
            let (lo, hi) = block.bounds(i);
            if hi < min_t || lo > max_t { return Ok(()); }
            if !pairs.iter().all(|&(name, value)| block.value_of(i, name) == Some(value)) { return Ok(()); }
            if !sets.iter().all(|(name, values)| block.value_of(i, *name).is_some_and(|v| values.binary_search(&v).is_ok())) { return Ok(()); }
            for (name, empty, matcher, seen) in &mut verify {
                let value = match *name { Some(name) => { let (block, i) = rd.record_at(ord)?; block.value_of(i, name) } None => None };
                let admitted = match value {
                    None => *empty,
                    Some(value) => match seen.get(&value) {
                        Some(&admitted) => admitted,
                        None => {
                            if let Some(memory) = memory { memory.charge(32)?; }
                            let admitted = matcher.matches(rd.symbol_at(value)?);
                            seen.insert(value, admitted);
                            admitted
                        }
                    },
                };
                if !admitted { return Ok(()); }
            }
            out.push(ord);
            Ok(())
        };
        // The candidate set is known before any record is read: fetch its blocks in one round.
        let driver = driver.as_ref().map(|(block, start, end)| &block.ords[*start..*end]);
        let candidates = match (driver, union.as_deref()) {
            (Some(list), Some(union)) => Some(if union.len() < list.len() { union } else { list }),
            (list, union) => list.or(union),
        };
        if let Some(candidates) = candidates {
            let first = candidates.partition_point(|&ord| (ord as usize) < candidate_bounds.start);
            let last = candidates.partition_point(|&ord| (ord as usize) < candidate_bounds.end);
            if first >= last { return Ok(out); }
            self.prefetch_records(candidates[first..last].iter().map(|&o| o as usize))?;
            for &ord in &candidates[first..last] { consider(self, ord as usize)?; }
        } else if let Some((_, name, value)) = sorted {
            let firsts = self.idx.monotone.iter().find(|(n, _)| *n == name).map(|(_, f)| f.clone()).unwrap();
            let (start, stop) = sorted_span(&firsts, value, value);
            if ordinals.start == 0 && ordinals.end >= self.idx.n_series {
                self.prefetch_records((start..stop).map(|b| b * per_records))?;
                for ord in self.monotone_postings(name, &firsts, value)? { consider(self, ord as usize)?; }
            } else {
                self.prefetch_records((candidate_bounds.start / per_records..=(candidate_bounds.end - 1) / per_records).map(|b| b * per_records))?;
                for ord in candidate_bounds { consider(self, ord)?; }
            }
        } else {
            self.prefetch_records((candidate_bounds.start / per_records..=(candidate_bounds.end - 1) / per_records).map(|b| b * per_records))?;
            for ord in candidate_bounds { consider(self, ord)?; }
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(super) mod testing {
    //! Editable view of an object's index for tamper tests.
    use super::*;

    pub struct Editable {
        pub symbols: Vec<String>,
        /// label ordinals, chunk ordinal, min_t, max_t
        pub series: Vec<(Vec<(u32, u32)>, usize, i64, i64)>,
        pub chunks: Vec<TsmChunkDescriptor>,
        pub clocks: Vec<encoder::EncodedClock>,
        pub chunk_region_len: u64,
    }

    impl Editable {
        pub fn from_index(idx: &TsmIndex) -> Editable {
            let mut rd = idx.reader();
            let symbols = (0..idx.symbols_len() as u32).map(|o| rd.symbol(o).unwrap()).collect();
            let series = (0..idx.series_len()).map(|ord| {
                let e = rd.entry(ord).unwrap();
                (rd.label_ords(ord).unwrap(), e.chunk_ordinal, e.min_t, e.max_t)
            }).collect();
            let chunks = (0..idx.chunks_len()).map(|c| rd.chunk(c).unwrap()).collect();
            let clocks = idx.encoded_clocks.iter().map(|c| encoder::EncodedClock { count: c.count, payload: c.payload.clone() }).collect();
            Editable { symbols, series, chunks, clocks, chunk_region_len: idx.chunk_region_len() }
        }

        pub fn index_bytes(&self) -> Vec<u8> {
            let symbols: Vec<&str> = self.symbols.iter().map(String::as_str).collect();
            let series: Vec<IndexSeries> = self.series.iter()
                .map(|(labels, chunk_ordinal, min_t, max_t)| IndexSeries { labels, chunk_ordinal: *chunk_ordinal, min_t: *min_t, max_t: *max_t }).collect();
            write_index(&mut crate::compression::Encoder::new().unwrap(), &symbols, &series, &ChunkBlocks::of(&mut crate::compression::Encoder::new().unwrap(), &self.chunks), &self.clocks, self.chunk_region_len).unwrap()
        }
    }

    /// Re-emits `data` with its index rebuilt after `tamper`; the chunk region is kept verbatim.
    pub fn rewrite(data: &[u8], tamper: impl FnOnce(&mut Editable)) -> Vec<u8> {
        let (chunk_len, idx_len) = super::super::decode_metrics_footer(data, data.len() as u64).unwrap();
        let idx = TsmIndex::from_bytes(&data[chunk_len as usize..(chunk_len + idx_len) as usize]).unwrap();
        let mut editable = Editable::from_index(&idx);
        tamper(&mut editable);
        let index = editable.index_bytes();
        let mut out = data[..chunk_len as usize].to_vec();
        out.extend_from_slice(&index);
        out.extend_from_slice(&chunk_len.to_le_bytes());
        out.extend_from_slice(&(index.len() as u32).to_le_bytes());
        out.extend_from_slice(&super::super::METRICS_MAGIC.to_le_bytes());
        out
    }

    /// Touches every block so lazily detected corruption surfaces.
    pub fn exercise(idx: &TsmIndex) -> Result<(), String> {
        let mut rd = idx.reader();
        for ord in 0..idx.series_len() { rd.entry(ord)?; rd.labels(ord)?; }
        for c in 0..idx.chunks_len() { rd.chunk(c)?; }
        for o in 0..idx.symbols_len() as u32 { rd.symbol(o)?; }
        for (name, value) in idx.label_pairs()? {
            if rd.postings(name, value)?.is_empty() { return Err("missing posting".into()); }
        }
        Ok(())
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::resources::Budget;

    fn lazy(bytes: &[u8], cache: Arc<ObjectCache>) -> TsmIndex {
        let dir = split_directory(bytes.len() as u64, bytes, 0).unwrap().1;
        let source = Source { resident: Some(Arc::new(bytes.to_vec())), object: None, base: 0 };
        TsmIndex::parse(dir, bytes.len() as u64, source, FetchPolicy { gap: 0, parallelism: 1 }, cache,
            "test:".into(), false, &mut |_| Ok(())).unwrap()
    }

    #[test]
    fn batched_ranges_share_uncacheable_values_preserve_order_and_retry() {
        let mut zstd = crate::compression::Encoder::new().unwrap();
        let chunks = ChunkBlocks::of(&mut zstd, &[TsmChunkDescriptor { off: 0, len: 6, ..Default::default() }]);
        let series = [IndexSeries { labels: &[], chunk_ordinal: 0, min_t: 0, max_t: 1 }];
        let bytes = write_index(&mut zstd, &[], &series, &chunks, &[], 6).unwrap();
        let tail_off = split_directory(bytes.len() as u64, &bytes, 0).unwrap().0;
        let bucket = crate::storage::MemBucket::new();
        let budget = Budget::new(4096);
        let cache = ObjectCache::with_budget(1, budget.clone());
        let idx = TsmIndex::open(bytes[tail_off as usize..].to_vec(), tail_off, bytes.len() as u64,
            bucket.clone(), "object", 6, FetchPolicy { gap: 8, parallelism: 2 }, cache.clone(), &mut |_| Ok(())).unwrap();
        let wants = [Want::Range(0, 2), Want::Range(4, 2), Want::Range(0, 2)];
        assert!(idx.fetch(&wants).is_err());
        bucket.put("object", b"abcdef").unwrap();
        let (ranges, blocks) = idx.fetch(&wants).unwrap();
        assert!(blocks.is_empty());
        assert_eq!(&**ranges[0], b"ab");
        assert_eq!(&**ranges[1], b"ef");
        assert_eq!(&**ranges[2], b"ab");
        let (Held::Cached(a), Held::Cached(b)) = (&ranges[0], &ranges[2]) else { panic!("expected charged ranges") };
        assert!(a.ptr_eq(b));
        assert_eq!(budget.used(), 4);
        drop(ranges);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn record_bounds_keep_compact_times_and_fall_back_for_wide_spans() {
        for bounds in [
            vec![(0, i32::MAX as i64)],
            vec![(0, i32::MAX as i64 + 1)],
            vec![(0, 30 * 86_400_000)],
            vec![(i64::MIN, i64::MIN + 1), (i64::MAX - 1, i64::MAX)],
            vec![(i64::MIN, i64::MAX)],
        ] {
            let series: Vec<_> = bounds.iter().map(|&(min_t, max_t)| IndexSeries { labels: &[], chunk_ordinal: 0, min_t, max_t }).collect();
            let chunks = [TsmChunkDescriptor { off: 0, len: 1, ..Default::default() }];
            let bytes = write_index(&mut crate::compression::Encoder::new().unwrap(), &[], &series, &ChunkBlocks::of(&mut crate::compression::Encoder::new().unwrap(), &chunks), &[], 1).unwrap();
            let cache = ObjectCache::with_budget(64 << 10, Budget::new(64 << 10));
            for idx in [TsmIndex::from_bytes(&bytes).unwrap(), lazy(&bytes, cache.clone())] {
                let mut reader = idx.reader();
                for (i, &expected) in bounds.iter().enumerate() { assert_eq!(reader.bounds(i).unwrap(), expected); }
                let block = idx.record_block(0).unwrap();
                assert_eq!(matches!(block.times, TimeBounds::Compact { .. }), bounds == [(0, i32::MAX as i64)]);
            }
        }
    }

    #[test]
    fn lazy_symbol_expansion_rejects_before_construction_and_releases_charge() {
        let prefix = "x".repeat(8192);
        let strings: Vec<_> = (0..64).map(|i| format!("{prefix}{i:04}")).collect();
        let symbols: Vec<_> = strings.iter().map(String::as_str).collect();
        let bytes = write_index(&mut crate::compression::Encoder::new().unwrap(), &symbols, &[], &ChunkBlocks::default(), &[], 0).unwrap();
        let budget = Budget::new(256 << 10);
        let cache = ObjectCache::with_budget(256 << 10, budget.clone());
        let idx = lazy(&bytes, cache.clone());
        for _ in 0..2 {
            let error = idx.reader().symbol(0).unwrap_err();
            assert!(error.contains("resource exhausted"), "{error}");
            assert_eq!(budget.used(), 0);
        }
        let cache = ObjectCache::with_budget(1 << 20, Budget::new(1 << 20));
        let idx = lazy(&bytes, cache.clone());
        for (i, expected) in strings.iter().enumerate() { assert_eq!(&idx.reader().symbol(i as u32).unwrap(), expected); }
    }
}

#[cfg(test)]
mod sorted_label_tests {
    use super::*;

    #[test]
    fn record_blocks_accept_absolute_and_delta_symbol_ordinals() {
        // Two one-label series. Both names and values descend in series order.
        let prior = [1, 1, 3, 1, 4, 2, 0, 2, 0, 0, 4, 4];
        let rows = [
            IndexSeries {labels: &[(3, 4)], chunk_ordinal: 0, min_t: 0, max_t: 2},
            IndexSeries {labels: &[(1, 2)], chunk_ordinal: 1, min_t: 0, max_t: 2},
        ];
        let mut encoded = Vec::new();
        write_records(&mut encoded, &rows);
        for bytes in [&prior[..], &encoded] {
            let (block, _) = parse_records(bytes, 2, 5, 2, &mut |_| Ok(())).unwrap();
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(block.labels(i).collect::<Vec<_>>(), row.labels);
                assert_eq!(block.bounds(i), (row.min_t, row.max_t));
            }
        }
        encoded[LABEL_DELTAS.len() + 2] = 1; // a negative first symbol
        assert!(parse_records(&encoded, 2, 5, 2, &mut |_| Ok(())).is_err());
    }

    use crate::metrics::{LabelMatcher, MatchOp};

    #[test]
    fn sorted_bounds_prune_posting_records_including_boundary_values() {
        use crate::storage::MemBucket;
        let symbols = ["a", "b", "c", "flag", "no", "yes", "zone"];
        let labels: Vec<_> = (0..4 * RECORDS_PER_BLOCK).map(|i| {
            let zone = if i < RECORDS_PER_BLOCK - 2 { 0 } else if i < 2 * RECORDS_PER_BLOCK + 2 { 1 } else { 2 };
            vec![(3, 4 + (i % 2) as u32), (6, zone)]
        }).collect();
        let series: Vec<_> = labels.iter().map(|labels| IndexSeries { labels, chunk_ordinal: 0, min_t: 0, max_t: 10 }).collect();
        let mut zstd = crate::compression::Encoder::new().unwrap();
        let chunks = ChunkBlocks::of(&mut zstd, &[TsmChunkDescriptor { off: 0, len: 1, ..Default::default() }]);
        let bytes = write_index(&mut zstd, &symbols, &series, &chunks, &[], 1).unwrap();
        let tail_off = split_directory(bytes.len() as u64, &bytes, 0).unwrap().0;
        let bucket = MemBucket::new();
        bucket.put("index", &bytes).unwrap();
        for zone in 0..3 {
            let cache = ObjectCache::new(4 << 20);
            let idx = TsmIndex::open(bytes[tail_off as usize..].to_vec(), tail_off, bytes.len() as u64,
                bucket.clone(), "index", 0, FetchPolicy { gap: 0, parallelism: 1 }, cache.clone(), &mut |_| Ok(())).unwrap();
            let expected: Vec<_> = labels.iter().enumerate().filter(|(_, l)| l[0].1 == 5 && l[1].1 == zone as u32).map(|(i, _)| i).collect();
            let actual = idx.reader().matching_series(0, 10,
                &[LabelMatcher::eq("flag", "yes"), LabelMatcher::eq("zone", symbols[zone])]).unwrap();
            assert_eq!(actual, expected);
            for b in 0..idx.records.len() {
                let needed = expected.iter().any(|ord| ord / RECORDS_PER_BLOCK == b);
                assert_eq!(cache.contains(&idx.block_key(Section::Records, b)), needed, "zone {zone}, block {b}");
            }
        }
        let budget = crate::resources::Budget::new(4 << 20);
        let cache = ObjectCache::with_budget(1, budget.clone());
        let idx = TsmIndex::open(bytes[tail_off as usize..].to_vec(), tail_off, bytes.len() as u64,
            bucket, "index", 0, FetchPolicy { gap: 0, parallelism: 1 }, cache.clone(), &mut |_| Ok(())).unwrap();
        let mut reader = idx.reader();
        let matchers = [LabelMatcher::eq("flag", "yes"), LabelMatcher::eq("zone", "a")];
        let selected = reader.matching_series(0, 10, &matchers).unwrap();
        let wants = reader.label_wants(&selected).unwrap();
        reader.fetch(&wants).unwrap();
        let pins = reader.into_blocks();
        let loads = cache.stats().loads;
        let mut reader = idx.reader_with(&pins);
        assert_eq!(reader.matching_series(0, 10, &matchers).unwrap(), selected);
        for ord in selected { assert_eq!(reader.labels(ord).unwrap(), vec![("flag".into(), "yes".into()), ("zone".into(), "a".into())]); }
        assert_eq!(cache.stats().loads, loads, "evicted blocks must survive from planning through decoding");
        assert!(cache.stats().cur_bytes <= 1);
        assert!(budget.used() > 0);
        drop(reader);
        drop(pins);
        assert_eq!(budget.used(), 0);
    }

    /// Point lookups through a sorted label read their record block in the symbols round and
    /// never touch postings; blocks that arrive as bystanders of a merged read are kept.
    #[test]
    fn sorted_point_lookup_fetches_records_with_symbols_and_keeps_bystanders() {
        use crate::storage::{MemBucket, ObjectInfo, ObjectStore, StoreError};
        struct Recording { inner: Arc<MemBucket>, reads: std::sync::Mutex<Vec<(u64, u64)>> }
        impl ObjectStore for Recording {
            fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(key) }
            fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> {
                self.reads.lock().unwrap().push((off, len));
                self.inner.get_range(key, off, len)
            }
            fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> { self.inner.put(key, data) }
            fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.inner.list(prefix) }
            fn delete(&self, key: &str) -> Result<(), StoreError> { self.inner.delete(key) }
            fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> { self.inner.stat(key) }
        }
        // Sorted symbols: flag, no, yes, z0000..z8191, zone. Zone values span three symbol
        // blocks and two record blocks; flag alternates, so it needs postings.
        let n = 2 * RECORDS_PER_BLOCK;
        let zones: Vec<String> = (0..n).map(|i| format!("z{i:04}")).collect();
        let mut symbols = vec!["flag", "no", "yes"];
        symbols.extend(zones.iter().map(String::as_str));
        symbols.push("zone");
        assert!(symbols.windows(2).all(|w| w[0] < w[1]) && symbols.len() > 2 * SYMBOLS_PER_BLOCK);
        let zone = 3 + n as u32;
        let labels: Vec<_> = (0..n).map(|i| vec![(0, 1 + (i % 2 == 0) as u32), (zone, 3 + i as u32)]).collect();
        let series: Vec<_> = labels.iter().map(|labels| IndexSeries { labels, chunk_ordinal: 0, min_t: 0, max_t: 10 }).collect();
        let mut zstd = crate::compression::Encoder::new().unwrap();
        let chunks = ChunkBlocks::of(&mut zstd, &[TsmChunkDescriptor { off: 0, len: 1, ..Default::default() }]);
        let bytes = write_index(&mut zstd, &symbols, &series, &chunks, &[], 1).unwrap();
        let blocks_len = split_directory(bytes.len() as u64, &bytes, 0).unwrap().0;
        let bucket = Arc::new(Recording { inner: MemBucket::new(), reads: Default::default() });
        bucket.put("index", &bytes).unwrap();
        let open = |gap| {
            let cache = ObjectCache::new(4 << 20);
            // Only the directory arrives in the tail, so every block costs a read.
            let idx = TsmIndex::open(bytes[blocks_len as usize..].to_vec(), blocks_len, bytes.len() as u64,
                bucket.clone(), "index", 0, FetchPolicy { gap, parallelism: 1 }, cache.clone(), &mut |_| Ok(())).unwrap();
            bucket.reads.lock().unwrap().clear();
            (idx, cache)
        };
        // Symbol blocks 0 ("flag", "yes") and 2 ("z8190", "zone"); record block 1.
        let matchers = [LabelMatcher::eq("flag", "yes"), LabelMatcher::eq("zone", "z8190")];

        let (idx, cache) = open(0);
        assert_eq!(idx.reader().matching_series(0, 10, &matchers).unwrap(), vec![8190]);
        let reads = bucket.reads.lock().unwrap().clone();
        assert_eq!(reads.len(), 3, "{reads:?}");
        let postings = idx.postings[0];
        assert!(reads.iter().all(|&(off, len)| off + len <= postings.off || off >= postings.off + postings.len as u64), "{reads:?}");
        assert!(cache.contains(&idx.block_key(Section::Records, 1)));
        assert!(!cache.contains(&idx.block_key(Section::Records, 0)));
        assert!(!cache.contains(&idx.block_key(Section::Postings, 0)));

        let (idx, cache) = open(1 << 20);
        let mut rd = idx.reader();
        assert_eq!(rd.matching_series(0, 10, &matchers).unwrap(), vec![8190]);
        assert_eq!(bucket.reads.lock().unwrap().len(), 1);
        // Symbol block 1 and record block 0 lay inside that read: kept, so no new request.
        assert!(!cache.contains(&idx.block_key(Section::Symbols, 1)));
        assert_eq!(rd.symbol(3 + 4095).unwrap(), zones[4095]);
        assert_eq!(rd.bounds(0).unwrap(), (0, 10));
        assert_eq!(bucket.reads.lock().unwrap().len(), 1);
        assert!(cache.contains(&idx.block_key(Section::Symbols, 1)) && cache.contains(&idx.block_key(Section::Records, 0)));
    }

    #[test]
    fn sorted_label_value_before_a_block_without_the_label_is_found() {
        let symbols = ["a", "b", "other", "zone"];
        let mut labels: Vec<Vec<(u32, u32)>> = vec![vec![(3, 0)], vec![(3, 1)]];
        for _ in 0..RECORDS_PER_BLOCK { labels.push(vec![(2, 0)]); }
        let series: Vec<IndexSeries> = labels.iter().map(|l| IndexSeries { labels: l, chunk_ordinal: 0, min_t: 0, max_t: 10 }).collect();
        let chunks = vec![TsmChunkDescriptor { off: 0, len: 1, kind: 0, ..Default::default() }];
        let bytes = write_index(&mut crate::compression::Encoder::new().unwrap(), &symbols, &series, &ChunkBlocks::of(&mut crate::compression::Encoder::new().unwrap(), &chunks), &[], 1).unwrap();
        let idx = TsmIndex::from_bytes(&bytes).unwrap();
        let mut rd = idx.reader();
        assert_eq!(rd.postings(3, 0).unwrap(), vec![0]);
        assert_eq!(rd.postings(3, 1).unwrap(), vec![1]);
        let m = vec![LabelMatcher { name: "zone".into(), op: MatchOp::Eq, value: "b".into() }];
        assert_eq!(rd.matching_series(0, 10, &m).unwrap(), vec![1]);
    }
}
