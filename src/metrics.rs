//! Metrics engine (`TSM2` IndexedColumnar format, inverted postings index,
//! selective ranged chunk reads, `MetricsStore`, and PromQL-style aggregations).

use crate::bloom::token_hash;
use crate::cache::ObjectCache;
use crate::resources::{QueryMemory, Reservation};
use crate::storage::{
    Engine, EngineConfig, FetchPolicy, LEVEL_RAW, MergeJob, ObjMeta, ObjectStore, SignalCodec, StoreError,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

mod index;
mod aggregate;
mod encoder;
mod pool;
mod histogram_group;
mod merge;
#[cfg(test)]
mod v2_tests;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod stream_tests;
pub use encoder::{MetricsEncodeStats, MetricsEncoder, MetricsWriteOptions, encode_chunk, encode_metrics};

pub const METRICS_MAGIC: u32 = 0x324D_5354;
pub const METRICS_FOOTER_LEN: usize = 16;

pub const STALE_NAN_BITS: u64 = 0x7ff0_0000_0000_0002;

mod payload;
mod chunk;
mod framing;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample { pub t: i64, pub v: f64 }


pub type Labels = Vec<(String, String)>;

#[derive(Clone, Debug, PartialEq)]
pub struct SeriesData {
    pub labels: Labels,
    pub samples: Vec<Sample>,
}

pub fn canonical_labels(labels: &mut Labels) {
    labels.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    labels.dedup_by(|a, b| a.0 == b.0);
}

pub fn labels_key(labels: &[(String, String)]) -> String {
    let mut s = String::with_capacity(labels.iter().map(|(k, v)| k.len() + v.len() + 2).sum());
    push_labels_key(&mut s, labels);
    s
}

fn push_labels_key(s: &mut String, labels: &[(String, String)]) {
    for (k, v) in labels {
        s.push_str(k);
        s.push('=');
        s.push_str(v);
        s.push('\0');
    }
}

/// Seeded 64-bit hash of a packed key; the head indexes series by it. The per-process seed
/// keeps a sender from choosing colliding label sets. Two lanes halve the multiply chain.
pub(crate) fn series_hash(key: &[u8]) -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let seed = *SEED.get_or_init(|| {
        let mut b = [0u8; 8];
        std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b)).ok();
        u64::from_le_bytes(b) ^ (std::time::UNIX_EPOCH.elapsed().map(|d| d.as_nanos() as u64).unwrap_or(0))
    });
    fn mum(a: u64, b: u64) -> u64 {
        let r = u128::from(a) * u128::from(b);
        r as u64 ^ (r >> 64) as u64
    }
    let word = |c: &[u8]| u64::from_le_bytes(c.try_into().unwrap());
    // Four independent lanes keep the multipliers in flight; a key is a few hundred bytes.
    let m = [seed | 1, seed.rotate_left(16) | 1, seed.rotate_left(32) | 1, seed.rotate_left(48) | 1];
    let mut h = [
        mum(seed ^ 0xa076_1d64_78bd_642f, key.len() as u64 ^ 0xe703_7ed1_a0b4_28db),
        seed ^ 0x8ebc_6af0_9c88_c6e3,
        seed ^ 0x5899_65cc_7537_4cc3,
        seed ^ 0x1d8e_4e27_c47d_124f,
    ];
    let mut step = |c: &[u8]| for i in 0..4 { h[i] = mum(h[i] ^ word(&c[i * 8..i * 8 + 8]), m[i]); };
    let mut chunks = key.chunks_exact(32);
    for c in &mut chunks { step(c); }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut t = [0u8; 32];
        t[..rest.len()].copy_from_slice(rest);
        step(&t);
    }
    mum(h[0] ^ h[1].rotate_left(29), seed.rotate_left(17) | 1) ^ mum(h[2] ^ h[3].rotate_left(13), seed.rotate_left(41) | 1)
}

pub(crate) fn varint_len(n: usize) -> usize {
    ((usize::BITS - (n | 1).leading_zeros()) as usize).div_ceil(7)
}

/// Canonical labels as protobuf `Label` messages (`name` 1, `value` 2, minimal lengths): the
/// head's series identity, compared with one `memcmp` and hashed by `series_hash`. A series
/// whose labels arrive sorted, contiguous and minimally encoded is already in this form.
pub(crate) fn pack_labels<'a>(out: &mut Vec<u8>, labels: impl Iterator<Item = (&'a [u8], &'a [u8])>) {
    fn len(out: &mut Vec<u8>, mut n: usize) {
        while n >= 0x80 { out.push(n as u8 | 0x80); n >>= 7; }
        out.push(n as u8);
    }
    for (k, v) in labels {
        out.push(0x0a);
        len(out, 2 + varint_len(k.len()) + k.len() + varint_len(v.len()) + v.len());
        out.push(0x0a);
        len(out, k.len());
        out.extend_from_slice(k);
        out.push(0x12);
        len(out, v.len());
        out.extend_from_slice(v);
    }
}

fn packed_labels(labels: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::new();
    pack_labels(&mut out, labels.iter().map(|(k, v)| (k.as_bytes(), v.as_bytes())));
    out
}

/// Iterates a packed key's labels; the bytes were UTF-8 validated when packed.
pub(crate) fn unpack_labels(mut key: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    fn field<'a>(b: &mut &'a [u8], tag: u8) -> Option<&'a [u8]> {
        let (&t, mut rest) = b.split_first()?;
        if t != tag { return None; }
        let (mut n, mut shift) = (0usize, 0);
        loop {
            let (&x, r) = rest.split_first()?;
            rest = r;
            n |= usize::from(x & 0x7f) << shift;
            if x & 0x80 == 0 { break; }
            shift += 7;
        }
        let (s, r) = rest.split_at_checked(n)?;
        *b = r;
        Some(s)
    }
    std::iter::from_fn(move || {
        let mut label = field(&mut key, 0x0a)?;
        Some((field(&mut label, 0x0a)?, field(&mut label, 0x12)?))
    })
}

pub(crate) fn label_text(b: &[u8]) -> &str { std::str::from_utf8(b).expect("packed labels are UTF-8") }

fn packed_label_value<'a>(key: &'a [u8], name: &str) -> &'a str {
    unpack_labels(key).find(|(k, _)| *k == name.as_bytes()).map_or("", |(_, v)| label_text(v))
}

struct HeadSeries {
    key: Arc<[u8]>,
    samples: Vec<Sample>,
    ordered: bool,
}

enum HeadSamples {
    Latest(Sample),
    Window(Vec<Sample>),
}

impl HeadSamples {
    fn into_vec(self) -> Vec<Sample> {
        match self { Self::Latest(sample) => vec![sample], Self::Window(samples) => samples }
    }
}

impl HeadSeries {
    fn extend(&mut self, samples: &[Sample]) {
        self.ordered &= samples.windows(2).all(|w| w[0].t <= w[1].t)
            && self.samples.last().zip(samples.first()).is_none_or(|(a, b)| a.t <= b.t);
        self.samples.extend_from_slice(samples);
    }
}

fn head_window(samples: &[Sample], ordered: bool, min_t: i64, max_t: i64, latest: bool) -> &[Sample] {
    if !ordered { return samples; }
    let end = samples.partition_point(|s| s.t <= max_t);
    if latest {
        return if end > 0 && samples[end - 1].t >= min_t { &samples[end - 1..end] } else { &[] };
    }
    let start = samples[..end].partition_point(|s| s.t < min_t);
    &samples[start..end]
}

const EMPTY: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Slot {
    hash: u64,
    idx: u32,
}

#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch never faults, whatever the address.
    unsafe { std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0) }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// One tenant's unflushed series. `slots` is a linear-probing table from series hash to
/// index, at most half full, so a probe stops at the first empty slot and the table can be
/// prefetched by hash alone. Unordered: the object encoder and every query boundary sort by
/// `labels_key`.
#[derive(Default)]
struct TenantHead {
    series: Vec<HeadSeries>,
    slots: Vec<Slot>,
}

impl TenantHead {
    fn prefetch_slot(&self, hash: u64) {
        if let Some(s) = self.slots.get(hash as usize & self.slots.len().wrapping_sub(1)) { prefetch(s); }
    }

    /// First series at or after table position `from` with this hash; `None` at an empty slot.
    fn probe(&self, hash: u64, from: usize) -> Option<(usize, u32)> {
        if self.slots.is_empty() { return None; }
        let mask = self.slots.len() - 1;
        let mut pos = from & mask;
        loop {
            let s = self.slots[pos];
            if s.idx == EMPTY { return None; }
            if s.hash == hash { return Some((pos, s.idx)); }
            pos = (pos + 1) & mask;
        }
    }

    fn find(&self, hash: u64, key: &[u8]) -> Option<usize> {
        let mut pos = hash as usize;
        while let Some((p, i)) = self.probe(hash, pos) {
            if &*self.series[i as usize].key == key { return Some(i as usize); }
            pos = p + 1;
        }
        None
    }

    fn push(&mut self, hash: u64, key: Arc<[u8]>, samples: Vec<Sample>) {
        if (self.series.len() + 1) * 2 > self.slots.len() { self.grow(); }
        let idx = self.series.len() as u32;
        let ordered = samples.windows(2).all(|w| w[0].t <= w[1].t);
        self.series.push(HeadSeries { key, samples, ordered });
        let mask = self.slots.len() - 1;
        let mut pos = hash as usize & mask;
        while self.slots[pos].idx != EMPTY { pos = (pos + 1) & mask; }
        self.slots[pos] = Slot { hash, idx };
    }

    fn grow(&mut self) {
        let n = (self.slots.len() * 2).max(1024);
        let old = std::mem::replace(&mut self.slots, vec![Slot { hash: 0, idx: EMPTY }; n]);
        let mask = self.slots.len() - 1;
        for s in old.into_iter().filter(|s| s.idx != EMPTY) {
            let mut pos = s.hash as usize & mask;
            while self.slots[pos].idx != EMPTY { pos = (pos + 1) & mask; }
            self.slots[pos] = s;
        }
    }

    fn into_series(self) -> Vec<SeriesData> {
        self.series.into_iter().map(|s| SeriesData {
            labels: unpack_labels(&s.key).map(|(k, v)| (label_text(k).to_owned(), label_text(v).to_owned())).collect(),
            samples: s.samples,
        }).collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatchOp {
    Eq,
    NotEq,
    Regex,
    NotRegex,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelMatcher {
    pub name: String,
    pub op: MatchOp,
    pub value: String,
}

impl LabelMatcher {
    pub fn eq(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            op: MatchOp::Eq,
            value: value.into(),
        }
    }

    pub fn matches(&self, val: &str) -> bool {
        match self.op {
            MatchOp::Eq => val == self.value,
            MatchOp::NotEq => val != self.value,
            MatchOp::Regex => simple_regex_match(&self.value, val),
            MatchOp::NotRegex => !simple_regex_match(&self.value, val),
        }
    }

    pub fn matches_labels(&self, labels: &[(String, String)]) -> bool {
        let val = labels
            .iter()
            .find(|(k, _)| k == &self.name)
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        self.matches(val)
    }
}

fn simple_regex_match(pat: &str, text: &str) -> bool {
    let pat = pat.trim_start_matches('^').trim_end_matches('$');
    if pat == ".*" || pat.is_empty() {
        return !pat.is_empty() || text.is_empty();
    }
    if pat.contains('|') {
        return pat.split('|').any(|alt| simple_regex_match(alt, text));
    }
    if let Some(prefix) = pat.strip_suffix(".*") {
        return text.starts_with(prefix);
    }
    if let Some(suffix) = pat.strip_prefix(".*") {
        return text.ends_with(suffix);
    }
    text == pat
}

/// Decodes an independent metric chunk. Grouped chunks require a series ordinal.
pub fn decode_chunk(buf: &[u8]) -> Result<Vec<Sample>, String> {
    encoder::decode(buf, None)
}

// ============================================================================
// TSM2 Object Layout (Chunks + Inverted Index + 16-Byte Footer)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TsmSeriesEntry {
    pub chunk_ordinal: usize,
    pub off: u64,
    pub len: u64,
    pub min_t: i64,
    pub max_t: i64,
}

#[derive(Clone, Debug, Default)]
pub struct TsmChunkDescriptor {
    pub off: u64,
    pub len: u64,
    /// Zero retains a complete standalone chunk; 4 and 5 store only value bodies.
    pub kind: u8,
    /// The value payload omits its row count when the index supplies it.
    pub implicit_count: bool,
    pub count: usize,
    pub clock: usize,
}

pub use index::{IndexReader, TsmIndex};

/// Parses a complete in-memory index region.
pub fn parse_metrics_index(index: &[u8]) -> Result<TsmIndex, String> { TsmIndex::from_bytes(index) }

fn encode_object(namespace: &str, series_in: &[SeriesData], encoder: &mut MetricsEncoder) -> Result<Vec<u8>, String> {
    let mut sorted: Vec<_> = series_in.iter().filter(|s| !s.samples.is_empty()).map(|s| {
        let labels = if s.labels.windows(2).all(|w| w[0].0 < w[1].0) { Cow::Borrowed(&s.labels) } else {
            let mut labels = s.labels.clone();
            canonical_labels(&mut labels);
            Cow::Owned(labels)
        };
        (labels, &s.samples)
    }).collect();
    // Keep the serialized-key ordering, including unusual label bytes, without rebuilding
    // two temporary strings on each comparison.
    sorted.sort_by_cached_key(|(labels, _)| labels_key(labels));
    let unbounded = crate::resources::Budget::new(u64::MAX);
    let mut builder = encoder.object_builder(namespace, encoder::unbounded_scratch(), std::path::Path::new(""), unbounded)?;
    let mut ords = Vec::new();
    for (labels, samples) in &sorted {
        ords.clear();
        for (k, v) in labels.iter() { ords.push((builder.intern(k)?, builder.intern(v)?)); }
        builder.push(&ords, samples)?;
    }
    let mut out = Vec::new();
    builder.finish(&mut out, None)?;
    Ok(out)
}

pub fn decode_metrics_footer(footer: &[u8], total_size: u64) -> Result<(u64, u64), String> {
    if footer.len() < METRICS_FOOTER_LEN {
        return Err("footer too short".into());
    }
    let f = &footer[footer.len() - METRICS_FOOTER_LEN..];
    let chunk_region_len = u64::from_le_bytes(f[0..8].try_into().unwrap());
    let index_len = u32::from_le_bytes(f[8..12].try_into().unwrap()) as u64;
    let magic = u32::from_le_bytes(f[12..16].try_into().unwrap());
    if magic != METRICS_MAGIC {
        return Err(format!("invalid TSM2 magic: {:#x}", magic));
    }
    if chunk_region_len.checked_add(index_len).and_then(|n| n.checked_add(METRICS_FOOTER_LEN as u64)) != Some(total_size) {
        return Err("TSM2 footer size mismatch".into());
    }
    Ok((chunk_region_len, index_len))
}

/// Decodes a chunk using the bounds and shared clocks retained in its object index.
pub fn decode_object_series_chunk(data: &[u8], series_ordinal: usize, rd: &mut IndexReader<'_>) -> Result<Vec<Sample>, String> {
    let entry = rd.entry(series_ordinal)?;
    let descriptor = rd.chunk(entry.chunk_ordinal)?;
    let clocks = rd.index().clocks();
    encoder::validate_descriptor_clock(&descriptor, (entry.min_t, entry.max_t), clocks)?;
    encoder::decode_descriptor(data, &descriptor, series_ordinal, (entry.min_t, entry.max_t), clocks, encoder::FULL_WINDOW)
}

/// Decodes the samples inside the closed time `window` for every alias of one physical chunk.
/// Generic chunks with unordered timestamps return every sample.
fn decode_object_chunk_many(data: &[u8], ordinals: &[usize], rd: &mut IndexReader<'_>, window: (i64, i64)) -> Result<Vec<(usize, Vec<Sample>)>, String> {
    let Some((&last, others)) = ordinals.split_last() else { return Ok(Vec::new()); };
    let entry = rd.entry(last)?;
    let descriptor = rd.chunk(entry.chunk_ordinal)?;
    let mut bounds = Vec::with_capacity(ordinals.len());
    for &ord in others {
        let other = rd.entry(ord)?;
        if other.chunk_ordinal != entry.chunk_ordinal { return Err("conflicting physical metrics chunk ordinals".into()); }
        if descriptor.kind != 0 && (other.min_t, other.max_t) != (entry.min_t, entry.max_t) {
            return Err("shared indexed timestamp chunk has inconsistent series bounds".into());
        }
        bounds.push((ord, (other.min_t, other.max_t)));
    }
    if descriptor.kind == 0 {
        if data.len() as u64 != descriptor.len { return Err("metrics physical payload length mismatch".into()); }
        bounds.push((last, (entry.min_t, entry.max_t)));
        if !bounds.windows(2).all(|w| w[0].0 < w[1].0) { bounds.sort_by_key(|(ord, _)| *ord); }
        return encoder::decode_many_with_clocks(data, ordinals,
            |ord| bounds.binary_search_by_key(&ord, |(o, _)| *o).ok().map(|i| bounds[i].1), rd.index().clocks(), window);
    }
    let clocks = rd.index().clocks();
    encoder::validate_descriptor_clock(&descriptor, (entry.min_t, entry.max_t), clocks)?;
    let decoded = encoder::decode_descriptor(data, &descriptor, last, (entry.min_t, entry.max_t), clocks, window)?;
    let mut out = Vec::with_capacity(ordinals.len());
    for &ord in others { out.push((ord, decoded.clone())); }
    out.push((last, decoded));
    Ok(out)
}

/// Decodes a self-contained range. Indexed-clock chunks need `decode_object_series_chunk`.
pub fn decode_series_chunk(data: &[u8], series_ordinal: usize) -> Result<Vec<Sample>, String> {
    encoder::decode_series(data, series_ordinal)
}

/// Decodes an object chunk using the time bounds already retained in its series index.
pub fn decode_indexed_series_chunk(data: &[u8], series_ordinal: usize, min_t: i64, max_t: i64) -> Result<Vec<Sample>, String> {
    encoder::decode_with_clock(data, Some(series_ordinal), Some((min_t, max_t)))
}

pub fn decode_metrics(data: &[u8]) -> Result<Vec<SeriesData>, String> {
    decode_metrics_budgeted(data, &crate::resources::Budget::new(u64::MAX)).map(|(series, _charge)| series)
}

pub(crate) fn decode_metrics_budgeted(data: &[u8], memory: &Arc<crate::resources::Budget>)
    -> Result<(Vec<SeriesData>, crate::resources::Reservation), String> {
    let reserve = |bytes: usize| memory.reserve_reclaiming(bytes as u64)
        .map_err(|e| format!("resource exhausted: metrics decoding: {e}"));
    let mut charge = reserve(0)?;
    let (_, idx_len) = decode_metrics_footer(data, data.len() as u64)?;
    let idx_start = data.len() - METRICS_FOOTER_LEN - (idx_len as usize);
    let idx = TsmIndex::from_bytes_reserved(&data[idx_start..data.len() - METRICS_FOOTER_LEN], &mut |bytes| {
        charge.absorb(reserve(bytes)?);
        Ok(())
    })?;
    if idx.chunk_region_len() != idx_start as u64 {
        return Err("metrics physical chunk lengths do not cover data region".into());
    }
    let mut rd = idx.reader();
    let mut by_range: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
    for ord in 0..idx.series_len() {
        let e = rd.entry(ord)?;
        by_range.entry((e.off, e.len)).or_default().push(ord);
    }
    // Covers result slots, range grouping, ordinals, and sorting overlap.
    charge.absorb(reserve(idx.series_len().checked_mul(1024).ok_or("metrics output size overflow")?)?);
    let mut decoded = Vec::with_capacity(idx.series_len());
    for ((off, len), ords) in by_range {
        let end = off.checked_add(len).filter(|&n| n <= idx_start as u64).ok_or("metrics chunk outside data region")? as usize;
        let bytes = &data[off as usize..end];
        let entry = rd.entry(ords[0])?;
        let n = encoder::decoded_sample_count(bytes, &rd.chunk(entry.chunk_ordinal)?)?;
        let retained = n.checked_mul(ords.len()).and_then(|n| n.checked_mul(std::mem::size_of::<Sample>()))
            .ok_or("metrics sample size overflow")?;
        charge.absorb(reserve(retained)?);
        // Covers decompressed value/delta bytes, sparse timestamp exceptions,
        // intermediate numeric vectors and allocation growth alongside output.
        let _working = reserve(n.checked_mul(256).and_then(|n| n.checked_add(4096)).ok_or("metrics working size overflow")?)?;
        decoded.extend(decode_object_chunk_many(bytes, &ords, &mut rd, encoder::FULL_WINDOW)?);
    }
    decoded.sort_by_key(|(ord, _)| *ord);
    let mut out = Vec::with_capacity(decoded.len());
    for (ord, samples) in decoded {
        let labels = rd.labels(ord)?;
        charge.absorb(reserve(labels.iter().map(|(k, v)| k.len() + v.len() + std::mem::size_of::<(String, String)>()).sum())?);
        out.push(SeriesData { labels, samples });
    }
    Ok((out, charge))
}

/// `(off, len, first, stop)`: a chunk range and the span of selected ordinals sharing it.
type ChunkRange = (u64, u64, usize, usize);

struct LatestEntry {
    key: String,
    ordinal: usize,
    entry: TsmSeriesEntry,
}

/// One object's selection with its chunk bytes read but not yet decoded.
struct Prepared {
    index: crate::cache::CacheRef<TsmIndex>,
    ords: Vec<usize>,
    matched: Vec<(usize, TsmSeriesEntry)>,
    ranges: Vec<ChunkRange>,
    groups: Vec<(u64, u64, std::ops::Range<usize>)>,
    blocks: Vec<index::Held<Vec<u8>>>,
    index_blocks: index::PinnedIndex,
    _scratch: Reservation,
}

impl Prepared {
    /// Visits each selected chunk's bytes with the span of `ords` decoded from it.
    fn chunks(&self, mut f: impl FnMut(&[u8], usize, usize) -> Result<(), StoreError>) -> Result<(), StoreError> {
        for ((off, len, span), block) in self.groups.iter().zip(&self.blocks) {
            if block.len() as u64 != *len { return Err(StoreError::Corrupt("short metrics chunk read".into())); }
            for &(chunk_off, chunk_len, start, stop) in &self.ranges[span.clone()] {
                f(&block[(chunk_off-off) as usize..(chunk_off-off+chunk_len) as usize], start, stop)?;
            }
        }
        Ok(())
    }
}

pub struct MetricsCodec { pool: pool::EncoderPool, cache: Arc<ObjectCache>, fetch: FetchPolicy }
impl MetricsCodec {
    fn new(cache: Arc<ObjectCache>, fetch: FetchPolicy) -> Self { Self { pool: pool::EncoderPool::new(), cache, fetch } }
    fn encode(&self, namespace: &str, series: &[SeriesData]) -> Result<Vec<u8>, String> {
        self.pool.encode(namespace, series)
    }
    fn configure(&self, options: MetricsWriteOptions) -> Result<(), String> {
        self.pool.configure(options)
    }

    /// Loads and validates an object's index before selecting chunk ranges.
    fn open_index(&self, bucket: &Arc<dyn ObjectStore>, cache: &Arc<ObjectCache>, om: &ObjMeta) -> Result<crate::cache::CacheRef<TsmIndex>, StoreError> {
        self.open_index_for_scan(bucket, cache, om, false)
    }

    fn open_index_for_scan(&self, bucket: &Arc<dyn ObjectStore>, cache: &Arc<ObjectCache>, om: &ObjMeta, whole: bool) -> Result<crate::cache::CacheRef<TsmIndex>, StoreError> {
        // An object no larger than the fetch gap comes whole: at the gap's own price for a
        // request its bytes cost less than the chunk round that would follow the index, and
        // later queries for other series are served without a round.
        let whole = whole || om.size <= self.fetch.gap.min((cache.stats().max_bytes / 4) as u64);
        let key = format!("metrics-index:{}:{}:{}", om.key, om.size, om.idx_len);
        // The leader keeps its typed error; followers of the same flight classify by prefix.
        let mut failure = None;
        let loaded = cache.load_typed_accounted(&key, 0, |charge| {
            self.open_index_uncached(bucket, cache, om, whole, &mut |bytes| cache.reserve_construction(charge, bytes))
                .map(|index| { let bytes = index.retained_bytes() + std::mem::size_of::<TsmIndex>(); (index, bytes) })
                .map_err(|e| { let message = e.to_string(); failure = Some(e); message })
        });
        match loaded {
            Ok((index, _)) => Ok(index),
            Err(message) => Err(failure.unwrap_or_else(|| corrupt(message))),
        }
    }

    fn open_index_uncached(&self, bucket: &Arc<dyn ObjectStore>, cache: &Arc<ObjectCache>, om: &ObjMeta, whole: bool, reserve: &mut dyn FnMut(usize) -> Result<(), String>) -> Result<TsmIndex, StoreError> {
        let footer_len = METRICS_FOOTER_LEN as u64;
        // One read captures the footer and the end of the index: all of it when small, else
        // its directory plus the sections stored last.
        let probe = index::tail_read(om.idx_len);
        let off = if whole { 0 } else { om.size.saturating_sub(probe + footer_len) };
        reserve((om.size - off) as usize).map_err(StoreError::ResourceExhausted)?;
        let mut tail = bucket.get_range(&om.key, off, om.size - off).map_err(|e| StoreError::Io(e.to_string()))?;
        if tail.len() as u64 != om.size - off { return Err(StoreError::Corrupt("short metrics tail read".into())); }
        let (chunk_len, idx_len) = decode_metrics_footer(&tail, om.size).map_err(corrupt)?;
        if om.idx_len != 0 && idx_len != om.idx_len { return Err(StoreError::Corrupt("metrics index length disagrees with manifest".into())); }
        if whole {
            // A bounded full scan needs all chunks anyway. Seed their exact range from the
            // index read so small objects cost one request instead of two dependent reads.
            cache.get_range(&om.key, 0, chunk_len, |_, _| Ok(tail[..chunk_len as usize].to_vec())).map_err(io)?;
        }
        tail.truncate(tail.len() - METRICS_FOOTER_LEN);
        let cache = cache.clone();
        let idx = if tail.len() as u64 >= idx_len {
            // Its own allocation: the cached index must not keep the chunk bytes read with it.
            let index = tail.split_off(tail.len() - idx_len as usize);
            TsmIndex::open_bytes(index, bucket.clone(), &om.key, chunk_len, self.fetch, cache, reserve)
        } else if idx_len <= index::WHOLE_READ_LIMIT {
            let bytes = bucket.get_range(&om.key, chunk_len, idx_len).map_err(|e| StoreError::Io(e.to_string()))?;
            TsmIndex::open_bytes(bytes, bucket.clone(), &om.key, chunk_len, self.fetch, cache, reserve)
        } else {
            let tail_off = idx_len - tail.len() as u64;
            match index::split_directory(idx_len, &tail, tail_off) {
                Ok(_) => TsmIndex::open(tail, tail_off, idx_len, bucket.clone(), &om.key, chunk_len, self.fetch, cache, reserve),
                Err(_) => {
                    // The directory outgrew the probe: read exactly the directory.
                    let dir_len = u64::from(u32::from_le_bytes(tail[tail.len() - 4..].try_into().unwrap()));
                    let start = idx_len.checked_sub(dir_len + 4).ok_or_else(|| StoreError::Corrupt("metrics index directory exceeds index region".into()))?;
                    let dir = bucket.get_range(&om.key, chunk_len + start, dir_len + 4).map_err(|e| StoreError::Io(e.to_string()))?;
                    TsmIndex::open(dir, start, idx_len, bucket.clone(), &om.key, chunk_len, self.fetch, cache, reserve)
                }
            }
        }.map_err(|e| if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) })?;
        if idx.chunk_region_len() != chunk_len {
            return Err(StoreError::Corrupt("metrics physical chunk lengths do not cover data region".into()));
        }
        Ok(idx)
    }
}

impl SignalCodec for MetricsCodec {
    fn summary_tokens(&self, data: &[u8]) -> HashSet<u64> {
        let mut tokens = HashSet::new();
        let Ok((_, idx_len)) = decode_metrics_footer(data, data.len() as u64) else {
            return tokens;
        };
        let idx_start = data.len() - METRICS_FOOTER_LEN - (idx_len as usize);
        let Ok(idx) = parse_metrics_index(&data[idx_start..data.len() - METRICS_FOOTER_LEN]) else {
            return tokens;
        };
        let Ok(pairs) = idx.label_pairs() else { return tokens; };
        let mut rd = idx.reader();
        let mut pairs: Vec<_> = pairs.into_iter().collect();
        pairs.sort_unstable();
        for (no, vo) in pairs {
            if let (Ok(name), Ok(val)) = (rd.symbol(no), rd.symbol(vo)) {
                tokens.insert(token_hash(&name, &val));
            }
        }
        tokens
    }

    fn index_len(&self, data: &[u8]) -> u64 {
        decode_metrics_footer(data, data.len() as u64)
            .map(|(_, ilen)| ilen)
            .unwrap_or(0)
    }

    fn generic_merge(&self, raws: &[&[u8]]) -> Result<Option<Vec<u8>>, String> {
        let mut by_series: BTreeMap<String, SeriesData> = BTreeMap::new();
        for &raw in raws {
            let decoded = decode_metrics(raw)?;
            for sd in decoded {
                let key = labels_key(&sd.labels);
                let entry = by_series.entry(key).or_insert_with(|| SeriesData {
                    labels: sd.labels.clone(),
                    samples: Vec::new(),
                });
                entry.samples.extend(sd.samples);
            }
        }
        if by_series.is_empty() {
            return Ok(None);
        }
        let merged: Vec<SeriesData> = by_series.into_values().collect();
        Ok(Some(self.encode("", &merged)?))
    }

    fn merge_streaming(&self, bucket: &Arc<dyn ObjectStore>, job: &MergeJob, inputs: &[ObjMeta])
        -> Option<Result<Option<(ObjMeta, Vec<String>)>, String>> {
        Some(merge::merge(self, bucket, job, inputs))
    }
}

// ============================================================================
// MetricsStore: In-Memory Head + Tiered TSM2 Objects + PromQL Aggregations
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggFunc {
    Sum,
    Avg,
    Min,
    Max,
    Count,
    Rate,
}

#[derive(Clone, Debug)]
pub struct QueryAgg {
    pub func: AggFunc,
    pub by: Vec<String>,
    pub step_ms: i64,
    pub range_ms: i64,
}

pub struct MetricsStore {
    memory: Arc<crate::resources::Budget>,
    engine: Engine<MetricsCodec>,
    codec: Arc<MetricsCodec>,
    cache: Arc<ObjectCache>,
    head: Mutex<HashMap<String, TenantHead>>,
    pending: Mutex<HashMap<String, Vec<Arc<Vec<SeriesData>>>>>,
    raw_ingested_bytes: std::sync::atomic::AtomicU64,
    ingested_samples: std::sync::atomic::AtomicU64,
}

pub(crate) fn labels_memory(labels: &Labels) -> usize {
    labels.iter().fold(0usize, |bytes, (k, v)| bytes.saturating_add(48).saturating_add(k.len()).saturating_add(v.len()))
}

fn merge_series_fragment(by_series: &mut BTreeMap<String, SeriesData>,
    needs_sort: &mut HashSet<String>, key: String, mut fragment: SeriesData,
    ordered: bool, reserve: usize) {
    if !ordered { needs_sort.insert(key.clone()); }
    match by_series.entry(key) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            fragment.samples.reserve_exact(reserve.saturating_sub(fragment.samples.len()));
            entry.insert(fragment);
        },
        std::collections::btree_map::Entry::Occupied(mut entry) => {
            if entry.get().samples.last().unwrap().t >= fragment.samples[0].t {
                needs_sort.insert(entry.key().clone());
            }
            entry.get_mut().samples.append(&mut fragment.samples);
        }
    }
}

fn finish_samples(mut series: SeriesData, ordered: bool) -> SeriesData {
    if !ordered {
        series.samples.sort_by_key(|s| s.t);
        series.samples.dedup_by(|later, earlier| {
            if later.t != earlier.t { return false; }
            earlier.v = later.v;
            true
        });
    }
    series
}

fn single_object_series(selected: Vec<(SeriesData, bool)>) -> Vec<SeriesData> {
    // Object records already arrive in key order in normal stores. A vector avoids a tree
    // node per series; stable sorting also handles repeated keys from standalone encoders.
    // One arena avoids a separate key allocation (and free) for every result series.
    let key_bytes = selected.iter().map(|(s, _)| s.labels.iter().map(|(k, v)| k.len() + v.len() + 2).sum::<usize>()).sum();
    let mut keys = String::with_capacity(key_bytes);
    let keyed: Vec<_> = selected.into_iter().map(|(s, ordered)| {
        let start = keys.len();
        for (name, value) in &s.labels { keys.push_str(name); keys.push('='); keys.push_str(value); keys.push('\0'); }
        (start..keys.len(), s, ordered)
    }).collect();
    finish_keyed_series(&keys, keyed)
}

fn finish_keyed_series(keys: &str, mut keyed: Vec<(std::ops::Range<usize>, SeriesData, bool)>) -> Vec<SeriesData> {
    keyed.sort_by(|a, b| keys[a.0.clone()].cmp(&keys[b.0.clone()]));
    keyed.dedup_by(|later, earlier| {
        if keys[later.0.clone()] != keys[earlier.0.clone()] { return false; }
        earlier.2 &= later.2 && earlier.1.samples.last().unwrap().t < later.1.samples[0].t;
        earlier.1.samples.append(&mut later.1.samples);
        true
    });
    keyed.into_iter().map(|(_, series, ordered)| finish_samples(series, ordered)).collect()
}

/// Budget refusals keep their class across string error boundaries.
fn corrupt(e: String) -> StoreError {
    if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) }
}
fn io(e: String) -> StoreError {
    if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Io(e) }
}

impl MetricsStore {
    pub fn new(bucket: Arc<dyn ObjectStore>, cfg: EngineConfig, cache_bytes: usize) -> Self {
        let cache = ObjectCache::with_budget(cache_bytes, cfg.resources.cache().clone());
        Self::with_cache(bucket, cfg, cache)
    }

    pub fn with_cache(bucket: Arc<dyn ObjectStore>, mut cfg: EngineConfig, cache: Arc<ObjectCache>) -> Self {
        if cfg.root.is_empty() {
            cfg.root = "metrics".to_string();
        }
        if cfg.ext.is_empty() {
            cfg.ext = ".tsm".to_string();
        }
        let codec = Arc::new(MetricsCodec::new(cache.clone(), cfg.fetch()));
        Self {
            memory: cfg.resources.memory().clone(),
            engine: Engine::new(bucket, codec.clone(), cfg),
            codec,
            cache,
            head: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            raw_ingested_bytes: std::sync::atomic::AtomicU64::new(0),
            ingested_samples: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Changes future flush/compaction writes; existing objects retain their encoding.
    pub fn set_write_options(&self, options: MetricsWriteOptions) -> Result<(), String> {
        self.codec.configure(options)
    }

    pub fn encode_stats(&self) -> MetricsEncodeStats {
        self.codec.pool.stats()
    }

    pub fn engine(&self) -> &Engine<MetricsCodec> {
        &self.engine
    }

    pub fn cache(&self) -> &Arc<ObjectCache> {
        &self.cache
    }

    pub(crate) fn query_memory(&self) -> QueryMemory { QueryMemory::new(self.memory.clone()) }

    pub fn raw_ingested_bytes(&self) -> u64 {
        self.raw_ingested_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn ingested_samples(&self) -> u64 {
        self.ingested_samples
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn active_head_tenants(&self) -> Vec<String> {
        let g = self.head.lock().unwrap();
        g.keys().cloned().collect()
    }

    /// Appends samples to the tenant's in-memory head buffer (immediately visible to queries).
    /// Labels are canonicalized; production paths decode once into a `Batch` instead.
    pub fn append(&self, tenant: &str, batch: &[SeriesData]) {
        let body = crate::remote_write::encode_v1(batch);
        let (batch, _charge) = crate::remote_write::decode_body(&body, 0, &crate::resources::Budget::new(u64::MAX))
            .expect("encoded series decode");
        self.append_batch(tenant, &batch);
    }

    pub(crate) fn retained_estimate(&self, tenant: &str, batch: &crate::remote_write::Batch) -> u64 {
        let head = self.head.lock().unwrap();
        let h = head.get(tenant);
        batch.series().iter().map(|s| {
            let key = batch.key_of(s);
            let new = h.is_none_or(|h| h.find(s.hash, key).is_none());
            batch.samples_of(s).len() as u64 * 32 + if new { key.len() as u64 + 160 } else { 0 }
        }).sum()
    }

    /// Appends a decoded request: a known series costs one hash probe, a new one owns its labels.
    pub(crate) fn append_batch(&self, tenant: &str, batch: &crate::remote_write::Batch) {
        let series = batch.series();
        let mut g = self.head.lock().unwrap();
        if !g.contains_key(tenant) { g.insert(tenant.to_owned(), TenantHead::default()); }
        let th = g.get_mut(tenant).unwrap();
        let (mut batch_bytes, mut batch_samples) = (0u64, 0u64);
        // On a 100k-series head the table slot, the series entry, its key and its sample
        // tail are each a cache miss; resolving the table a pass ahead and prefetching the
        // rest `AHEAD` series early overlaps them. A miss on the hash match (collision, or a
        // series first seen earlier in this batch) falls back to the full probe.
        const AHEAD: usize = 8;
        let mut hit = vec![EMPTY; series.len()];
        for (i, s) in series.iter().enumerate() {
            if let Some(n) = series.get(i + AHEAD) { th.prefetch_slot(n.hash); }
            hit[i] = th.probe(s.hash, s.hash as usize).map_or(EMPTY, |(_, idx)| idx);
        }
        for (i, s) in series.iter().enumerate() {
            if let Some(&h) = hit.get(i + 2 * AHEAD).filter(|&&h| h != EMPTY) { prefetch(&th.series[h as usize]); }
            if let Some(&h) = hit.get(i + AHEAD).filter(|&&h| h != EMPTY) {
                let e = &th.series[h as usize];
                prefetch(e.key.as_ptr());
                prefetch(e.samples.as_ptr().wrapping_add(e.samples.len()));
            }
            let (key, samples) = (batch.key_of(s), batch.samples_of(s));
            batch_bytes += key.len() as u64 + samples.len() as u64 * 16;
            batch_samples += samples.len() as u64;
            let found = match hit[i] {
                h if h != EMPTY && *th.series[h as usize].key == *key => Some(h as usize),
                _ => th.find(s.hash, key),
            };
            match found {
                Some(i) => th.series[i].extend(samples),
                None => th.push(s.hash, key.into(), samples.to_vec()),
            }
        }
        drop(g);
        self.raw_ingested_bytes
            .fetch_add(batch_bytes, std::sync::atomic::Ordering::Relaxed);
        self.ingested_samples
            .fetch_add(batch_samples, std::sync::atomic::Ordering::Relaxed);
    }

    /// Parses Prometheus / OpenMetrics text exposition format lines into `(SeriesData, sample_count)`:
    /// `http_requests_total{method="GET",code="200"} 1027 1395066363000`
    pub fn parse_prometheus_text(text: &str) -> Result<(Vec<SeriesData>, usize), String> {
        Self::parse_prometheus_text_budgeted(text, &crate::resources::Budget::new(u64::MAX))
            .map(|(batch, count, _charge)| (batch, count))
    }

    pub(crate) fn parse_prometheus_text_budgeted(text: &str, memory: &Arc<crate::resources::Budget>)
        -> Result<(Vec<SeriesData>, usize, crate::resources::Reservation), String> {
        let reserve = |bytes| memory.reserve_reclaiming(bytes)
            .map_err(|e| format!("resource exhausted: Prometheus text parsing: {e}"));
        let mut retained = reserve(0)?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(1_700_000_000_000);
        let mut by_series: BTreeMap<String, SeriesData> = BTreeMap::new();
        let mut count = 0usize;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (metric_part, rest) = if let Some(brace_open) = line.find('{') {
                let brace_close = line[brace_open..]
                    .find('}')
                    .ok_or("unclosed '{' in Prometheus text line")?
                    + brace_open;
                (&line[..=brace_close], line[brace_close + 1..].trim())
            } else {
                let mut sp = line.split_whitespace();
                let m = sp.next().unwrap_or("");
                let r = line[m.len()..].trim();
                (m, r)
            };

            let mut parts = rest.split_whitespace();
            let Some(val_str) = parts.next() else {
                continue;
            };
            let Ok(v) = val_str.parse::<f64>() else {
                continue;
            };
            let t = parts
                .next()
                .and_then(|ts_s| ts_s.parse::<i64>().ok())
                .unwrap_or(now_ms);

            // Cover simultaneous labels, sorting scratch, canonical key growth,
            // and a new map node plus its eventual batch slot.
            let label_count = metric_part.bytes().filter(|&b| b == b',').count() as u64 + 2;
            let temporary_bytes = (metric_part.len() as u64).saturating_mul(8)
                .saturating_add(label_count.saturating_mul(4 * std::mem::size_of::<(String, String)>() as u64))
                .saturating_add(1536);
            let temporary = reserve(temporary_bytes)?;
            let mut labels = Vec::new();
            if let Some(brace_open) = metric_part.find('{') {
                let name = metric_part[..brace_open].trim();
                if !name.is_empty() {
                    labels.push(("__name__".to_string(), name.to_string()));
                }
                let inner = &metric_part[brace_open + 1..metric_part.len() - 1];
                for pair in inner.split(',') {
                    let p = pair.trim();
                    if let Some((k, v_raw)) = p.split_once('=') {
                        let k = k.trim();
                        let v_clean = v_raw.trim().trim_matches('"');
                        if !k.is_empty() {
                            labels.push((k.to_string(), v_clean.to_string()));
                        }
                    }
                }
            } else {
                labels.push(("__name__".to_string(), metric_part.trim().to_string()));
            }
            canonical_labels(&mut labels);
            let skey = labels_key(&labels);
            // Four slots cover minimum Vec capacity and overlapping allocations on growth.
            retained.absorb(reserve(4 * std::mem::size_of::<Sample>() as u64)?);
            match by_series.entry(skey) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    entry.get_mut().samples.push(Sample { t, v });
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    retained.absorb(temporary);
                    entry.insert(SeriesData { labels, samples: vec![Sample { t, v }] });
                }
            }
            count += 1;
        }

        let batch: Vec<SeriesData> = by_series.into_values().collect();
        Ok((batch, count, retained))
    }

    /// Parses and ingests Prometheus / OpenMetrics text exposition format lines:
    /// `http_requests_total{method="GET",code="200"} 1027 1395066363000`
    pub fn ingest_prometheus_text(&self, tenant: &str, text: &str) -> Result<usize, String> {
        let (batch, count, _charge) = Self::parse_prometheus_text_budgeted(text, &self.memory)?;
        self.append(tenant, &batch);
        Ok(count)
    }

    /// Flushes the tenant's head buffer into an immutable `TSM2` object on object storage.
    pub fn flush(&self, tenant: &str) -> Result<Option<ObjMeta>, StoreError> {
        self.detach(tenant).map_or(Ok(None), |head| self.persist(tenant, head))
    }

    pub(crate) fn detach(&self, tenant: &str) -> Option<Arc<Vec<SeriesData>>> {
        let mut head = self.head.lock().unwrap();
        let mut pending = self.pending.lock().unwrap();
        // Publication order defines duplicate-timestamp precedence within an owner.
        if pending.get(tenant).is_some_and(|heads| !heads.is_empty()) { return None; }
        let series = Arc::new(head.remove(tenant)?.into_series());
        pending.entry(tenant.to_owned()).or_default().push(Arc::clone(&series));
        Some(series)
    }

    /// Keep acknowledged rows visible until the object is published or the head is restored.
    pub(crate) fn persist(&self, tenant: &str, series: Arc<Vec<SeriesData>>) -> Result<Option<ObjMeta>, StoreError> {
        let mut min_t = i64::MAX;
        let mut max_t = i64::MIN;
        for s in series.iter() {
            for smp in &s.samples {
                min_t = min_t.min(smp.t);
                max_t = max_t.max(smp.t);
            }
        }
        let result = if series.is_empty() { Ok(None) } else {
            self.codec.encode(tenant, &series).map_err(corrupt).and_then(|data| {
                let tokens = self.codec.summary_tokens(&data);
                self.engine.stage_object(tenant, LEVEL_RAW, &data, min_t, max_t, 0, &tokens)
            }).map(Some)
        };
        let mut head = self.head.lock().unwrap();
        if let Ok(Some(om)) = &result { self.engine.publish_object(tenant, om.clone()); }
        if result.is_err() {
            let restored = head.entry(tenant.to_owned()).or_default();
            for old in series.iter() {
                let key = packed_labels(&old.labels);
                match restored.find(series_hash(&key), &key) {
                    Some(i) => {
                        let newer = std::mem::take(&mut restored.series[i].samples);
                        restored.series[i].ordered = true;
                        restored.series[i].extend(&old.samples);
                        restored.series[i].extend(&newer);
                    }
                    None => restored.push(series_hash(&key), key.into(), old.samples.clone()),
                }
            }
        }
        let mut pending = self.pending.lock().unwrap();
        if let Some(heads) = pending.get_mut(tenant) {
            heads.retain(|p| !Arc::ptr_eq(p, &series));
            if heads.is_empty() { pending.remove(tenant); }
        }
        drop(pending);
        drop(head);
        // The uploaded object is already owned and readable. A metadata failure leaves it
        // dirty for the next commit; restoring the head here would duplicate its rows.
        if result.is_ok() { self.engine.commit_due(tenant)?; }
        result
    }

    pub(crate) fn owned_snapshot(&self, tenant: &str, known: u64, filter: &crate::fleet::HeadFilter, budget: &mut crate::fleet::SnapshotBudget) -> Result<(Vec<SeriesData>, u64, Option<Vec<ObjMeta>>), StoreError> {
        self.engine.ensure_loaded(tenant)?;
        let head = self.head.lock().unwrap();
        let pending = self.pending.lock().unwrap();
        let mut rows = Vec::new();
        let mut take = |labels: Labels, samples: &[Sample], ordered: bool| -> Result<(), StoreError> {
            if let Some(selectors) = filter.metrics.as_deref().filter(|_| ordered) {
                let mut matching = selectors.iter().filter(|q| q.matchers.iter().all(|m| m.matches_labels(&labels)));
                let Some(q) = matching.next() else { return Ok(()); };
                if matching.next().is_none() {
                    // A selector union retains all values tied at its latest timestamp.
                    let tied = q.latest && selectors.len() > 1;
                    let window = head_window(samples, true, q.min_t, q.max_t, q.latest && !tied);
                    let Some(last) = window.last() else { return Ok(()); };
                    let window = if tied { &window[window.partition_point(|s| s.t < last.t)..] } else { window };
                    budget.reserve((window.len() * std::mem::size_of::<Sample>() + labels.iter().map(|(k,v)| k.len()+v.len()+48).sum::<usize>() + 128) as u64)?;
                    rows.push(SeriesData { labels, samples: window.to_vec() });
                    return Ok(());
                }
            }
            let selected: Option<Vec<_>> = filter.metrics.as_ref().map(|sels| sels.iter().filter(|s| s.matchers.iter().all(|m| m.matches_labels(&labels)))
                .map(|q| (q, q.latest.then(|| samples.iter().filter(|s| q.min_t <= s.t && s.t <= q.max_t).map(|s| s.t).max()).flatten())).collect());
            let keeps = |s: &&Sample| selected.as_ref().is_none_or(|sels| sels.iter().any(|(q,last)| q.min_t <= s.t && s.t <= q.max_t && (!q.latest || *last == Some(s.t))));
            let count = samples.iter().filter(keeps).count();
            if count == 0 { return Ok(()); }
            budget.reserve((count * std::mem::size_of::<Sample>() + labels.iter().map(|(k,v)| k.len()+v.len()+48).sum::<usize>() + 128) as u64)?;
            rows.push(SeriesData { labels, samples: samples.iter().filter(keeps).copied().collect() });
            Ok(())
        };
        if let Some(heads) = pending.get(tenant) { for h in heads { for row in h.iter() { take(row.labels.clone(), &row.samples, false)?; } } }
        if let Some(h) = head.get(tenant) {
            for s in &h.series {
                // Reject unrelated series before allocating their expanded labels.
                if filter.metrics.as_ref().is_some_and(|sels| !sels.iter().any(|q| q.matchers.iter().all(|m| m.matches(packed_label_value(&s.key, &m.name))))) { continue; }
                take(unpack_labels(&s.key).map(|(k,v)| (label_text(k).to_owned(), label_text(v).to_owned())).collect(), &s.samples, s.ordered)?;
            }
        }
        let (revision, objects) = self.engine.manifest_snapshot(tenant, known, budget)?;
        Ok((rows, revision, objects))
    }

    pub(crate) fn query_view(&self, tenant: &str, objects: Vec<ObjMeta>, rows: Vec<SeriesData>) -> Self {
        // Peer rows already own canonical labels. Keep the immutable fragments instead of
        // rebuilding the ingestion table and unpacking its labels again during evaluation.
        let pending = if rows.is_empty() { HashMap::new() } else { HashMap::from([(tenant.to_owned(), vec![Arc::new(rows)])]) };
        Self { memory: self.memory.clone(), engine: self.engine.snapshot_engine(tenant, objects), codec: self.codec.clone(), cache: self.cache.clone(),
            head: Mutex::new(HashMap::new()), pending: Mutex::new(pending),
            raw_ingested_bytes: Default::default(), ingested_samples: Default::default() }
    }

    fn has_head(&self, tenant: &str) -> bool {
        let head = self.head.lock().unwrap();
        head.get(tenant).is_some_and(|h| !h.series.is_empty())
            || self.pending.lock().unwrap().get(tenant).is_some_and(|h| !h.is_empty())
    }

    /// Snapshot before planning objects: a flush publishing between the two may be read
    /// twice (deduplicated by timestamp), but cannot disappear from both sources.
    fn snapshot_head(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: &QueryMemory) -> Result<Vec<SeriesData>, StoreError> {
        self.snapshot_head_with(tenant, min_t, max_t, matchers, false, memory)
    }

    fn snapshot_head_with(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], latest: bool, memory: &QueryMemory) -> Result<Vec<SeriesData>, StoreError> {
        self.snapshot_head_packed(tenant, min_t, max_t, matchers, latest, memory)?.into_iter().map(|(key, samples)| {
            let bytes = unpack_labels(&key).fold(0usize, |n, (k, v)| n.saturating_add(k.len()).saturating_add(v.len()).saturating_add(48));
            memory.charge(bytes.saturating_mul(4)).map_err(corrupt)?;
            Ok(SeriesData { labels: unpack_labels(&key).map(|(k, v)| (label_text(k).to_owned(), label_text(v).to_owned())).collect(), samples: samples.into_vec() })
        }).collect()
    }

    fn snapshot_head_packed(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], latest: bool, memory: &QueryMemory) -> Result<Vec<(Arc<[u8]>, HeadSamples)>, StoreError> {
        let head = self.head.lock().unwrap();
        let pending = self.pending.lock().unwrap();
        let mut out = Vec::new();
        let mut take = |key: &mut dyn FnMut() -> Arc<[u8]>, label_bytes: usize, samples: &[Sample]| -> Result<(), StoreError> {
            let selected = || samples.iter().copied().filter(|s| min_t <= s.t && s.t <= max_t);
            let last = latest.then(|| selected().max_by_key(|s| s.t)).flatten();
            let count = if latest { usize::from(last.is_some()) } else { selected().count() };
            if count == 0 { return Ok(()); }
            // Packed snapshot, full merge key and container/sort scratch. Expanded labels
            // are charged separately, after projection, outside the ingestion lock.
            memory.charge(512usize.saturating_add(label_bytes.saturating_mul(3)).saturating_add(count.saturating_mul(128))).map_err(corrupt)?;
            out.push((key(), if latest { HeadSamples::Latest(last.unwrap()) } else { HeadSamples::Window(selected().collect()) }));
            Ok(())
        };
        if let Some(heads) = pending.get(tenant) {
            for h in heads {
                for sd in h.iter() {
                    if matchers.iter().all(|m| m.matches_labels(&sd.labels)) {
                        take(&mut || packed_labels(&sd.labels).into(), labels_memory(&sd.labels), &sd.samples)?;
                    }
                }
            }
        }
        if let Some(h) = head.get(tenant) {
            for s in &h.series {
                if !matchers.iter().all(|m| m.matches(packed_label_value(&s.key, &m.name))) { continue; }
                take(&mut || s.key.clone(), s.key.len(),
                    head_window(&s.samples, s.ordered, min_t, max_t, latest))?;
            }
        }
        // Immutable keys are shared; latest samples stay inline under the ingestion lock.
        // Label expansion, projection, identity hashing and sorting happen after release.
        Ok(out)
    }

    pub fn maintain(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        self.engine.maintain(tenant, now_t)
    }

    fn load_index(&self, om: &ObjMeta) -> Result<crate::cache::CacheRef<TsmIndex>, StoreError> {
        self.codec.open_index(self.engine.bucket(), &self.cache, om)
    }

    /// Resolves matchers against one object and reads every chunk range the selection needs,
    /// leaving the samples undecoded so many objects can be read together and decoded in order.
    fn prepare_object(&self, min_t: i64, max_t: i64, matchers: &[LabelMatcher], index: crate::cache::CacheRef<TsmIndex>, memory: &QueryMemory) -> Result<Prepared, StoreError> {
        self.prepare_range(min_t, max_t, matchers, &index, memory, 0..index.series_len())
    }

    /// Prepares and consumes one object in series-ordinal batches. While a batch's pinned index
    /// blocks and chunk ranges exceed a budget the batch halves; a single record block that
    /// still does not fit fails the query.
    fn each_prepared(&self, min_t: i64, max_t: i64, matchers: &[LabelMatcher], index: &crate::cache::CacheRef<TsmIndex>, memory: &QueryMemory,
        mut batch: usize, mut consume: impl FnMut(Prepared) -> Result<(), StoreError>) -> Result<(), StoreError> {
        let (n, block) = (index.series_len(), index::RECORDS_PER_BLOCK);
        let mut start = 0;
        while start < n {
            let end = start.saturating_add(batch).min(n);
            match self.prepare_range(min_t, max_t, matchers, index, memory, start..end) {
                Ok(prepared) => { consume(prepared)?; start = end; }
                Err(StoreError::ResourceExhausted(_)) if batch > block => batch = (batch / 2).div_ceil(block) * block,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn prepare_range(&self, min_t: i64, max_t: i64, matchers: &[LabelMatcher], index: &crate::cache::CacheRef<TsmIndex>, memory: &QueryMemory, ordinals: std::ops::Range<usize>) -> Result<Prepared, StoreError> {
        let _matching = memory.reserve(ordinals.len().saturating_mul(32).saturating_add(index.reader_memory())).map_err(corrupt)?;
        let mut rd = index.reader();
        let ords = rd.matching_series_batch(min_t, max_t, matchers, memory, ordinals).map_err(corrupt)?;
        let _entries = memory.reserve(ords.len().saturating_mul(128)).map_err(corrupt)?;
        rd.prefetch_entries(&ords).map_err(corrupt)?;
        let matched = ords.into_iter().map(|ord| rd.entry(ord).map(|entry| (ord, entry)).map_err(corrupt)).collect::<Result<Vec<_>, _>>()?;
        self.prepare_matched(index, rd, matched, memory)
    }

    fn latest_plan(&self, object: &ObjMeta, matchers: &[LabelMatcher]) -> Result<crate::cache::CacheRef<Vec<LatestEntry>>, StoreError> {
        let key = format!("metrics-latest:{}:{}:{}:{matchers:?}", object.key, object.size, object.idx_len);
        let mut failure = None;
        let loaded = self.cache.load_typed_accounted(&key, 0, |charge| {
            let index = self.load_index(object).map_err(|error| { let message = error.to_string(); failure = Some(error); message })?;
            let memory = self.query_memory();
            let _matching = memory.reserve(index.series_len().saturating_mul(32).saturating_add(index.reader_memory()))?;
            let mut rd = index.reader();
            // Time bounds remain in the plan: an immutable object can serve every query time.
            let ords = rd.matching_series_accounted(i64::MIN, i64::MAX, matchers, &memory)?;
            rd.prefetch_entries(&ords)?;
            let wants = rd.label_wants(&ords)?;
            rd.fetch(&wants)?;
            self.cache.reserve_construction(charge, ords.len() * std::mem::size_of::<LatestEntry>() + std::mem::size_of::<Vec<LatestEntry>>())?;
            let mut entries = Vec::with_capacity(ords.len());
            for ordinal in ords {
                let key = rd.reserved_series_key(ordinal, &mut |bytes| self.cache.reserve_construction(charge, bytes))?;
                entries.push(LatestEntry { key, ordinal, entry: rd.entry(ordinal)? });
            }
            let bytes = entries.capacity() * std::mem::size_of::<LatestEntry>() + std::mem::size_of::<Vec<LatestEntry>>()
                + entries.iter().map(|e| e.key.capacity()).sum::<usize>();
            Ok((entries, bytes))
        });
        loaded.map(|(plan, _)| plan).map_err(|message| failure.unwrap_or_else(|| corrupt(message)))
    }

    fn prepare_matched(&self, index: &crate::cache::CacheRef<TsmIndex>, rd: IndexReader<'_>, matched: Vec<(usize, TsmSeriesEntry)>, memory: &QueryMemory) -> Result<Prepared, StoreError> {
        self.prepare_matched_with_labels(index, rd, matched, memory, true)
    }

    fn prepare_matched_with_labels(&self, index: &crate::cache::CacheRef<TsmIndex>, mut rd: IndexReader<'_>, mut matched: Vec<(usize, TsmSeriesEntry)>, memory: &QueryMemory, labels: bool) -> Result<Prepared, StoreError> {
        // Ordinals, entries, chunk ranges and label wants: about 112 bytes per matched series.
        let scratch = memory.reserve(matched.len().saturating_mul(128).saturating_add(index.reader_memory())).map_err(corrupt)?;
        let (mut ranges, mut groups, mut blocks): (Vec<ChunkRange>, Vec<_>, Vec<_>) = (Vec::new(), Vec::new(), Vec::new());
        if !matched.is_empty() {
            let range_key = |(_, e): &(usize, TsmSeriesEntry)| (e.off, e.len);
            if !matched.windows(2).all(|w| range_key(&w[0]) <= range_key(&w[1])) {
                matched.sort_by_key(range_key);
            }
            // Keep group membership as slices into the ordinal list, without a vector per chunk.
            for (position, (_, entry)) in matched.iter().enumerate() {
                match ranges.last_mut() {
                    Some(last) if (last.0, last.1) == (entry.off, entry.len) => last.3 = position + 1,
                    _ => ranges.push((entry.off, entry.len, position, position + 1)),
                }
            }
            // Every selected chunk range and the symbol blocks their labels need go out in one
            // concurrent round, where chunks closer together than a round trip is worth share a
            // request. Each chunk is asked for and kept by its own range, so a later selection
            // that shares it finds it, whatever its neighbours were then.
            groups = ranges.iter().enumerate().map(|(i, r)| (r.0, r.1, i..i + 1)).collect();
            let mut wants: Vec<index::Want> = groups.iter().map(|&(off, len, _)| index::Want::Range(off, len)).collect();
            if labels {
                let ords: Vec<usize> = matched.iter().map(|(ord, _)| *ord).collect();
                wants.extend(rd.label_wants(&ords).map_err(corrupt)?);
            }
            blocks = rd.fetch(&wants).map_err(io)?;
        }
        let index_blocks = rd.into_blocks();
        Ok(Prepared { ords: matched.iter().map(|(ord, _)| *ord).collect(), matched, ranges, groups, blocks, index: index.clone(), index_blocks, _scratch: scratch })
    }

    /// Decodes a prepared object's chunks into per-series fragments, in series order.
    fn decode_prepared(&self, p: &Prepared, min_t: i64, max_t: i64, memory: &QueryMemory) -> Result<Vec<(SeriesData, bool)>, StoreError> {
        self.decode_prepared_with(p, min_t, max_t, false, 2, memory, |rd, ord, samples, ordered| {
            Ok((SeriesData { labels: rd.labels(ord).map_err(corrupt)?, samples }, ordered))
        })
    }

    /// `label_copies` is how many owned copies of each series' labels the caller retains:
    /// full labels plus a merge key, or a projection plus an identity key.
    fn decode_prepared_with<T>(&self, p: &Prepared, min_t: i64, max_t: i64, latest: bool, label_copies: usize, memory: &QueryMemory,
        mut build: impl FnMut(&mut index::IndexReader<'_>, usize, Vec<Sample>, bool) -> Result<T, StoreError>) -> Result<Vec<T>, StoreError> {
        let mut rd = p.index.reader_with(&p.index_blocks);
        let mut selected = Vec::new();
        p.chunks(|chunk, start, stop| {
            let descriptor = rd.chunk(p.matched[start].1.chunk_ordinal).map_err(corrupt)?;
            // Generic chunks count every member's samples; indexed ones repeat one count per member.
            let samples = encoder::decoded_sample_count(chunk, &descriptor).map_err(corrupt)?
                .saturating_mul(if descriptor.kind != 0 { stop - start } else { 1 });
            // Decoder columns live for this chunk; sample vectors (with merge growth) and labels stay.
            let _decoding = memory.reserve(samples.saturating_mul(64)).map_err(corrupt)?;
            memory.charge(samples.saturating_mul(32)).map_err(corrupt)?;
            for &ord in &p.ords[start..stop] {
                let labels = rd.label_memory(ord).map_err(corrupt)?;
                memory.charge(256usize.saturating_add(labels.saturating_mul(label_copies))).map_err(corrupt)?;
            }
            let indexed = descriptor.kind != 0;
            let last = p.matched[start].1.max_t;
            let lo = if latest && indexed && last <= max_t { min_t.max(last) } else { min_t };
            for (ord, mut samples) in decode_object_chunk_many(chunk, &p.ords[start..stop], &mut rd, (lo, max_t)).map_err(corrupt)? {
                // Indexed grids and shared clocks were windowed against validated descriptors.
                // Generic chunks still require value-side bounds/order checks.
                if !indexed { samples.retain(|s| s.t >= min_t && s.t <= max_t); }
                if !samples.is_empty() {
                    if latest {
                        let sample = *samples.iter().max_by_key(|s| s.t).unwrap();
                        samples = vec![sample];
                    }
                    let ordered = indexed || samples.windows(2).all(|w| w[0].t < w[1].t);
                    selected.push((ord, build(&mut rd, ord, samples, ordered)?));
                }
            }
            Ok(())
        })?;
        selected.sort_by_key(|(ord, _)| *ord);
        Ok(selected.into_iter().map(|(_, series)| series).collect())
    }

    #[cfg(feature = "sql-datafusion")]
    pub(crate) fn sql_label_names(&self, tenant: &str, catalog: &crate::cache::ObjectCache) -> Result<std::collections::BTreeSet<String>, String> {
        let mut names = std::collections::BTreeSet::new();
        for om in self.engine.list_objects(tenant).map_err(|e| e.to_string())? {
            let key = format!("sql-metric-labels:{}:{}", om.key, om.size);
            let (object_names, _) = catalog.load_typed(&key, || {
                let idx = self.load_index(&om).map_err(|e| e.to_string())?;
                let mut rd = idx.reader();
                let mut ordinals = std::collections::BTreeSet::new();
                for ord in 0..idx.series_len() { ordinals.extend(rd.label_ords(ord)?.into_iter().map(|(n, _)| n)); }
                let names: std::collections::BTreeSet<_> = ordinals.into_iter().map(|ord| rd.symbol(ord)).collect::<Result<_, _>>()?;
                let bytes = names.iter().map(|s: &String| s.len() + 80).sum();
                Ok((names, bytes))
            })?;
            names.extend(object_names.iter().cloned());
        }
        let head = self.head.lock().unwrap();
        if let Some(head) = head.get(tenant) {
            for series in &head.series { names.extend(unpack_labels(&series.key).map(|(k, _)| label_text(k).to_owned())); }
        }
        let pending = self.pending.lock().unwrap();
        if let Some(pending) = pending.get(tenant) {
            for batch in pending { for series in batch.iter() { names.extend(series.labels.iter().map(|(k, _)| k.clone())); } }
        }
        Ok(names)
    }

    /// Label sets of series matching `matchers` with data overlapping `[min_t, max_t]`, sorted
    /// and deduplicated. Reads object indexes only (per-series bounds, no chunk reads) plus the head.
    pub fn series_labels(
        &self,
        tenant: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
    ) -> Result<Vec<Labels>, StoreError> {
        let memory = self.query_memory();
        let head_snapshot = self.snapshot_head(tenant, min_t, max_t, matchers, &memory)?;
        let eq_pairs: Vec<(&str, &str)> = matchers
            .iter()
            .filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str()))
            .collect();
        let mut out: BTreeMap<String, Labels> = BTreeMap::new();
        let planned = self.engine.plan_read_objects(tenant, min_t, max_t, &eq_pairs)?;
        let found = self.engine.config().fetch().each(&planned, |om| {
            let idx = self.load_index(om)?;
            let _matching = memory.reserve(idx.series_len().saturating_mul(32).saturating_add(idx.reader_memory())).map_err(corrupt)?;
            let mut rd = idx.reader();
            let ords = rd.matching_series_accounted(min_t, max_t, matchers, &memory).map_err(corrupt)?;
            let wants = rd.label_wants(&ords).map_err(corrupt)?;
            rd.fetch(&wants).map_err(io)?;
            ords.into_iter().map(|ord| {
                let bytes = rd.label_memory(ord).map_err(corrupt)?;
                memory.charge(bytes.saturating_mul(4).saturating_add(512)).map_err(corrupt)?;
                rd.labels(ord).map_err(corrupt)
            }).collect::<Result<Vec<_>, _>>()
        })?;
        for l in found.into_iter().flatten() { out.entry(labels_key(&l)).or_insert(l); }
        for sd in head_snapshot { out.entry(labels_key(&sd.labels)).or_insert(sd.labels); }
        Ok(out.into_values().collect())
    }

    /// Selects and deduplicates time series matching `matchers` in `[min_t, max_t]`
    /// across both tiered `TSM2` objects (with Bloom pruning + selective chunk reads) and the head buffer.
    pub fn select(
        &self,
        tenant: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
    ) -> Result<Vec<SeriesData>, StoreError> {
        self.select_accounted(tenant, min_t, max_t, matchers, &self.query_memory())
    }

    pub(crate) fn select_accounted(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: &QueryMemory)
        -> Result<Vec<SeriesData>, StoreError> {
        let head_snapshot = self.snapshot_head(tenant, min_t, max_t, matchers, memory)?;
        let eq_pairs: Vec<(&str, &str)> = matchers
            .iter()
            .filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str()))
            .collect();

        let planned = self.engine.plan_read_objects(tenant, min_t, max_t, &eq_pairs)?;
        // Preserve parallel reads when they fit, but stop pinning all indexes/chunks
        // together when a long window exceeds the live cache budget.
        let whole_limit = index::DIRECTORY_PROBE.min((self.cache.stats().max_bytes / 4) as u64);
        let single_object = planned.len() == 1;
        let mut by_series: BTreeMap<String, SeriesData> = BTreeMap::new();
        let mut needs_sort = HashSet::new();
        let (mut offset, mut window) = (0, planned.len());
        while offset < planned.len() {
            let end = (offset + window).min(planned.len());
            let prepared = match self.engine.config().fetch().each(&planned[offset..end], |om| {
                let whole = matchers.is_empty() && min_t <= om.min_t && max_t >= om.max_t && om.size <= whole_limit;
                let idx = self.codec.open_index_for_scan(self.engine.bucket(), &self.cache, om, whole)?;
                self.prepare_object(min_t, max_t, matchers, idx, memory)
            }) {
                Ok(prepared) => prepared,
                Err(StoreError::ResourceExhausted(_)) if window > 1 => {
                    // Failed preparation drops every pin before retrying a smaller window.
                    window = (window / 2).max(1);
                    continue;
                }
                Err(StoreError::ResourceExhausted(_)) => {
                    // One object alone exceeds the live budget: stream it in ordinal batches.
                    let idx = self.codec.open_index_for_scan(self.engine.bucket(), &self.cache, &planned[offset], false)?;
                    let mut selected = Vec::new();
                    self.each_prepared(min_t, max_t, matchers, &idx, memory, idx.series_len().div_ceil(2),
                        |p| Ok(selected.extend(self.decode_prepared(&p, min_t, max_t, memory)?)))?;
                    if single_object && head_snapshot.is_empty() { return Ok(single_object_series(selected)); }
                    for (sd, ordered) in selected {
                        merge_series_fragment(&mut by_series, &mut needs_sort, labels_key(&sd.labels), sd, ordered, 0);
                    }
                    offset = end;
                    continue;
                }
                Err(error) => return Err(error),
            };
            for p in prepared {
                let selected = self.decode_prepared(&p, min_t, max_t, memory)?;
                // An uncached index can be much larger than its selected samples. Release it
                // before constructing the result map instead of pinning both allocations.
                drop(p);
                if single_object && head_snapshot.is_empty() {
                    return Ok(single_object_series(selected));
                }
                for (sd, ordered) in selected {
                    let k = labels_key(&sd.labels);
                    merge_series_fragment(&mut by_series, &mut needs_sort, k, sd, ordered, 0);
                }
            }
            offset = end;
        }

        for sd in head_snapshot {
            let ordered = sd.samples.windows(2).all(|w| w[0].t < w[1].t);
            merge_series_fragment(&mut by_series, &mut needs_sort, labels_key(&sd.labels), sd, ordered, 0);
        }

        Ok(by_series.into_iter().map(|(key, series)| finish_samples(series, !needs_sort.contains(&key))).collect())
    }

    /// Newest point per series in the closed window, including stale markers. Visit sources
    /// in reverse merge precedence so equal timestamps keep the same winner as `select`.
    #[cfg(test)]
    pub(crate) fn select_latest(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher]) -> Result<Vec<SeriesData>, StoreError> {
        self.select_latest_accounted(tenant, min_t, max_t, matchers, &self.query_memory())
    }

    pub(crate) fn select_latest_accounted(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: &QueryMemory) -> Result<Vec<SeriesData>, StoreError> {
        self.select_latest_projected_accounted(tenant, min_t, max_t, matchers, &|_| true, memory)
    }

    pub(crate) fn select_latest_projected_accounted(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], keep: &(dyn Fn(&str) -> bool + Sync), memory: &QueryMemory) -> Result<Vec<SeriesData>, StoreError> {
        let head = self.snapshot_head_packed(tenant, min_t, max_t, matchers, true, memory)?;
        let eq_pairs: Vec<_> = matchers.iter().filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str())).collect();
        let planned = self.engine.plan_read_objects(tenant, min_t, max_t, &eq_pairs)?;
        let lone = head.is_empty() && planned.len() == 1;
        let mut latest = HashMap::<String, SeriesData>::with_capacity(head.len());
        let merge = |latest: &mut HashMap<String, SeriesData>, key: String, row: SeriesData| {
            if latest.get(&key).is_none_or(|old| row.samples[0].t > old.samples[0].t) { latest.insert(key, row); }
        };
        for (packed, samples) in head.into_iter().rev() {
            let bytes = unpack_labels(&packed).filter(|(name, _)| keep(label_text(name)))
                .fold(0usize, |n, (k, v)| n.saturating_add(k.len()).saturating_add(v.len()).saturating_add(48));
            memory.charge(bytes.saturating_mul(4)).map_err(corrupt)?;
            let mut key = String::with_capacity(packed.len());
            let mut labels = Vec::new();
            for (name, value) in unpack_labels(&packed) {
                let (name, value) = (label_text(name), label_text(value));
                key.push_str(name); key.push('='); key.push_str(value); key.push('\0');
                if keep(name) { labels.push((name.to_owned(), value.to_owned())); }
            }
            merge(&mut latest, key, SeriesData { labels, samples: samples.into_vec() });
        }
        let objects: Vec<_> = planned.iter().rev().collect();
        let (mut offset, mut window) = (0, self.engine.config().fetch().parallelism.max(1));
        while offset < objects.len() {
            let end = (offset + window).min(objects.len());
            let plans = match self.engine.config().fetch().each(&objects[offset..end], |object| self.latest_plan(object, matchers)) {
                Ok(plans) => plans.into_iter().map(Some).collect(),
                Err(StoreError::ResourceExhausted(_)) if window > 1 => { window = (window / 2).max(1); continue; }
                // The extra identity cache is optional; a narrow read may still fit.
                Err(StoreError::ResourceExhausted(_)) => vec![None],
                Err(error) => return Err(error),
            };
            for (object, plan) in objects[offset..end].iter().zip(plans) {
                let decode = |prepared: &Prepared, memory: &QueryMemory| {
                    let mut scratch = String::new();
                    self.decode_prepared_with(prepared, min_t, max_t, true, 1, memory, |rd, ord, samples, _| {
                        scratch.clear();
                        let labels = rd.projected_labels(ord, keep, &mut scratch).map_err(corrupt)?;
                        Ok((scratch.clone(), SeriesData { labels, samples }))
                    })
                };
                let consume = |latest: &mut HashMap<String, SeriesData>, prepared: Prepared| {
                    for (key, row) in decode(&prepared, memory)?.into_iter().rev() { merge(latest, key, row); }
                    Ok(())
                };
                if let Some(plan) = plan {
                    let _entries = memory.reserve(plan.len().saturating_mul(128)).map_err(corrupt)?;
                    let matched = plan.iter().filter(|p| p.entry.min_t <= max_t && p.entry.max_t >= min_t
                        && latest.get(&p.key).is_none_or(|s| s.samples[0].t < p.entry.max_t))
                        .map(|p| (p.ordinal, p.entry.clone())).collect::<Vec<_>>();
                    drop(plan);
                    if matched.is_empty() { continue; }
                    let index = self.load_index(object)?;
                    // Workers take contiguous ordinal runs, so the joined rows stay in ordinal order.
                    let charges = memory.slabbed();
                    let parts = crate::query_parallel::map_chunks(&matched, 1024, memory, |part| Ok(self
                        .prepare_matched(&index, index.reader(), part.to_vec(), &charges)
                        .and_then(|prepared| decode(&prepared, &charges)))).map_err(corrupt)?;
                    let mut rows = Vec::with_capacity(matched.len());
                    for part in parts { rows.extend(part?); }
                    // Records in strict key order are distinct and sorted: no identity map needed.
                    if lone && rows.windows(2).all(|pair| pair[0].0 < pair[1].0) {
                        return Ok(rows.into_iter().map(|(_, row)| row).collect());
                    }
                    for (key, row) in rows.into_iter().rev() { merge(&mut latest, key, row); }
                } else {
                    let index = self.load_index(object)?;
                    self.each_prepared(min_t, max_t, matchers, &index, memory, index.series_len(), |p| consume(&mut latest, p))?;
                }
            }
            offset = end;
        }
        let mut latest: Vec<_> = latest.into_iter().collect();
        latest.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        Ok(latest.into_iter().map(|(_, row)| row).collect())
    }

    /// Projection preserves original series order and identity; equal projected label sets
    /// remain separate members. None leaves multi-object/head merges on the existing path.
    pub(crate) fn try_select_projected(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher],
        keep: &dyn Fn(&str) -> bool) -> Result<Option<Vec<SeriesData>>, StoreError> {
        self.try_select_projected_accounted(tenant, min_t, max_t, matchers, keep, &self.query_memory())
    }

    pub(crate) fn try_select_projected_accounted(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher],
        keep: &dyn Fn(&str) -> bool, memory: &QueryMemory) -> Result<Option<Vec<SeriesData>>, StoreError> {
        if self.has_head(tenant) { return Ok(None); }
        let eq_pairs: Vec<_> = matchers.iter().filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str())).collect();
        let planned = self.engine.plan_read_objects(tenant, min_t, max_t, &eq_pairs)?;
        if planned.len() != 1 { return Ok(None); }
        let om = &planned[0];
        let whole_limit = index::DIRECTORY_PROBE.min((self.cache.stats().max_bytes / 4) as u64);
        let whole = matchers.is_empty() && min_t <= om.min_t && max_t >= om.max_t && om.size <= whole_limit;
        let idx = self.codec.open_index_for_scan(self.engine.bucket(), &self.cache, om, whole)?;
        let (mut keys, mut selected) = (String::new(), Vec::new());
        self.each_prepared(min_t, max_t, matchers, &idx, memory, idx.series_len(), |prepared| {
            selected.extend(self.decode_prepared_with(&prepared, min_t, max_t, false, 1, memory, |rd, ord, samples, ordered| {
                let start = keys.len();
                let labels = rd.projected_labels(ord, keep, &mut keys).map_err(corrupt)?;
                Ok((start..keys.len(), SeriesData { labels, samples }, ordered))
            })?);
            Ok(())
        })?;
        if self.has_head(tenant) { return Ok(None); }
        Ok(Some(finish_keyed_series(&keys, selected)))
    }

    /// Reduces bounded batches of series before releasing their decoded samples. Fragments
    /// from every object and the head merge in `select`'s precedence; results are in key order.
    pub(crate) fn map_projected_accounted<T: Send>(&self, tenant: &str, min_t: i64, max_t: i64,
        matchers: &[LabelMatcher], keep: &(dyn Fn(&str) -> bool + Sync), memory: &QueryMemory,
        map: impl Fn(SeriesData) -> Result<T, StoreError> + Sync) -> Result<Vec<T>, StoreError> {
        let planning = memory.scoped();
        let head = self.snapshot_head(tenant, min_t, max_t, matchers, &planning)?;
        let eq_pairs: Vec<_> = matchers.iter().filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str())).collect();
        let planned = self.engine.plan_read_objects(tenant, min_t, max_t, &eq_pairs)?;
        let prefetch_cap = (self.cache.stats().max_bytes / 2).max(crate::storage::FETCH_MAX_BYTES as usize) as u64;
        if head.is_empty() && planned.len() == 1 {
            let index = self.codec.open_index_for_scan(self.engine.bucket(), &self.cache, &planned[0], false)?;
            let _matching = planning.reserve(index.series_len().saturating_mul(64)
                .saturating_add(index.reader_memory())).map_err(corrupt)?;
            let mut rd = index.reader();
            let ords = rd.matching_series_accounted(min_t, max_t, matchers, &planning).map_err(corrupt)?;
            if ords.is_empty() { return Ok(Vec::new()); }
            rd.prefetch_entries(&ords).map_err(corrupt)?;
            let mut wants = rd.label_wants(&ords).map_err(corrupt)?;
            let entries = ords.iter().map(|&ord| rd.entry(ord).map(|e| (ord, e)))
                .collect::<Result<Vec<_>, _>>().map_err(corrupt)?;
            let mut chunks: Vec<(u64, u64)> = entries.iter().map(|(_, e)| (e.off, e.len)).collect();
            chunks.sort_unstable();
            chunks.dedup();
            if chunks.iter().map(|c| c.1).sum::<u64>() <= prefetch_cap {
                wants.extend(chunks.into_iter().map(|(off, len)| index::Want::Range(off, len)));
            }
            rd.fetch(&wants).map_err(io)?;
            drop(rd);
            // Split at physical chunk boundaries so multi-series histogram groups decode once.
            let mut parts: Vec<&[(usize, TsmSeriesEntry)]> = Vec::new();
            let mut pos = 0;
            while pos < entries.len() {
                let mut end = (pos + 256).min(entries.len());
                while end < entries.len() && entries[end].1.chunk_ordinal == entries[end - 1].1.chunk_ordinal {
                    end += 1;
                }
                parts.push(&entries[pos..end]);
                pos = end;
            }
            let part_results = crate::query_parallel::map_chunks(&parts, 1, memory, |slice| {
                let mut keys = String::new();
                let cap: usize = slice.iter().map(|items| items.len()).sum();
                let mut out: Vec<(std::ops::Range<usize>, T)> = Vec::with_capacity(cap);
                for &items in slice {
                    let (mut offset, mut batch_size) = (0, items.len().max(1));
                    while offset < items.len() {
                        let mut stop = (offset + batch_size).min(items.len());
                        while stop < items.len() && items[stop].1.chunk_ordinal == items[stop - 1].1.chunk_ordinal {
                            stop += 1;
                        }
                        let batch = &items[offset..stop];
                        let scratch = memory.batched();
                        let base_keys_len = keys.len();
                        let decoded = (|| -> Result<Vec<(std::ops::Range<usize>, SeriesData, bool)>, StoreError> {
                            let rd = index.reader();
                            let prepared = self.prepare_matched(&index, rd, batch.to_vec(), &scratch)?;
                            self.decode_prepared_with(&prepared, min_t, max_t, false, 1, &scratch, |rd, ord, samples, ordered| {
                                let start = keys.len();
                                let labels = rd.projected_labels(ord, keep, &mut keys).map_err(corrupt)?;
                                Ok((start..keys.len(), SeriesData { labels, samples }, ordered))
                            })
                        })();
                        let rows = match decoded {
                            Ok(rows) => rows,
                            Err(StoreError::ResourceExhausted(_)) if batch_size > 8 => {
                                keys.truncate(base_keys_len);
                                batch_size = (batch_size / 2).max(8);
                                continue;
                            }
                            Err(error) => return Err(error.to_string()),
                        };
                        for (kr, series, ordered) in rows {
                            out.push((kr, map(finish_samples(series, ordered)).map_err(|e| e.to_string())?));
                        }
                        offset = stop;
                    }
                }
                Ok((keys, out))
            }).map_err(corrupt)?;
            drop(_matching);
            let total: usize = part_results.iter().map(|(_, items)| items.len()).sum();
            let key_of = |p: usize, r: &std::ops::Range<usize>| &part_results[p].0[r.clone()];
            let mut ordered_refs: Vec<(usize, usize)> = Vec::with_capacity(total);
            let mut strict = true;
            for (p, (_, items)) in part_results.iter().enumerate() {
                for i in 0..items.len() {
                    if let Some(&(lp, li)) = ordered_refs.last() {
                        if key_of(lp, &part_results[lp].1[li].0) >= key_of(p, &items[i].0) {
                            strict = false;
                        }
                    }
                    ordered_refs.push((p, i));
                }
            }
            if strict {
                let mut flat = Vec::with_capacity(total);
                for (_, items) in part_results {
                    flat.extend(items.into_iter().map(|(_, v)| v));
                }
                return Ok(flat);
            }
            ordered_refs.sort_by(|&(ap, ai), &(bp, bi)| {
                key_of(ap, &part_results[ap].1[ai].0).cmp(key_of(bp, &part_results[bp].1[bi].0))
            });
            let dup = ordered_refs.windows(2).any(|w| {
                let ((ap, ai), (bp, bi)) = (w[0], w[1]);
                key_of(ap, &part_results[ap].1[ai].0) == key_of(bp, &part_results[bp].1[bi].0)
            });
            if !dup {
                let mut slots: Vec<Vec<Option<T>>> = part_results.into_iter()
                    .map(|(_, items)| items.into_iter().map(|(_, v)| Some(v)).collect()).collect();
                return Ok(ordered_refs.into_iter().map(|(p, i)| slots[p][i].take().unwrap()).collect());
            }
        }
        let objects = self.engine.config().fetch().each(&planned, |om| {
            let index = self.codec.open_index_for_scan(self.engine.bucket(), &self.cache, om, false)?;
            let _matching = planning.reserve(index.series_len().saturating_mul(64)
                .saturating_add(index.reader_memory())).map_err(corrupt)?;
            let mut rd = index.reader();
            let ords = rd.matching_series_accounted(min_t, max_t, matchers, &planning).map_err(corrupt)?;
            rd.prefetch_entries(&ords).map_err(corrupt)?;
            let mut wants = rd.label_wants(&ords).map_err(corrupt)?;
            // The chunks the batches will decode share the labels' round rather than taking
            // one per batch, unless they are too many bytes to ask for at once.
            let mut chunks = ords.iter().map(|&ord| rd.entry(ord).map(|e| (e.off, e.len)))
                .collect::<Result<Vec<_>, _>>().map_err(corrupt)?;
            chunks.sort_unstable();
            chunks.dedup();
            if chunks.iter().map(|c| c.1).sum::<u64>() <= prefetch_cap {
                wants.extend(chunks.into_iter().map(|(off, len)| index::Want::Range(off, len)));
            }
            rd.fetch(&wants).map_err(io)?;
            let keys = ords.into_iter().map(|ord| {
                planning.charge(rd.label_memory(ord).map_err(corrupt)?.saturating_mul(2)
                    .saturating_add(128)).map_err(corrupt)?;
                let mut key = String::new();
                rd.projected_labels(ord, &|_| false, &mut key).map_err(corrupt)?;
                Ok((key, ord))
            }).collect::<Result<Vec<_>, StoreError>>()?;
            drop(rd);
            Ok::<_, StoreError>((index, keys))
        })?;
        // (series key, source, ordinal). Sources are the planned objects, then the head, so
        // sorting puts each series' fragments together in merge order.
        let (mut members, mut indexes) = (Vec::new(), Vec::with_capacity(objects.len()));
        for (source, (index, keys)) in objects.into_iter().enumerate() {
            members.extend(keys.into_iter().map(|(key, ord)| (key, source, ord)));
            indexes.push(index);
        }
        for (position, row) in head.iter().enumerate() {
            planning.charge(labels_memory(&row.labels).saturating_add(128)).map_err(corrupt)?;
            members.push((labels_key(&row.labels), indexes.len(), position));
        }
        members.sort_unstable();
        let groups: Vec<_> = members.chunk_by(|a, b| a.0 == b.0).collect();
        let results = crate::query_parallel::map_chunks(&groups, 256, memory, |items| {
            let mut out = Vec::with_capacity(items.len());
            let (mut offset, mut batch_size) = (0, 256);
            while offset < items.len() {
                let batch = &items[offset..(offset + batch_size).min(items.len())];
                let scratch = memory.batched();
                let decode = || -> Result<Vec<Option<(SeriesData, bool)>>, StoreError> {
                    let mut merged: Vec<Option<(SeriesData, bool)>> = batch.iter().map(|_| None).collect();
                    let mut merge = |group: usize, mut row: SeriesData, ordered: bool| match &mut merged[group] {
                        Some((series, all)) => {
                            *all &= ordered && series.samples.last().unwrap().t < row.samples[0].t;
                            series.samples.append(&mut row.samples);
                        }
                        slot => *slot = Some((row, ordered)),
                    };
                    for (source, index) in indexes.iter().enumerate() {
                        let mut wanted: Vec<_> = batch.iter().enumerate().flat_map(|(group, members)|
                            members.iter().filter(move |m| m.1 == source).map(move |m| (m.2, group))).collect();
                        if wanted.is_empty() { continue; }
                        wanted.sort_unstable();
                        let mut rd = index.reader();
                        let ords: Vec<_> = wanted.iter().map(|(ord, _)| *ord).collect();
                        rd.prefetch_entries(&ords).map_err(corrupt)?;
                        let matched = ords.into_iter().map(|ord| rd.entry(ord).map(|entry| (ord, entry))
                            .map_err(corrupt)).collect::<Result<Vec<_>, _>>()?;
                        let prepared = self.prepare_matched(index, rd, matched, &scratch)?;
                        let mut key = String::new();
                        for (ord, row, ordered) in self.decode_prepared_with(&prepared, min_t, max_t, false, 1, &scratch,
                            |rd, ord, samples, ordered| {
                                key.clear();
                                let labels = rd.projected_labels(ord, keep, &mut key).map_err(corrupt)?;
                                Ok((ord, SeriesData { labels, samples }, ordered))
                            })? {
                            merge(wanted[wanted.partition_point(|(o, _)| *o < ord)].1, row, ordered);
                        }
                    }
                    for (group, members) in batch.iter().enumerate() {
                        for row in members.iter().filter(|m| m.1 == indexes.len()).map(|m| &head[m.2]) {
                            if row.samples.is_empty() { continue; }
                            scratch.charge(row.samples.len().saturating_mul(32)
                                .saturating_add(labels_memory(&row.labels))).map_err(corrupt)?;
                            let labels = row.labels.iter().filter(|(name, _)| keep(name)).cloned().collect();
                            let ordered = row.samples.windows(2).all(|w| w[0].t < w[1].t);
                            merge(group, SeriesData { labels, samples: row.samples.clone() }, ordered);
                        }
                    }
                    Ok(merged)
                };
                let merged = match decode() {
                    Ok(merged) => merged,
                    Err(StoreError::ResourceExhausted(_)) if batch_size > 1 => { batch_size /= 2; continue; }
                    Err(error) => return Err(error.to_string()),
                };
                for (series, ordered) in merged.into_iter().flatten() {
                    out.push(map(finish_samples(series, ordered)).map_err(|e| e.to_string())?);
                }
                offset += batch.len();
            }
            Ok(out)
        }).map_err(corrupt)?;
        Ok(results.into_iter().flatten().collect())
    }

    /// Evaluates a grouped PromQL-style aggregation (`Sum`, `Avg`, `Min`, `Max`, `Count`, `Rate`)
    /// over `[min_t, max_t]` at `agg.step_ms` resolution.
    pub fn query_agg(
        &self,
        tenant: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
        agg: &QueryAgg,
    ) -> Result<Vec<SeriesData>, StoreError> {
        let lookback = agg.range_ms.max(agg.step_ms).max(1);
        let lo = min_t.saturating_sub(lookback);
        let raw_series = match self.try_select_projected(tenant, lo, max_t, matchers,
            &|name| agg.by.iter().any(|by| by == name))? {
            Some(rows) => rows,
            None => self.select(tenant, lo, max_t, matchers)?,
        };

        Ok(aggregate::evaluate(&raw_series, min_t, max_t, agg))
    }

    fn count_batch_size(&self) -> usize {
        // One index record block amortizes scan planning without retaining a large result.
        // Keep metadata below a quarter of small budgets; every allocation still needs admission.
        (self.memory.limit() / 4096).clamp(1, index::RECORDS_PER_BLOCK as u64) as usize
    }

    /// Additive count reduction over disjoint objects. No per-series result survives a batch.
    /// Overlapping sources and duplicate records require the normal identity/timestamp merge.
    pub(crate) fn try_count_samples(&self, tenant: &str, min_t: i64, max_t: i64, matchers: &[LabelMatcher], memory: &QueryMemory)
        -> Result<Option<u64>, StoreError> {
        // Observe the head before planning, as select does. A concurrent later append is
        // outside this snapshot; a head already awaiting publication must use the merge path.
        if self.has_head(tenant) { return Ok(None); }
        let eq_pairs: Vec<_> = matchers.iter().filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str())).collect();
        let mut planned = self.engine.plan_read_objects(tenant, min_t, max_t, &eq_pairs)?;
        planned.sort_by_key(|o| o.min_t);
        if planned.windows(2).any(|w| w[0].max_t >= w[1].min_t) { return Ok(None); }
        let mut total = 0u64;
        let batch = self.count_batch_size();
        for object in planned {
            let index = self.load_index(&object)?;
            let _matching = memory.reserve(index.reader_memory().saturating_add(batch * 160)).map_err(corrupt)?;
            let mut previous = None;
            for start in (0..index.series_len()).step_by(batch) {
                // A new reader releases pinned index blocks between batches, including
                // symbols loaded by regex matchers. Cache eviction can then reclaim them.
                let mut rd = index.reader();
                let ords = rd.matching_series_batch(min_t, max_t, matchers, memory, start..start.saturating_add(batch)).map_err(corrupt)?;
                let mut matched = Vec::with_capacity(ords.len());
                for ord in ords {
                    // Normal objects have one record per series in key order. Standalone
                    // encoders can emit repeated keys; never count those twice.
                    if let Some(prev) = previous {
                        if rd.same_labels(prev, ord).map_err(corrupt)? { return Ok(None); }
                    }
                    previous = Some(ord);
                    matched.push((ord, rd.entry(ord).map_err(corrupt)?));
                }
                if matched.is_empty() { continue; }
                // Counting needs record identities and samples, not owned label strings.
                let prepared = self.prepare_matched_with_labels(&index, rd, matched, memory, false)?;
                let mut rd = index.reader_with(&prepared.index_blocks);
                prepared.chunks(|chunk, start, stop| {
                    let descriptor = rd.chunk(prepared.matched[start].1.chunk_ordinal).map_err(corrupt)?;
                    let count = encoder::decoded_sample_count(chunk, &descriptor).map_err(corrupt)?;
                    let _decoded = memory.reserve(count.saturating_mul(128).saturating_add(512)
                        .saturating_mul(stop - start)).map_err(corrupt)?;
                    for (_, mut samples) in decode_object_chunk_many(chunk, &prepared.ords[start..stop], &mut rd, (min_t, max_t)).map_err(corrupt)? {
                        samples.retain(|s| min_t <= s.t && s.t <= max_t);
                        let ordered = samples.windows(2).all(|w| w[0].t < w[1].t);
                        let series = finish_samples(SeriesData { labels: Vec::new(), samples }, ordered);
                        let count = series.samples.iter().filter(|s| s.v.to_bits() != STALE_NAN_BITS).count() as u64;
                        total = total.checked_add(count).ok_or_else(|| corrupt("sample count overflow".into()))?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(Some(total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemBucket;

    #[test]
    fn detached_metrics_stay_visible_until_publication() {
        let store = MetricsStore::new(Arc::new(MemBucket::default()), EngineConfig::default(), 1 << 20);
        let labels = vec![("__name__".into(), "up".into())];
        store.append("t", &[SeriesData { labels: labels.clone(), samples: vec![Sample { t: 1, v: 1.0 }] }]);
        let detached = store.detach("t").unwrap();
        assert_eq!(store.select("t", 0, 10, &[]).unwrap()[0].samples, vec![Sample { t: 1, v: 1.0 }]);
        assert_eq!(store.series_labels("t", 0, 10, &[]).unwrap(), vec![labels.clone()]);
        assert!(store.try_select_projected("t", 0, 10, &[], &|_| true).unwrap().is_none());
        store.append("t", &[SeriesData { labels, samples: vec![Sample { t: 1, v: 2.0 }, Sample { t: 2, v: 3.0 }] }]);
        let expected = vec![Sample { t: 1, v: 2.0 }, Sample { t: 2, v: 3.0 }];
        assert_eq!(store.select("t", 0, 10, &[]).unwrap()[0].samples, expected);
        store.persist("t", detached).unwrap();
        assert_eq!(store.select("t", 0, 10, &[]).unwrap()[0].samples, expected);
        assert!(store.pending.lock().unwrap().is_empty());
    }

    #[test]
    fn hashed_head_merges_batches_and_flushes_in_key_order() {
        let bucket = Arc::new(MemBucket::default());
        let store = MetricsStore::new(bucket.clone(), EngineConfig::default(), 1 << 20);
        let batch = |t: i64| -> Vec<SeriesData> { (0..40).rev().map(|i| SeriesData {
            labels: vec![("__name__".into(), format!("m{}", i % 7)), ("i".into(), i.to_string())],
            samples: vec![Sample { t, v: (i as i64 * t) as f64 }],
        }).collect() };
        store.append("t", &batch(1));
        store.append("t", &batch(2));
        {
            let head = store.head.lock().unwrap();
            let tb = &head["t"];
            assert_eq!(tb.series.len(), 40);
            assert!(tb.series.iter().all(|sd| sd.samples.iter().map(|s| s.t).eq([1, 2])));
        }
        let mut sorted: BTreeMap<String, SeriesData> = BTreeMap::new();
        for sd in batch(1) { sorted.insert(labels_key(&sd.labels), sd); }
        for sd in batch(2) { sorted.get_mut(&labels_key(&sd.labels)).unwrap().samples.extend(sd.samples); }
        let sorted: Vec<SeriesData> = sorted.into_values().collect();
        let fresh = MetricsStore::new(Arc::new(MemBucket::default()), EngineConfig::default(), 1 << 20);
        let om = store.flush("t").unwrap().unwrap();
        let raw = bucket.get(&om.key).unwrap();
        assert_eq!(raw, fresh.codec.encode("t", &sorted).unwrap());
        assert_eq!(decode_metrics(&raw).unwrap(), sorted);
    }

    #[test]
    fn append_reuses_canonical_identity_and_normalizes_other_callers() {
        let store = MetricsStore::new(Arc::new(MemBucket::default()), EngineConfig::default(), 1 << 20);
        let canonical = vec![("__name__".into(), "up".into()), ("job".into(), "node".into())];
        for (t, labels) in [(1, canonical.clone()), (2, canonical.clone()),
            (3, vec![canonical[1].clone(), canonical[0].clone(), canonical[1].clone()])] {
            store.append("t", &[SeriesData { labels, samples: vec![Sample { t, v: t as f64 }] }]);
        }
        let result = store.select("t", 0, 10, &[]).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].labels, canonical);
        assert_eq!(result[0].samples.len(), 3);
    }

    #[test]
    fn test_metrics_chunk_and_special_floats_roundtrip() {
        let samples = vec![
            Sample { t: 1000, v: 12.345 },
            Sample {
                t: 2000,
                v: f64::NAN,
            },
            Sample {
                t: 3000,
                v: f64::from_bits(STALE_NAN_BITS),
            },
            Sample {
                t: 4000,
                v: f64::INFINITY,
            },
            Sample {
                t: 5000,
                v: f64::NEG_INFINITY,
            },
            Sample {
                t: 6000,
                v: -99.875,
            },
        ];
        let mut buf = Vec::new();
        encode_chunk(&mut buf, &samples).unwrap();
        let dec = decode_chunk(&buf).unwrap();
        assert_eq!(dec.len(), samples.len());
        assert_eq!(dec[0], samples[0]);
        assert!(dec[1].v.is_nan());
        assert_eq!(dec[2].v.to_bits(), STALE_NAN_BITS);
        assert!(dec[3].v.is_infinite() && dec[3].v.is_sign_positive());
        assert!(dec[4].v.is_infinite() && dec[4].v.is_sign_negative());
        assert_eq!(dec[5], samples[5]);
    }

    #[test]
    fn object_encoding_normalizes_without_mutating_input() {
        let input = vec![
            SeriesData { labels: vec![("z".into(), "2".into()), ("a".into(), "last".into()),
                                      ("a".into(), "first".into())],
                samples: vec![Sample { t: 3, v: 1.0 }, Sample { t: 1, v: 2.0 },
                              Sample { t: 3, v: 3.0 }, Sample { t: 2, v: 4.0 }, Sample { t: 3, v: -0.0 }] },
            SeriesData { labels: vec![("ignored".into(), "empty".into())], samples: vec![] },
        ];
        let before = input.clone();
        let expected = vec![SeriesData { labels: vec![("a".into(), "first".into()), ("z".into(), "2".into())],
            samples: vec![Sample { t: 1, v: 2.0 }, Sample { t: 2, v: 4.0 }, Sample { t: 3, v: -0.0 }] }];
        let encoded = encode_metrics(&input).unwrap();
        assert_eq!(encoded, encode_metrics(&expected).unwrap());
        let decoded = decode_metrics(&encoded).unwrap();
        assert_eq!(decoded, expected);
        assert_eq!(decoded[0].samples[2].v.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(input, before);
        assert_eq!(input[0].samples[4].v.to_bits(), before[0].samples[4].v.to_bits());
    }

    #[test]
    fn object_series_order_retains_serialized_label_key_order() {
        let names = ["a=", "a", "a\0", "b", "aa"];
        let input: Vec<_> = names.iter().enumerate().map(|(i, name)| SeriesData {
            labels: vec![(name.to_string(), "x=y\0z".into())],
            samples: vec![Sample { t: 0, v: i as f64 }],
        }).collect();
        let encoded = encode_metrics(&input).unwrap();
        let decoded = decode_metrics(&encoded).unwrap();
        let mut expected = input;
        expected.sort_by_key(|s| labels_key(&s.labels));
        assert_eq!(decoded, expected);
        assert_eq!(encoded, encode_metrics(&expected).unwrap());
    }

    #[test]
    fn empty_singleton_and_dense_timestamp_chunks_round_trip() {
        let cases = [vec![], vec![Sample { t: -1000, v: -0.0 }],
                     vec![Sample { t: 0, v: 1.25 }, Sample { t: 15000, v: 2.5 }, Sample { t: 31000, v: 3.0 }]];
        for samples in cases {
            let mut encoded = Vec::new();
            encode_chunk(&mut encoded, &samples).unwrap();
            let decoded = decode_chunk(&encoded).unwrap();
            assert_eq!(samples.len(), decoded.len());
            for (a, b) in samples.iter().zip(decoded) {
                assert_eq!(a.t, b.t);
                assert_eq!(a.v.to_bits(), b.v.to_bits());
            }
            if samples.len() == 1 {
                assert_eq!(encoded.len(), 17);
                assert_eq!(encoded[0], 3);
            }
        }
    }

    #[test]
    fn integer_valued_chunks_preserve_negative_zero() {
        for values in [[0.0, -0.0, 1.0], [-0.0, -0.0, -0.0], [-1.0, -0.0, 0.0]] {
            let samples: Vec<_> = values.into_iter().enumerate().map(|(i, v)| Sample { t: i as i64, v }).collect();
            let mut encoded = Vec::new();
            encode_chunk(&mut encoded, &samples).unwrap();
            let decoded = decode_chunk(&encoded).unwrap();
            assert_eq!(samples.len(), decoded.len());
            for (a, b) in samples.iter().zip(decoded) {
                assert_eq!(a.t, b.t);
                assert_eq!(a.v.to_bits(), b.v.to_bits());
            }
        }
    }

    #[test]
    fn test_metrics_store_head_flush_compaction_and_aggregations() {
        let bucket = MemBucket::new();
        let store = MetricsStore::new(
            bucket,
            EngineConfig {
                owner: "w1".to_string(),
                compact_grace: 500,
                ..Default::default()
            },
            4 << 20,
        );

        store.append(
            "t1",
            &[
                SeriesData {
                    labels: vec![
                        ("__name__".into(), "http_requests_total".into()),
                        ("host".into(), "h1".into()),
                        ("env".into(), "prod".into()),
                    ],
                    samples: vec![
                        Sample { t: 1000, v: 10.0 },
                        Sample { t: 2000, v: 30.0 },
                    ],
                },
                SeriesData {
                    labels: vec![
                        ("__name__".into(), "http_requests_total".into()),
                        ("host".into(), "h2".into()),
                        ("env".into(), "prod".into()),
                    ],
                    samples: vec![
                        Sample { t: 1000, v: 20.0 },
                        Sample { t: 2000, v: 50.0 },
                    ],
                },
            ],
        );

        // Flush batch 1
        let om1 = store.flush("t1").unwrap().unwrap();
        assert!(om1.idx_len > 0);

        // Append overlapping update for h1 at t=2000 (30.0 -> 40.0) + new point at t=3000
        store.append(
            "t1",
            &[SeriesData {
                labels: vec![
                    ("__name__".into(), "http_requests_total".into()),
                    ("host".into(), "h1".into()),
                    ("env".into(), "prod".into()),
                ],
                samples: vec![
                    Sample { t: 2000, v: 40.0 },
                    Sample { t: 3000, v: 70.0 },
                ],
            }],
        );

        // Query before second flush combines tiered TSM2 object + head buffer with deduplication
        let h1_res = store
            .select("t1", 0, 5000, &[LabelMatcher::eq("host", "h1")])
            .unwrap();
        assert_eq!(h1_res.len(), 1);
        assert_eq!(
            h1_res[0].samples,
            vec![
                Sample { t: 1000, v: 10.0 },
                Sample { t: 2000, v: 40.0 },
                Sample { t: 3000, v: 70.0 },
            ]
        );

        // Flush batch 2 and run maintain compaction
        store.flush("t1").unwrap();
        store.maintain("t1", 90_000_000).unwrap();

        // Grouped Sum by (env) at t=1000..2000
        let sum_res = store
            .query_agg(
                "t1",
                1000,
                2000,
                &[LabelMatcher::eq("__name__", "http_requests_total")],
                &QueryAgg {
                    func: AggFunc::Sum,
                    by: vec!["env".into()],
                    step_ms: 1000,
                    range_ms: 1000,
                },
            )
            .unwrap();
        assert_eq!(sum_res.len(), 1);
        assert_eq!(sum_res[0].labels, vec![("env".into(), "prod".into())]);
        assert_eq!(
            sum_res[0].samples,
            vec![
                Sample { t: 1000, v: 30.0 }, // 10 + 20
                Sample { t: 2000, v: 90.0 }, // 40 + 50
            ]
        );
    }
}

#[cfg(test)]
mod clock_tests;

#[cfg(test)]
mod descriptor_tests;
