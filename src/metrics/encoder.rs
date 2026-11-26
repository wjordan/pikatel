//! Chunk assembly and bounded, validated hints reused across metric objects.
use super::{framing, histogram_group, payload, Sample};
use crate::bloom::append_uvarint;
use crate::resources::{Budget, Reservation, ScratchPool, SpillBuffer};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct MetricsWriteOptions {
    pub histogram_groups: bool,
    /// Bounded FIFO hint cache. Hints never replace current-value validation; zero disables it.
    pub cached_series: usize,
}
impl Default for MetricsWriteOptions {
    fn default() -> Self { Self { histogram_groups: true, cached_series: 4096 } }
}

#[derive(Clone, Debug, Default)]
pub struct MetricsEncodeStats {
    pub objects: u64,
    pub hint_hits: u64,
    pub groups: u64,
    pub grouped_series: u64,
    pub saved_group_bytes: u64,
    pub chunk_share_candidates: u64,
    pub shared_chunks: u64,
    pub saved_shared_bytes: u64,
    pub cached_series: usize,
    pub indexed_grid_chunks: u64,
    pub saved_grid_bytes: u64,
}

pub(super) const CLOCK_MAX_ENTRIES: usize = 64;
pub(super) const CLOCK_MAX_SAMPLES: usize = 65_536;
pub(super) const CLOCK_MAX_BYTES: usize = 65_536;

pub(super) struct EncodedClock {
    pub count: usize,
    pub payload: Vec<u8>,
}

const SHARE_MAX_BYTES: usize = 256;
const SHARE_MAX_ENTRIES: usize = 4096;

/// `(range to stage, range the series refers to)`; a shared chunk stages nothing.
type Placement = (Option<(u64, u64)>, (u64, u64));

#[derive(Default)]
struct ChunkShares {
    ranges: HashMap<u64, (u64, u64, (i64, i64))>,
    candidates: u64,
    shared: u64,
    saved: u64,
}

impl ChunkShares {
    fn key(chunk: &[u8], clock: (i64, i64)) -> Option<u64> {
        if chunk.len() > SHARE_MAX_BYTES || !matches!(chunk.first().copied(), Some(0 | 2 | 3 | 4)) { return None; }
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        chunk.hash(&mut hash);
        if chunk.first() == Some(&4) { clock.hash(&mut hash); }
        Some(hash.finish())
    }

    /// An earlier identical chunk, re-read from the staged stream. A collision can miss
    /// sharing, but cannot change a value or its timestamps.
    fn lookup(&self, staged: &mut SpillBuffer, chunk: &[u8], hash: u64, clock: (i64, i64)) -> Result<Option<(u64, u64)>, String> {
        let Some(&(off, len, prior_clock)) = self.ranges.get(&hash) else { return Ok(None); };
        if len as usize != chunk.len() || (chunk.first() == Some(&4) && clock != prior_clock) { return Ok(None); }
        let mut prior = [0u8; SHARE_MAX_BYTES];
        staged.read_at(off, &mut prior[..chunk.len()]).map_err(|e| format!("metrics staged chunk read: {e}"))?;
        Ok((&prior[..chunk.len()] == chunk).then_some((off, len)))
    }

    /// Shares `chunk` with an identical earlier one, or stages it and remembers its range.
    fn place(&mut self, staged: &mut SpillBuffer, chunk: &[u8], clock: (i64, i64)) -> Result<Placement, String> {
        let range = (staged.len(), chunk.len() as u64);
        let Some(hash) = Self::key(chunk, clock) else { return Ok((Some(range), range)); };
        self.candidates += 1;
        if let Some(prior) = self.lookup(staged, chunk, hash, clock)? {
            self.shared += 1;
            self.saved += chunk.len() as u64;
            return Ok((None, prior));
        }
        // Keep offsets into the output rather than retaining a second payload copy.
        if self.ranges.len() < SHARE_MAX_ENTRIES { self.ranges.entry(hash).or_insert((range.0, range.1, clock)); }
        Ok((Some(range), range))
    }

    fn independent_cost(&self, staged: &mut SpillBuffer, bytes: &[u8], offsets: &[usize], sizes: &[usize], clocks: &[(i64, i64)]) -> Result<usize, String> {
        let mut cost = 0;
        let mut planned = Vec::new();
        for ((&off, &len), &clock) in offsets.iter().zip(sizes).zip(clocks) {
            let chunk = &bytes[off..off + len];
            if let Some(hash) = Self::key(chunk, clock) {
                if self.lookup(staged, chunk, hash, clock)?.is_some() { continue; }
                if let Some(&(_, previous, size, prior_clock)) = planned.iter().find(|&&(key, _, _, _)| key == hash) {
                    if size == len && (chunk.first() != Some(&4) || clock == prior_clock)
                        && &bytes[previous..previous + size] == chunk { continue; }
                } else if !self.ranges.contains_key(&hash) && self.ranges.len() + planned.len() < SHARE_MAX_ENTRIES {
                    planned.push((hash, off, len, clock));
                }
            }
            cost += len;
        }
        Ok(cost)
    }

    fn account(self, stats: &mut MetricsEncodeStats) {
        stats.chunk_share_candidates += self.candidates;
        stats.shared_chunks += self.shared;
        stats.saved_shared_bytes += self.saved;
    }
}

/// `(sample count, encoded times, census hash)` of a kind-0 chunk.
type Clock<'a> = (usize, &'a [u8], u64);

/// Counts identical irregular clocks while chunks stream past; the table is bounded by
/// `CLOCK_MAX_ENTRIES`/`CLOCK_MAX_BYTES`, so the census never grows with the object.
#[derive(Default)]
struct ClockCensus {
    candidates: Vec<(u64, EncodedClock, usize)>,
    lookup: HashMap<u64, usize>,
    retained_bytes: usize,
}

impl ClockCensus {
    /// Identical encoded clocks plus sample counts prove timestamp equality without decoding.
    fn clock(chunk: &[u8]) -> Result<Option<Clock<'_>>, String> {
        if chunk.first() != Some(&0) { return Ok(None); }
        let mut r = framing::Reader::new(&chunk[1..]);
        let count = r.size(1 << 24)?;
        let times = r.frame()?;
        if !(2..=CLOCK_MAX_SAMPLES).contains(&count) || times.len() > CLOCK_MAX_BYTES { return Ok(None); }
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        count.hash(&mut hash); times.hash(&mut hash);
        Ok(Some((count, times, hash.finish())))
    }

    fn observe(&mut self, chunk: &[u8]) -> Result<(), String> {
        let Some((count, times, hash)) = Self::clock(chunk)? else { return Ok(()); };
        if let Some(&i) = self.lookup.get(&hash) {
            let (_, clock, uses) = &mut self.candidates[i];
            if clock.count == count && clock.payload == times { *uses += 1; }
        } else if self.candidates.len() < CLOCK_MAX_ENTRIES && self.retained_bytes + times.len() <= CLOCK_MAX_BYTES {
            self.retained_bytes += times.len();
            self.lookup.insert(hash, self.candidates.len());
            self.candidates.push((hash, EncodedClock { count, payload: times.to_vec() }, 1));
        }
        Ok(())
    }

    /// Clocks whose table entry costs less than the frames it replaces, keyed by census hash.
    fn choose(self) -> (Vec<EncodedClock>, HashMap<u64, usize>) {
        let width = |n: usize| ((usize::BITS - n.leading_zeros()).max(1) as usize).div_ceil(7);
        let mut clocks = Vec::new();
        let mut chosen = HashMap::new();
        let mut sample_count = 0;
        for (hash, clock, uses) in self.candidates {
            let framed = width(clock.payload.len()) + clock.payload.len();
            let saved = uses * framed.saturating_sub(1);
            let cost = width(clock.count) + framed;
            // The one-byte table count is present even for an empty table. Ordinals
            // stay one byte under the entry bound, including their varint framing.
            if uses < 2 || saved <= cost || sample_count + clock.count > CLOCK_MAX_SAMPLES { continue; }
            sample_count += clock.count;
            chosen.insert(hash, clocks.len());
            clocks.push(clock);
        }
        (clocks, chosen)
    }
}

pub struct MetricsEncoder {
    pub(super) options: MetricsWriteOptions,
    time: payload::Times,
    value: payload::Values,
    pub(super) index: crate::compression::Encoder,
    pub(super) index_buffer: Vec<u8>,
    pub(super) encoded_clocks: Vec<EncodedClock>,
    hints: HashMap<u64, payload::Hint>,
    fifo: VecDeque<u64>,
    stats: MetricsEncodeStats,
    namespace: u64,
}
impl MetricsEncoder {
    pub fn new(options: MetricsWriteOptions) -> Result<Self, String> {
        if options.cached_series > 1 << 20 { return Err("metrics hint cache exceeds limit".into()); }
        Ok(Self { options, time: payload::Times::default(), value: payload::Values::default(),
            index: crate::compression::Encoder::new()?, index_buffer: Vec::new(), encoded_clocks: Vec::new(), hints: HashMap::new(), fifo: VecDeque::new(),
            stats: MetricsEncodeStats::default(), namespace: 0 })
    }
    pub fn encode(&mut self, series: &[super::SeriesData]) -> Result<Vec<u8>, String> {
        self.encode_for_namespace("", series)
    }
    /// Namespaces isolate hints across tenants without retaining tenant or label strings.
    pub fn encode_for_namespace(&mut self, namespace: &str, series: &[super::SeriesData]) -> Result<Vec<u8>, String> {
        super::encode_object(namespace, series, self)
    }
    pub fn stats(&self) -> MetricsEncodeStats {
        self.stats.clone()
    }

    /// Encodes an independent chunk while reusing contexts and scratch, without a series hint.
    pub fn encode_chunk(&mut self, samples: &[Sample]) -> Result<Vec<u8>, String> {
        self.chunk(samples, &mut payload::Hint::default())
    }

    pub(super) fn chunk(&mut self, samples: &[Sample], hint: &mut payload::Hint) -> Result<Vec<u8>, String> {
        super::chunk::encode_with(&mut self.time, &mut self.value, samples, hint)
    }

    fn indexed_chunk(&mut self, samples: &[Sample], hint: &mut payload::Hint) -> Result<Vec<u8>, String> {
        if samples.len() >= 2 && samples.len() <= 1 << 24 {
            let first = samples[0].t;
            let last = samples[samples.len() - 1].t;
            if let Ok(step) = indexed_step(samples.len(), first, last) {
                if samples.iter().enumerate().all(|(i, s)| s.t as i128 == first as i128 + i as i128 * step) {
                    let values = self.value.encode(samples, hint)?;
                    let mut out = vec![4];
                    append_uvarint(&mut out, samples.len() as u64);
                    append_uvarint(&mut out, values.len() as u64);
                    out.extend_from_slice(&values);
                    self.stats.indexed_grid_chunks += 1;
                    let width = |v: i64| (((64 - (((v << 1) ^ (v >> 63)) as u64).leading_zeros()).max(1) + 6) / 7) as u64;
                    // The old regular timestamp frame has a one-byte length and mode.
                    self.stats.saved_grid_bytes += 2 + width(first) + width(step as i64);
                    return Ok(out);
                }
            }
        }
        self.chunk(samples, hint)
    }
    fn append_series(&mut self, out: &mut Vec<u8>, s: &histogram_group::SeriesRef<'_>) -> Result<(), String> {
        if s.samples.len() <= 1 {
            append_small(out, s.samples); return Ok(());
        }
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        self.namespace.hash(&mut hash); s.labels.hash(&mut hash);
        let key = hash.finish();
        let mut hint = if let Some(hint) = self.hints.get(&key) {
            self.stats.hint_hits += 1; hint.clone()
        } else { payload::Hint::default() };
        // Histogram admission caps each member's read amplification against its
        // independent chunk. Keep that baseline stable when omitting regular clocks.
        let chunk = if is_bucket(s.labels) { self.chunk(s.samples, &mut hint)? }
            else { self.indexed_chunk(s.samples, &mut hint)? };
        out.extend_from_slice(&chunk);
        if self.options.cached_series > 0 && (!hint.is_empty() || self.hints.contains_key(&key)) {
            if !self.hints.contains_key(&key) {
                if self.hints.len() >= self.options.cached_series {
                    if let Some(old) = self.fifo.pop_front() { self.hints.remove(&old); }
                }
                self.fifo.push_back(key);
            }
            self.hints.insert(key, hint);
        }
        Ok(())
    }
    fn group(&mut self, members: &[(usize, &[Sample])]) -> Result<Option<Vec<u8>>, String> {
        histogram_group::encode_group(members, |samples| self.time.encode(samples),
            payload::encode_values_with_base)
    }

    /// Starts one object. Series are pushed in output order; chunk bytes stage in `pool`
    /// scratch and index state is charged to `budget`, so decoded samples never coexist.
    pub(super) fn object_builder<'s>(&mut self, namespace: &str, pool: ScratchPool, dir: &Path, budget: Arc<Budget>)
        -> Result<ObjectBuilder<'_, 's>, String> {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        namespace.hash(&mut hash); self.namespace = hash.finish();
        self.encoded_clocks.clear();
        let charge = budget.reserve(0).map_err(|e| format!("resource exhausted: metrics object assembly: {e}"))?;
        let memory_limit = pool.memory.limit();
        Ok(ObjectBuilder { encoder: self, dir: dir.to_owned(), staged: SpillBuffer::new(pool, memory_limit),
            physical: Vec::new(), clockable: Vec::new(), shares: ChunkShares::default(), census: ClockCensus::default(),
            symbols: Vec::new(), lookup: HashMap::new(), label_pairs: Vec::new(), series: Vec::new(),
            run: Vec::new(), run_name: None, scratch: Vec::new(), budget, charge, uncharged: 0 })
    }
}

fn is_bucket(labels: &[(&str, &str)]) -> bool {
    labels.iter().any(|&(k, v)| k == "__name__" && v.ends_with("_bucket")) && labels.iter().any(|&(k, _)| k == "le")
}

fn views<'a>(symbols: &'a [Cow<'_, str>], pairs: &[(u32, u32)]) -> Vec<(&'a str, &'a str)> {
    pairs.iter().map(|&(k, v)| (&*symbols[k as usize], &*symbols[v as usize])).collect()
}

struct SeriesEntry { labels: (u32, u32), range: (u64, u64), min_t: i64, max_t: i64 }

/// Assembles one object from series in output order. Pass one stages complete chunks
/// (shared when identical) and counts irregular clocks; `finish` streams the staged chunks
/// through clock sharing and header stripping, then writes the index.
pub(super) struct ObjectBuilder<'e, 's> {
    encoder: &'e mut MetricsEncoder,
    dir: PathBuf,
    staged: SpillBuffer,
    physical: Vec<(u64, u64)>,
    clockable: Vec<bool>,
    shares: ChunkShares,
    census: ClockCensus,
    symbols: Vec<Cow<'s, str>>,
    lookup: HashMap<&'s str, u32>,
    label_pairs: Vec<(u32, u32)>,
    series: Vec<SeriesEntry>,
    /// Bucket series of one metric name wait here so a family can be grouped.
    run: Vec<(usize, Vec<Sample>)>,
    run_name: Option<u32>,
    scratch: Vec<u8>,
    budget: Arc<Budget>,
    charge: Reservation,
    uncharged: u64,
}

const CHARGE_STEP: u64 = 1 << 20;
const STAGED_WINDOW: u64 = 1 << 20;

impl<'e, 's> ObjectBuilder<'e, 's> {
    fn exhausted(e: impl std::fmt::Display) -> String { format!("resource exhausted: metrics object assembly: {e}") }

    fn charge(&mut self, bytes: u64) -> Result<(), String> {
        self.uncharged += bytes;
        if self.uncharged >= CHARGE_STEP { self.settle()?; }
        Ok(())
    }

    fn settle(&mut self) -> Result<(), String> {
        let charge = self.budget.reserve_reclaiming(self.uncharged).map_err(Self::exhausted)?;
        self.charge.absorb(charge);
        self.uncharged = 0;
        Ok(())
    }

    /// The `__name__` value's symbol and whether the series is a histogram bucket.
    fn name_of(&self, labels: &[(u32, u32)]) -> (Option<u32>, bool) {
        let (mut name, mut le) = (None, false);
        for &(k, v) in labels {
            match &*self.symbols[k as usize] { "__name__" => name = Some(v), "le" => le = true, _ => {} }
        }
        (name, le && name.is_some_and(|v| self.symbols[v as usize].ends_with("_bucket")))
    }

    pub(super) fn intern(&mut self, symbol: &'s str) -> Result<u32, String> {
        if let Some(&ord) = self.lookup.get(symbol) { return Ok(ord); }
        let ord = u32::try_from(self.symbols.len()).map_err(|_| "metrics symbol table exceeds format size limit")?;
        self.lookup.insert(symbol, ord);
        self.symbols.push(Cow::Borrowed(symbol));
        self.charge(symbol.len() as u64 + 40)?;
        Ok(ord)
    }

    /// Installs an already sorted, deduplicated symbol table.
    pub(super) fn set_symbols(&mut self, symbols: Vec<String>) -> Result<(), String> {
        if symbols.len() > u32::MAX as usize { return Err("metrics symbol table exceeds format size limit".into()); }
        if !symbols.windows(2).all(|w| w[0] < w[1]) { return Err("metrics symbol table is not sorted".into()); }
        self.charge(symbols.iter().map(|s| s.len() as u64 + 24).sum())?;
        self.symbols = symbols.into_iter().map(Cow::Owned).collect();
        Ok(())
    }

    pub(super) fn symbols(&self) -> &[Cow<'s, str>] { &self.symbols }
    pub(super) fn series_len(&self) -> usize { self.series.len() }

    /// Appends a series. Samples are ordered and deduplicated here; later duplicates win.
    pub(super) fn push(&mut self, labels: &[(u32, u32)], samples: &[Sample]) -> Result<(), String> {
        if samples.is_empty() { return Ok(()); }
        let samples = if samples.windows(2).all(|w| w[0].t < w[1].t) { Cow::Borrowed(samples) } else {
            let mut sorted = samples.to_vec();
            sorted.sort_by_key(|s| s.t);
            sorted.dedup_by(|later, earlier| {
                if later.t != earlier.t { return false; }
                earlier.v = later.v;
                true
            });
            Cow::Owned(sorted)
        };
        let start = u32::try_from(self.label_pairs.len()).map_err(|_| "metrics label table exceeds format size limit")?;
        self.label_pairs.extend_from_slice(labels);
        let entry = self.series.len();
        self.series.push(SeriesEntry { labels: (start, labels.len() as u32), range: (0, 0),
            min_t: samples[0].t, max_t: samples[samples.len() - 1].t });
        self.charge((std::mem::size_of::<SeriesEntry>() + 8 * labels.len()) as u64)?;
        let (name, bucket) = self.name_of(labels);
        if self.encoder.options.histogram_groups && (bucket || (name.is_some() && name == self.run_name)) {
            if name != self.run_name { self.flush_run()?; }
            self.run_name = name;
            self.run.push((entry, samples.into_owned()));
            return Ok(());
        }
        self.flush_run()?;
        self.emit(entry, &samples)
    }

    fn emit(&mut self, entry: usize, samples: &[Sample]) -> Result<(), String> {
        let pairs = self.series[entry].labels;
        let view = views(&self.symbols, &self.label_pairs[pairs.0 as usize..][..pairs.1 as usize]);
        let bucket = is_bucket(&view);
        let mut chunk = std::mem::take(&mut self.scratch);
        chunk.clear();
        self.encoder.append_series(&mut chunk, &histogram_group::SeriesRef { labels: &view, samples })?;
        drop(view);
        let range = self.place(&chunk, bounds(samples), bucket)?;
        self.scratch = chunk;
        self.series[entry].range = range;
        Ok(())
    }

    fn place(&mut self, chunk: &[u8], clock: (i64, i64), bucket: bool) -> Result<(u64, u64), String> {
        let (fresh, range) = self.shares.place(&mut self.staged, chunk, clock)?;
        if let Some(range) = fresh {
            self.staged.append(&self.dir, chunk).map_err(Self::exhausted)?;
            self.physical.push(range);
            self.clockable.push(!bucket);
            if !bucket { self.census.observe(chunk)?; }
            self.charge(24)?;
        }
        Ok(range)
    }

    fn flush_run(&mut self) -> Result<(), String> {
        let run = std::mem::take(&mut self.run);
        self.run_name = None;
        if run.is_empty() { return Ok(()); }
        // The tables leave `self` for the duration so label views can outlive staging calls.
        let symbols = std::mem::take(&mut self.symbols);
        let pairs = std::mem::take(&mut self.label_pairs);
        let result = self.emit_run(&run, &symbols, &pairs);
        self.symbols = symbols;
        self.label_pairs = pairs;
        result
    }

    fn emit_run(&mut self, run: &[(usize, Vec<Sample>)], symbols: &[Cow<'s, str>], pairs: &[(u32, u32)]) -> Result<(), String> {
        let views: Vec<Vec<(&str, &str)>> = run.iter().map(|&(entry, _)| {
            let (start, len) = self.series[entry].labels;
            views(symbols, &pairs[start as usize..][..len as usize])
        }).collect();
        let refs: Vec<_> = run.iter().zip(&views).map(|((_, samples), labels)|
            histogram_group::SeriesRef { labels, samples }).collect();
        let groups = histogram_group::plan_groups(&refs);
        let mut member_of = vec![None; run.len()];
        for (group_index, members) in groups.iter().enumerate() {
            for &i in members { member_of[i] = Some(group_index); }
        }
        // Only a candidate group's independent encodings must survive the size comparison.
        let mut independent = Vec::new();
        for i in 0..run.len() {
            let Some(group_index) = member_of[i] else {
                let mut chunk = std::mem::take(&mut self.scratch);
                chunk.clear();
                self.encoder.append_series(&mut chunk, &refs[i])?;
                let range = self.place(&chunk, bounds(refs[i].samples), is_bucket(&views[i]))?;
                self.scratch = chunk;
                self.series[run[i].0].range = range;
                continue;
            };
            let members = &groups[group_index];
            if members.iter().copied().min() != Some(i) { continue; }
            independent.clear();
            let mut offsets = Vec::with_capacity(members.len());
            let mut sizes = Vec::with_capacity(members.len());
            let mut clocks = Vec::with_capacity(members.len());
            for &m in members {
                let off = independent.len();
                self.encoder.append_series(&mut independent, &refs[m])?;
                offsets.push(off);
                sizes.push(independent.len() - off);
                clocks.push(bounds(refs[m].samples));
            }
            let grouped: Vec<_> = members.iter().map(|&m| (run[m].0, refs[m].samples)).collect();
            let group = self.encoder.group(&grouped)?;
            let worth = match &group {
                Some(g) => histogram_group::worth_grouping(g.len(), &sizes)
                    && g.len() < self.shares.independent_cost(&mut self.staged, &independent, &offsets, &sizes, &clocks)?,
                None => false,
            };
            if worth {
                let group = group.unwrap();
                let range = (self.staged.len(), group.len() as u64);
                self.staged.append(&self.dir, &group).map_err(Self::exhausted)?;
                self.physical.push(range);
                self.clockable.push(false);
                self.charge(24)?;
                for &m in members { self.series[run[m].0].range = range; }
                self.encoder.stats.groups += 1;
                self.encoder.stats.grouped_series += members.len() as u64;
                self.encoder.stats.saved_group_bytes += (independent.len() - group.len()) as u64;
            } else {
                for (((&m, &off), &len), &clock) in members.iter().zip(&offsets).zip(&sizes).zip(&clocks) {
                    let range = self.place(&independent[off..off + len], clock, true)?;
                    self.series[run[m].0].range = range;
                }
            }
        }
        Ok(())
    }

    /// Writes chunk region, index and footer to `out`; returns the region and index lengths.
    /// `tokens` receives the object's hashed label pairs when a summary is wanted.
    pub(super) fn finish(mut self, out: &mut dyn Write, tokens: Option<&mut HashSet<u64>>) -> Result<(u64, u32), String> {
        self.flush_run()?;
        let (clocks, chosen) = std::mem::take(&mut self.census).choose();
        self.encoder.encoded_clocks = clocks;
        self.charge(self.series.len() as u64 * 48 + self.symbols.len() as u64 * 16)?;
        self.settle()?;
        let io = |e: std::io::Error| format!("metrics object write: {e}");

        // Pass two: shared clocks become kind 5 and kinds 4/5 keep only their value bodies.
        let mut chunks = super::index::ChunkBlocks::default();
        let mut written = 0u64;
        let (mut window_off, mut window) = (0u64, Vec::new());
        for (i, &(off, len)) in self.physical.iter().enumerate() {
            if off < window_off || off + len > window_off + window.len() as u64 {
                let n = (self.staged.len() - off).min(STAGED_WINDOW.max(len));
                window.resize(n as usize, 0);
                self.staged.read_at(off, &mut window).map_err(|e| format!("metrics staged chunk read: {e}"))?;
                window_off = off;
            }
            let chunk = &window[(off - window_off) as usize..][..len as usize];
            let mut descriptor = super::TsmChunkDescriptor { off: written, ..Default::default() };
            let shared = if self.clockable[i] { ClockCensus::clock(chunk)? } else { None }
                .and_then(|(count, times, hash)| chosen.get(&hash).copied()
                    .filter(|&id| self.encoder.encoded_clocks[id].count == count && self.encoder.encoded_clocks[id].payload == times)
                    .map(|id| (count, id)));
            let values = if let Some((count, id)) = shared {
                let mut r = framing::Reader::new(&chunk[1..]);
                r.size(CLOCK_MAX_SAMPLES)?;
                r.frame()?;
                let values = r.frame()?;
                r.finish()?;
                descriptor.kind = 5;
                descriptor.count = count;
                descriptor.clock = id;
                Some(values)
            } else if matches!(chunk.first(), Some(4 | 5)) {
                descriptor.kind = chunk[0];
                let mut r = framing::Reader::new(&chunk[1..]);
                descriptor.count = r.size(1 << 24)?;
                if descriptor.kind == 5 { descriptor.clock = r.size(CLOCK_MAX_ENTRIES - 1)?; }
                let values = r.frame()?;
                r.finish()?;
                Some(values)
            } else { None };
            let payload = match values {
                Some(values) => {
                    // A canonical value frame repeats the count already present in its descriptor.
                    let prefix = super::varint_len(descriptor.count);
                    if values.len() > prefix
                        && crate::bloom::read_uvarint(values) == Some((descriptor.count as u64, prefix)) {
                        descriptor.implicit_count = true;
                        &values[prefix..]
                    } else { values }
                }
                // Histogram groups keep their complete frames and dependency bound.
                None => chunk,
            };
            if payload.is_empty() { return Err("empty physical metrics payload".into()); }
            out.write_all(payload).map_err(io)?;
            written += payload.len() as u64;
            descriptor.len = payload.len() as u64;
            chunks.push(&mut self.encoder.index, descriptor)?;
        }
        drop(window);
        let chunks = chunks.finish(&mut self.encoder.index)?;

        if !self.symbols.windows(2).all(|w| w[0] < w[1]) {
            let mut order: Vec<u32> = (0..self.symbols.len() as u32).collect();
            order.sort_by(|&a, &b| self.symbols[a as usize].cmp(&self.symbols[b as usize]));
            let mut remap = vec![0u32; order.len()];
            for (new, &old) in order.iter().enumerate() { remap[old as usize] = new as u32; }
            let mut sorted = Vec::with_capacity(order.len());
            for old in order { sorted.push(std::mem::take(&mut self.symbols[old as usize])); }
            self.symbols = sorted;
            for pair in &mut self.label_pairs { *pair = (remap[pair.0 as usize], remap[pair.1 as usize]); }
        }
        let symbols: Vec<&str> = self.symbols.iter().map(|s| &**s).collect();
        if let Some(tokens) = tokens {
            let mut seen = HashSet::new();
            for &(name, value) in &self.label_pairs {
                if seen.insert((name, value)) { tokens.insert(crate::bloom::token_hash(symbols[name as usize], symbols[value as usize])); }
            }
        }
        let mut index_series = Vec::with_capacity(self.series.len());
        for s in &self.series {
            let chunk_ordinal = self.physical.binary_search(&s.range).map_err(|_| "metrics series range is not a staged chunk")?;
            index_series.push(super::index::IndexSeries { labels: &self.label_pairs[s.labels.0 as usize..][..s.labels.1 as usize],
                chunk_ordinal, min_t: s.min_t, max_t: s.max_t });
        }
        self.encoder.index_buffer = super::index::write_index(&mut self.encoder.index, &symbols, &index_series, &chunks,
            &self.encoder.encoded_clocks, written)?;
        let index_len = u32::try_from(self.encoder.index_buffer.len()).map_err(|_| "metrics index exceeds format size limit")?;
        out.write_all(&self.encoder.index_buffer).map_err(io)?;
        out.write_all(&written.to_le_bytes()).map_err(io)?;
        out.write_all(&index_len.to_le_bytes()).map_err(io)?;
        out.write_all(&super::METRICS_MAGIC.to_le_bytes()).map_err(io)?;
        std::mem::take(&mut self.shares).account(&mut self.encoder.stats);
        self.encoder.stats.objects += 1;
        self.encoder.stats.cached_series = self.encoder.hints.len();
        Ok((written, index_len))
    }

    /// Pass-one output for tests: staged chunk bytes and each series' range within them.
    #[cfg(test)]
    fn staged(mut self) -> Result<(Vec<u8>, Vec<(u64, u64)>), String> {
        self.flush_run()?;
        std::mem::take(&mut self.shares).account(&mut self.encoder.stats);
        let mut data = Vec::new();
        self.staged.copy_to(&mut data).map_err(|e| e.to_string())?;
        Ok((data, self.series.iter().map(|s| s.range).collect()))
    }
}

/// Unbounded scratch for callers that already hold the whole input in memory.
pub(super) fn unbounded_scratch() -> ScratchPool { ScratchPool::new(u64::MAX, 0) }

#[cfg(test)]
impl MetricsEncoder {
    /// Pass-one chunk stream and per-series ranges for `series` in the given order.
    pub(super) fn chunks(&mut self, series: &[histogram_group::SeriesRef<'_>]) -> Result<(Vec<u8>, Vec<(u64, u64)>), String> {
        let mut builder = self.object_builder("", unbounded_scratch(), Path::new(""), Budget::new(u64::MAX))?;
        let mut ords = Vec::new();
        for s in series {
            ords.clear();
            for &(k, v) in s.labels { ords.push((builder.intern(k)?, builder.intern(v)?)); }
            builder.push(&ords, s.samples)?;
        }
        builder.staged()
    }
}

pub fn encode_metrics(series: &[super::SeriesData]) -> Result<Vec<u8>, String> {
    MetricsEncoder::new(MetricsWriteOptions::default())?.encode(series)
}
pub fn encode_chunk(dst: &mut Vec<u8>, samples: &[Sample]) -> Result<(), String> {
    let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default())?;
    dst.extend_from_slice(&encoder.chunk(samples, &mut payload::Hint::default())?);
    Ok(())
}

fn bounds(samples: &[Sample]) -> (i64, i64) {
    match (samples.first(), samples.last()) {
        (Some(first), Some(last)) => (first.t, last.t),
        _ => (0, 0),
    }
}

fn indexed_step(count: usize, first: i64, last: i64) -> Result<i128, String> {
    if !(2..=1 << 24).contains(&count) || first >= last {
        return Err("invalid indexed timestamp count or bounds".into());
    }
    let span = last as i128 - first as i128;
    let intervals = count as i128 - 1;
    if span % intervals != 0 || span / intervals == 0 {
        return Err("indexed timestamp bounds do not form a regular grid".into());
    }
    Ok(span / intervals)
}

pub(super) fn decode(data: &[u8], ordinal: Option<usize>) -> Result<Vec<Sample>, String> {
    decode_with_clock(data, ordinal, None)
}

pub(super) fn decode_with_clock(data: &[u8], ordinal: Option<usize>, clock: Option<(i64, i64)>) -> Result<Vec<Sample>, String> {
    decode_with_clocks(data, ordinal, clock, &[], FULL_WINDOW)
}

pub(super) fn validate_descriptor_clock(descriptor: &super::TsmChunkDescriptor, bounds: (i64, i64), clocks: &[Vec<i64>]) -> Result<(), String> {
    match descriptor.kind {
        0 => Ok(()),
        4 => indexed_step(descriptor.count, bounds.0, bounds.1).map(|_| ()),
        5 => {
            let times = clocks.get(descriptor.clock).ok_or("shared timestamp ordinal out of bounds")?;
            if descriptor.count < 2 || times.len() != descriptor.count || Some(bounds) != times.first().copied().zip(times.last().copied()) {
                return Err("shared timestamp count or bounds mismatch".into());
            }
            Ok(())
        },
        _ => Err("unknown metrics descriptor kind".into()),
    }
}

/// Read counts before any sample/value/timestamp allocation.
pub(super) fn decoded_sample_count(data: &[u8], descriptor: &super::TsmChunkDescriptor) -> Result<usize, String> {
    if descriptor.kind != 0 { return Ok(descriptor.count); }
    let (&kind, rest) = data.split_first().ok_or("missing metrics chunk kind")?;
    let mut reader = framing::Reader::new(rest);
    match kind {
        2 => Ok(0),
        3 => Ok(1),
        0 | 4 | 5 => reader.size(1 << 24),
        1 => {
            reader.size(histogram_group::MAX_GROUP_SERIES)?;
            reader.size(1 << 24)
        }
        _ => Err("unknown metrics chunk kind".into()),
    }
}

pub(super) const FULL_WINDOW: (i64, i64) = (i64::MIN, i64::MAX);

/// Sample index range of a regular grid inside the closed time window.
fn grid_window(count: usize, first: i64, step: i128, (min_t, max_t): (i64, i64)) -> (usize, usize) {
    let (first, count) = (first as i128, count as i128);
    let lo = if min_t as i128 <= first { 0 } else { ((min_t as i128 - first + step - 1) / step).min(count) };
    let hi = if max_t as i128 >= first + (count - 1) * step { count } else { ((max_t as i128 - first).div_euclid(step) + 1).clamp(0, count) };
    (lo as usize, hi.max(lo) as usize)
}

fn clock_window(times: &[i64], (min_t, max_t): (i64, i64)) -> (usize, usize) {
    let lo = times.partition_point(|&t| t < min_t);
    (lo, times.partition_point(|&t| t <= max_t).max(lo))
}

fn grid_samples(values: Vec<f64>, first: i64, step: i128, lo: usize) -> Vec<Sample> {
    values.into_iter().enumerate().map(|(i, v)| Sample { t: (first as i128 + (lo + i) as i128 * step) as i64, v }).collect()
}

/// Decodes the samples of an object chunk whose timestamps fall inside `window`.
pub(super) fn decode_descriptor(data: &[u8], descriptor: &super::TsmChunkDescriptor, ordinal: usize, bounds: (i64, i64), clocks: &[Vec<i64>], window: (i64, i64)) -> Result<Vec<Sample>, String> {
    if data.len() as u64 != descriptor.len { return Err("metrics physical payload length mismatch".into()); }
    if descriptor.kind == 0 { return decode_with_clocks(data, Some(ordinal), Some(bounds), clocks, window); }
    validate_descriptor_clock(descriptor, bounds, clocks)?;
    let decode = |range| if descriptor.implicit_count {
        payload::values_body_window(data, descriptor.count, range)
    } else { payload::values_window(data, descriptor.count, range) };
    if descriptor.kind == 4 {
        let step = indexed_step(descriptor.count, bounds.0, bounds.1)?;
        let (lo, hi) = grid_window(descriptor.count, bounds.0, step, window);
        Ok(grid_samples(decode((lo, hi))?, bounds.0, step, lo))
    } else {
        let times = &clocks[descriptor.clock];
        let (lo, hi) = clock_window(times, window);
        Ok(times[lo..hi].iter().copied().zip(decode((lo, hi))?).map(|(t, v)| Sample { t, v }).collect())
    }
}

pub(super) fn decode_with_clocks(data: &[u8], ordinal: Option<usize>, clock: Option<(i64, i64)>, clocks: &[Vec<i64>], window: (i64, i64)) -> Result<Vec<Sample>, String> {
    let (&kind, rest) = data.split_first().ok_or("missing metrics chunk kind")?;
    if kind == 2 {
        if !rest.is_empty() { return Err("trailing empty chunk bytes".into()); }
        return Ok(Vec::new());
    }
    if kind == 3 {
        if rest.len() != 16 { return Err("invalid singleton chunk length".into()); }
        return Ok(vec![Sample { t: i64::from_le_bytes(rest[..8].try_into().unwrap()),
            v: f64::from_bits(u64::from_le_bytes(rest[8..].try_into().unwrap())) }]);
    }
    if kind == 1 {
        return histogram_group::decode_group(data, ordinal.ok_or("histogram group requires series ordinal")?,
            payload::times, payload::values_with_base);
    }
    if kind == 4 {
        let (first, last) = clock.ok_or("indexed timestamp chunk requires series bounds")?;
        let mut r = framing::Reader::new(rest);
        let n = r.size(1 << 24)?;
        let values = r.frame()?;
        r.finish()?;
        let step = indexed_step(n, first, last)?;
        let (lo, hi) = grid_window(n, first, step, window);
        return Ok(grid_samples(payload::values_window(values, n, (lo, hi))?, first, step, lo));
    }
    if kind == 5 {
        let mut r = framing::Reader::new(rest);
        let n = r.size(CLOCK_MAX_SAMPLES)?;
        let id = r.size(CLOCK_MAX_ENTRIES - 1)?;
        let times = clocks.get(id).ok_or("shared timestamp ordinal out of bounds")?;
        if n < 2 || times.len() != n || clock != times.first().copied().zip(times.last().copied()) {
            return Err("shared timestamp count or bounds mismatch".into());
        }
        let values = r.frame()?;
        r.finish()?;
        let (lo, hi) = clock_window(times, window);
        let values = payload::values_window(values, n, (lo, hi))?;
        return Ok(times[lo..hi].iter().copied().zip(values).map(|(t,v)| Sample { t,v }).collect());
    }
    super::chunk::decode_window(data, window)

}

pub(super) fn decode_series(data: &[u8], ordinal: usize) -> Result<Vec<Sample>, String> {
    decode(data, Some(ordinal))
}

#[cfg(test)]
pub(super) fn decode_many(data: &[u8], ordinals: &[usize], clock: impl FnMut(usize) -> Option<(i64, i64)>) -> Result<Vec<(usize, Vec<Sample>)>, String> {
    decode_many_with_clocks(data, ordinals, clock, &[], FULL_WINDOW)
}

pub(super) fn decode_many_with_clocks(data: &[u8], ordinals: &[usize], mut clock: impl FnMut(usize) -> Option<(i64, i64)>, clocks: &[Vec<i64>], window: (i64, i64)) -> Result<Vec<(usize, Vec<Sample>)>, String> {
    if data.first() == Some(&1) {
        histogram_group::decode_group_many(data, ordinals, payload::times, payload::values_with_base)
    } else {
        let Some((&last, others)) = ordinals.split_last() else { return Ok(Vec::new()); };
        let bounds = if matches!(data.first(), Some(4 | 5)) {
            let bounds = clock(last).ok_or("indexed timestamp chunk requires series bounds")?;
            if others.iter().any(|&ord| clock(ord) != Some(bounds)) {
                return Err("shared indexed timestamp chunk has inconsistent series bounds".into());
            }
            Some(bounds)
        } else { None };
        let decoded = decode_with_clocks(data, Some(last), bounds, clocks, window)?;
        let mut out = Vec::with_capacity(ordinals.len());
        for &ord in others { out.push((ord, decoded.clone())); }
        out.push((last, decoded));
        Ok(out)
    }
}

use super::chunk::append_small as append_small;

#[cfg(test)]
mod tests {
    use super::*;
    fn strs(labels: &super::super::Labels) -> Vec<(&str, &str)> { labels.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect() }
    fn test_staged(first: &[u8]) -> SpillBuffer {
        let mut staged = SpillBuffer::new(unbounded_scratch(), u64::MAX);
        staged.append(Path::new(""), first).unwrap();
        staged
    }

    fn assert_sample_bits(actual: &[Sample], expected: &[Sample]) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.t, b.t);
            assert_eq!(a.v.to_bits(), b.v.to_bits());
        }
    }

    #[test]
    fn independent_batch_decoding_skips_empty_selection_and_rejects_corruption() {
        assert!(decode_many(&[], &[], |_| None).unwrap().is_empty());
        assert!(decode_many(&[99], &[], |_| None).unwrap().is_empty());
        assert!(decode_many(&[], &[3,7], |_| None).is_err());
        assert!(decode_many(&[99], &[3,7], |_| None).is_err());
    }

    #[test]
    fn indexed_regular_grids_preserve_extremes_and_standalone_chunks() {
        let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
        for times in [vec![i64::MIN, i64::MAX], vec![i64::MIN, -1, i64::MAX - 1], vec![-30, -15, 0, 15]] {
            let samples: Vec<_> = times.iter().enumerate().map(|(i, &t)| Sample {
                t, v: f64::from_bits([(-0.0f64).to_bits(), 0x7ff8_0000_0000_0023, 0x7ff0_0000_0000_0002, 1][i]),
            }).collect();
            let standalone = encoder.encode_chunk(&samples).unwrap();
            assert_eq!(standalone[0], 0);
            assert_sample_bits(&decode(&standalone, None).unwrap(), &samples);
            let indexed = encoder.indexed_chunk(&samples, &mut payload::Hint::default()).unwrap();
            assert_eq!(indexed[0], 4);
            assert!(indexed.len() < standalone.len());
            assert!(decode(&indexed, None).is_err());
            assert_sample_bits(&decode_with_clock(&indexed, None, Some(bounds(&samples))).unwrap(), &samples);
        }
        let irregular: Vec<_> = [0, 15, 31, 45].iter().map(|&t| Sample { t, v: 1. }).collect();
        let indexed = encoder.indexed_chunk(&irregular, &mut payload::Hint::default()).unwrap();
        assert_eq!(indexed[0], 0);
        assert_sample_bits(&decode(&indexed, None).unwrap(), &irregular);
        assert_eq!(encoder.stats().indexed_grid_chunks, 3);
    }

    #[test]
    fn indexed_clock_bounds_counts_frames_and_sharing_are_checked() {
        let values = zform::numeric::FloatEncoder::default().encode(&[0.;3], &mut Default::default());
        let mut good = vec![4, 3]; append_uvarint(&mut good, values.len() as u64); good.extend(values);
        assert_eq!(decode_with_clock(&good, None, Some((-15, 15))).unwrap().iter().map(|s| s.t).collect::<Vec<_>>(), [-15, 0, 15]);
        for clock in [None, Some((15, -15)), Some((0, 0)), Some((0, 3)), Some((i64::MIN, i64::MAX))] {
            assert!(decode_with_clock(&good, None, clock).is_err());
        }
        for count in [0, 1, (1 << 24) + 1, u64::MAX] {
            let mut payload = vec![4]; append_uvarint(&mut payload, count);
            payload.extend_from_slice(&good[2..]);
            assert!(decode_with_clock(&payload, None, Some((0, 2))).is_err());
        }
        for end in 0..good.len() { assert!(decode_with_clock(&good[..end], None, Some((0, 2))).is_err()); }
        let mut trailing = good.to_vec(); trailing.push(0);
        assert!(decode_with_clock(&trailing, None, Some((0, 2))).is_err());
        assert!(decode_many(&good, &[0,1], |ord| Some((ord as i64, ord as i64 + 2))).is_err());
        assert!(decode_many(&good, &[0,1], |ord| (ord == 0).then_some((0, 2))).is_err());
        assert_eq!(decode_many(&good, &[0,1], |_| Some((0, 2))).unwrap().len(), 2);

        let mut shares = ChunkShares::default();
        let mut staged = test_staged(&good);
        let hash = ChunkShares::key(&good, (1, 3)).unwrap();
        // Even a forced hash collision must compare the contextual clock exactly.
        shares.ranges.insert(hash, (0, good.len() as u64, (0, 2)));
        let fresh = (good.len() as u64, good.len() as u64);
        assert_eq!(shares.place(&mut staged, &good, (1, 3)).unwrap(), (Some(fresh), fresh));
        assert_eq!(shares.shared, 0);
    }

    #[test]
    fn sharing_requires_complete_timestamp_and_value_identity() {
        let samples = |bits: u64, offset: i64| (0..8).map(|i| Sample { t: i * 15 + offset,
            v: f64::from_bits(bits) }).collect::<Vec<_>>();
        let changing: Vec<_> = (0..8).map(|i| Sample { t: i * 15, v: (i * i + 3) as f64 }).collect();
        let values = vec![samples(0, 0), samples(0, 0), samples((-0.0f64).to_bits(), 0), samples(0, 1),
            changing.clone(), changing, samples(0x7ff8_0000_0000_0023, 0),
            samples(0x7ff8_0000_0000_0023, 0), samples(0x7ff8_0000_0000_0024, 0)];
        let labels: Vec<_> = (0..values.len()).map(|i| vec![("instance".into(), i.to_string())]).collect();
        let labels: Vec<_> = labels.iter().map(strs).collect();
        let refs: Vec<_> = labels.iter().zip(&values).map(|(labels, samples)|
            histogram_group::SeriesRef { labels, samples }).collect();
        let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
        let (data, ranges) = encoder.chunks(&refs).unwrap();
        assert_eq!(ranges[0], ranges[1]);
        assert_ne!(ranges[0], ranges[2]);
        assert_ne!(ranges[0], ranges[3]);
        assert_eq!(ranges[4], ranges[5]);
        assert_eq!(ranges[6], ranges[7]);
        assert_ne!(ranges[6], ranges[8]);
        assert_eq!(encoder.stats().shared_chunks, 3);
        for (ord, &(off, len)) in ranges.iter().enumerate() {
            assert_sample_bits(&decode_with_clock(&data[off as usize..(off + len) as usize], Some(ord), Some(bounds(&values[ord]))).unwrap(), &values[ord]);
        }
        let (off, len) = ranges[4];
        for (ord, decoded) in decode_many(&data[off as usize..(off + len) as usize], &[4,5], |ord| Some(bounds(&values[ord]))).unwrap() {
            assert_sample_bits(&decoded, &values[ord]);
        }
        // A reused encoder cannot keep references into the preceding object's output.
        let (again, again_ranges) = encoder.chunks(&refs).unwrap();
        assert_eq!(again, data);
        assert_eq!(again_ranges, ranges);
    }

    #[test]
    fn sharing_bounds_work_and_compares_bytes_after_hash_collisions() {
        let a = [0,1,2];
        let b = [0,3,4];
        let mut staged = test_staged(&a);
        let mut shares = ChunkShares::default();
        shares.ranges.insert(ChunkShares::key(&b, (0, 0)).unwrap(), (0, a.len() as u64, (0, 0)));
        assert_eq!(shares.place(&mut staged, &b, (0, 0)).unwrap(), (Some((3, 3)), (3, 3)));
        staged.append(Path::new(""), &b).unwrap();
        assert_eq!(shares.shared, 0);

        shares.ranges.clear();
        let hash = ChunkShares::key(&a, (0, 0)).unwrap();
        shares.ranges.insert(hash, (0,a.len() as u64, (0, 0)));
        let mut key = 0;
        while shares.ranges.len() < SHARE_MAX_ENTRIES {
            if key != hash { shares.ranges.insert(key, (0,a.len() as u64, (0, 0))); }
            key += 1;
        }
        let before = shares.ranges.len();
        assert!(shares.place(&mut staged, &b, (0, 0)).unwrap().0.is_some());
        staged.append(Path::new(""), &b).unwrap();
        assert_eq!(shares.ranges.len(), before);
        assert_eq!(shares.place(&mut staged, &a, (0, 0)).unwrap(), (None, (0, a.len() as u64)));
        assert_eq!(shares.shared, 1);
        let repeated = [b,b].concat();
        assert_eq!(shares.independent_cost(&mut staged, &repeated, &[0,3], &[3,3], &[(0,0);2]).unwrap(), 6);
        let large = vec![0; SHARE_MAX_BYTES + 1];
        assert_eq!(shares.place(&mut staged, &large, (0, 0)).unwrap().0, Some((staged.len(), large.len() as u64)));
        assert_eq!(shares.ranges.len(), before);
    }

    #[test]
    fn sharing_and_histogram_groups_preserve_object_ordinals() {
        let mut total = 0;
        let samples: Vec<_> = (0..128).map(|i| { total += (i * 47 + i * i * 13) % 101 + 1;
            Sample { t: i * 15, v: total as f64 } }).collect();
        let mut labels = vec![vec![("__name__".into(), "ordinary_a".into())]];
        let mut values = vec![(0..8).map(|i| Sample { t: i * 15, v: 1. }).collect::<Vec<_>>()];
        for (bucket, le) in ["0.01", "0.1", "1", "+Inf"].iter().enumerate() {
            labels.push(vec![("__name__".into(), "request_bucket".into()), ("le".into(), (*le).into())]);
            values.push(samples.iter().map(|s| Sample { t: s.t, v: s.v + (bucket * 10) as f64 }).collect());
        }
        labels.push(vec![("__name__".into(), "ordinary_b".into())]);
        values.push(values[0].clone());
        let labels: Vec<_> = labels.iter().map(strs).collect();
        let refs: Vec<_> = labels.iter().zip(&values).map(|(labels, samples)|
            histogram_group::SeriesRef { labels, samples }).collect();
        let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
        let (data, ranges) = encoder.chunks(&refs).unwrap();
        assert_eq!(encoder.stats().groups, 1);
        assert_eq!(ranges[0], ranges[5]);
        assert_eq!(ranges[1], ranges[4]);
        for (ord, &(off,len)) in ranges.iter().enumerate() {
            assert_sample_bits(&decode_with_clock(&data[off as usize..(off + len) as usize], Some(ord), Some(bounds(&values[ord]))).unwrap(), &values[ord]);
        }
    }

    #[test]
    fn identical_buckets_prefer_shared_independent_chunks() {
        let labels: Vec<_> = ["1", "2", "3", "+Inf"].iter().map(|le| vec![
            ("__name__".into(), "request_bucket".into()), ("le".into(), (*le).into())]).collect();
        let samples: Vec<_> = (0..128).map(|i| Sample { t: i * 15, v: 1. }).collect();
        let labels: Vec<_> = labels.iter().map(strs).collect();
        let refs: Vec<_> = labels.iter().map(|labels| histogram_group::SeriesRef { labels, samples: &samples }).collect();
        let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
        let (data,ranges) = encoder.chunks(&refs).unwrap();
        assert_eq!(encoder.stats().groups, 0);
        assert_eq!(encoder.stats().shared_chunks, 3);
        assert!(ranges.iter().all(|range| *range == ranges[0]));
        for (ord, decoded) in decode_many(&data, &[0,1,2,3], |_| Some(bounds(&samples))).unwrap() { assert!(ord < 4); assert_sample_bits(&decoded, &samples); }
    }

    #[test]
    fn clock_omission_keeps_histogram_read_amplification_admission_stable() {
        let mut random = 17u64;
        let mut total = 0;
        let base: Vec<_> = (0..60).map(|_| {
            random ^= random << 13; random ^= random >> 7; random ^= random << 17;
            total += (random % 11) as i64;
            total
        }).collect();
        let labels: Vec<_> = (0..8).map(|i| vec![("__name__".into(), "request_bucket".into()),
            ("le".into(), (i + 1).to_string())]).collect();
        let samples: Vec<Vec<_>> = (0..8).map(|bucket| base.iter().enumerate().map(|(i, value)| Sample {
            t: 1_790_856_000_000 + i as i64 * 15_000,
            v: if bucket == 0 { 0. } else { (*value + bucket * 10) as f64 },
        }).collect()).collect();
        let labels: Vec<_> = labels.iter().map(strs).collect();
        let refs: Vec<_> = labels.iter().zip(&samples).map(|(labels, samples)|
            histogram_group::SeriesRef { labels, samples }).collect();
        let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
        let full: Vec<_> = samples.iter().map(|s| encoder.encode_chunk(s).unwrap().len()).collect();
        let short: Vec<_> = samples.iter().map(|s| encoder.indexed_chunk(s, &mut payload::Hint::default()).unwrap().len()).collect();
        let (data, ranges) = encoder.chunks(&refs).unwrap();
        // Codec improvements can make independent chunks too small to admit a group.
        // The chosen layout must still bound each member's read amplification.
        assert!(full.iter().zip(&short).all(|(full, short)| full > short));
        for (ord, &(off, len)) in ranges.iter().enumerate() {
            assert!(len as usize <= full[ord] * histogram_group::MAX_GROUP_SERIES);
            if data[off as usize] == 0 { assert_eq!(len as usize, full[ord]); }
            else { assert_eq!(data[off as usize], 1); assert_eq!(ranges[ord], ranges[0]); }
        }
        for (ord, &(off, len)) in ranges.iter().enumerate() {
            let decoded = decode(&data[off as usize..(off + len) as usize], Some(ord)).unwrap();
            assert_sample_bits(&decoded, &samples[ord]);
        }
        let mut ungrouped = MetricsEncoder::new(MetricsWriteOptions { histogram_groups: false, ..Default::default() }).unwrap();
        let (data, ranges) = ungrouped.chunks(&refs).unwrap();
        for (ord, &(off, len)) in ranges.iter().enumerate() {
            assert_eq!(data[off as usize], 0);
            assert_eq!(len as usize, full[ord]);
            assert_sample_bits(&decode(&data[off as usize..(off + len) as usize], None).unwrap(), &samples[ord]);
        }
        assert_eq!(ungrouped.stats().indexed_grid_chunks, 0);
    }

    #[test]
    fn rejected_group_streams_independent_chunks_with_nonmonotonic_ranges() {
        let labels = [
            vec![("__name__".into(), "request_bucket".into()), ("le".into(), "10".into())],
            vec![("__name__".into(), "request_bucket".into()), ("le".into(), "2".into())],
            vec![("__name__".into(), "temperature".into())],
        ];
        // Numeric bucket order differs from object order; decreasing counts reject grouping.
        let samples: Vec<Vec<Sample>> = [1., 2., 12.345].into_iter().map(|v|
            (0..4).map(|i| Sample { t: i * 15000, v }).collect()).collect();
        let labels: Vec<_> = labels.iter().map(strs).collect();
        let refs: Vec<_> = labels.iter().zip(&samples).map(|(labels, samples)|
            histogram_group::SeriesRef { labels, samples }).collect();
        let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
        let (bytes, ranges) = encoder.chunks(&refs).unwrap();
        assert_eq!(encoder.stats().groups, 0);
        assert!(ranges[1].0 < ranges[0].0 && ranges[0].0 < ranges[2].0);
        for (ord, &(off, len)) in ranges.iter().enumerate() {
            assert_eq!(decode_with_clock(&bytes[off as usize..(off + len) as usize], Some(ord), Some(bounds(&samples[ord]))).unwrap(), samples[ord]);
        }
    
    }
}
