//! Prometheus remote-write receiver: snappy block decompression, a minimal protobuf
//! wire decoder, and the 1.0 (`prometheus.WriteRequest`) and 2.0
//! (`io.prometheus.write.v2.Request`) schemas. Histograms and exemplars are counted
//! and dropped; samples go through `UnifiedDb::append_metrics` like the text path.

use crate::metrics::{Sample, SeriesData};
use crate::db::UnifiedDb;
use std::io::Write;

/// Decoded-size cap; the declared length is checked before allocating.
pub const MAX_DECODED: usize = 64 << 20;
/// Memory-budget credit taken per reservation while decoding labels.
const DECODE_CREDIT_CHUNK: u64 = 256 << 10;

/// Decodes the snappy block format (not the framed stream format).
pub fn snappy_decode(src: &[u8], max_len: usize) -> Result<Vec<u8>, String> {
    snappy_decode_budgeted(src, max_len, &crate::resources::Budget::new(max_len as u64)).map(|(bytes, _charge)| bytes)
}

pub(crate) fn snappy_decode_budgeted(src: &[u8], max_len: usize, budget: &std::sync::Arc<crate::resources::Budget>) -> Result<(Vec<u8>, crate::resources::Reservation), String> {
    let mut p = 0usize;
    let mut want = 0u64;
    for shift in (0..35).step_by(7) {
        let b = *src.get(p).ok_or("snappy: truncated length")?;
        p += 1;
        want |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            break;
        }
        if shift == 28 {
            return Err("snappy: length varint too long".into());
        }
    }
    if want > u64::from(u32::MAX) || want as usize > max_len {
        return Err(format!("snappy: declared length {want} exceeds limit {max_len}"));
    }
    let want = want as usize;
    // A copy op expands at most ~22x. Reject impossible declarations before reserving.
    if want > src.len().saturating_mul(24) {
        return Err("snappy: declared length exceeds possible expansion".into());
    }
    let charge = budget.reserve(want as u64).map_err(|e| format!("resource exhausted: snappy output: {e}"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(want).map_err(|e| format!("resource exhausted: snappy output: {e}"))?;
    let le = |p: usize, n: usize| -> Result<usize, String> {
        let b = src.get(p..p + n).ok_or("snappy: truncated tag")?;
        Ok(b.iter().rev().fold(0usize, |a, &x| (a << 8) | x as usize))
    };
    while p < src.len() {
        let tag = src[p];
        p += 1;
        let (len, off) = match tag & 3 {
            0 => {
                let mut len = (tag >> 2) as usize;
                if len >= 60 {
                    let n = len - 59;
                    len = le(p, n)?;
                    p += n;
                }
                let len = len + 1;
                let lit = src.get(p..p.saturating_add(len)).ok_or("snappy: literal past end of input")?;
                if out.len() + len > want {
                    return Err("snappy: output exceeds declared length".into());
                }
                out.extend_from_slice(lit);
                p += len;
                continue;
            }
            1 => {
                let off = (((tag >> 5) as usize) << 8) | le(p, 1)?;
                p += 1;
                (4 + ((tag >> 2) & 7) as usize, off)
            }
            2 => {
                let off = le(p, 2)?;
                p += 2;
                ((tag >> 2) as usize + 1, off)
            }
            _ => {
                let off = le(p, 4)?;
                p += 4;
                ((tag >> 2) as usize + 1, off)
            }
        };
        if off == 0 || off > out.len() {
            return Err(format!("snappy: bad copy offset {off} at output {}", out.len()));
        }
        if out.len() + len > want {
            return Err("snappy: output exceeds declared length".into());
        }
        let start = out.len() - off;
        if off >= len {
            out.extend_from_within(start..start + len);
        } else {
            // Overlapping copy repeats the last `off` bytes.
            for i in 0..len {
                out.push(out[start + i]);
            }
        }
    }
    if out.len() != want {
        return Err(format!("snappy: decoded {} bytes, declared {want}", out.len()));
    }
    Ok((out, charge))
}

pub(crate) enum Field<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32,
}

/// Protobuf wire reader over one message's bytes.
pub(crate) struct Pb<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Pb<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }

    #[inline(always)]
    fn varint(&mut self) -> Result<u64, String> {
        // Lengths and tags are almost always one byte.
        if let Some(&b) = self.b.get(self.p).filter(|&&b| b < 0x80) {
            self.p += 1;
            return Ok(u64::from(b));
        }
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.b.get(self.p).ok_or("protobuf: truncated varint")?;
            self.p += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("protobuf: varint too long".into())
    }

    #[inline(always)]
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.b.get(self.p..self.p.saturating_add(n)).ok_or("protobuf: field past end of message")?;
        self.p += n;
        Ok(s)
    }

    #[inline(always)]
    pub(crate) fn next(&mut self) -> Result<Option<(u64, Field<'a>)>, String> {
        if self.p >= self.b.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let f = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => Field::Fixed64(u64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            2 => {
                let n = self.varint()? as usize;
                Field::Bytes(self.take(n)?)
            }
            5 => {
                self.take(4)?;
                Field::Fixed32
            }
            w => return Err(format!("protobuf: unsupported wire type {w}")),
        };
        Ok(Some((key >> 3, f)))
    }
}

/// Sample message, identical in 1.0 and 2.0: `value` 1 (double), `timestamp` 2 (int64 ms).
#[inline(always)]
fn decode_sample(b: &[u8]) -> Result<Sample, String> {
    // Senders write value then timestamp; anything else takes the generic reader.
    if let Some((0x09, rest)) = b.split_first() {
        if let Some((value, rest)) = rest.split_first_chunk::<8>() {
            if let Some((0x10, rest)) = rest.split_first() {
                // Contemporary Unix milliseconds occupy six protobuf bytes. The message
                // boundary gives the length, so all continuation bits can be checked together.
                if let [a, b, c, d, e, f] = *rest
                    && (a & b & c & d & e) >= 128 && f < 128 {
                    let t = u64::from(a & 127) | u64::from(b & 127) << 7
                        | u64::from(c & 127) << 14 | u64::from(d & 127) << 21
                        | u64::from(e & 127) << 28 | u64::from(f) << 35;
                    return Ok(Sample { t: t as i64, v: f64::from_le_bytes(*value) });
                }
                let mut pb = Pb::new(rest);
                if let (Ok(t), true) = (pb.varint(), pb.p == rest.len()) {
                    return Ok(Sample { t: t as i64, v: f64::from_le_bytes(*value) });
                }
            }
        }
    }
    let (mut t, mut v) = (0i64, 0f64);
    let mut pb = Pb::new(b);
    while let Some((num, f)) = pb.next()? {
        match (num, f) {
            (1, Field::Fixed64(x)) => v = f64::from_bits(x),
            (2, Field::Varint(x)) => t = x as i64,
            _ => {}
        }
    }
    Ok(Sample { t, v })
}

/// Grows vectors against the memory budget before each allocation.
struct Grow<'a>(&'a mut dyn FnMut(usize) -> Result<(), String>);

impl Grow<'_> {
    fn push<T>(&mut self, v: &mut Vec<T>, x: T) -> Result<(), String> {
        if v.len() == v.capacity() {
            let add = v.capacity().max(64);
            (self.0)(add * std::mem::size_of::<T>())?;
            v.try_reserve_exact(add).map_err(|e| format!("resource exhausted: remote-write decoding: {e}"))?;
        }
        v.push(x);
        Ok(())
    }
}

/// Byte ranges of one label in `Batch::raw`: name start, name end, value start, value end.
type LabelRange = [u32; 4];

/// One series of a decoded request: `key` is its canonical `metrics::pack_labels` bytes, a
/// span of `Batch::raw` when the labels arrived in that form and of `Batch::keys` otherwise;
/// `hash` is their `series_hash`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeriesRef {
    samples: (u32, u32),
    key: (u32, u32),
    key_in_raw: bool,
    pub hash: u64,
}

/// A decoded remote-write request: canonical label keys, samples and the raw body it was
/// decoded from, so appending a known series costs a hash probe and no allocation. UTF-8 is
/// validated here.
#[derive(Default)]
pub struct Batch {
    raw: Vec<u8>,
    keys: Vec<u8>,
    series: Vec<SeriesRef>,
    samples: Vec<Sample>,
    pub histograms: usize,
    pub exemplars: usize,
}

impl Batch {
    pub fn samples(&self) -> usize { self.samples.len() }
    pub(crate) fn series(&self) -> &[SeriesRef] { &self.series }
    pub(crate) fn samples_of(&self, s: &SeriesRef) -> &[Sample] { &self.samples[s.samples.0 as usize..s.samples.1 as usize] }
    pub(crate) fn key_of(&self, s: &SeriesRef) -> &[u8] {
        let b = if s.key_in_raw { &self.raw } else { &self.keys };
        &b[s.key.0 as usize..s.key.1 as usize]
    }
    pub(crate) fn labels_of(&self, s: &SeriesRef) -> impl Iterator<Item = (&[u8], &[u8])> {
        crate::metrics::unpack_labels(self.key_of(s))
    }
    pub(crate) fn owned_labels(&self, s: &SeriesRef) -> Vec<(String, String)> {
        let text = |b: &[u8]| crate::metrics::label_text(b).to_owned();
        self.labels_of(s).map(|(k, v)| (text(k), text(v))).collect()
    }
    pub fn to_series_data(&self) -> Vec<SeriesData> {
        self.series.iter().map(|s| SeriesData { labels: self.owned_labels(s), samples: self.samples_of(s).to_vec() }).collect()
    }
}

/// How a series' label bytes get UTF-8 checked.
enum Utf8 {
    /// The label fields were contiguous on the wire: one check over the span. Every field
    /// header ends in an ASCII byte, so a valid span means every string is valid.
    Span(usize, usize),
    Each,
    Done,
}

struct Parser<'g, 'r> {
    grow: Grow<'g>,
    /// The current series' labels; the key is built from them unless the wire span serves.
    labels: Vec<LabelRange>,
    series: Vec<SeriesRef>,
    samples: Vec<Sample>,
    keys: Vec<u8>,
    base: usize,
    raw: &'r [u8],
}

impl Parser<'_, '_> {
    fn range(&self, name: &[u8], value: &[u8]) -> LabelRange {
        let off = |s: &[u8]| (s.as_ptr() as usize - self.base) as u32;
        [off(name), off(name) + name.len() as u32, off(value), off(value) + value.len() as u32]
    }

    fn name(&self, r: &LabelRange) -> &[u8] { &self.raw[r[0] as usize..r[1] as usize] }
    fn value(&self, r: &LabelRange) -> &[u8] { &self.raw[r[2] as usize..r[3] as usize] }

    /// Records the series. `canonical` is a wire span already in key form (labels sorted,
    /// contiguous, minimally encoded) and serves as the key in place; otherwise the scratch
    /// labels are canonicalized and packed. `sorted` says they arrived in strict name order.
    fn finish(&mut self, sorted: bool, canonical: Option<(usize, usize)>, utf8: Utf8, samples: (usize, usize)) -> Result<(), String> {
        if !sorted {
            let raw = self.raw;
            let (name, value) = (|r: &LabelRange| &raw[r[0] as usize..r[1] as usize], |r: &LabelRange| &raw[r[2] as usize..r[3] as usize]);
            self.labels.sort_by(|a, b| name(a).cmp(name(b)).then_with(|| value(a).cmp(value(b))));
            self.labels.dedup_by(|b, a| name(a) == name(b));
        }
        let each = |p: &Self| p.labels.iter().try_for_each(|r| {
            std::str::from_utf8(p.name(r)).and(std::str::from_utf8(p.value(r))).map(drop).map_err(|_| "protobuf: label is not UTF-8".to_string())
        });
        match utf8 {
            Utf8::Span(s, e) if is_utf8(&self.raw[s..e]) => {}
            Utf8::Done => {}
            _ => each(self)?,
        }
        let key = match canonical {
            Some((s, e)) => (s, e),
            None => {
                let need: usize = self.labels.iter().map(|r| (r[1] - r[0] + r[3] - r[2]) as usize + 12).sum();
                if self.keys.len() + need > self.keys.capacity() {
                    let add = need.max(self.keys.capacity());
                    (self.grow.0)(add)?;
                    self.keys.try_reserve_exact(add).map_err(|e| format!("resource exhausted: remote-write decoding: {e}"))?;
                }
                let (k0, raw) = (self.keys.len(), self.raw);
                crate::metrics::pack_labels(&mut self.keys, self.labels.iter()
                    .map(|r| (&raw[r[0] as usize..r[1] as usize], &raw[r[2] as usize..r[3] as usize])));
                (k0, self.keys.len())
            }
        };
        let bytes = if canonical.is_some() { &self.raw[key.0..key.1] } else { &self.keys[key.0..key.1] };
        let hash = crate::metrics::series_hash(bytes);
        let s = SeriesRef { samples: (samples.0 as u32, samples.1 as u32), key: (key.0 as u32, key.1 as u32), key_in_raw: canonical.is_some(), hash };
        self.grow.push(&mut self.series, s)
    }
}

/// Label message: `name` 1, `value` 2. The flag says the bytes are exactly name then value
/// with minimal lengths, the canonical key form.
#[inline(always)]
fn decode_label(b: &[u8]) -> Result<(&[u8], &[u8], bool), String> {
    if let Some((name, rest)) = exact_bytes(b, 0x0a) {
        if let Some((value, rest)) = exact_bytes(rest, 0x12) {
            if rest.is_empty() { return Ok((name, value, true)); }
        }
    }
    let (mut name, mut value): (&[u8], &[u8]) = (&[], &[]);
    let mut lp = Pb::new(b);
    while let Some((n, f)) = lp.next()? {
        match (n, f) {
            (1, Field::Bytes(s)) => name = s,
            (2, Field::Bytes(s)) => value = s,
            _ => {}
        }
    }
    Ok((name, value, false))
}

/// Whether the varint in `b[..end]` has no spare bytes: one byte, or a nonzero last one.
#[inline(always)]
fn minimal_varint(b: &[u8], end: usize) -> bool { end == 1 || b[end - 1] != 0 }

/// `tag`, a minimal length varint and that many bytes; then the rest.
#[inline(always)]
fn exact_bytes(b: &[u8], tag: u8) -> Option<(&[u8], &[u8])> {
    let (&t, rest) = b.split_first()?;
    if t != tag { return None; }
    let mut pb = Pb::new(rest);
    let n = pb.varint().ok()? as usize;
    if !minimal_varint(rest, pb.p) { return None; }
    rest[pb.p..].split_at_checked(n)
}

fn parse(raw: Vec<u8>, v2: bool, reserve: &mut dyn FnMut(usize) -> Result<(), String>) -> Result<Batch, String> {
    if raw.len() > u32::MAX as usize { return Err("protobuf: request exceeds 4 GiB".into()); }
    let mut p = Parser { grow: Grow(reserve), labels: Vec::new(), series: Vec::new(), samples: Vec::new(),
        keys: Vec::new(), base: raw.as_ptr() as usize, raw: &raw };
    let (histograms, exemplars) = if v2 { parse_v2(&mut p)? } else { parse_v1(&mut p)? };
    let Parser { keys, series, samples, .. } = p;
    Ok(Batch { raw, keys, series, samples, histograms, exemplars })
}

/// Whether `b` is UTF-8, checking 8 bytes per step for the usual all-ASCII labels.
#[inline(always)]
fn is_utf8(b: &[u8]) -> bool {
    let (words, rest) = b.as_chunks::<8>();
    let high = words.iter().fold(0, |acc, w| acc | u64::from_ne_bytes(*w)) | rest.iter().fold(0, |acc, &x| acc | u64::from(x));
    high & 0x8080_8080_8080_8080 == 0 || std::str::from_utf8(b).is_ok()
}

/// The shape senders write: labels first, each `0a L 0a n name 12 v value` with one-byte
/// lengths, nonempty and in strict name order, then only samples. Such labels are already
/// the canonical key, so they need no per-label bookkeeping. Returns the end of the label
/// span, checked as UTF-8, with the samples appended; None, samples untouched, otherwise.
#[inline(always)]
fn canonical_v1(p: &mut Parser, ts: &[u8]) -> Result<Option<usize>, String> {
    let (s0, mut at) = (p.samples.len(), 0);
    let mut prev: &[u8] = &[];
    while let [0x0a, l, ..] = ts[at..] {
        let lb = match ts.get(at + 2..at + 2 + l as usize) { Some(lb) if l < 0x80 => lb, _ => return Ok(None) };
        let &[0x0a, n, ref rest @ ..] = lb else { return Ok(None) };
        let Some((name, [0x12, v, value @ ..])) = rest.split_at_checked(n as usize) else { return Ok(None) };
        // Names usually differ in their first byte; that settles the order without memcmp.
        let ordered = match (name.first(), prev.first()) { (Some(a), Some(b)) if a != b => a > b, _ => name > prev };
        if n >= 0x80 || *v == 0 || value.len() != *v as usize || !ordered || name.is_empty() { return Ok(None); }
        prev = name;
        at += 2 + l as usize;
    }
    let labels = at;
    if labels == 0 || !is_utf8(&ts[..labels]) { return Ok(None); }
    while let [0x12, l, ..] = ts[at..] {
        let Some(sb) = ts.get(at + 2..at + 2 + l as usize).filter(|_| l < 0x80) else { break };
        let s = decode_sample(sb)?;
        p.grow.push(&mut p.samples, s)?;
        at += 2 + l as usize;
    }
    if at != ts.len() {
        p.samples.truncate(s0);
        return Ok(None);
    }
    Ok(Some(labels))
}

/// 1.0 `prometheus.WriteRequest`; `metadata` (3) is skipped. Returns (histograms, exemplars).
fn parse_v1(p: &mut Parser) -> Result<(usize, usize), String> {
    let (mut histograms, mut exemplars) = (0, 0);
    let mut req = Pb::new(p.raw);
    while let Some((num, f)) = req.next()? {
        let (1, Field::Bytes(ts)) = (num, f) else { continue };
        let s0 = p.samples.len();
        if let Some(end) = canonical_v1(p, ts)? {
            if p.samples.len() == s0 { continue; }
            let start = ts.as_ptr() as usize - p.base;
            p.finish(true, Some((start, start + end)), Utf8::Done, (s0, p.samples.len()))?;
            continue;
        }
        p.labels.clear();
        let (mut span, mut contiguous, mut sorted, mut canonical) = (None, true, true, true);
        let mut pb = Pb::new(ts);
        let mut start = 0;
        while let Some((num, f)) = pb.next()? {
            match (num, f) {
                (1, Field::Bytes(lb)) => {
                    let (name, value, exact) = decode_label(lb)?;
                    canonical &= exact && ts[start] == 0x0a && minimal_varint(&ts[start + 1..], pb.p - start - 1 - lb.len());
                    let field = (ts.as_ptr() as usize - p.base + start, ts.as_ptr() as usize - p.base + pb.p);
                    match &mut span {
                        None => span = Some(field),
                        Some((_, end)) => { contiguous &= *end == field.0; *end = field.1; }
                    }
                    if value.is_empty() {
                        canonical = false; // an empty value is no label: the wire span is not the key
                    } else {
                        sorted &= p.labels.last().is_none_or(|last| p.name(last) < name);
                        let r = p.range(name, value);
                        p.grow.push(&mut p.labels, r)?;
                    }
                }
                (2, Field::Bytes(sb)) => { let s = decode_sample(sb)?; p.grow.push(&mut p.samples, s)?; }
                (3, Field::Bytes(_)) => exemplars += 1,
                (4, Field::Bytes(_)) => histograms += 1,
                _ => {}
            }
            start = pb.p;
        }
        if p.samples.len() == s0 { continue; }
        let utf8 = match span { Some((s, e)) if contiguous => Utf8::Span(s, e), _ => Utf8::Each };
        let key = match span { Some(se) if contiguous && sorted && canonical => Some(se), _ => None };
        p.finish(sorted, key, utf8, (s0, p.samples.len()))?;
    }
    Ok((histograms, exemplars))
}

/// 2.0 `io.prometheus.write.v2.Request`: labels are pairs of indexes into `symbols` (4).
fn parse_v2(p: &mut Parser) -> Result<(usize, usize), String> {
    // Symbols may follow timeseries on the wire, so collect both before resolving.
    let mut symbols: Vec<&[u8]> = Vec::new();
    let mut series: Vec<&[u8]> = Vec::new();
    let mut req = Pb::new(p.raw);
    while let Some((num, f)) = req.next()? {
        match (num, f) {
            (4, Field::Bytes(s)) => {
                std::str::from_utf8(s).map_err(|_| "protobuf: symbol is not UTF-8".to_string())?;
                p.grow.push(&mut symbols, s)?;
            }
            (5, Field::Bytes(s)) => p.grow.push(&mut series, s)?,
            _ => {}
        }
    }
    let (mut histograms, mut exemplars) = (0, 0);
    let mut refs: Vec<u64> = Vec::new();
    for ts in series {
        let s0 = p.samples.len();
        p.labels.clear();
        refs.clear();
        let mut pb = Pb::new(ts);
        while let Some((num, f)) = pb.next()? {
            match (num, f) {
                (1, Field::Bytes(packed)) => {
                    let mut rp = Pb::new(packed);
                    while rp.p < packed.len() { let r = rp.varint()?; p.grow.push(&mut refs, r)?; }
                }
                (1, Field::Varint(r)) => p.grow.push(&mut refs, r)?,
                (2, Field::Bytes(sb)) => { let s = decode_sample(sb)?; p.grow.push(&mut p.samples, s)?; }
                (3, Field::Bytes(_)) => histograms += 1,
                (4, Field::Bytes(_)) => exemplars += 1,
                _ => {}
            }
        }
        if refs.len() % 2 != 0 {
            return Err("protobuf: odd labels_refs length".into());
        }
        let mut sorted = true;
        for pair in refs.chunks_exact(2) {
            let name = *symbols.get(pair[0] as usize).ok_or("protobuf: name symbol out of range")?;
            let value = *symbols.get(pair[1] as usize).ok_or("protobuf: value symbol out of range")?;
            if value.is_empty() { continue; }
            sorted &= p.labels.last().is_none_or(|last| p.name(last) < name);
            let r = p.range(name, value);
            p.grow.push(&mut p.labels, r)?;
        }
        if p.samples.len() == s0 { continue; }
        p.finish(sorted, None, Utf8::Done, (s0, p.samples.len()))?;
    }
    Ok((histograms, exemplars))
}

/// Decodes a 1.0 `prometheus.WriteRequest` without memory accounting (tests, tools).
pub fn decode_v1(buf: &[u8]) -> Result<Batch, String> {
    parse(buf.to_vec(), false, &mut |_| Ok(()))
}

/// Decodes a 2.0 `io.prometheus.write.v2.Request` without memory accounting.
pub fn decode_v2(buf: &[u8]) -> Result<Batch, String> {
    parse(buf.to_vec(), true, &mut |_| Ok(()))
}

/// Encodes series as an uncompressed 1.0 `WriteRequest`: the WAL and head representation
/// for samples that did not arrive as remote-write (text exposition, tests).
pub fn encode_v1(series: &[SeriesData]) -> Vec<u8> {
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 { out.push(v as u8 | 0x80); v >>= 7; }
        out.push(v as u8);
    }
    fn bytes_field(out: &mut Vec<u8>, num: u8, b: &[u8]) {
        out.push(num << 3 | 2);
        varint(out, b.len() as u64);
        out.extend_from_slice(b);
    }
    let (mut out, mut ts, mut item) = (Vec::new(), Vec::new(), Vec::new());
    for s in series {
        ts.clear();
        for (k, v) in &s.labels {
            item.clear();
            bytes_field(&mut item, 1, k.as_bytes());
            bytes_field(&mut item, 2, v.as_bytes());
            bytes_field(&mut ts, 1, &item);
        }
        for smp in &s.samples {
            item.clear();
            item.push(1 << 3 | 1);
            item.extend_from_slice(&smp.v.to_bits().to_le_bytes());
            item.push(2 << 3);
            varint(&mut item, smp.t as u64);
            bytes_field(&mut ts, 2, &item);
        }
        bytes_field(&mut out, 1, &ts);
    }
    out
}

/// Metrics WAL record: magic, flags (bit 0 snappy, bit 1 2.0 schema), then the request body.
pub const WAL_MAGIC: &[u8; 4] = b"TMR1";
pub const FLAG_SNAPPY: u8 = 1;
pub const FLAG_V2: u8 = 2;

pub fn is_wal_record(payload: &[u8]) -> bool { payload.starts_with(WAL_MAGIC) }

/// Decodes a request body under `memory`, taking credit in chunks: the budget counter is
/// shared by every decoder thread and charging it per label made it the hottest cache line.
pub(crate) fn decode_body(body: &[u8], flags: u8, memory: &std::sync::Arc<crate::resources::Budget>) -> Result<(Batch, crate::resources::Reservation), String> {
    let mut charge = memory.reserve(0).expect("zero reservation");
    let raw = if flags & FLAG_SNAPPY != 0 {
        let (raw, c) = snappy_decode_budgeted(body, MAX_DECODED, memory)?;
        charge.absorb(c);
        raw
    } else {
        charge.absorb(memory.reserve_reclaiming(body.len() as u64).map_err(|e| format!("resource exhausted: remote-write decoding: {e}"))?);
        body.to_vec()
    };
    let batch = parse_budgeted(raw, flags & FLAG_V2 != 0, memory, &mut charge)?;
    Ok((batch, charge))
}

fn parse_budgeted(raw: Vec<u8>, v2: bool, memory: &std::sync::Arc<crate::resources::Budget>, charge: &mut crate::resources::Reservation) -> Result<Batch, String> {
    let mut credit = 0u64;
    parse(raw, v2, &mut |bytes: usize| {
        let bytes = bytes as u64;
        if bytes > credit {
            let c = memory.reserve_reclaiming(bytes.max(DECODE_CREDIT_CHUNK))
                .or_else(|_| memory.reserve_reclaiming(bytes))
                .map_err(|e| format!("resource exhausted: remote-write decoding: {e}"))?;
            credit += c.bytes();
            charge.absorb(c);
        }
        credit -= bytes;
        Ok(())
    })
}

/// Bounds concurrent decoders to the cores available. Extra runnable decoders only preempt
/// the thread whose fdatasync completion every queued writer is waiting on.
struct DecodeGate { free: std::sync::Mutex<usize>, released: std::sync::Condvar }

struct DecodePermit(&'static DecodeGate);

impl Drop for DecodePermit {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap() += 1;
        self.0.released.notify_one();
    }
}

fn decode_permit() -> DecodePermit {
    static GATE: std::sync::OnceLock<DecodeGate> = std::sync::OnceLock::new();
    let gate = GATE.get_or_init(|| DecodeGate {
        free: std::sync::Mutex::new(crate::query_parallel::processors()),
        released: std::sync::Condvar::new(),
    });
    let mut free = gate.free.lock().unwrap();
    while *free == 0 { free = gate.released.wait(free).unwrap(); }
    *free -= 1;
    DecodePermit(gate)
}

/// Replays one WAL record written by `handle_with_budget` or `UnifiedDb::append_metrics`.
pub(crate) fn replay(db: &UnifiedDb, tenant: &str, payload: &[u8]) -> Result<(), String> {
    let (flags, body) = payload.get(4..).and_then(|p| p.split_first()).ok_or("truncated metrics WAL record")?;
    let (batch, _charge) = decode_body(body, *flags, &db.memory_budget())?;
    db.append_metrics_batch(tenant, &batch, *flags, body)
}

/// True when a `POST /api/v1/write` should be handled as remote-write rather than text/JSON.
pub fn is_remote_write(content_type: &str, content_encoding: &str) -> bool {
    content_type.to_ascii_lowercase().contains("protobuf") || content_encoding.trim().eq_ignore_ascii_case("snappy")
}

pub struct RwResp {
    pub status: u16,
    pub body: String,
    pub samples: usize,
    pub histograms: usize,
    pub exemplars: usize,
    _charges: Option<(crate::resources::Reservation, crate::resources::Reservation)>,
}

/// Decodes and appends one remote-write request. 4xx for bad input (senders do not
/// retry those), 5xx for store failures (senders retry).
pub fn handle(db: &UnifiedDb, tenant: &str, query_str: &str, content_type: &str, content_encoding: &str, body: &[u8]) -> RwResp {
    handle_with_budget(db, tenant, query_str, content_type, content_encoding, body, &crate::resources::Budget::child(db.memory_budget(), MAX_DECODED as u64))
}

pub(crate) fn handle_with_budget(db: &UnifiedDb, tenant: &str, query_str: &str, content_type: &str, content_encoding: &str, body: &[u8], budget: &std::sync::Arc<crate::resources::Budget>) -> RwResp {
    let err = |status: u16, msg: String| RwResp { status, body: msg, samples: 0, histograms: 0, exemplars: 0, _charges: None };
    let mut parts = content_type.split(';');
    let base = parts.next().unwrap_or("").trim();
    if !base.is_empty() && !base.eq_ignore_ascii_case("application/x-protobuf") {
        return err(415, format!("unsupported content type {content_type:?}"));
    }
    let proto = parts
        .filter_map(|p| p.split_once('='))
        .find(|(k, _)| k.trim().eq_ignore_ascii_case("proto"))
        .map(|(_, v)| v.trim().trim_matches('"'))
        .unwrap_or("prometheus.WriteRequest");
    let v2 = match proto {
        "prometheus.WriteRequest" => false,
        "io.prometheus.write.v2.Request" => true,
        other => return err(415, format!("unsupported remote-write proto {other:?}")),
    };
    if !content_encoding.trim().eq_ignore_ascii_case("snappy") {
        return err(415, format!("remote-write requires Content-Encoding: snappy, got {content_encoding:?}"));
    }
    let memory = db.memory_budget();
    let mut charge = memory.reserve(0).expect("zero reservation");
    let permit = decode_permit();
    let decoded = snappy_decode_budgeted(body, MAX_DECODED, budget)
        .and_then(|(raw, raw_charge)| parse_budgeted(raw, v2, &memory, &mut charge).map(|b| (b, raw_charge)));
    drop(permit);
    let (batch, raw_charge) = match decoded {
        Ok(d) => d,
        Err(e) => return err(exhausted_status(&e).unwrap_or(400), e),
    };
    let flags = FLAG_SNAPPY | if v2 { FLAG_V2 } else { 0 };
    let stored = db.append_metrics_batch(tenant, &batch, flags, body).and_then(|_| {
        if query_str.contains("flush=true") || query_str.contains("flush=1") {
            db.flush_metrics(tenant)?;
        }
        Ok(())
    });
    match stored {
        Ok(()) => RwResp { status: 204, body: String::new(), samples: batch.samples(), histograms: batch.histograms,
            exemplars: batch.exemplars, _charges: Some((charge, raw_charge)) },
        Err(e) => err(exhausted_status(&e).unwrap_or(500), e),
    }
}

/// Admission refusals are retryable (503) unless the batch exceeds a fixed limit (413).
pub(crate) fn exhausted_status(e: &str) -> Option<u16> {
    e.starts_with("resource exhausted:").then(|| if e.ends_with("split batch") { 413 } else { 503 })
}

/// Writes the response with the 2.0 written-stats headers; 1.0 senders ignore them.
/// Histograms and exemplars are not stored, so they are reported as dropped.
pub fn write_http(w: &mut impl Write, r: &RwResp, keep: bool) -> Result<(), String> {
    let reason = match r.status {
        204 => "No Content",
        400 => "Bad Request",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {} {reason}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\
         X-Prometheus-Remote-Write-Samples-Written: {}\r\n\
         X-Prometheus-Remote-Write-Histograms-Written: 0\r\n\
         X-Prometheus-Remote-Write-Exemplars-Written: 0\r\n\
         X-Pika-Dropped-Histograms: {}\r\nX-Pika-Dropped-Exemplars: {}\r\n{}{}\r\n",
        r.status,
        r.body.len(),
        r.samples,
        r.histograms,
        r.exemplars,
        crate::server::retry_after(r.status),
        crate::server::connection_header(keep),
    );
    w.write_all(head.as_bytes())
        .and_then(|_| w.write_all(r.body.as_bytes()))
        .and_then(|_| w.flush())
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemBucket;
    use std::io::Read;
    use std::sync::Arc;

    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn bytes_field(out: &mut Vec<u8>, num: u64, b: &[u8]) {
        varint(out, num << 3 | 2);
        varint(out, b.len() as u64);
        out.extend_from_slice(b);
    }
    fn sample(v: f64, t: i64) -> Vec<u8> {
        let mut s = vec![0x09];
        s.extend_from_slice(&v.to_bits().to_le_bytes());
        varint(&mut s, 2 << 3);
        varint(&mut s, t as u64);
        s
    }
    fn series_v1(labels: &[(&str, &str)], samples: &[(f64, i64)], histograms: usize) -> Vec<u8> {
        let mut ts = Vec::new();
        for (k, v) in labels {
            let mut l = Vec::new();
            bytes_field(&mut l, 1, k.as_bytes());
            bytes_field(&mut l, 2, v.as_bytes());
            bytes_field(&mut ts, 1, &l);
        }
        for &(v, t) in samples {
            bytes_field(&mut ts, 2, &sample(v, t));
        }
        for _ in 0..histograms {
            bytes_field(&mut ts, 4, &[0x08, 0x01]);
        }
        ts
    }
    fn write_request_v1() -> Vec<u8> {
        let mut req = Vec::new();
        let a = series_v1(&[("__name__", "rw_up"), ("job", "a")], &[(1.0, 1_700_000_000_000), (2.5, 1_700_000_015_000)], 0);
        let b = series_v1(&[("__name__", "rw_temp"), ("job", "b")], &[(-3.25, 1_700_000_000_000)], 1);
        bytes_field(&mut req, 1, &a);
        bytes_field(&mut req, 3, b"\x08\x01metadata-skipped");
        bytes_field(&mut req, 1, &b);
        req
    }
    /// Snappy encoder that only emits literals; exercises the decoder's literal path at every length.
    fn snappy_literal(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(&mut out, raw.len() as u64);
        for chunk in raw.chunks(70_000) {
            let n = chunk.len() - 1;
            if n < 60 {
                out.push((n as u8) << 2);
            } else if n < 256 {
                out.extend_from_slice(&[60 << 2, n as u8]);
            } else {
                out.extend_from_slice(&[62 << 2, n as u8, (n >> 8) as u8, (n >> 16) as u8]);
            }
            out.extend_from_slice(chunk);
        }
        out
    }

    #[test]
    fn store_refusals_map_to_retry_or_too_large() {
        let dir = std::env::temp_dir().join(format!("rw-status-{}", std::process::id()));
        let wal = crate::storage::SegmentedWal::open(&dir).unwrap();
        let too_large = wal.append(1, "t", &vec![0; 64 << 20]).unwrap_err().to_string();
        assert_eq!(exhausted_status(&too_large), Some(413), "{too_large}");
        assert_eq!(exhausted_status("resource exhausted: ingest head budget is full"), Some(503));
        assert_eq!(exhausted_status("storage I/O error: disk full"), None);
        drop(wal);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn remote_write_decode_admission_precedes_head_mutation() {
        let dir = std::env::temp_dir().join(format!("rw-budget-{}", std::process::id()));
        let body = snappy_literal(&write_request_v1());
        let cfg = crate::storage::EngineConfig::default().with_memory_limit(256);
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), &dir, cfg, 0).unwrap();
        let memory = db.memory_budget();
        let response = handle_with_budget(&db, "t", "", "application/x-protobuf", "snappy", &body, &crate::resources::Budget::new(MAX_DECODED as u64));
        assert_eq!(response.status, 503, "{}", response.body);
        assert!(response.body.contains("remote-write decoding"));
        assert_eq!(memory.used(), 0);
        drop(db);

        let cfg = crate::storage::EngineConfig::default().with_memory_limit(1 << 20);
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), &dir, cfg, 0).unwrap();
        let memory = db.memory_budget();
        let response = handle(&db, "t", "", "application/x-protobuf", "snappy", &body);
        assert_eq!(response.status, 204, "{}", response.body);
        let used = memory.used();
        let (decode, raw) = response._charges.as_ref().unwrap();
        let held = decode.bytes() + raw.bytes();
        assert!(decode.bytes() > 0 && raw.bytes() > 0);
        drop(response);
        assert_eq!(memory.used(), used - held);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn v2_repeated_symbol_expansion_is_admitted_and_never_copied() {
        let mut request = Vec::new();
        bytes_field(&mut request, 4, &[b'x'; 4096]);
        for i in 0..20u8 { bytes_field(&mut request, 4, format!("n{i:02}").as_bytes()); }
        let mut ts = Vec::new();
        for i in 1..=20u8 { bytes_field(&mut ts, 1, &[i, 0]); }
        bytes_field(&mut ts, 2, &sample(1.0, 1));
        bytes_field(&mut request, 5, &ts);
        // 20 references to a 4 KiB symbol decode as ranges; only the hash key spans them.
        for (limit, ok) in [(16usize << 10, false), (128 << 10, true)] {
            let memory = crate::resources::Budget::new(limit as u64);
            let mut charge = memory.reserve(0).unwrap();
            let decoded = parse(request.clone(), true, &mut |bytes| {
                charge.absorb(memory.reserve(bytes as u64).map_err(|e| e.to_string())?);
                Ok(())
            });
            assert_eq!(decoded.is_ok(), ok, "{limit}: {:?}", decoded.err());
            assert!(memory.peak_used() <= memory.limit());
            drop((decoded, charge));
            assert_eq!(memory.used(), 0);
        }
        let d = decode_v2(&request).unwrap();
        assert_eq!(d.labels_of(&d.series()[0]).count(), 20);
    }

    #[test]
    fn empty_label_values_are_no_label() {
        let mut req = Vec::new();
        bytes_field(&mut req, 1, &series_v1(&[("__name__", "up"), ("job", "a"), ("model", "")], &[(1.0, 1)], 0));
        bytes_field(&mut req, 1, &series_v1(&[("__name__", "up"), ("job", "a")], &[(2.0, 2)], 0));
        let d = decode_v1(&req).unwrap();
        assert_eq!(d.owned_labels(&d.series()[0]), vec![("__name__".to_string(), "up".to_string()), ("job".to_string(), "a".to_string())]);
        assert_eq!(d.key_of(&d.series()[0]), d.key_of(&d.series()[1]));
    }

    #[test]
    fn snappy_reserves_before_decode_and_releases_errors() {
        let input = snappy_literal(&[7; 100]);
        let budget = crate::resources::Budget::new(100);
        let (bytes, charge) = snappy_decode_budgeted(&input, 100, &budget).unwrap();
        assert_eq!(bytes, [7; 100]);
        assert_eq!(budget.used(), 100);
        assert!(snappy_decode_budgeted(&input, 100, &budget).err().unwrap().starts_with("resource exhausted:"));
        drop(charge);
        assert!(snappy_decode_budgeted(&input[..input.len() - 1], 100, &budget).is_err());
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn snappy_decodes_all_tag_kinds() {
        // "abcd" then copy-1 len 8 off 4, copy-2 len 3 off 12, copy-4 len 2 off 1 (overlapping).
        let mut c = vec![17, 3 << 2];
        c.extend_from_slice(b"abcd");
        c.push(1 | ((8 - 4) << 2));
        c.push(4);
        c.extend_from_slice(&[2 | ((3 - 1) << 2), 12, 0]);
        c.extend_from_slice(&[3 | ((2 - 1) << 2), 1, 0, 0, 0]);
        assert_eq!(snappy_decode(&c, 1 << 20).unwrap(), b"abcdabcdabcdabccc");

        // format_description.txt's overlap example: "ab" + copy(offset 2, length 6) = "abababab".
        assert_eq!(snappy_decode(&[8, 1 << 2, b'a', b'b', 1 | (2 << 2), 2], 64).unwrap(), b"abababab");

        for n in [0usize, 1, 59, 60, 61, 255, 256, 300, 70_001] {
            let raw: Vec<u8> = (0..n).map(|i| (i * 7 % 251) as u8).collect();
            assert_eq!(snappy_decode(&snappy_literal(&raw), 1 << 20).unwrap(), raw, "len {n}");
        }
    }

    #[test]
    fn snappy_rejects_malformed_and_oversized() {
        let bad: &[(&[u8], &str)] = &[
            (&[], "empty"),
            (&[5, 3 << 2, b'a'], "literal past end"),
            (&[5, 0, b'a', 1, 2], "copy offset beyond output"),
            (&[5, 0, b'a', 1, 0], "zero offset"),
            (&[1, 1 << 2, b'a', b'b'], "longer than declared"),
            (&[3, 0, b'a'], "shorter than declared"),
            (&[0xff, 0xff, 0xff, 0xff, 0x7f], "declared > limit"),
            (&[0x80, 0x80, 0x80, 0x80, 0x80, 0x01], "length varint too long"),
            (&[4, 2 << 2], "truncated copy tag"),
        ];
        for (input, why) in bad {
            assert!(snappy_decode(input, MAX_DECODED).is_err(), "{why}");
        }
        assert!(snappy_decode(&snappy_literal(&[0; 100]), 99).is_err(), "caller limit");
    }

    #[test]
    fn decodes_v1_write_request() {
        let d = decode_v1(&write_request_v1()).unwrap();
        assert_eq!(d.samples(), 3);
        assert_eq!((d.histograms, d.exemplars), (1, 0));
        let lbl = |s: &[(&str, &str)]| s.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>();
        assert_eq!(
            d.to_series_data(),
            vec![
                SeriesData {
                    labels: lbl(&[("__name__", "rw_up"), ("job", "a")]),
                    samples: vec![Sample { t: 1_700_000_000_000, v: 1.0 }, Sample { t: 1_700_000_015_000, v: 2.5 }],
                },
                SeriesData {
                    labels: lbl(&[("__name__", "rw_temp"), ("job", "b")]),
                    samples: vec![Sample { t: 1_700_000_000_000, v: -3.25 }],
                },
            ]
        );
        assert!(decode_v1(&[0x0a, 0x05, 0x0a]).is_err(), "truncated");
    }

    #[test]
    fn v1_label_shapes_decode_to_canonical_keys() {
        let long = "x".repeat(200);
        let one = |labels: &[(&[u8], &[u8])], after: &[u8]| {
            let mut ts = Vec::new();
            for (k, v) in labels {
                let mut l = Vec::new();
                bytes_field(&mut l, 1, k);
                bytes_field(&mut l, 2, v);
                bytes_field(&mut ts, 1, &l);
            }
            bytes_field(&mut ts, 2, &sample(1.5, 1_700_000_000_000));
            ts.extend_from_slice(after);
            let mut req = Vec::new();
            bytes_field(&mut req, 1, &ts);
            decode_v1(&req)
        };
        let late_label = { let mut l = Vec::new(); bytes_field(&mut l, 1, b"z"); bytes_field(&mut l, 2, b"1"); let mut f = Vec::new(); bytes_field(&mut f, 1, &l); f };
        let exemplar = { let mut f = Vec::new(); bytes_field(&mut f, 3, &[]); f };
        type Case<'a> = (Vec<(&'a [u8], &'a [u8])>, Vec<u8>, Vec<(&'a str, &'a str)>);
        let cases: Vec<Case> = vec![
            (vec![(b"__name__", b"m"), (b"job", b"a")], vec![], vec![("__name__", "m"), ("job", "a")]),
            (vec![(b"job", b"a"), (b"__name__", b"m")], vec![], vec![("__name__", "m"), ("job", "a")]),
            (vec![(b"__name__", b"m"), (b"empty", b""), (b"job", b"a")], vec![], vec![("__name__", "m"), ("job", "a")]),
            (vec![(b"__name__", b"m"), (b"job", b"a"), (b"job", b"b")], vec![], vec![("__name__", "m"), ("job", "a")]),
            (vec![(b"aa", b"1"), (b"ab", b"2"), (b"b", b"3")], vec![], vec![("aa", "1"), ("ab", "2"), ("b", "3")]),
            (vec![(b"ab", b"1"), (b"a", b"2")], vec![], vec![("a", "2"), ("ab", "1")]),
            (vec![(b"__name__", b"m"), (b"long", long.as_bytes())], vec![], vec![("__name__", "m"), ("long", &long)]),
            (vec![(b"__name__", b"m"), (b"city", "Zürich".as_bytes())], vec![], vec![("__name__", "m"), ("city", "Zürich")]),
            (vec![(b"__name__", b"m")], late_label, vec![("__name__", "m"), ("z", "1")]),
            (vec![(b"__name__", b"m")], exemplar, vec![("__name__", "m")]),
        ];
        for (wire, after, want) in cases {
            let d = one(&wire, &after).unwrap();
            let s = d.series()[0];
            let mut key = Vec::new();
            crate::metrics::pack_labels(&mut key, want.iter().map(|(k, v)| (k.as_bytes(), v.as_bytes())));
            assert_eq!(d.key_of(&s), &key[..], "{want:?}");
            assert_eq!(s.hash, crate::metrics::series_hash(&key));
            assert_eq!(d.samples_of(&s), &[Sample { t: 1_700_000_000_000, v: 1.5 }]);
        }
        for bad in [&b"\xff"[..], b"a\xc3"] {
            let err = one(&[(b"__name__", b"m"), (b"job", bad)], &[]).err();
            assert_eq!(err.as_deref(), Some("protobuf: label is not UTF-8"));
        }
    }

    #[test]
    fn decodes_v2_request_with_symbols() {
        let mut ts = Vec::new();
        let mut refs = Vec::new();
        for r in [1u64, 2, 3, 4] {
            varint(&mut refs, r);
        }
        bytes_field(&mut ts, 1, &refs);
        bytes_field(&mut ts, 2, &sample(7.0, 1_700_000_000_000));
        bytes_field(&mut ts, 3, &[0x08, 0x01]);
        let mut req = Vec::new();
        bytes_field(&mut req, 5, &ts); // timeseries before symbols
        for s in ["", "__name__", "rw_v2", "job", "c"] {
            bytes_field(&mut req, 4, s.as_bytes());
        }
        let d = decode_v2(&req).unwrap();
        assert_eq!((d.samples(), d.histograms), (1, 1));
        let series = d.to_series_data();
        assert_eq!(series[0].labels, vec![("__name__".into(), "rw_v2".into()), ("job".into(), "c".into())]);
        assert_eq!(series[0].samples, vec![Sample { t: 1_700_000_000_000, v: 7.0 }]);

        let mut bad = Vec::new();
        bytes_field(&mut bad, 5, &[0x0a, 0x02, 0x01, 0x09]);
        bytes_field(&mut bad, 4, b"");
        assert!(decode_v2(&bad).is_err(), "symbol ref out of range");
    }

    #[test]
    fn remote_write_over_http_then_query() {
        let dir = std::env::temp_dir().join(format!("pikatel_rw_{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(MemBucket::new(), &dir, "w1", 8 << 20).unwrap());
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = crate::server::HttpServer::new(db.clone());
        let h = std::thread::spawn(move || srv.serve_listener(listener, Some(1)));

        let body = snappy_literal(&write_request_v1());
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        let head = format!(
            "POST /api/v1/write HTTP/1.1\r\nHost: x\r\nContent-Type: application/x-protobuf\r\n\
             Content-Encoding: snappy\r\nConnection: close\r\nX-Prometheus-Remote-Write-Version: 0.1.0\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(&body).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        h.join().unwrap().unwrap();
        assert!(resp.starts_with("HTTP/1.1 204"), "{resp}");
        assert!(resp.contains("X-Prometheus-Remote-Write-Samples-Written: 3\r\n"), "{resp}");
        assert!(resp.contains("X-Pika-Dropped-Histograms: 1\r\n"), "{resp}");

        let q = crate::server::dispatch(&db, "GET", "/api/v1/query", "query=rw_up&time=1700000020", "default", "", b"");
        let out = String::from_utf8_lossy(&q.body);
        assert_eq!(q.status, 200, "{out}");
        assert!(out.contains("\"job\":\"a\"") && out.contains("\"2.5\""), "{out}");
        let names = crate::server::dispatch(&db, "GET", "/api/v1/label/__name__/values", "", "default", "", b"");
        let out = String::from_utf8_lossy(&names.body);
        assert!(out.contains("rw_up") && out.contains("rw_temp"), "{out}");

        let mut wrong_proto = handle(&db, "default", "", "application/x-protobuf;proto=foo.Bar", "snappy", &body);
        assert_eq!(wrong_proto.status, 415);
        wrong_proto = handle(&db, "default", "", "application/x-protobuf", "snappy", b"\x05\x00");
        assert_eq!(wrong_proto.status, 400);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
