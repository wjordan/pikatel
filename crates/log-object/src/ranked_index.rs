//! Object-local BM25 postings for immutable log rows.
//!
//! Version 1: magic, row and term counts, total token count, row lengths, then a
//! directory of 32-bit offsets into the sorted term records. A record stores a
//! length-prefixed term, document frequency, and (row delta, frequency) pairs.
//! A trailing IEEE CRC-32 covers all preceding bytes.
//! RBM2 adds a missing-document count after total tokens. A row length of u32::MAX
//! marks a missing projection, which is excluded from that field's corpus statistics.
//! Physical row order is the order in which the compactor pushes documents.

mod analyzer;
mod fields;
pub(crate) use fields::Descriptor;
pub use fields::{FieldBuilders, FieldDirectory, FieldPostings};
mod porter_rules;
mod unicode_table;

use crate::text_search::{crc32_ieee, crc32_ieee_resume};
use crate::wire::{read_bytes, read_uvarint};
use resource_budget::{Budget, Reservation};
use std::{
    collections::{BTreeMap, HashMap},
    convert::Infallible,
    io::{self, BufWriter, Write},
    mem::size_of,
    sync::{Arc, OnceLock},
};

const MAGIC: &[u8; 4] = b"RBM1";
const HEADER: usize = 20;
const SPARSE_MAGIC: &[u8; 4] = b"RBM2";
const MISSING: u32 = u32::MAX;
const CHECKSUM: usize = 4;

struct CheckedWriter<W> {
    inner: W,
    crc: u32,
}

impl<W: Write> Write for CheckedWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.crc = crc32_ieee_resume(self.crc, &[&buf[..written]]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn corrupt() -> String {
    "corrupt ranked log index".into()
}

fn too_large() -> String {
    "ranked log index exceeds its 32-bit object limit".into()
}

fn varint(value: u32, bytes: &mut [u8; 5]) -> &[u8] {
    let mut remaining = value;
    let mut size = 0;
    while remaining >= 128 {
        bytes[size] = remaining as u8 | 128;
        remaining >>= 7;
        size += 1;
    }
    bytes[size] = remaining as u8;
    &bytes[..=size]
}

fn varint_len(value: u32) -> usize {
    (32 - value.leading_zeros()).max(1).div_ceil(7) as usize
}

#[derive(Default)]
struct BuilderMemory {
    budget: Option<Arc<Budget>>,
    charge: Option<Reservation>,
}

impl BuilderMemory {
    fn reserve(&mut self, bytes: usize) -> Result<(), String> {
        if let Some(budget) = &self.budget {
            let extra = budget
                .reserve_reclaiming(bytes as u64)
                .map_err(|e| format!("resource exhausted: ranked index build: {e}"))?;
            if let Some(existing) = &mut self.charge {
                existing.absorb(extra);
            } else {
                self.charge = Some(extra);
            }
        }
        Ok(())
    }

    fn grow<T>(&mut self, values: &mut Vec<T>, extra: usize) -> Result<(), String> {
        let needed = values.len().checked_add(extra).ok_or_else(too_large)?;
        if needed > values.capacity() {
            let target = needed.max(values.capacity().saturating_mul(2)).max(8);
            let bytes = (target - values.capacity())
                .checked_mul(size_of::<T>())
                .ok_or_else(too_large)?;
            self.reserve(bytes)?;
            values
                .try_reserve_exact(target - values.len())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

// Keep the last row writable until its final frequency is known. Completed
// postings already have their on-disk encoding, even during compaction.
struct Postings {
    bytes: Vec<u8>,
    last_row: u32,
    last_delta: u32,
    last_frequency: u32,
    documents: u32,
}

impl Postings {
    fn first(row: u32) -> Self {
        Self {
            bytes: Vec::new(),
            last_row: row,
            last_delta: row,
            last_frequency: 1,
            documents: 1,
        }
    }

    fn add(&mut self, row: u32, memory: &mut BuilderMemory) -> Result<(), String> {
        if row == self.last_row {
            self.last_frequency = self.last_frequency.checked_add(1).ok_or_else(too_large)?;
        } else {
            let mut a = [0; 5];
            let mut b = [0; 5];
            let delta = varint(self.last_delta, &mut a);
            let frequency = varint(self.last_frequency, &mut b);
            memory.grow(&mut self.bytes, delta.len() + frequency.len())?;
            self.bytes.extend_from_slice(delta);
            self.bytes.extend_from_slice(frequency);
            self.last_delta = row - self.last_row;
            self.last_row = row;
            self.last_frequency = 1;
            self.documents += 1;
        }
        Ok(())
    }

    fn record_len(&self, term: &str) -> Result<u32, String> {
        let len = u32::try_from(term.len()).map_err(|_| too_large())?;
        let overhead = varint_len(len)
            + varint_len(self.documents)
            + varint_len(self.last_delta)
            + varint_len(self.last_frequency);
        u32::try_from(term.len() as u64 + self.bytes.len() as u64 + overhead as u64)
            .map_err(|_| too_large())
    }

    fn write(&self, term: &str, sink: &mut impl Write) -> io::Result<()> {
        let mut scratch = [0; 5];
        sink.write_all(varint(term.len() as u32, &mut scratch))?;
        sink.write_all(term.as_bytes())?;
        sink.write_all(varint(self.documents, &mut scratch))?;
        sink.write_all(&self.bytes)?;
        sink.write_all(varint(self.last_delta, &mut scratch))?;
        sink.write_all(varint(self.last_frequency, &mut scratch))
    }
}

fn visit_tokens(
    part: &[u8],
    mut emit: impl FnMut(&str) -> Result<(), String>,
) -> Result<(), String> {
    for chunk in part.utf8_chunks() {
        analyzer::tokens(chunk.valid(), &mut emit)?;
    }
    Ok(())
}

struct BuildingRow<'a> {
    builder: &'a mut Builder,
    ordinal: u32,
    length: u32,
}

impl BuildingRow<'_> {
    fn add(&mut self, term: &str) -> Result<(), String> {
        self.length = self.length.checked_add(1).ok_or_else(too_large)?;
        let builder = &mut self.builder;
        if let Some(entry) = builder.terms.get_mut(term) {
            entry.add(self.ordinal, &mut builder.memory)?;
        } else {
            // Allow two B-tree slots per key, including child pointers, so
            // partially filled internal nodes consume the shared budget.
            let slot = size_of::<(String, Postings)>() + size_of::<usize>();
            builder.memory.reserve(2 * slot + term.len())?;
            builder
                .terms
                .insert(term.to_owned(), Postings::first(self.ordinal));
        }
        Ok(())
    }

    fn finish(self) -> Result<(), String> {
        if self.length == MISSING {
            return Err(too_large());
        }
        let builder = self.builder;
        builder.memory.grow(&mut builder.lengths, 1)?;
        builder.lengths.push(self.length);
        builder.tokens += u64::from(self.length);
        builder.failed = false;
        Ok(())
    }
}

#[derive(Default)]
pub struct Builder {
    terms: BTreeMap<String, Postings>,
    lengths: Vec<u32>,
    missing: u32,
    tokens: u64,
    memory: BuilderMemory,
    failed: bool,
}

impl Builder {
    pub fn with_budget(budget: Option<Arc<Budget>>) -> Self {
        Self {
            memory: BuilderMemory {
                budget,
                charge: None,
            },
            ..Self::default()
        }
    }

    pub fn push(&mut self, text: &[u8]) -> Result<(), String> {
        self.push_parts([text])
    }

    /// A message and each stored field value are separate token streams in the same document.
    pub fn push_parts<'a>(
        &mut self,
        parts: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<(), String> {
        let mut row = self.begin_row()?;
        for part in parts {
            visit_tokens(part, |term| row.add(term))?;
        }
        row.finish()
    }

    fn begin_row(&mut self) -> Result<BuildingRow<'_>, String> {
        if self.failed {
            return Err("ranked index builder has an incomplete row".into());
        }
        self.failed = true;
        let ordinal = u32::try_from(self.lengths.len()).map_err(|_| too_large())?;
        if ordinal == u32::MAX {
            return Err(too_large());
        }
        Ok(BuildingRow {
            builder: self,
            ordinal,
            length: 0,
        })
    }

    fn push_missing(&mut self) -> Result<(), String> {
        if self.failed {
            return Err("ranked index builder has an incomplete row".into());
        }
        self.failed = true;
        if self.lengths.len() >= u32::MAX as usize {
            return Err(too_large());
        }
        self.memory.grow(&mut self.lengths, 1)?;
        self.lengths.push(MISSING);
        self.failed = false;
        self.missing += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.finish_to(&mut bytes)?;
        Ok(bytes)
    }

    /// Streams lengths, dictionary offsets and postings without building another copy of the index.
    pub fn finish_to(self, sink: &mut impl Write) -> Result<usize, String> {
        if self.failed {
            return Err("ranked index builder has an incomplete row".into());
        }
        let rows = self.lengths.len() as u32;
        let terms = u32::try_from(self.terms.len()).map_err(|_| too_large())?;
        let mut checked = CheckedWriter {
            inner: sink,
            crc: 0,
        };
        let mut sink = BufWriter::new(&mut checked);
        let write_err = |e: io::Error| format!("ranked index write: {e}");
        sink.write_all(if self.missing == 0 {
            MAGIC
        } else {
            SPARSE_MAGIC
        })
        .map_err(write_err)?;
        sink.write_all(&rows.to_le_bytes()).map_err(write_err)?;
        sink.write_all(&terms.to_le_bytes()).map_err(write_err)?;
        sink.write_all(&self.tokens.to_le_bytes())
            .map_err(write_err)?;
        if self.missing != 0 {
            sink.write_all(&self.missing.to_le_bytes())
                .map_err(write_err)?;
        }
        for length in self.lengths {
            sink.write_all(&length.to_le_bytes()).map_err(write_err)?;
        }
        let mut offset = 0u32;
        for (term, postings) in &self.terms {
            sink.write_all(&offset.to_le_bytes()).map_err(write_err)?;
            offset = offset
                .checked_add(postings.record_len(term)?)
                .ok_or_else(too_large)?;
        }
        sink.write_all(&offset.to_le_bytes()).map_err(write_err)?;
        for (term, postings) in self.terms {
            postings.write(&term, &mut sink).map_err(write_err)?;
        }
        sink.flush().map_err(write_err)?;
        drop(sink);
        checked
            .inner
            .write_all(&checked.crc.to_le_bytes())
            .map_err(write_err)?;
        usize::try_from(
            (HEADER + CHECKSUM + usize::from(self.missing != 0) * 4) as u64
                + 4 * (u64::from(rows) + u64::from(terms) + 1)
                + u64::from(offset),
        )
        .map_err(|_| too_large())
    }
}

pub struct Query {
    terms: Vec<String>,
    slots: HashMap<String, Vec<usize>>,
}

impl Query {
    pub fn new(input: &str) -> Self {
        let mut terms = Vec::new();
        let mut slots: HashMap<String, Vec<usize>> = HashMap::new();
        // Repeated clauses retain their contributions and ordering in the sum.
        let Ok(()) = analyzer::tokens(input, |term| {
            slots.entry(term.to_owned()).or_default().push(terms.len());
            terms.push(term.to_owned());
            Ok::<_, Infallible>(())
        });
        Self { terms, slots }
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn row_heap_bound(&self) -> usize {
        self.terms.len() * size_of::<u64>()
    }

    pub fn stats(&self) -> CorpusStats {
        CorpusStats {
            documents: 0,
            tokens: 0,
            df: vec![0; self.terms.len()],
            weights: OnceLock::new(),
        }
    }

    pub fn analyze_row(&self, text: &[u8]) -> RowTerms {
        self.analyze_parts([text])
    }

    pub fn analyze_parts<'a>(&self, parts: impl IntoIterator<Item = &'a [u8]>) -> RowTerms {
        let mut row = RowTerms {
            length: 0,
            counts: Vec::new(),
        };
        for part in parts {
            for chunk in part.utf8_chunks() {
                let Ok(()) = analyzer::tokens(chunk.valid(), |term| {
                    row.length += 1;
                    if let Some(slots) = self.slots.get(term) {
                        if row.counts.is_empty() {
                            row.counts.reserve_exact(self.terms.len());
                            row.counts.resize(self.terms.len(), 0);
                        }
                        for &slot in slots {
                            row.counts[slot] += 1;
                        }
                    }
                    Ok::<_, Infallible>(())
                });
            }
        }
        row
    }
}

/// A window of a text, as a byte range, with its query-term coverage.
#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    pub bytes: std::ops::Range<usize>,
    pub score: f64,
}

impl Query {
    /// The `count` windows of `chars` characters that best cover the query, best first.
    /// Windows start every three quarters of their width. A window scores each query term
    /// it contains by that term's corpus weight, plus a tenth of the weight per log-count
    /// so repeats break ties. Equal windows keep text order, so a text with no query term
    /// yields its opening.
    pub fn passages(
        &self,
        text: &str,
        corpus: &CorpusStats,
        chars: usize,
        count: usize,
    ) -> Vec<Passage> {
        if text.is_empty() || chars == 0 || count == 0 {
            return Vec::new();
        }
        let idf = &corpus.weights().idf;
        let stride = (chars - chars / 4).max(1);
        // (first character, one past the last character, term slots)
        let mut hits: Vec<(usize, usize, &[usize])> = Vec::new();
        // A query has few terms: comparing against each is cheaper than hashing every word.
        let wanted: Vec<(&str, &[usize])> = self
            .slots
            .iter()
            .map(|(term, slots)| (term.as_str(), slots.as_slice()))
            .collect();
        let mut initial = [false; 256];
        for (term, _) in &wanted {
            initial[usize::from(term.as_bytes()[0])] = true;
        }
        let Ok(()) = analyzer::spans(text, |first| initial[usize::from(first)], |term, from, to| {
            // Terms are short; a byte loop beats a library call per candidate.
            let same = |wanted: &str| wanted.len() == term.len() && wanted.bytes().eq(term.bytes());
            if let Some((_, slots)) = wanted.iter().find(|(wanted, _)| same(wanted)) {
                hits.push((from, to, slots));
            }
            Ok::<_, Infallible>(())
        });
        let total = text.chars().count();
        // A window that starts inside the last full one adds no text.
        let windows = 1 + total.saturating_sub(chars).div_ceil(stride);
        let byte_at = |at: usize| match text.is_ascii() {
            true => at.min(text.len()),
            false => text.char_indices().nth(at).map_or(text.len(), |(byte, _)| byte),
        };
        let mut counts = vec![0u32; self.terms.len()];
        let mut first = 0;
        let mut scored: Vec<(f64, usize)> = (0..windows)
            .map(|w| {
                let (from, to) = (w * stride, w * stride + chars);
                while first < hits.len() && hits[first].0 < from {
                    first += 1;
                }
                counts.fill(0);
                for (_, end, slots) in hits[first..].iter().take_while(|hit| hit.0 < to) {
                    if *end <= to {
                        for &slot in *slots {
                            counts[slot] += 1;
                        }
                    }
                }
                let score = counts
                    .iter()
                    .zip(idf)
                    .filter(|(n, _)| **n != 0)
                    .map(|(&n, &idf)| idf * (1.0 + 0.1 * f64::from(n).ln_1p()))
                    .sum();
                (score, w)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(count);
        scored
            .into_iter()
            .map(|(score, w)| Passage {
                bytes: byte_at(w * stride)..byte_at(w * stride + chars),
                score,
            })
            .collect()
    }
}

pub struct RowTerms {
    length: u64,
    counts: Vec<u64>,
}

impl RowTerms {
    /// A missing named field contributes neither a document nor tokens to that field's corpus.
    pub fn absent() -> Self {
        Self {
            length: u64::MAX,
            counts: Vec::new(),
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.counts.capacity() * size_of::<u64>()
    }

    pub fn add_stats(&self, corpus: &mut CorpusStats) {
        if self.length == u64::MAX {
            return;
        }
        corpus.weights.take();
        corpus.documents += 1;
        corpus.tokens += u128::from(self.length);
        for (df, &tf) in corpus.df.iter_mut().zip(&self.counts) {
            *df += u128::from(tf > 0);
        }
    }

    pub fn score(&self, corpus: &CorpusStats) -> f64 {
        if self.counts.is_empty() {
            return 0.0;
        }
        let weights = corpus.weights();
        let norm = weights.norm(self.length as f64);
        self.counts
            .iter()
            .zip(&weights.idf)
            .filter(|(tf, _)| **tf != 0)
            .map(|(&tf, &idf)| contribution(idf, tf as f64, norm))
            .sum()
    }
}

pub struct CorpusStats {
    documents: u128,
    tokens: u128,
    df: Vec<u128>,
    weights: OnceLock<Weights>,
}

impl CorpusStats {
    fn weights(&self) -> &Weights {
        self.weights.get_or_init(|| {
            let docs = self.documents as f64;
            let idf = self
                .df
                .iter()
                .map(|&df| {
                    let df = df as f64;
                    let idf = ((docs - df + 0.5) / (df + 0.5)).ln();
                    if idf <= 0.0 { 1e-6 } else { idf }
                })
                .collect();
            Weights {
                avg: if self.tokens == 0 {
                    1.0
                } else {
                    self.tokens as f64 / docs
                },
                idf,
            }
        })
    }
}

struct Weights {
    avg: f64,
    idf: Vec<f64>,
}

impl Weights {
    fn norm(&self, length: f64) -> f64 {
        1.2 * (1.0 - 0.75 + 0.75 * length / self.avg)
    }
}

fn contribution(idf: f64, tf: f64, norm: f64) -> f64 {
    idf * ((tf * 2.2) / (tf + norm))
}

fn u32_at(words: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(words[i * 4..i * 4 + 4].try_into().unwrap())
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    u32::try_from(read_uvarint(bytes, at)?).map_err(|_| corrupt())
}

struct Record<'a> {
    key: &'a [u8],
    df: u32,
    pairs: &'a [u8],
}

impl Record<'_> {
    fn visit(
        &self,
        index: &Index<'_>,
        mut visit: impl FnMut(usize, u32, u32),
    ) -> Result<(), String> {
        let mut pos = 0;
        let mut row = 0u32;
        for i in 0..self.df {
            let delta = read_u32(self.pairs, &mut pos)?;
            if i > 0 && delta == 0 {
                return Err(corrupt());
            }
            row = row.checked_add(delta).ok_or_else(corrupt)?;
            if row as usize >= index.rows() {
                return Err(corrupt());
            }
            let frequency = read_u32(self.pairs, &mut pos)?;
            let length = u32_at(index.lengths, row as usize);
            if frequency == 0 || frequency > length || length == MISSING {
                return Err(corrupt());
            }
            visit(row as usize, frequency, length);
        }
        if pos != self.pairs.len() {
            return Err(corrupt());
        }
        Ok(())
    }
}

/// A borrowed view of the immutable section. Header checks are constant time.
/// Every traversed term record checks its own byte and physical row bounds.
pub struct Index<'a> {
    lengths: &'a [u8],
    documents: usize,
    offsets: &'a [u8],
    records: &'a [u8],
    tokens: u64,
}

impl<'a> Index<'a> {
    /// Verify once when admitting bytes from storage to the immutable object cache.
    pub fn admit(bytes: &'a [u8]) -> Result<Self, String> {
        let end = bytes.len().checked_sub(CHECKSUM).ok_or_else(corrupt)?;
        let (body, checksum) = bytes.split_at(end);
        if crc32_ieee(body) != u32::from_le_bytes(checksum.try_into().unwrap()) {
            return Err(corrupt());
        }
        let index = Self::open(bytes)?;
        if body.starts_with(SPARSE_MAGIC) {
            let mut documents = 0;
            let mut tokens = 0u64;
            for word in index.lengths.chunks_exact(4) {
                let length = u32::from_le_bytes(word.try_into().unwrap());
                if length != MISSING {
                    documents += 1;
                    tokens += u64::from(length);
                }
            }
            if documents != index.documents || tokens != index.tokens {
                return Err(corrupt());
            }
        }
        Ok(index)
    }

    pub fn open(bytes: &'a [u8]) -> Result<Self, String> {
        let bytes = &bytes[..bytes.len().checked_sub(CHECKSUM).ok_or_else(corrupt)?];
        if bytes.len() < HEADER || (&bytes[..4] != MAGIC && &bytes[..4] != SPARSE_MAGIC) {
            return Err(corrupt());
        }
        let rows = u32_at(bytes, 1) as usize;
        let terms = u32_at(bytes, 2) as usize;
        let tokens = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        if tokens > rows as u64 * u64::from(u32::MAX) || terms as u64 > tokens {
            return Err(corrupt());
        }
        let (header, documents) = if &bytes[..4] == SPARSE_MAGIC {
            if bytes.len() < HEADER + 4 {
                return Err(corrupt());
            }
            (
                HEADER + 4,
                rows.checked_sub(u32_at(bytes, 5) as usize)
                    .ok_or_else(corrupt)?,
            )
        } else {
            (HEADER, rows)
        };
        let length_end = rows
            .checked_mul(4)
            .and_then(|n| header.checked_add(n))
            .ok_or_else(corrupt)?;
        let dir_size = terms
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(corrupt)?;
        let directory_end = length_end.checked_add(dir_size).ok_or_else(corrupt)?;
        if directory_end > bytes.len() {
            return Err(corrupt());
        }
        let lengths = &bytes[header..length_end];
        let offsets = &bytes[length_end..directory_end];
        let records = &bytes[directory_end..];
        if u32_at(offsets, 0) != 0 || u32_at(offsets, terms) as usize != records.len() {
            return Err(corrupt());
        }
        Ok(Self {
            lengths,
            documents,
            offsets,
            records,
            tokens,
        })
    }

    pub fn rows(&self) -> usize {
        self.lengths.len() / 4
    }

    fn record(&self, ordinal: usize) -> Result<Record<'a>, String> {
        let start = u32_at(self.offsets, ordinal) as usize;
        let end = u32_at(self.offsets, ordinal + 1) as usize;
        let bytes = self.records.get(start..end).ok_or_else(corrupt)?;
        let mut at = 0;
        let key = read_bytes(bytes, &mut at)?;
        let df = read_u32(bytes, &mut at)?;
        let pairs = &bytes[at..];
        if key.is_empty()
            || df == 0
            || df as usize > self.documents
            || df as usize > pairs.len() / 2
        {
            return Err(corrupt());
        }
        Ok(Record { key, df, pairs })
    }

    fn find(&self, term: &str) -> Result<Option<Record<'a>>, String> {
        let mut lo = 0;
        let mut hi = self.offsets.len() / 4 - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let record = self.record(mid)?;
            match record.key.cmp(term.as_bytes()) {
                std::cmp::Ordering::Equal => return Ok(Some(record)),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }

    /// Whole-segment corpus statistics need only the header and the query terms' directory entries.
    pub fn add_stats(&self, query: &Query, corpus: &mut CorpusStats) -> Result<(), String> {
        corpus.weights.take();
        corpus.documents += self.documents as u128;
        corpus.tokens += u128::from(self.tokens);
        for (term, df) in query.terms.iter().zip(&mut corpus.df) {
            if let Some(record) = self.find(term)? {
                *df += u128::from(record.df);
            }
        }
        Ok(())
    }

    /// Use for a partial segment, e.g. when excluding rows during a transition from head to storage.
    pub fn add_stats_where(
        &self,
        query: &Query,
        corpus: &mut CorpusStats,
        include: impl Fn(usize) -> bool,
    ) -> Result<(), String> {
        corpus.weights.take();
        for row in 0..self.rows() {
            let length = u32_at(self.lengths, row);
            if length != MISSING && include(row) {
                corpus.documents += 1;
                corpus.tokens += u128::from(length);
            }
        }
        for (term, df) in query.terms.iter().zip(&mut corpus.df) {
            if let Some(record) = self.find(term)? {
                record.visit(self, |row, _, _| *df += u128::from(include(row)))?;
            }
        }
        Ok(())
    }

    /// Scores physical rows using statistics from the same query's entire visible corpus.
    pub fn scores(&self, query: &Query, corpus: &CorpusStats) -> Result<Vec<f64>, String> {
        let weights = corpus.weights();
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(self.rows())
            .map_err(|e| e.to_string())?;
        scores.resize(self.rows(), 0.0);
        for (term, &idf) in query.terms.iter().zip(&weights.idf) {
            if let Some(record) = self.find(term)? {
                record.visit(self, |row, frequency, length| {
                    scores[row] +=
                        contribution(idf, f64::from(frequency), weights.norm(f64::from(length)));
                })?;
            }
        }
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(docs: &[&[u8]]) -> Vec<u8> {
        let mut builder = Builder::default();
        for doc in docs {
            builder.push(doc).unwrap();
        }
        builder.finish().unwrap()
    }

    #[test]
    fn partitions_preserve_bm25_scores_from_visible_rows() {
        let rows: &[&[u8]] = &[
            b"Willow running",
            b"stopped",
            b"",
            b"willow willow runs",
            b"rare",
            b"none",
        ];
        let left = encode(&rows[..3]);
        let right = encode(&rows[3..]);
        let left = Index::open(&left).unwrap();
        let right = Index::open(&right).unwrap();
        let query = Query::new("willows run RARE willow");
        let mut corpus = query.stats();
        left.add_stats(&query, &mut corpus).unwrap();
        right
            .add_stats_where(&query, &mut corpus, |r| r != 2)
            .unwrap();

        let scanned: Vec<_> = rows[..5].iter().map(|doc| query.analyze_row(doc)).collect();
        let mut reference = query.stats();
        for row in &scanned {
            row.add_stats(&mut reference);
        }
        let actual: Vec<_> = left
            .scores(&query, &corpus)
            .unwrap()
            .into_iter()
            .chain(right.scores(&query, &corpus).unwrap().into_iter().take(2))
            .collect();
        assert_eq!(
            actual,
            scanned
                .iter()
                .map(|r| r.score(&reference))
                .collect::<Vec<_>>()
        );
        assert_eq!(corpus.documents, 5);
        assert_eq!(corpus.tokens, 7);
        assert_eq!(corpus.df, [2, 2, 1, 2]);
        assert_eq!(
            actual[4],
            ((5.0_f64 - 1.0 + 0.5) / (1.0 + 0.5)).ln() * (2.2 / (1.0 + 1.2 * (0.25 + 0.75 / 1.4)))
        );
    }

    #[test]
    fn field_boundaries_and_invalid_utf8_match_scanned_rows() {
        let parts: &[&[u8]] = &[b"caf\xc3\xa9", b"decoding", b"ab\xffcd", b""];
        let mut builder = Builder::default();
        builder.push_parts(parts.iter().copied()).unwrap();
        let bytes = builder.finish().unwrap();
        let index = Index::open(&bytes).unwrap();
        for (input, expected) in [
            ("café DECODES ab cd", true),
            ("cafedecoding", false),
            ("abcd", false),
        ] {
            let q = Query::new(input);
            let mut corpus = q.stats();
            index.add_stats(&q, &mut corpus).unwrap();
            let score = index.scores(&q, &corpus).unwrap()[0];
            assert_eq!(score > 0.0, expected);
            assert_eq!(score, q.analyze_parts(parts.iter().copied()).score(&corpus));
        }
    }

    #[test]
    fn damaged_lengths_offsets_and_postings_are_errors() {
        let bytes = encode(&[b"x", b"x x"]);
        for boundary in 0..bytes.len() {
            assert!(Index::open(&bytes[..boundary]).is_err());
        }
        let mut corrupt = bytes.clone();
        corrupt[20..24].copy_from_slice(&0_u32.to_le_bytes());
        let index = Index::open(&corrupt).unwrap();
        let query = Query::new("x");
        let mut corpus = query.stats();
        index.add_stats(&query, &mut corpus).unwrap();
        assert!(index.scores(&query, &corpus).is_err());

        let mut corrupt = bytes;
        let n = corrupt.len();
        corrupt[n - CHECKSUM - 1] = 0xff;
        let index = Index::open(&corrupt).unwrap();
        assert!(index.scores(&query, &corpus).is_err());
        assert!(
            index
                .add_stats_where(&query, &mut query.stats(), |_| true)
                .is_err()
        );
    }

    #[test]
    fn cache_admission_rejects_any_single_byte_corruption() {
        let mut bytes = encode(&[b"one two", b"two three"]);
        Index::admit(&bytes).unwrap();
        for i in 0..bytes.len() {
            bytes[i] ^= 1;
            assert!(Index::admit(&bytes).is_err());
            bytes[i] ^= 1;
        }
    }

    #[test]
    fn first_byte_filter_skips_only_words_whose_stem_starts_elsewhere() {
        let text = "ies dies skies eed feed agreed bed red ing sing string sky happy by yes its ied tied \
            relational conditional rational lion ion onion sses asses caresses ponies ties ss s a an aed \
            oed eing ying yed eye aye all ell roll controlling yielding using being ed es \
            \u{c9}clairs \u{c9}T\u{c9}S \u{e9}t\u{e9} \u{e6}ons I'd don't x1 3rd 2024-05-01 e\u{301}tude \u{301}mark";
        let text = format!("{text} {} tail", "z".repeat(40_000));
        let collect = |wanted: &dyn Fn(u8) -> bool| {
            let mut out = Vec::new();
            let Ok(()) = analyzer::spans(&text, wanted, |term, from, to| {
                out.push((term.to_owned(), from, to));
                Ok::<_, Infallible>(())
            });
            out
        };
        let all = collect(&|_| true);
        assert!(all.len() > 50, "{}", all.len());
        assert_eq!(all.last().unwrap().0, "tail");
        let mut firsts: Vec<u8> = all.iter().map(|(term, ..)| term.as_bytes()[0]).collect();
        firsts.sort_unstable();
        firsts.dedup();
        for first in firsts {
            let expected: Vec<_> = all.iter().filter(|(term, ..)| term.as_bytes()[0] == first).cloned().collect();
            assert_eq!(collect(&|b| b == first), expected, "{}", first as char);
        }
    }

    #[test]
    fn passages_prefer_windows_covering_rare_query_terms() {
        let filler = "né ".repeat(40); // 120 characters, 160 bytes
        let text = format!("{filler}common {filler}rare common rare {filler}tail");
        let query = Query::new("rare common absent");
        let mut corpus = query.stats();
        for doc in [text.as_str(), "common", "common", "other", "other", "other"] {
            query.analyze_row(doc.as_bytes()).add_stats(&mut corpus);
        }
        let best = query.passages(&text, &corpus, 40, 2);
        assert_eq!(best.len(), 2);
        // 30-character steps: "rare common rare" starts at character 247, inside window 8.
        let window = &text[best[0].bytes.clone()];
        assert_eq!(window.chars().count(), 40);
        assert!(window.contains("rare common rare"));
        assert_eq!(text[..best[0].bytes.start].chars().count(), 240);
        assert!(best[0].score > best[1].score && best[1].score > 0.0);
        // No query term: the opening, then the next window, each cut on character boundaries.
        let plain = query.passages(&filler, &corpus, 40, 3);
        let offsets: Vec<_> = plain.iter().map(|p| (p.bytes.start, p.bytes.end)).collect();
        assert_eq!(offsets, [(0, 53), (40, 93), (80, 133)]);
        assert!(plain.iter().all(|p| p.score == 0.0));
        // A term cut by the window edge does not count for that window.
        let cut = query.passages("xxxx rare", &corpus, 8, 1);
        assert_eq!((cut[0].bytes.clone(), cut[0].score), (0..8, 0.0));
        assert_eq!(query.passages("rare", &corpus, 8, 5).len(), 1);
        assert_eq!(query.passages("rare then more", &corpus, 12, 5).len(), 2);
        assert!(query.passages("", &corpus, 8, 1).is_empty());
    }

    #[test]
    fn combining_marks_inside_a_query_word_preserve_its_boundaries() {
        let query = Query::new("cafe\u{301}ine");
        assert_eq!(query.terms.len(), 1);
        let row = query.analyze_row("cafe\u{301}ine".as_bytes());
        let mut corpus = query.stats();
        row.add_stats(&mut corpus);
        assert!(row.score(&corpus) > 0.0);
    }

    #[test]
    fn refusing_a_vocabulary_reservation_discards_the_partial_row() {
        let budget = Budget::new(256);
        let mut builder = Builder::with_budget(Some(budget.clone()));
        assert!(builder.push(b"one two three four five").is_err());
        assert!(builder.push(b"").is_err());
        assert!(builder.finish().is_err());
        assert_eq!(budget.used(), 0);
    }
}
