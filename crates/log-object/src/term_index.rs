// Term index for one log object, as a sidecar (`ti-build`) or an object section (`compact
// --term-index`): per term a truncated hash fingerprint, the exact row df, a block list and rows per
// block. No term bytes and no verify step: a fingerprint hit is the answer. So a count for a word
// absent from the object is wrong, reporting an indexed term's df, with odds of about keys / 2^48
// per object (1 in 28M at 10M keys); q4n re-tests the rows it returns and is never wrong.
//
// Tokens are maximal runs of WORD_BYTES on the row `emit_row` reconstructs, deduped per row, which
// is exactly what `contains_word_bytes` matches for an all-word-byte needle. Identifier-like tokens
// (`is_identifier`) are left out and their lookups declined.
//
// Layout: header | u40 directory (one entry per hash bucket) | pages | postings. A lookup reads the
// header, two directory entries, one page and at most one posting range, so a term costs a few
// small ranged reads regardless of index size.
//
// The build spills (hash, row) pairs to an unlinked temp file, one hash-ordered shard at a time, so
// its memory is the tokenizer buffers plus the largest shards rather than every pair.

use super::platform::{MmapBytes, BlockDecoder, cpu_seconds, peak_rss_bytes};
use super::text_search::{is_word_byte, xxh64};
use super::wire::{read_uvarint};
use super::format::{parse_section_directory};
use super::object::{TslogObject};
use super::columns::{decode_any_column};
use std::{fs, path::Path, time::Instant};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use super::ingest_raw::{self, append_uvarint};
use super::platform::madvise;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::sync::Mutex;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
}

pub const DEFAULT_FP_BITS: u32 = 48;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    // Narrow section fingerprints, so a test can find a colliding absent word.
    pub static TEST_FP_BITS: std::cell::Cell<u32> = const { std::cell::Cell::new(DEFAULT_FP_BITS) };
}
const INLINE_MAX: u64 = 4; // block lists up to this long live in the page, longer ones in postings
const PAGE_KEYS: u64 = 128; // average keys per bucket

// ---- Bit coding -------------------------------------------------------------

#[derive(Default)]
struct BitW {
    buf: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitW {
    fn put(&mut self, v: u64, bits: u32) {
        if bits > 32 {
            self.put(v & 0xffff_ffff, 32);
            self.put(v >> 32, bits - 32);
            return;
        }
        if bits == 0 {
            return;
        }
        self.acc |= (v & ((1u64 << bits) - 1)) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    fn unary(&mut self, q: u64) {
        let mut q = q;
        while q >= 32 {
            self.put(u32::MAX as u64, 32);
            q -= 32;
        }
        self.put((1u64 << q) - 1, q as u32);
        self.put(0, 1);
    }
    fn rice(&mut self, v: u64, k: u32) {
        self.unary(v >> k);
        self.put(v, k);
    }
    // Elias gamma, v >= 1.
    fn gamma(&mut self, v: u64) {
        let nb = 63 - v.leading_zeros();
        self.unary(nb as u64);
        self.put(v, nb);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.buf.push(self.acc as u8);
        }
        self.buf
    }
}

struct BitR<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> BitR<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    #[inline]
    fn peek(&self) -> u64 {
        let i = self.pos >> 3;
        let mut w = [0u8; 8];
        if i + 8 <= self.b.len() {
            w.copy_from_slice(&self.b[i..i + 8]);
        } else if i < self.b.len() {
            w[..self.b.len() - i].copy_from_slice(&self.b[i..]);
        }
        u64::from_le_bytes(w) >> (self.pos & 7)
    }
    fn get(&mut self, bits: u32) -> u64 {
        if bits > 32 {
            let lo = self.get(32);
            return lo | (self.get(bits - 32) << 32);
        }
        if bits == 0 {
            return 0;
        }
        let v = self.peek() & ((1u64 << bits) - 1);
        self.pos += bits as usize;
        v
    }
    fn unary(&mut self) -> u64 {
        let mut q = 0u64;
        loop {
            let ones = (!self.peek()).trailing_zeros().min(56) as u64;
            self.pos += ones as usize;
            q += ones;
            if ones < 56 {
                self.pos += 1;
                return q;
            }
        }
    }
    fn rice(&mut self, k: u32) -> u64 {
        let q = self.unary();
        (q << k) | self.get(k)
    }
    // u64::MAX for a code wider than 63 bits, which only corrupt input holds.
    fn gamma(&mut self) -> u64 {
        let nb = self.unary();
        if nb > 63 {
            self.pos = self.b.len() * 8;
            return u64::MAX;
        }
        (1u64 << nb) | self.get(nb as u32)
    }
    fn skip(&mut self, bits: u64) {
        self.pos += bits as usize;
    }
}

fn ceil_log2(n: u64) -> u32 {
    if n <= 1 { 0 } else { 64 - (n - 1).leading_zeros() }
}

// Golomb-Rice parameter for gaps with the given mean.
fn rice_k(mean: u64) -> u32 {
    let m = mean.saturating_mul(69) / 100;
    if m <= 1 { 0 } else { 63 - m.leading_zeros() }
}
// ---- Postings ---------------------------------------------------------------

const P_RICE: u8 = 0;
const P_VARINT_ZSTD: u8 = 1;
const P_BITSET: u8 = 2;
const P_BITSET_ZSTD: u8 = 3;

fn encode_posting(items: &[u32], universe: u64, zenc: &mut ingest_raw::BlockEncoder) -> Vec<u8> {
    let df = items.len() as u64;
    let k = rice_k(universe / df.max(1));
    let mut w = BitW::default();
    let mut prev = 0u64;
    for (i, &it) in items.iter().enumerate() {
        w.rice(it as u64 - prev - (i > 0) as u64, k);
        prev = it as u64;
    }
    let mut best = vec![P_RICE, k as u8];
    best.extend_from_slice(&w.finish());
    let framed = |tag: u8, raw_len: usize, z: &[u8]| {
        let mut o = vec![tag];
        append_uvarint(&mut o, raw_len as u64);
        o.extend_from_slice(z);
        o
    };
    if df >= 32 {
        let mut raw = Vec::with_capacity(items.len() * 2);
        let mut prev = 0u64;
        for &it in items {
            append_uvarint(&mut raw, it as u64 - prev);
            prev = it as u64;
        }
        let c = framed(P_VARINT_ZSTD, raw.len(), &zenc.compress(&raw));
        if c.len() < best.len() {
            best = c;
        }
    }
    if df.saturating_mul(1024) >= universe {
        let mut bits = vec![0u8; ((universe + 7) / 8) as usize];
        for &it in items {
            bits[(it >> 3) as usize] |= 1 << (it & 7);
        }
        let z = zenc.compress(&bits);
        let c = framed(P_BITSET_ZSTD, bits.len(), &z);
        if c.len() < best.len() {
            best = c;
        }
        if bits.len() + 1 < best.len() {
            best = vec![P_BITSET];
            best.extend_from_slice(&bits);
        }
    }
    best
}

// `universe` bounds what a corrupt length can make it allocate.
fn decode_posting(b: &[u8], df: usize, universe: u64, zdec: &mut BlockDecoder) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(df.min(universe as usize));
    let mut pos = 1usize;
    let max_raw = (universe as usize / 8 + 1).max(df.saturating_mul(10));
    match *b.first().ok_or("empty posting")? {
        P_RICE => {
            let k = *b.get(1).filter(|&&k| k < 64).ok_or("bad posting")? as u32;
            let mut r = BitR::new(&b[2..]);
            let mut prev = 0u64;
            for i in 0..df {
                let g = r.rice(k);
                prev = prev.wrapping_add(g).wrapping_add((i > 0) as u64);
                out.push(prev as u32);
            }
        }
        P_VARINT_ZSTD => {
            let raw_len = read_uvarint(b, &mut pos)? as usize;
            if raw_len > max_raw {
                return Err("bad posting".into());
            }
            let raw = zdec.decompress_exact(b.get(pos..).ok_or("bad posting")?, raw_len)?;
            let mut p = 0usize;
            let mut prev = 0u64;
            for _ in 0..df {
                prev = prev.wrapping_add(read_uvarint(&raw, &mut p)?);
                out.push(prev as u32);
            }
        }
        P_BITSET | P_BITSET_ZSTD => {
            let tmp;
            let bits: &[u8] = if b[0] == P_BITSET {
                &b[1..]
            } else {
                let raw_len = read_uvarint(b, &mut pos)? as usize;
                if raw_len > max_raw {
                    return Err("bad posting".into());
                }
                tmp = zdec.decompress_exact(b.get(pos..).ok_or("bad posting")?, raw_len)?;
                &tmp
            };
            for (i, &byte) in bits.iter().enumerate() {
                let mut v = byte;
                while v != 0 && out.len() <= df {
                    out.push((i as u32) * 8 + v.trailing_zeros());
                    v &= v - 1;
                }
            }
        }
        t => return Err(format!("bad posting tag {}", t)),
    }
    if out.len() != df {
        return Err(format!("posting holds {} items, want {}", out.len(), df));
    }
    Ok(out)
}
// ---- Tokenizer --------------------------------------------------------------

pub fn words(row: &[u8]) -> impl Iterator<Item = &[u8]> {
    row.split(|&b| !is_word_byte(b)).filter(|w| !w.is_empty())
}

// Identifier-like tokens: all digits, or 16+ lowercase hex holding a digit (hashes, ids). No word is
// one, they are about half the index's bytes, and needles of this kind fall back to a scan.
pub fn is_identifier(w: &[u8]) -> bool {
    let hex = |c: &u8| c.is_ascii_digit() || (b'a'..=b'f').contains(c);
    w.iter().all(u8::is_ascii_digit) || (w.len() >= 16 && w.iter().all(hex) && w.iter().any(u8::is_ascii_digit))
}

fn indexed_words(row: &[u8]) -> impl Iterator<Item = &[u8]> {
    words(row).filter(|w| !is_identifier(w))
}

pub fn build_tix1_in_memory(rows: &[&[u8]], block_starts: &[u32], fp_bits: u32) -> Result<Vec<u8>, String> {
    let mut p = Tix1Pairs::default();
    for r in rows {
        p.add_row(r);
    }
    p.finish(block_starts, fp_bits)
}

/// Accumulates deduped (term hash, row) pairs one row at a time, so a caller need not keep every
/// row's text alive until the build.
#[derive(Default)]
pub struct Tix1Pairs {
    pairs: Vec<(u64, u32)>,
    hs: Vec<u64>,
    rows: u32,
}

impl Tix1Pairs {
    pub fn add_row(&mut self, row: &[u8]) {
        self.hs.clear();
        self.hs.extend(indexed_words(row).map(xxh64));
        self.hs.sort_unstable();
        self.hs.dedup();
        let i = self.rows;
        self.pairs.extend(self.hs.iter().map(|&h| (h, i)));
        self.rows += 1;
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn finish(mut self, block_starts: &[u32], fp_bits: u32) -> Result<Vec<u8>, String> {
        let pairs = &mut self.pairs;
        pairs.sort_unstable();
        let keys = pairs.chunk_by(|a, b| a.0 == b.0).count() as u64;
        let mut b = Builder::new(fp_bits, keys, self.rows as u64, block_starts);
        let mut r_list = Vec::new();
        for term in pairs.chunk_by(|a, b| a.0 == b.0) {
            r_list.clear();
            r_list.extend(term.iter().map(|p| p.1));
            b.add(term[0].0, &r_list);
        }
        let mut out = Vec::new();
        b.finish(&mut out)?;
        Ok(out)
    }
}

// ---- Sidecar builder ----------------------------------------------------------

struct PageEnt {
    rem: u64,
    rows: Vec<u32>,
    merged: bool,
}

const MAGIC: &[u8; 8] = b"TIX1\0\0\0\0";
const HEADER_LEN: usize = 8 + 8 * 14;

#[derive(Default, Debug)]
pub struct SizeStats {
    pub keys: u64,
    pub merged: u64,
    pub pages_bytes: u64,
    pub postings_bytes: u64,
    pub total: u64,
}

struct Builder<'a> {
    fp_bits: u32,
    offsets_k: u32,
    row_bits: u32,
    n_rows: u64,
    n_blocks: u64,
    block_starts: &'a [u32],
    bucket_bits: u32,
    block_bits: u32,
    dir: Vec<u64>,
    pages: Vec<u8>,
    postings: Vec<u8>,
    page: Vec<PageEnt>,
    page_bucket: u64,
    pending: Option<PageEnt>, // same truncated fingerprint as the next term merges here
    zenc: ingest_raw::BlockEncoder,
    stats: SizeStats,
}

impl<'a> Builder<'a> {
    fn new(fp_bits: u32, n_keys: u64, n_rows: u64, block_starts: &'a [u32]) -> Self {
        let n_blocks = block_starts.len().saturating_sub(1) as u64;
        Builder {
            fp_bits,
            offsets_k: 0,
            row_bits: 0,
            n_rows,
            n_blocks,
            block_starts,
            bucket_bits: ceil_log2((n_keys / PAGE_KEYS).max(1)).min(fp_bits - 1),
            block_bits: ceil_log2(n_blocks),
            dir: vec![0],
            pages: Vec::new(),
            postings: Vec::new(),
            page: Vec::new(),
            page_bucket: 0,
            pending: None,
            zenc: ingest_raw::BlockEncoder::new(3),
            stats: SizeStats::default(),
        }
    }

    // Blocks with at most `k` of a term's rows also list those rows, so a reader finds them without
    // scanning the block.
    fn with_offsets(mut self, k: u32) -> Self {
        let max_rows = self.block_starts.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        (self.offsets_k, self.row_bits) = (k, if k > 0 { ceil_log2(max_rows as u64) } else { 0 });
        self
    }

    fn put_offsets(&self, w: &mut BitW, rows: &[u32], blocks: &[u32], counts: &[u32]) {
        let mut at = 0;
        for (&b, &c) in blocks.iter().zip(counts) {
            if c <= self.offsets_k {
                for &r in &rows[at..at + c as usize] {
                    w.put((r - self.block_starts[b as usize]) as u64, self.row_bits);
                }
            }
            at += c as usize;
        }
    }

    // Terms arrive in hash order, rows ascending.
    fn add(&mut self, hash: u64, rows: &[u32]) {
        let bucket = if self.bucket_bits == 0 { 0 } else { hash >> (64 - self.bucket_bits) };
        let rem = (hash >> (64 - self.fp_bits)) & ((1u64 << (self.fp_bits - self.bucket_bits)) - 1);
        if let Some(p) = &mut self.pending {
            if p.rem == rem && self.page_bucket == bucket {
                p.rows.extend_from_slice(rows);
                p.rows.sort_unstable();
                p.rows.dedup();
                p.merged = true;
                return;
            }
        }
        self.take_pending();
        while self.page_bucket < bucket {
            self.flush_page();
            self.page_bucket += 1;
        }
        self.pending = Some(PageEnt { rem, rows: rows.to_vec(), merged: false });
    }

    fn take_pending(&mut self) {
        if let Some(p) = self.pending.take() {
            self.page.push(p);
        }
    }

    fn flush_page(&mut self) {
        let ents = std::mem::take(&mut self.page);
        if ents.is_empty() {
            self.dir.push(self.pages.len() as u64);
            return;
        }
        let mut w = BitW::default();
        w.gamma(ents.len() as u64 + 1);
        w.put(self.postings.len() as u64, 40);
        let fp_k = rice_k(ents.last().unwrap().rem / ents.len() as u64);
        w.put(fp_k as u64, 6);
        let mut prev = 0u64;
        let mut merged_at = Vec::new();
        for (i, e) in ents.iter().enumerate() {
            w.rice(e.rem - prev, fp_k);
            prev = e.rem;
            if e.merged {
                merged_at.push(i as u64);
            }
            let df = e.rows.len() as u64;
            let (blocks, per_block) = block_counts(self.block_starts, &e.rows);
            w.gamma(df);
            if df > 1 {
                w.gamma(blocks.len() as u64);
            }
            if blocks.len() as u64 <= INLINE_MAX {
                put_inline(&mut w, &blocks, self.block_bits, self.n_blocks);
                put_block_counts(&mut w, &per_block, df);
                self.put_offsets(&mut w, &e.rows, &blocks, &per_block);
            } else {
                let enc = encode_posting(&blocks, self.n_blocks, &mut self.zenc);
                let mut cw = BitW::default();
                put_block_counts(&mut cw, &per_block, df);
                self.put_offsets(&mut cw, &e.rows, &blocks, &per_block);
                let mut rec = Vec::with_capacity(enc.len() + 16);
                append_uvarint(&mut rec, enc.len() as u64);
                rec.extend_from_slice(&enc);
                rec.extend_from_slice(&cw.finish());
                w.gamma(rec.len() as u64);
                self.postings.extend_from_slice(&rec);
            }
        }
        // Merged entries are rare, so a per-page trailer is cheaper than a per-key flag.
        w.gamma(merged_at.len() as u64 + 1);
        let pos_bits = ceil_log2(ents.len() as u64);
        for &m in &merged_at {
            w.put(m, pos_bits);
        }
        self.stats.keys += ents.len() as u64;
        self.stats.merged += merged_at.len() as u64;
        self.pages.extend_from_slice(&w.finish());
        self.dir.push(self.pages.len() as u64);
    }

    fn finish(mut self, out: &mut impl Write) -> Result<SizeStats, String> {
        self.take_pending();
        let n_buckets = 1u64 << self.bucket_bits;
        while self.page_bucket < n_buckets {
            self.flush_page();
            self.page_bucket += 1;
        }
        debug_assert_eq!(self.dir.len() as u64, n_buckets + 1);
        let dir_off = HEADER_LEN as u64;
        let pages_off = dir_off + self.dir.len() as u64 * 5;
        let postings_off = pages_off + self.pages.len() as u64;
        let mut head = Vec::with_capacity(HEADER_LEN + self.dir.len() * 5);
        head.extend_from_slice(MAGIC);
        // Slots 2, 3, 6 and 7 are the constants of the one remaining variant; slot 4 flags that
        // identifier-like tokens are left out; slots 0 and 5 are the row-offset limit and width (0
        // in indexes written before offsets).
        let (fp, bb) = (self.fp_bits as u64, self.bucket_bits as u64);
        let (k, rb) = (self.offsets_k as u64, self.row_bits as u64);
        for v in [k, fp, 1, 1, 1, rb, u32::MAX as u64, INLINE_MAX, bb, self.n_rows, self.n_blocks, dir_off, pages_off, postings_off] {
            head.extend_from_slice(&v.to_le_bytes());
        }
        for &d in &self.dir {
            head.extend_from_slice(&d.to_le_bytes()[..5]);
        }
        for section in [&head, &self.pages, &self.postings] {
            out.write_all(section).map_err(|e| e.to_string())?;
        }
        self.stats.pages_bytes = self.pages.len() as u64;
        self.stats.postings_bytes = self.postings.len() as u64;
        self.stats.total = postings_off + self.postings.len() as u64;
        Ok(self.stats)
    }
}

fn block_counts(starts: &[u32], rows: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let (mut blocks, mut counts): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let mut b = 0usize;
    for &r in rows {
        while starts[b + 1] <= r {
            b += 1;
        }
        if blocks.last() == Some(&(b as u32)) {
            *counts.last_mut().unwrap() += 1;
        } else {
            blocks.push(b as u32);
            counts.push(1);
        }
    }
    (blocks, counts)
}

// Sorted items with no pointer: the first as a fixed-width id, then gaps with a df-derived Rice k.
fn put_inline(w: &mut BitW, items: &[u32], item_bits: u32, universe: u64) {
    w.put(items[0] as u64, item_bits);
    let k = rice_k(universe / items.len() as u64);
    for p in items.windows(2) {
        w.rice((p[1] - p[0] - 1) as u64, k);
    }
}

// Per-block row counts; omitted when every block holds one row, which df == blocks already says.
fn put_block_counts(w: &mut BitW, counts: &[u32], df: u64) {
    if df > counts.len() as u64 {
        for &c in counts {
            w.gamma(c as u64);
        }
    }
}

fn get_block_counts(r: &mut BitR, n: usize, df: u64) -> Vec<u32> {
    if df > n as u64 { (0..n).map(|_| r.gamma() as u32).collect() } else { vec![1; n] }
}

// Rows within each block of at most `offsets_k` rows, None for the others.
fn get_offsets(r: &mut BitR, h: &Header, counts: &[u32]) -> Vec<Option<Vec<u32>>> {
    let some = |c: u32| h.offsets_k > 0 && c <= h.offsets_k;
    counts.iter().map(|&c| some(c).then(|| (0..c).map(|_| r.get(h.row_bits) as u32).collect())).collect()
}

fn skip_offsets(r: &mut BitR, h: &Header, counts: &[u32]) -> Vec<Option<Vec<u32>>> {
    let n: u64 = counts.iter().filter(|&&c| h.offsets_k > 0 && c <= h.offsets_k).map(|&c| c as u64).sum();
    r.skip(n * h.row_bits as u64);
    Vec::new()
}

fn get_inline(r: &mut BitR, n: usize, item_bits: u32, universe: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut v = r.get(item_bits);
    out.push(v as u32);
    let k = rice_k(universe / n as u64);
    for _ in 1..n {
        v = v.wrapping_add(r.rice(k)).wrapping_add(1);
        out.push(v as u32);
    }
    out
}

// ---- Reader -----------------------------------------------------------------

pub trait Ranged {
    fn read(&self, off: u64, len: usize) -> Result<Vec<u8>, String>;
}

impl Ranged for Vec<u8> {
    fn read(&self, off: u64, len: usize) -> Result<Vec<u8>, String> {
        let s = off as usize;
        self.get(s..s.checked_add(len).ok_or("read past end")?).map(|b| b.to_vec()).ok_or_else(|| "read past end".to_string())
    }
}

impl Ranged for &[u8] {
    fn read(&self, off: u64, len: usize) -> Result<Vec<u8>, String> {
        let s = off as usize;
        self.get(s..s.checked_add(len).ok_or("read past end")?).map(|b| b.to_vec()).ok_or_else(|| "read past end".to_string())
    }
}

impl Ranged for [u8] {
    fn read(&self, off: u64, len: usize) -> Result<Vec<u8>, String> {
        let s = off as usize;
        self.get(s..s.checked_add(len).ok_or("read past end")?).map(|b| b.to_vec()).ok_or_else(|| "read past end".to_string())
    }
}

// Exact ranged reads with accounting; POSIX_FADV_RANDOM keeps the kernel from reading ahead, the
// behaviour a bucket-backed reader with range GETs would have.
pub struct FileSrc {
    f: fs::File,
    base: u64, // where the index starts: 0 for a sidecar, the section offset inside an object
    len: u64,  // and its length; reads past it are errors
    pub ios: AtomicUsize,
    pub bytes: AtomicUsize,
}

impl FileSrc {
    pub fn open(p: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let f = fs::File::open(p).map_err(|e| format!("{}: {}", p.display(), e))?;
        unsafe {
            posix_fadvise(f.as_raw_fd(), 0, 0, 1);
        }
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        Ok(Self { f, base: 0, len, ios: AtomicUsize::new(0), bytes: AtomicUsize::new(0) })
    }
}

impl Ranged for FileSrc {
    fn read(&self, off: u64, len: usize) -> Result<Vec<u8>, String> {
        if off.checked_add(len as u64).is_none_or(|end| end > self.len) {
            return Err("term index read past its end".into());
        }
        let mut v = vec![0u8; len];
        self.f.read_exact_at(&mut v, self.base + off).map_err(|e| e.to_string())?;
        self.ios.fetch_add(1, Relaxed);
        self.bytes.fetch_add(len, Relaxed);
        Ok(v)
    }
}

#[derive(Clone, Debug)]
pub struct Header {
    fp_bits: u32,
    offsets_k: u32,
    row_bits: u32,
    skips_identifiers: bool,
    bucket_bits: u32,
    n_rows: u64,
    n_blocks: u64,
    dir_off: u64,
    pages_off: u64,
    postings_off: u64,
}

pub fn read_header<R: Ranged + ?Sized>(src: &R) -> Result<Header, String> {
    let b = src.read(0, HEADER_LEN)?;
    if &b[..8] != MAGIC {
        return Err("bad sidecar magic".into());
    }
    let u = |i: usize| u64::from_le_bytes(b[8 + i * 8..16 + i * 8].try_into().unwrap());
    let h = Header {
        fp_bits: u(1) as u32,
        offsets_k: u(0) as u32,
        row_bits: u(5) as u32,
        skips_identifiers: u(4) == 1,
        bucket_bits: u(8) as u32,
        n_rows: u(9),
        n_blocks: u(10),
        dir_off: u(11),
        pages_off: u(12),
        postings_off: u(13),
    };
    let ok = (1..64).contains(&u(1))
        && u(8) < u(1).min(64)
        && u(5) <= 32
        && u(0) <= 1 << 16
        && h.n_blocks <= u32::MAX as u64
        && h.n_rows <= u32::MAX as u64
        && h.dir_off == HEADER_LEN as u64
        && h.dir_off.checked_add(((1u64 << h.bucket_bits) + 1) * 5) == Some(h.pages_off)
        && h.pages_off <= h.postings_off;
    if !ok {
        return Err("corrupt term index header".into());
    }
    Ok(h)
}

#[derive(Debug, Clone)]
enum List {
    Inline { blocks: Vec<u32>, counts: Vec<u32>, rows: Vec<Option<Vec<u32>>> },
    Posting { off: u64, len: usize },
}

#[derive(Debug, Clone)]
pub struct Hit {
    pub df: u64,
    pub merged: bool, // terms sharing this fingerprint: df is the size of their row union
    pub n_blocks: usize,
    list: List,
}

// Err for a needle with non-word bytes, which spans tokens, or an identifier the index left out.
pub fn lookup<R: Ranged + ?Sized>(src: &R, h: &Header, term: &[u8]) -> Result<Option<Hit>, String> {
    if term.is_empty() || !term.iter().all(|&b| is_word_byte(b)) {
        return Err("term index only answers a single word".into());
    }
    if h.skips_identifiers && is_identifier(term) {
        return Err("term index leaves out identifier-like tokens".into());
    }
    let hash = xxh64(term);
    let bucket = if h.bucket_bits == 0 { 0 } else { hash >> (64 - h.bucket_bits) };
    let d = src.read(h.dir_off + bucket * 5, 10)?;
    let u40 = |b: &[u8]| {
        let mut w = [0u8; 8];
        w[..5].copy_from_slice(&b[..5]);
        u64::from_le_bytes(w)
    };
    let (a, z) = (u40(&d[..5]), u40(&d[5..]));
    if a == z {
        return Ok(None);
    }
    if a > z || h.pages_off + z > h.postings_off {
        return Err("corrupt term index directory".into());
    }
    let raw = src.read(h.pages_off + a, (z - a) as usize)?;
    let corrupt = || Err("corrupt term index page".to_string());
    let want = (hash >> (64 - h.fp_bits)) & ((1u64 << (h.fp_bits - h.bucket_bits)) - 1);
    let block_bits = ceil_log2(h.n_blocks);

    let mut r = BitR::new(&raw);
    // Every entry and merge mark takes at least a bit, which bounds both loops.
    let n = r.gamma() - 1;
    if n > raw.len() as u64 * 8 {
        return corrupt();
    }
    let n = n as usize;
    let mut post_off = r.get(40);
    let fp_k = r.get(6) as u32;
    let mut cur = 0u64;
    let mut found: Option<(usize, Hit)> = None;
    for i in 0..n {
        cur = cur.wrapping_add(r.rice(fp_k));
        let df = r.gamma();
        let nb = if df > 1 { r.gamma() } else { 1 };
        if df > h.n_rows || nb > h.n_blocks || nb > df {
            return corrupt();
        }
        let nb = nb as usize;
        let list = if nb as u64 <= INLINE_MAX {
            let blocks = get_inline(&mut r, nb, block_bits, h.n_blocks);
            let counts = get_block_counts(&mut r, nb, df);
            let rows = if cur == want && found.is_none() { get_offsets(&mut r, h, &counts) } else { skip_offsets(&mut r, h, &counts) };
            List::Inline { blocks, counts, rows }
        } else {
            let len = r.gamma();
            post_off = post_off.wrapping_add(len);
            List::Posting { off: post_off.wrapping_sub(len), len: len as usize }
        };
        if cur == want && found.is_none() {
            found = Some((i, Hit { df, merged: false, n_blocks: nb, list }));
        }
    }
    let n_merged = r.gamma() - 1;
    if n_merged > raw.len() as u64 * 8 {
        return corrupt();
    }
    let pos_bits = ceil_log2(n as u64);
    for _ in 0..n_merged {
        let pos = r.get(pos_bits) as usize;
        if let Some((fi, hit)) = &mut found {
            hit.merged |= pos == *fi;
        }
    }
    Ok(found.map(|(_, hit)| hit))
}

// Blocks and rows per block of a hit.
pub fn load_blocks<R: Ranged + ?Sized>(src: &R, h: &Header, hit: &Hit, zdec: &mut BlockDecoder) -> Result<(Vec<u32>, Vec<u32>, Vec<Option<Vec<u32>>>), String> {
    match &hit.list {
        List::Inline { blocks, counts, rows } => Ok((blocks.clone(), counts.clone(), rows.clone())),
        List::Posting { off, len } => {
            let b = src.read(h.postings_off.checked_add(*off).ok_or("corrupt term index posting")?, *len)?;
            let mut p = 0usize;
            let enc_len = read_uvarint(&b, &mut p)? as usize;
            let enc = b.get(p..).and_then(|t| t.get(..enc_len)).ok_or("corrupt term index posting")?;
            let blocks = decode_posting(enc, hit.n_blocks, h.n_blocks, zdec)?;
            let mut r = BitR::new(&b[p + enc_len..]);
            let c = get_block_counts(&mut r, blocks.len(), hit.df);
            let rows = get_offsets(&mut r, h, &c);
            Ok((blocks, c, rows))
        }
    }
}

// ---- Spill: tokenize to a temp file, sort shard by shard -------------------------

const N_SHARDS: usize = 256;
const BUF_RECS: usize = 32 * 1024 / std::mem::size_of::<Rec>();
const RELEASE_MAP_BLOCKS: usize = 64;
const MADV_DONTNEED: i32 = 4;

// 12 B in memory and on disk, so a shard reads and writes as raw bytes without packing.
#[derive(Clone, Copy)]
#[repr(C, packed(4))]
struct Rec {
    hash: u64,
    row: u32,
}

fn rec_bytes(r: &[Rec]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(r.as_ptr() as *const u8, std::mem::size_of_val(r)) }
}

fn rec_bytes_mut(r: &mut [Rec]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(r.as_mut_ptr() as *mut u8, std::mem::size_of_val(r)) }
}

struct SpoolTail {
    len: u64,
    extents: Vec<Vec<(u64, u32)>>, // per shard: (offset, records)
    charge: Option<resource_budget::Reservation>, // the file's bytes, against a disk budget
}

struct Spool {
    file: fs::File,
    tail: Mutex<SpoolTail>,
    disk: Option<std::sync::Arc<resource_budget::Budget>>,
}

impl Spool {
    // Already unlinked once this returns, so a crash leaves nothing behind.
    fn create(dir: &Path) -> Result<Self, String> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let p = dir.join(format!(".tix-spool-{}-{}", std::process::id(), SEQ.fetch_add(1, Relaxed)));
        let file = fs::OpenOptions::new().read(true).write(true).create_new(true).open(&p).map_err(|e| format!("{}: {}", p.display(), e))?;
        fs::remove_file(&p).map_err(|e| e.to_string())?;
        Ok(Spool { file, tail: Mutex::new(SpoolTail { len: 0, extents: vec![Vec::new(); N_SHARDS], charge: None }), disk: None })
    }

    // The lock only reserves the range, so a write stalled on writeback doesn't block the others.
    fn append(&self, shard: usize, recs: &[Rec]) -> Result<(), String> {
        let b = rec_bytes(recs);
        let off = {
            let mut t = self.tail.lock().unwrap();
            if let Some(d) = &self.disk {
                let more = d.reserve(b.len() as u64).map_err(|e| format!("resource exhausted: term index spool: {e}"))?;
                match &mut t.charge {
                    Some(c) => c.absorb(more),
                    c => *c = Some(more),
                }
            }
            let off = t.len;
            t.len += b.len() as u64;
            t.extents[shard].push((off, recs.len() as u32));
            off
        };
        self.file.write_all_at(b, off).map_err(|e| format!("spool write: {}", e))
    }

    fn load(&self, ext: &[(u64, u32)]) -> Result<Vec<Rec>, String> {
        let n: usize = ext.iter().map(|e| e.1 as usize).sum();
        let mut recs = vec![Rec { hash: 0, row: 0 }; n];
        let mut pos = 0usize;
        for &(off, m) in ext {
            let m = m as usize;
            self.file.read_exact_at(rec_bytes_mut(&mut recs[pos..pos + m]), off).map_err(|e| format!("spool read: {}", e))?;
            pos += m;
        }
        Ok(recs)
    }

    fn store(&self, ext: &[(u64, u32)], recs: &[Rec]) -> Result<(), String> {
        let mut pos = 0usize;
        for &(off, m) in ext {
            let m = m as usize;
            self.file.write_all_at(rec_bytes(&recs[pos..pos + m]), off).map_err(|e| format!("spool write: {}", e))?;
            pos += m;
        }
        Ok(())
    }
}

struct TokState {
    cap: usize,
    bufs: Vec<Vec<Rec>>,
    row_hashes: Vec<u64>,
}

impl TokState {
    fn new(cap: usize) -> Self {
        Self { cap, bufs: (0..N_SHARDS).map(|_| Vec::new()).collect(), row_hashes: Vec::new() }
    }

    fn add_row(&mut self, spool: &Spool, row: u32, bytes: &[u8]) -> Result<(), String> {
        let hs = &mut self.row_hashes;
        hs.clear();
        hs.extend(indexed_words(bytes).map(xxh64));
        hs.sort_unstable();
        hs.dedup();
        for &hash in hs.iter() {
            let shard = (hash >> 56) as usize;
            let buf = &mut self.bufs[shard];
            if buf.capacity() == 0 {
                buf.reserve_exact(self.cap);
            }
            buf.push(Rec { hash, row });
            if buf.len() == self.cap {
                spool.append(shard, buf)?;
                buf.clear();
            }
        }
        Ok(())
    }

    fn flush(&mut self, spool: &Spool) -> Result<(), String> {
        for (shard, buf) in self.bufs.iter_mut().enumerate() {
            if !buf.is_empty() {
                spool.append(shard, buf)?;
            }
            *buf = Vec::new();
        }
        Ok(())
    }
}

fn block_starts_of(obj: &TslogObject<'_>) -> Vec<u32> {
    let mut s = Vec::with_capacity(obj.entries.len() + 1);
    let mut acc = 0u32;
    s.push(0);
    for e in &obj.entries {
        acc += e.count as u32;
        s.push(acc);
    }
    s
}

// Calls `f(row_in_block, bytes)` for every row of block `b`.
fn for_each_block_row(
    obj: &mut TslogObject<'_>,
    b: usize,
    zdec: &mut BlockDecoder,
    scratch: &mut Vec<u8>,
    mut f: impl FnMut(usize, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    if let Some(lines) = &obj.lines {
        let mut result = Ok(());
        lines.each(&lines.rows(b, None), |row, message| {
            if result.is_ok() {
                result = f((row - lines.starts[b]) as usize, message);
            }
        })?;
        return result;
    }
    let rows = obj.entries[b].count;
    let cr = obj.entries[b].col_ranges.get("_msg").copied().ok_or("no _msg column")?;
    let raw = obj.column(b, cr, scratch)?;
    let dense = decode_any_column(raw, rows, zdec)?;
    for (r, bytes) in dense.iter().enumerate() {
        f(r, bytes)?;
    }
    Ok(())
}

fn run_workers(threads: usize, f: impl Fn() -> Result<(), String> + Sync) -> Result<(), String> {
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1)).map(|_| s.spawn(&f)).collect();
        hs.into_iter().try_for_each(|h| h.join().map_err(|_| "worker panicked".to_string())?)
    })
}

// Spills every row's (hash, row) pairs on `threads` workers; returns the block starts.
fn tokenize_object(path: &Path, threads: usize, spool: &Spool) -> Result<Vec<u32>, String> {
    let data = MmapBytes::open(path)?;
    let starts = {
        let mut z = BlockDecoder::new();
        let obj = TslogObject::open(&data, &mut z)?;
        block_starts_of(&obj)
    };
    let cursor = AtomicUsize::new(0);
    let n_blocks = starts.len() - 1;
    run_workers(threads, || {
        let mut zdec = BlockDecoder::new();
        let mut obj = TslogObject::open(&data, &mut zdec)?;
        // Clones share decoded pages, so the workers hold one copy of the dictionaries between them.
        let mut st = TokState::new(BUF_RECS);
        let mut scratch = Vec::new();
        loop {
            let b = cursor.fetch_add(1, Relaxed);
            if b >= n_blocks {
                return st.flush(spool);
            }
            // Finished blocks are not read again, so their pages needn't stay in this process's RSS.
            if b % RELEASE_MAP_BLOCKS == 0 {
                unsafe { madvise(data.ptr, data.len, MADV_DONTNEED) };
            }
            let base = starts[b];
            for_each_block_row(&mut obj, b, &mut zdec, &mut scratch, |r, bytes| st.add_row(spool, base + r as u32, bytes))?;
        }
    })?;
    Ok(starts)
}

#[derive(Default)]
struct SortStats {
    keys: u64,
    pairs: u64,
    max_shard: u64,
    spool_bytes: u64,
}

type Mem<'a> = Option<&'a std::sync::Arc<resource_budget::Budget>>;

// Holds `held` at `bytes` of `memory`, the build's in-memory pairs and output.
fn charge(memory: Mem, held: &mut Option<resource_budget::Reservation>, bytes: u64) -> Result<(), String> {
    let Some(m) = memory else { return Ok(()) };
    let have = held.as_ref().map_or(0, |h| h.bytes());
    if bytes <= have {
        held.as_mut().map(|h| h.shrink_to(bytes));
        return Ok(());
    }
    let more = m.reserve(bytes - have).map_err(|e| format!("resource exhausted: term index build: {e}"))?;
    match held {
        Some(h) => h.absorb(more),
        h => *h = Some(more),
    }
    Ok(())
}

fn shard_bytes(ext: &[(u64, u32)]) -> u64 {
    ext.iter().map(|e| e.1 as u64).sum::<u64>() * std::mem::size_of::<Rec>() as u64
}

// Sorts each shard in place in the temp file and counts keys, which `Builder::new` needs up front.
fn sort_shards(spool: &Spool, threads: usize, memory: Mem) -> Result<SortStats, String> {
    let tail = spool.tail.lock().unwrap();
    let cursor = AtomicUsize::new(0);
    let total = Mutex::new(SortStats { spool_bytes: tail.len, ..Default::default() });
    run_workers(threads, || loop {
        let i = cursor.fetch_add(1, Relaxed);
        let Some(ext) = tail.extents.get(i) else { return Ok(()) };
        let mut held = None;
        charge(memory, &mut held, shard_bytes(ext))?;
        let mut recs = spool.load(ext)?;
        recs.sort_unstable_by_key(|r| (r.hash, r.row));
        spool.store(ext, &recs)?;
        let keys = recs.chunk_by(|a, b| { let (x, y) = (a.hash, b.hash); x == y }).count() as u64;
        let mut t = total.lock().unwrap();
        t.keys += keys;
        t.pairs += recs.len() as u64;
        t.max_shard = t.max_shard.max(recs.len() as u64);
    })?;
    Ok(total.into_inner().unwrap())
}

// Feeds the sorted shards to the builder in hash order, one shard in memory at a time.
fn build_sidecar(spool: &Spool, starts: &[u32], keys: u64, fp_bits: u32, offsets_k: u32, memory: Mem, out: &mut impl Write) -> Result<SizeStats, String> {
    let n_rows = *starts.last().unwrap_or(&0) as u64;
    let mut b = Builder::new(fp_bits, keys, n_rows, starts).with_offsets(offsets_k);
    let mut rows: Vec<u32> = Vec::new();
    let tail = spool.tail.lock().unwrap();
    let mut held = None;
    for ext in &tail.extents {
        charge(memory, &mut held, shard_bytes(ext) + (b.pages.len() + b.postings.len()) as u64)?;
        let recs = spool.load(ext)?;
        for term in recs.chunk_by(|a, b| { let (x, y) = (a.hash, b.hash); x == y }) {
            rows.clear();
            rows.extend(term.iter().map(|r| r.row));
            b.add(term[0].hash, &rows);
        }
    }
    b.finish(out)
}

/// Builds an object's term index from the rows compaction writes, fed block by block in object
/// order and spilled to an unlinked file in `dir`.
pub struct RowTokens {
    spool: Spool,
    memory: Option<std::sync::Arc<resource_budget::Budget>>,
    bufs: Option<resource_budget::Reservation>, // the tokenizers' per-shard buffers
    states: Vec<TokState>,
    starts: Vec<u32>,
    offsets_k: u32,
    fp_bits: u32,
}

impl RowTokens {
    /// `disk`, when given, is charged for the spill file as it grows, and `memory` for the pairs
    /// and index bytes the sort and build hold. Blocks holding at most `offsets_k` of a word's rows
    /// list them (0: counts and block lists only).
    pub fn new(
        dir: &Path,
        threads: usize,
        disk: Option<std::sync::Arc<resource_budget::Budget>>,
        memory: Option<std::sync::Arc<resource_budget::Budget>>,
        offsets_k: u32,
    ) -> Result<Self, String> {
        let states = (0..threads.max(1)).map(|_| TokState::new(BUF_RECS)).collect();
        #[cfg(any(test, feature = "test-support"))]
        let fp_bits = TEST_FP_BITS.with(|c| c.get());
        #[cfg(not(any(test, feature = "test-support")))]
        let fp_bits = DEFAULT_FP_BITS;
        let mut bufs = None;
        charge(memory.as_ref(), &mut bufs, (threads.max(1) * N_SHARDS * BUF_RECS * std::mem::size_of::<Rec>()) as u64)?;
        Ok(Self { spool: Spool { disk, ..Spool::create(dir)? }, memory, bufs, states, starts: vec![0], offsets_k, fp_bits })
    }

    pub fn add_block(&mut self, rows: &[&[u8]]) -> Result<(), String> {
        let base = *self.starts.last().unwrap();
        let end = u32::try_from(base as usize + rows.len()).map_err(|_| "term index: too many rows")?;
        let per = rows.len().div_ceil(self.states.len()).max(1);
        let spool = &self.spool;
        std::thread::scope(|s| {
            let hs: Vec<_> = self.states.iter_mut().zip(rows.chunks(per)).enumerate().map(|(i, (st, part))| {
                s.spawn(move || part.iter().enumerate().try_for_each(|(j, r)| st.add_row(spool, base + (i * per + j) as u32, r)))
            }).collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| "tokenizer panicked".to_string())?)
        })?;
        self.starts.push(end);
        Ok(())
    }

    /// Writes the TIX1 bytes to `out` and returns their length.
    pub fn write(mut self, out: &mut impl Write) -> Result<usize, String> {
        let threads = self.states.len();
        for st in &mut self.states {
            st.flush(&self.spool)?;
        }
        self.states.clear();
        self.bufs = None;
        let st = sort_shards(&self.spool, threads, self.memory.as_ref())?;
        Ok(build_sidecar(&self.spool, &self.starts, st.keys, self.fp_bits, self.offsets_k, self.memory.as_ref(), out)?.total as usize)
    }
}

/// Object section holding a TIX1 index of the object's rows (`compact --term-index`). Version 2
/// adds row offsets; version 1 sections read the same, without them.
pub const SECTION: u16 = 13;
pub const SECTION_VERSION: u16 = 2;

// Blocks holding at most this many of a term's rows list them, at `row_bits` per row. On the GH
// Archive fixture K=2 covers 79% of block entries for +71% index bytes, K=8 93% for +114%.
pub const OFFSETS_K: u32 = 8;

/// The term-index section of the object at `path` as a ranged source, found with two small reads
/// of the object's tail; None when the object has none.
pub fn open_section(path: &Path) -> Result<Option<FileSrc>, String> {
    let mut src = FileSrc::open(path)?;
    let size = src.f.metadata().map_err(|e| e.to_string())?.len() as usize;
    if size < 16 {
        return Err("object too small".into());
    }
    let t = src.read((size - 16) as u64, 16)?;
    if &t[12..] != b"TSL3" {
        return Err("bad magic (expected TSL3)".into());
    }
    let dir_len = u32::from_le_bytes(t[..4].try_into().unwrap()) as usize;
    let mut dir = src.read(size.checked_sub(16 + dir_len).ok_or("corrupt section dir")? as u64, dir_len)?;
    dir.extend_from_slice(&t[..4]);
    let Some(s) = parse_section_directory(&dir, size)?.into_iter().find(|s| s.kind == SECTION) else {
        return Ok(None);
    };
    // The section is optional, so one this reader doesn't know is as good as none.
    if s.version > SECTION_VERSION {
        return Ok(None);
    }
    (src.base, src.len) = (s.off as u64, s.len as u64);
    Ok(Some(src))
}

/// Whether a term index can answer `word`: one token of word bytes, not an identifier.
pub fn answers(word: &[u8]) -> bool {
    !word.is_empty() && word.iter().all(|&b| is_word_byte(b)) && !is_identifier(word)
}

/// Rows and blocks holding `word` across the objects at `paths`, from their term-index sections;
/// None unless every object has one and none merged the word's fingerprint with another term's.
pub fn count_word<'p>(paths: impl IntoIterator<Item = &'p Path>, word: &[u8]) -> Result<Option<(u64, u64)>, String> {
    if !answers(word) {
        return Ok(None);
    }
    let (mut rows, mut blocks) = (0u64, 0u64);
    for p in paths {
        let Some(src) = open_section(p)? else { return Ok(None) };
        match lookup(&src, &read_header(&src)?, word)? {
            Some(hit) if hit.merged => return Ok(None),
            Some(hit) => (rows, blocks) = (rows + hit.df, blocks + hit.n_blocks as u64),
            None => {}
        }
    }
    Ok(Some((rows, blocks)))
}

/// A block holding a word: its row count and, for sparse blocks, the rows within it.
pub struct BlockHits {
    pub block: usize,
    pub count: Option<u32>,
    pub rows: Option<Vec<u32>>,
}

/// The blocks of the object at `path` holding `word` from the object's term index; None when it
/// has none or can't answer `word`. A merged fingerprint makes the blocks a superset and the counts
/// upper bounds, so then neither counts nor rows are given.
pub fn word_blocks(path: &Path, word: &[u8]) -> Result<Option<Vec<BlockHits>>, String> {
    if !answers(word) {
        return Ok(None);
    }
    match open_section(path)? {
        Some(src) => word_blocks_in(&src, word),
        None => Ok(None),
    }
}

/// `word_blocks` from a term index read through `src`.
pub fn word_blocks_in<R: Ranged + ?Sized>(src: &R, word: &[u8]) -> Result<Option<Vec<BlockHits>>, String> {
    if !answers(word) {
        return Ok(None);
    }
    let h = read_header(src)?;
    let Some(hit) = lookup(src, &h, word)? else { return Ok(Some(Vec::new())) };
    let (blocks, counts, rows) = load_blocks(src, &h, &hit, &mut BlockDecoder::new())?;
    let rows = rows.into_iter().chain(std::iter::repeat(None));
    let hits = blocks.into_iter().zip(counts).zip(rows).map(|((b, c), r)| {
        let exact = !hit.merged;
        BlockHits { block: b as usize, count: exact.then_some(c), rows: r.filter(|_| exact) }
    });
    Ok(Some(hits.collect()))
}

/// Statistics from writing one independently readable term-index sidecar.
pub struct BuildReport {
    pub rows: u32,
    pub blocks: usize,
    pub terms: u64,
    pub pairs: u64,
    pub spool_bytes: u64,
    pub max_shard: u64,
    pub size: SizeStats,
    pub tokenize_seconds: f64,
    pub sort_seconds: f64,
    pub build_seconds: f64,
    pub cpu_seconds: f64,
    pub tokenize_rss: u64,
    pub peak_rss: u64,
}

/// Build a sidecar for one object. Store discovery and publication policy belong to the caller.
pub fn build_file(input: &Path, output: &Path, scratch: &Path, threads: usize, fp_bits: u32) -> Result<BuildReport, String> {
    if !(8..=63).contains(&fp_bits) { return Err("--fp-bits must be in 8..=63".into()); }
    let (t0, c0) = (Instant::now(), cpu_seconds());
    let spool = Spool::create(scratch)?;
    let starts = tokenize_object(input, threads, &spool)?;
    let (t1, rss1) = (t0.elapsed().as_secs_f64(), peak_rss_bytes());
    let st = sort_shards(&spool, threads, None)?;
    let t2 = t0.elapsed().as_secs_f64();
    let tmp = output.with_extension("tix.tmp");
    let mut f = std::io::BufWriter::new(fs::File::create(&tmp).map_err(|e| e.to_string())?);
    let size = build_sidecar(&spool, &starts, st.keys, fp_bits, 0, None, &mut f)?;
    f.flush().map_err(|e| e.to_string())?;
    fs::rename(&tmp, output).map_err(|e| e.to_string())?;
    Ok(BuildReport { rows: *starts.last().unwrap_or(&0), blocks: starts.len()-1, terms: st.keys,
        pairs: st.pairs, spool_bytes: st.spool_bytes, max_shard: st.max_shard, size,
        tokenize_seconds: t1, sort_seconds: t2-t1, build_seconds: t0.elapsed().as_secs_f64()-t2,
        cpu_seconds: cpu_seconds()-c0, tokenize_rss: rss1, peak_rss: peak_rss_bytes() })
}

// ---- Tests --------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use crate::contains_word_bytes;
    use super::*;

    const TRICKY: &[&str] = &[
        r#"{"a":"clickhouse"}"#,
        r#"{"a":"x\nclickhouse y"}"#,           // raw escape: the token is `nclickhouse`
        r#"{"a":"\"clickhouse\""}"#,            // an escaped quote is punctuation
        r#"{"clickhouse":1}"#,                  // key, reconstructed rows include keys
        "caf\u{e9}clickhouse\u{e9}",            // high bytes are not word bytes
        "_clickhouse clickhouse_ clickhouse1",  // word bytes either side
        "ClickHouse CLICKHOUSE",                // case-sensitive
        "click-house click.house",
        "",
        "\u{1F600}",
        "plain words words words",
    ];


    fn starts_for(n: usize, block_size: usize) -> Vec<u32> {
        let mut starts: Vec<u32> = (0..n).step_by(block_size).map(|x| x as u32).collect();
        starts.push(n as u32);
        starts
    }

    // Spills through two states taking alternate rows, which is how racing workers interleave.
    fn side_of(rows: &[&[u8]], block_size: usize, fp_bits: u32) -> (Vec<u8>, SizeStats, Vec<u32>) {
        let spool = Spool::create(&std::env::temp_dir()).unwrap();
        let (mut a, mut b) = (TokState::new(3), TokState::new(3));
        for (i, r) in rows.iter().enumerate().rev() {
            if i % 2 == 0 { a.add_row(&spool, i as u32, r).unwrap() } else { b.add_row(&spool, i as u32, r).unwrap() }
        }
        a.flush(&spool).unwrap();
        b.flush(&spool).unwrap();
        let starts = starts_for(rows.len(), block_size);
        let st = sort_shards(&spool, 2, None).unwrap();
        let mut side = Vec::new();
        let size = build_sidecar(&spool, &starts, st.keys, fp_bits, 0, None, &mut side).unwrap();
        assert_eq!(size.total, side.len() as u64);
        (side, size, starts)
    }

    fn truth(rows: &[&[u8]], term: &[u8]) -> u64 {
        rows.iter().filter(|r| contains_word_bytes(r, term)).count() as u64
    }

    fn corpus() -> Vec<Vec<u8>> {
        let mut rows: Vec<Vec<u8>> = TRICKY.iter().map(|s| s.as_bytes().to_vec()).collect();
        for i in 0..400u32 {
            rows.push(format!("w{} common {} {}", i, if i % 2 == 0 { "even" } else { "odd" }, if i % 37 == 0 { "rare37" } else { "" }).into_bytes());
        }
        rows
    }

    #[test]
    fn every_word_and_nonword_matches_contains_word_bytes() {
        let owned = corpus();
        let rows: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let mut needles: Vec<Vec<u8>> = vec![
            b"clickhouse".to_vec(),
            b"nclickhouse".to_vec(),
            b"click".to_vec(),
            b"house".to_vec(),
            b"caf".to_vec(),
            b"_clickhouse".to_vec(),
            b"absent_word".to_vec(),
            b"qzkvxjwmpltr".to_vec(),
            b"4dffe6f2e3796348c27a".to_vec(),
            b"4dffe6f2e3796348c27g".to_vec(),
        ];
        needles.extend(rows.iter().flat_map(|r| words(r)).map(|w| w.to_vec()));
        needles.sort();
        needles.dedup();
        // rows 0, 2, 3, 4 of TRICKY; the raw `\\nclickhouse` of row 1 does not count.
        assert_eq!(truth(&rows, b"clickhouse"), 4);
        assert!(!contains_word_bytes(rows[1], b"clickhouse"));
        assert!(contains_word_bytes(rows[1], b"nclickhouse"));
        let (side, ..) = side_of(&rows, 7, DEFAULT_FP_BITS);
        let h = read_header(&side).unwrap();
        assert!(needles.iter().any(|n| is_identifier(n)), "corpus needs an identifier");
        for n in &needles {
            if is_identifier(n) {
                assert!(lookup(&side, &h, n).is_err());
                continue;
            }
            let df = lookup(&side, &h, n).unwrap().map_or(0, |hit| hit.df);
            assert_eq!(df, truth(&rows, n), "{:?}", String::from_utf8_lossy(n));
        }
    }

    #[test]
    fn block_lists_hold_rows_per_block() {
        let owned = corpus();
        let rows: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let (side, _, starts) = side_of(&rows, 7, DEFAULT_FP_BITS);
        let h = read_header(&side).unwrap();
        let mut z = BlockDecoder::new();
        // `common` and `even` span more than INLINE_MAX blocks, the others stay in the page.
        for t in [&b"common"[..], b"even", b"rare37", b"w5", b"clickhouse"] {
            let hit = lookup(&side, &h, t).unwrap().unwrap();
            let (blocks, counts, _) = load_blocks(&side, &h, &hit, &mut z).unwrap();
            assert_eq!(hit.df, truth(&rows, t));
            assert_eq!(counts.iter().map(|&x| x as u64).sum::<u64>(), hit.df);
            for (b, n) in blocks.iter().zip(&counts) {
                let (a, e) = (starts[*b as usize] as usize, starts[*b as usize + 1] as usize);
                assert_eq!(truth(&rows[a..e], t), *n as u64);
            }
        }
    }

    #[test]
    fn needle_with_nonword_bytes_declines_to_answer() {
        let rows: Vec<&[u8]> = vec![b"click-house", b"click house"];
        let (side, ..) = side_of(&rows, 1, DEFAULT_FP_BITS);
        let h = read_header(&side).unwrap();
        assert!(lookup(&side, &h, b"click-house").is_err());
        assert!(lookup(&side, &h, b"").is_err());
    }

    #[test]
    fn empty_input_answers_zero() {
        let (side, size, _) = side_of(&[], 1, DEFAULT_FP_BITS);
        assert_eq!(size.keys, 0);
        let h = read_header(&side).unwrap();
        assert!(lookup(&side, &h, b"word").unwrap().is_none());
    }

    #[test]
    fn narrow_fingerprints_merge_into_row_unions() {
        // At 10 bits, 400 keys merge: no term is lost, and df only grows where the merge is flagged.
        let owned = corpus();
        let rows: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let (side, size, _) = side_of(&rows, 7, 10);
        assert!(size.merged > 0, "expected merged entries at 10 bits");
        let h = read_header(&side).unwrap();
        for w in rows.iter().flat_map(|r| indexed_words(r)) {
            let hit = lookup(&side, &h, w).unwrap().unwrap();
            let t = truth(&rows, w);
            assert!(if hit.merged { hit.df >= t } else { hit.df == t }, "{:?}", String::from_utf8_lossy(w));
        }
    }

    #[test]
    fn spilled_build_matches_in_memory_build() {
        let owned = corpus();
        let rows: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let (side, _, starts) = side_of(&rows, 7, 40);
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            let mut hs: Vec<u64> = indexed_words(r).map(xxh64).collect();
            hs.sort_unstable();
            hs.dedup();
            pairs.extend(hs.into_iter().map(|h| (h, i as u32)));
        }
        pairs.sort_unstable();
        let mut distinct: Vec<u64> = pairs.iter().map(|p| p.0).collect();
        distinct.dedup();
        let mut b = Builder::new(40, distinct.len() as u64, rows.len() as u64, &starts);
        for h in distinct {
            let rs: Vec<u32> = pairs.iter().filter(|p| p.0 == h).map(|p| p.1).collect();
            b.add(h, &rs);
        }
        let mut want = Vec::new();
        b.finish(&mut want).unwrap();
        assert!(side == want);
    }

    #[test]
    fn corrupt_sections_fail_cleanly() {
        let starts: Vec<u32> = (0..=12).map(|b| b * 50).collect();
        let words: Vec<String> = (0..40).map(|i| format!("w{}x", "q".repeat(i % 7 + 1)) + &"z".repeat(i / 7)).collect();
        let mut sorted: Vec<(u64, Vec<u32>)> = words.iter().enumerate()
                        // Dense words get posting lists, sparse ones (i >= 20) inline lists with row offsets.
            .map(|(i, w)| (xxh64(w.as_bytes()), (0..600u32).filter(|&r| if i < 20 { (r * 7 + i as u32) % (i as u32 % 5 + 1) == 0 } else { r % 197 == i as u32 }).collect()))
            .collect();
        sorted.sort();
        let mut b = Builder::new(48, sorted.len() as u64, 600, &starts).with_offsets(4);
        for (h, rows) in &sorted {
            b.add(*h, rows);
        }
        let mut good = Vec::new();
        b.finish(&mut good).unwrap();
        let probe = |side: &[u8]| -> Result<(), String> {
            let h = read_header(side)?;
            for w in [0, 3, 20, 33].map(|i| &words[i]) {
                if let Some(hit) = lookup(side, &h, w.as_bytes())? {
                    load_blocks(side, &h, &hit, &mut BlockDecoder::new())?;
                }
            }
            Ok(())
        };
        probe(&good).unwrap();
        for n in 0..good.len() {
            let _ = probe(&good[..n]);
        }
        for bit in 0..good.len() * 8 {
            let mut bad = good.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            let _ = probe(&bad);
        }
    }

    #[test]
    fn row_offsets_list_blocks_up_to_k_and_v1_has_none() {
        const K: u32 = 3;
        let starts: Vec<u32> = (0..=8).map(|b| b * 100).collect();
        // Per block hit counts around K: inline (at most INLINE_MAX blocks) and posting lists.
        let terms: [(&[u8], &[u32]); 2] = [(b"alpha", &[K, K + 1, 1]), (b"beta", &[K, K + 1, 1, 2, 0, K, 0, 7])];
        let rows_of = |counts: &[u32]| -> Vec<u32> {
            counts.iter().enumerate().flat_map(|(b, &c)| (0..c).map(move |i| b as u32 * 100 + 7 + i * 13)).collect()
        };
        let mut sorted: Vec<_> = terms.iter().map(|(w, c)| (xxh64(w), rows_of(c))).collect();
        sorted.sort();
        for k in [0, K] {
            let mut b = Builder::new(48, 2, 800, &starts).with_offsets(k);
            for (h, rows) in &sorted {
                b.add(*h, rows);
            }
            let mut side = Vec::new();
            b.finish(&mut side).unwrap();
            let h = read_header(&side).unwrap();
            for (w, counts) in terms {
                let hit = lookup(&side, &h, w).unwrap().unwrap();
                let (blocks, got_counts, rows) = load_blocks(&side, &h, &hit, &mut BlockDecoder::new()).unwrap();
                let want: Vec<(u32, u32)> = counts.iter().enumerate().filter(|p| *p.1 > 0).map(|(b, &c)| (b as u32, c)).collect();
                assert_eq!(blocks.iter().copied().zip(got_counts.iter().copied()).collect::<Vec<_>>(), want);
                for ((b, c), r) in want.iter().zip(&rows) {
                    let listed = (0..*c).map(|i| 7 + i * 13).collect::<Vec<u32>>();
                    assert_eq!(r.as_ref(), (k > 0 && *c <= k).then_some(&listed), "{} block {b} k={k}", String::from_utf8_lossy(w));
                }
            }
        }
    }

    #[test]
    fn spool_and_build_are_charged_to_their_budgets() {
        let rows: Vec<Vec<u8>> = (0..200).map(|i| format!("word{} other{}", i, i * 7).into_bytes()).collect();
        let rows: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
        let bufs = (2 * N_SHARDS * BUF_RECS * std::mem::size_of::<Rec>()) as u64;
        let budget = resource_budget::Budget::new;
        for (disk, mem, ok) in [(64u64, u64::MAX, false), (1 << 20, u64::MAX, true), (1 << 20, bufs - 1, false), (1 << 20, bufs, true)] {
            let mem = budget(mem);
            let built = RowTokens::new(&std::env::temp_dir(), 2, Some(budget(disk)), Some(mem.clone()), OFFSETS_K).and_then(|mut t| {
                t.add_block(&rows)?;
                t.write(&mut Vec::new())
            });
            assert_eq!(built.is_ok(), ok, "{disk} {built:?}");
            if !ok {
                assert!(built.unwrap_err().contains("resource exhausted"));
            }
            assert_eq!(mem.used(), 0);
        }
        // The build holds a shard and the index bytes so far.
        let (spool, mut st) = (Spool::create(&std::env::temp_dir()).unwrap(), TokState::new(3));
        rows.iter().enumerate().for_each(|(i, r)| st.add_row(&spool, i as u32, r).unwrap());
        st.flush(&spool).unwrap();
        let keys = sort_shards(&spool, 2, None).unwrap().keys;
        let mem = budget(256);
        let built = build_sidecar(&spool, &starts_for(rows.len(), 7), keys, DEFAULT_FP_BITS, OFFSETS_K, Some(&mem), &mut Vec::new());
        assert!(built.unwrap_err().contains("resource exhausted"));
        assert_eq!(mem.used(), 0);
    }

    #[test]
    fn posting_encodings_round_trip() {
        let mut z = ingest_raw::BlockEncoder::new(3);
        let mut d = BlockDecoder::new();
        for (items, u) in [
            (vec![5u32], 1000u64),
            (vec![0, 1, 2, 3, 999], 1000),
            ((0..1000).collect::<Vec<u32>>(), 1000),
            ((0..500).map(|x| x * 2).collect(), 1000),
            ((0..64).map(|x| 100_000 + x * 7).collect(), 2_000_000),
        ] {
            let enc = encode_posting(&items, u, &mut z);
            assert_eq!(decode_posting(&enc, items.len(), u, &mut d).unwrap(), items);
        }
    }

    #[test]
    fn bit_codes_round_trip() {
        let mut w = BitW::default();
        let vals = [0u64, 1, 5, 1023, (1u64 << 40) + 3, u32::MAX as u64, u64::MAX >> 1];
        for &v in &vals {
            w.put(v, 64);
            w.gamma(v + 1);
            w.rice(v % 4096, 5);
        }
        let b = w.finish();
        let mut r = BitR::new(&b);
        for &v in &vals {
            assert_eq!(r.get(64), v);
            assert_eq!(r.gamma(), v + 1);
            assert_eq!(r.rice(5), v % 4096);
        }
    }
}
