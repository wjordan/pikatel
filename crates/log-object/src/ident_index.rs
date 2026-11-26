//! Optional block filters for identifiers excluded from the word index.
//! Maximal-run lengths make whole-run Bloom probes safe for substring queries.
use super::ingest_raw::HashSet64;
use super::{bloom_may_contain, xxh64};
use super::ingest_raw::{append_uvarint, build_bloom_with_floor};

pub const SECTION: u16 = 11;
pub const VERSION: u16 = 2;

fn member(b: u8, dotted: bool) -> bool {
    if dotted { b.is_ascii_digit() || b == b'.' } else { b.is_ascii_hexdigit() }
}

pub fn encode(messages: &[&[u8]]) -> Vec<u8> {
    encode_with_bits(messages, 7)
}

/// Hex and digit-or-dot membership bitmasks for 64 bytes.
fn classify(buf: &[u8; 64]) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let (mut hex, mut dot) = (0u64, 0u64);
        // SAFETY: SSE2 is part of the x86_64 baseline; loads stay inside `buf`.
        unsafe {
            let below = |v, lo: u8, n: u8| {
                let x = _mm_sub_epi8(v, _mm_set1_epi8(lo as i8));
                _mm_cmpeq_epi8(_mm_min_epu8(x, _mm_set1_epi8(n as i8 - 1)), x)
            };
            for k in 0..4 {
                let v = _mm_loadu_si128(buf.as_ptr().add(16 * k).cast());
                let digit = below(v, b'0', 10);
                let alpha = below(_mm_or_si128(v, _mm_set1_epi8(0x20)), b'a', 6);
                let point = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'.' as i8));
                hex |= (_mm_movemask_epi8(_mm_or_si128(digit, alpha)) as u16 as u64) << (16 * k);
                dot |= (_mm_movemask_epi8(_mm_or_si128(digit, point)) as u16 as u64) << (16 * k);
            }
        }
        (hex, dot)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (mut hex, mut dot) = (0u64, 0u64);
        for (i, &b) in buf.iter().enumerate() {
            hex |= (b.is_ascii_hexdigit() as u64) << i;
            dot |= ((b.is_ascii_digit() || b == b'.') as u64) << i;
        }
        (hex, dot)
    }
}

/// Calls `f(start, end)` for each run of at least four set bits, in order. Bits past the end must be clear.
fn long_runs(mask: &[u64], mut f: impl FnMut(usize, usize)) {
    let word = |w: usize| mask.get(w).copied().unwrap_or(0);
    // Bit i of starts(w) is set when bits i..i+4 of the mask are all set.
    let starts = |w: usize| {
        let (m, n) = (word(w), word(w + 1));
        m & (m >> 1 | n << 63) & (m >> 2 | n << 62) & (m >> 3 | n << 61)
    };
    let mut pos = 0;
    loop {
        let mut w = pos / 64;
        let mut bits = starts(w) & (!0u64 << (pos % 64));
        while bits == 0 {
            w += 1;
            if w >= mask.len() { return; }
            bits = starts(w);
        }
        let start = w * 64 + bits.trailing_zeros() as usize;
        let mut zeros = !word(w) & (!0u64 << (start % 64));
        while zeros == 0 {
            w += 1;
            zeros = !word(w);
        }
        pos = w * 64 + zeros.trailing_zeros() as usize;
        f(start, pos);
    }
}

/// Hashes of the longest runs seen so far; only those runs reach the Bloom.
#[derive(Default)]
struct LongestRuns { max_len: usize, hashes: HashSet64 }

impl LongestRuns {
    fn add(&mut self, run: &[u8]) {
        if run.len() > self.max_len {
            self.max_len = run.len();
            self.hashes.clear();
        }
        if run.len() == self.max_len { self.hashes.insert(xxh64(run)); }
    }
}

/// Manual sizing probes can compare false positives at a fixed bits-per-key budget.
pub fn encode_with_bits(messages: &[&[u8]], bits_per_key: usize) -> Vec<u8> {
    let (mut hex, mut dotted) = (LongestRuns::default(), LongestRuns::default());
    // A minimum 8-gram hash per 40-byte window preserves substring safety while
    // adjacent windows in long identifiers usually share one fingerprint.
    let mut windows = HashSet64::default();
    let mut pending = Vec::new();
    let mut saturated = false;
    let mut grams = Vec::new();
    let (mut hex_mask, mut dot_mask) = (Vec::new(), Vec::new());
    for msg in messages {
        // Bitmasks keep the per-byte work branch-free; short hex runs dominate text
        // and would otherwise mispredict at every run end.
        hex_mask.clear();
        dot_mask.clear();
        let mut chunks = msg.chunks_exact(64);
        let mut tail = [0u8; 64];
        tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
        for chunk in (&mut chunks).map(|c| c.try_into().unwrap()).chain([&tail]) {
            let (h, d) = classify(chunk);
            hex_mask.push(h);
            dot_mask.push(d);
        }
        long_runs(&dot_mask, |s, e| dotted.add(&msg[s..e]));
        long_runs(&hex_mask, |s, e| {
            let run = &msg[s..e];
            hex.add(run);
            if run.len() < 40 || saturated { return; }
            pending.push(run);
            // Shorter blocks need only the maximal-run filter. Bound the references
            // retained while waiting to see whether a longer run occurs.
            if pending.len() == 512 {
                saturated = add_windows(&mut pending, &mut grams, &mut windows);
            }
        });
    }
    if hex.max_len > 40 && !saturated {
        saturated = add_windows(&mut pending, &mut grams, &mut windows);
    }
    let mut out = Vec::new();
    for (runs, kind_dotted) in [(&hex, false), (&dotted, true)] {
        append_uvarint(&mut out, runs.max_len as u64);
        let bloom = if !kind_dotted && runs.max_len > 40 { Vec::new() } else { build_bloom_with_floor(&runs.hashes, 64, (runs.hashes.len() * 8).clamp(64, 1 << 20) as u32) };
        append_uvarint(&mut out, bloom.len() as u64);
        out.extend_from_slice(&bloom);
    }
    // Windows only index blocks whose longest hex run exceeds 40 bytes.
    if hex.max_len <= 40 { windows.clear(); saturated = false; }
    let bits = (windows.len().saturating_mul(bits_per_key)).clamp(64, 1 << 20) as u32;
    let bloom = if saturated { Vec::new() } else { build_bloom_with_floor(&windows, 64, bits) };
    append_uvarint(&mut out, bloom.len() as u64);
    out.extend_from_slice(&bloom);
    out
}

fn add_windows(runs: &mut Vec<&[u8]>, grams: &mut Vec<u64>, windows: &mut HashSet64) -> bool {
    for run in runs.drain(..) {
        if run.len() == 40 {
            windows.insert(run.windows(8).map(xxh64).min().unwrap());
        } else {
            grams.clear();
            grams.extend(run.windows(8).map(xxh64));
            for w in grams.windows(33) {
                windows.insert(*w.iter().min().unwrap());
                if windows.len() > 100_000 { return true; }
            }
        }
        if windows.len() > 100_000 { return true; }
    }
    false
}

pub(crate) fn answers(needle: &[u8]) -> bool {
    let dotted = needle.contains(&b'.');
    needle.len() >= 4 && needle.iter().all(|&b| member(b, dotted))
}

pub fn may_contain(bytes: &[u8], needle: &[u8]) -> Result<bool, String> {
    if !answers(needle) { return Ok(true); }
    let dotted = needle.contains(&b'.');
    let mut p = 0;
    let mut pass = true;
    let mut hex_max = 0;
    for kind in [false, true] {
        let max_len = super::read_uvarint(bytes, &mut p)? as usize;
        let len = super::read_uvarint(bytes, &mut p)? as usize;
        let end = p.checked_add(len).ok_or("identifier index overflow")?;
        let bloom = bytes.get(p..end).ok_or("truncated identifier index")?;
        if !kind { hex_max = max_len; }
        if kind == dotted {
            // A shorter needle could occur inside a longer run, which was hashed whole.
            pass = needle.len() < max_len || (needle.len() == max_len && ((!kind && max_len > 40) || bloom_may_contain(bloom, xxh64(needle))));
        }
        p = end;
    }
    if !dotted && needle.len() >= 40 && hex_max > 40 {
        let len = super::read_uvarint(bytes, &mut p)? as usize;
        let end = p.checked_add(len).ok_or("identifier index overflow")?;
        let bloom = bytes.get(p..end).ok_or("truncated identifier index")?;
        pass &= bloom.is_empty() || bloom_may_contain(bloom, needle[..40].windows(8).map(xxh64).min().unwrap());
    }
    Ok(pass)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_matches_member() {
        for b in 0..=255u8 {
            let mut buf = [0u8; 64];
            buf[17] = b;
            assert_eq!(classify(&buf), ((member(b, false) as u64) << 17, (member(b, true) as u64) << 17), "{b}");
        }
    }

    #[test]
    fn identifiers_and_substrings_never_false_negative() {
        let data = encode(&[b"sha=817d0a7d01234567 ip=192.168.123.123 n=12345678"]);
        for value in ["817d0a7d01234567", "0a7d012345", "192.168.123.123", "168.123", "12345678", "1234"] {
            assert!(may_contain(&data, value.as_bytes()).unwrap(), "{value}");
        }
        assert!(!may_contain(&data, b"ffffffffffffffff").unwrap());
        assert!(!may_contain(&data, b"192.168.123.124").unwrap());
        assert!(!may_contain(&encode(&[b"n=12345678"]), b"87654321").unwrap());
        assert!(may_contain(&data, b"sha=").unwrap());
        let long = b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let data = encode(&[long]);
        for len in [4, 16, 39, 40, 41, 64] {
            for needle in long.windows(len) {
                assert!(may_contain(&data, needle).unwrap());
            }
        }
        assert!(!may_contain(&data, b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap());
    }
}
