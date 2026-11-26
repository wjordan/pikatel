//! Object-level Bloom summaries for O(result) query pruning.
//!
//! Each object's manifest entry carries a compact label summary: a Bloom filter
//! over every `(name, value)` pair its series/streams carry (plus `_trace_id` for traces).
//! Because every filter uses `k = 7` and a power-of-two bit count `>= floor_bits`,
//! filters are fold-mergeable via `union_blooms`: since `(h mod m2) mod m1 == h mod m1`
//! when `m1 | m2`, folding a larger filter into `m1`-bit slices and OR-ing them yields
//! the exact filter that would have been built at size `m1`.

use std::collections::HashSet;

pub const BLOOM_FPR: f64 = 0.01;
pub const BLOOM_K: u32 = 7;
pub const DEFAULT_BLOOM_FLOOR_BITS: u32 = 1 << 14; // 16 Kbit = 2 KiB
pub const MAX_BLOOM_BITS: u32 = 1 << 23; // 8 Mbit = 1 MiB

pub use crate::varint::{append_uvarint, append_varint, read_uvarint, read_varint};

/// Hashes a `"name\x00value"` pair to 64 bits with a high-avalanche mixer.
/// The NUL separator ensures injectivity across the pair boundary so `("ab", "c")`
/// and `("a", "bc")` never collide structurally.
#[inline]
pub fn token_hash(name: &str, value: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0u64;
    h = h.wrapping_mul(0x100000001b3);
    for &b in value.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // MurmurHash3 64-bit finalizer for uniform upper/lower 32-bit halves
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    h
}

/// Kirsch-Mitzenmacher double hashing: derives the `i`-th bit position in `[0, m)`.
#[inline]
fn bloom_index(h: u64, i: u32, m: u32) -> u32 {
    let h1 = h as u32;
    let h2 = (h >> 32) as u32;
    h1.wrapping_add(i.wrapping_mul(h2)) % m
}

#[inline]
fn optimal_bits(n: usize, p: f64) -> u32 {
    let ln2 = std::f64::consts::LN_2;
    let m = (-(n as f64) * p.ln() / (ln2 * ln2)).ceil();
    if m < 64.0 {
        64
    } else if m > (MAX_BLOOM_BITS as f64) {
        MAX_BLOOM_BITS
    } else {
        m as u32
    }
}

#[inline]
fn next_pow2(v: u32) -> u32 {
    if v <= 64 {
        64
    } else {
        v.next_power_of_two().min(MAX_BLOOM_BITS)
    }
}

fn encode_bloom(m: u32, bitset: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + bitset.len());
    append_uvarint(&mut out, m as u64);
    append_uvarint(&mut out, BLOOM_K as u64);
    out.extend_from_slice(bitset);
    out
}

pub fn parse_bloom(blob: &[u8]) -> Option<(u32, u32, &[u8])> {
    let (m64, n1) = read_uvarint(blob)?;
    if m64 == 0 || m64 > (MAX_BLOOM_BITS as u64) {
        return None;
    }
    let rest = &blob[n1..];
    let (k64, n2) = read_uvarint(rest)?;
    if k64 == 0 || k64 > 64 {
        return None;
    }
    let bitset = &rest[n2..];
    if bitset.len() != ((m64 + 7) / 8) as usize {
        return None;
    }
    Some((m64 as u32, k64 as u32, bitset))
}

/// Builds a self-describing Bloom filter `[uvarint m_bits][uvarint k=7][bitset]`
/// over a set of pre-hashed tokens. Returns an empty `Vec` when `tokens` is empty.
pub fn build_bloom(tokens: &HashSet<u64>, floor_bits: u32) -> Vec<u8> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let floor = if floor_bits == 0 {
        DEFAULT_BLOOM_FLOOR_BITS
    } else {
        floor_bits.next_power_of_two().clamp(64, MAX_BLOOM_BITS)
    };
    let m = floor.max(next_pow2(optimal_bits(tokens.len(), BLOOM_FPR)));
    let mut bitset = vec![0u8; (m / 8) as usize];
    for &h in tokens {
        for i in 0..BLOOM_K {
            let idx = bloom_index(h, i, m);
            bitset[(idx >> 3) as usize] |= 1u8 << (idx & 7);
        }
    }
    encode_bloom(m, &bitset)
}

/// Reports whether the Bloom filter possibly contains `(name, value)`.
/// An empty or malformed filter returns `true` (unknown -> never prune).
pub fn bloom_has(blob: &[u8], name: &str, value: &str) -> bool {
    let Some((m, k, bitset)) = parse_bloom(blob) else {
        return true;
    };
    let h = token_hash(name, value);
    for i in 0..k {
        let idx = bloom_index(h, i, m);
        if (bitset[(idx >> 3) as usize] & (1u8 << (idx & 7))) == 0 {
            return false;
        }
    }
    true
}

/// Folds every filter to the minimum power-of-two size (bounded by `floor_bits`)
/// and ORs them together into a single superset Bloom filter with zero false negatives.
pub fn union_blooms(blobs: &[&[u8]], floor_bits: u32) -> Option<Vec<u8>> {
    if blobs.is_empty() {
        return None;
    }
    let floor = if floor_bits == 0 {
        DEFAULT_BLOOM_FLOOR_BITS
    } else {
        floor_bits
    };
    let mut size = floor;
    for &b in blobs {
        let (m, k, _) = parse_bloom(b)?;
        if k != BLOOM_K || m < 64 || !m.is_power_of_two() {
            return None;
        }
        size = size.min(m);
    }
    let acc_len = (size / 8) as usize;
    let mut acc = vec![0u8; acc_len];
    for &b in blobs {
        let (_, _, bitset) = parse_bloom(b)?;
        for chunk in bitset.chunks_exact(acc_len) {
            for (dst, &src) in acc.iter_mut().zip(chunk.iter()) {
                *dst |= src;
            }
        }
    }
    Some(encode_bloom(size, &acc))
}

/// Folds a single mergeable filter down to `min(m_bits, its_size)`.
pub fn fold_bloom(blob: &[u8], m_bits: u32) -> Option<Vec<u8>> {
    union_blooms(&[blob], m_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_hash_injective_separator() {
        assert_ne!(token_hash("ab", "c"), token_hash("a", "bc"));
        assert_eq!(token_hash("service", "api"), token_hash("service", "api"));
    }

    #[test]
    fn test_bloom_build_and_query() {
        let mut toks = HashSet::new();
        for i in 0..200 {
            toks.insert(token_hash("host", &format!("node-{}", i)));
        }
        let blob = build_bloom(&toks, 1024);
        assert!(!blob.is_empty());

        // Zero false negatives for all inserted tokens
        for i in 0..200 {
            assert!(bloom_has(&blob, "host", &format!("node-{}", i)));
        }

        // Check false positive rate on 10,000 absent tokens (< 3%)
        let mut fp = 0;
        for i in 1000..11000 {
            if bloom_has(&blob, "host", &format!("node-{}", i)) {
                fp += 1;
            }
        }
        assert!(fp < 300, "unexpectedly high FPR: {}/10000", fp);
    }

    #[test]
    fn test_empty_bloom_never_prunes() {
        let empty = build_bloom(&HashSet::new(), 1024);
        assert!(empty.is_empty());
        assert!(bloom_has(&empty, "any", "thing"));
    }

    #[test]
    fn test_union_blooms_power_of_two_folding() {
        let mut t1 = HashSet::new();
        t1.insert(token_hash("env", "prod"));
        t1.insert(token_hash("host", "h1"));
        let b1 = build_bloom(&t1, 1024);

        let mut t2 = HashSet::new();
        for i in 0..500 {
            t2.insert(token_hash("metric", &format!("m_{}", i)));
        }
        let b2 = build_bloom(&t2, 4096); // larger power-of-two filter

        let merged = union_blooms(&[&b1, &b2], 1024).expect("should merge");
        assert!(bloom_has(&merged, "env", "prod"));
        assert!(bloom_has(&merged, "host", "h1"));
        for i in 0..500 {
            assert!(bloom_has(&merged, "metric", &format!("m_{}", i)));
        }
    }
}
