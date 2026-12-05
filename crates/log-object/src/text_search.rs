use super::platform::{memmem};
use super::wire::{read_uvarint};

// ---- Fast Byte Search & Word Matching ---------------------------------------

pub(super) static WORD_BYTES: [bool; 256] = {
    let mut table = [false; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        table[i] = b == b'_' || (b >= b'0' && b <= b'9') || (b >= b'A' && b <= b'Z') || (b >= b'a' && b <= b'z');
        i += 1;
    }
    table
};

#[inline(always)]
pub fn is_word_byte(b: u8) -> bool {
    unsafe { *WORD_BYTES.get_unchecked(b as usize) }
}

#[inline(always)]
pub(super) fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if haystack.len() < needle.len() {
        return None;
    }
    let ptr = unsafe {
        memmem(
            haystack.as_ptr(),
            haystack.len(),
            needle.as_ptr(),
            needle.len(),
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { ptr.offset_from(haystack.as_ptr()) as usize })
    }
}

#[inline(always)]
pub fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    find_subslice(haystack, needle).is_some()
}

#[inline]
pub fn contains_word_bytes(s: &[u8], word: &[u8]) -> bool {
    if word.is_empty() || s.len() < word.len() {
        return false;
    }
    let mut off = 0usize;
    while off + word.len() <= s.len() {
        let Some(pos) = find_subslice(&s[off..], word) else {
            return false;
        };
        let i = off + pos;
        let end = i + word.len();
        let left_ok = i == 0 || !is_word_byte(unsafe { *s.get_unchecked(i - 1) });
        let right_ok = end == s.len() || !is_word_byte(unsafe { *s.get_unchecked(end) });
        if left_ok && right_ok {
            return true;
        }
        off = i + 1;
    }
    false
}

/// `needle` in `s` as a substring or, with `word`, a whole word; with `fold` (a lowercase needle
/// with an ASCII letter) ignoring ASCII case, as `LogQuery::matches_entry` matches words.
#[inline(always)]
pub fn needle_in(s: &[u8], needle: &[u8], word: bool, fold: bool) -> bool {
    if fold {
        return with_folded(s, |l| needle_in(l, needle, word, false));
    }
    if word { contains_word_bytes(s, needle) } else { contains_subslice(s, needle) }
}

// Calls `f` on an ASCII-lowercased copy of `s` in a per-thread buffer; `f` must not re-enter.
pub(super) fn with_folded<R>(s: &[u8], f: impl FnOnce(&[u8]) -> R) -> R {
    thread_local! { static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }
    BUF.with_borrow_mut(|b| {
        b.clear();
        b.extend(s.iter().map(u8::to_ascii_lowercase));
        f(b)
    })
}

// ---- XXH64 & CRC32-IEEE & Bloom Filters -------------------------------------

pub(super) const PRIME64_1: u64 = 11400714785074694791;
pub(super) const PRIME64_2: u64 = 14029467366897019727;
pub(super) const PRIME64_3: u64 = 1609587929392839161;
pub(super) const PRIME64_4: u64 = 9650029242287828579;
pub(super) const PRIME64_5: u64 = 2870177450012600261;

#[inline(always)]
pub(super) fn xxh64_round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME64_2))
        .rotate_left(31)
        .wrapping_mul(PRIME64_1)
}

#[inline(always)]
pub(super) fn xxh64_merge_round(mut acc: u64, val: u64) -> u64 {
    let val = xxh64_round(0, val);
    acc ^= val;
    acc.wrapping_mul(PRIME64_1).wrapping_add(PRIME64_4)
}

#[inline]
pub fn xxh64(input: &[u8]) -> u64 {
    let len = input.len();
    let mut p = 0usize;
    let mut h64: u64;

    if len >= 32 {
        let mut v1 = PRIME64_1.wrapping_add(PRIME64_2);
        let mut v2 = PRIME64_2;
        let mut v3 = 0u64;
        let mut v4 = 0u64.wrapping_sub(PRIME64_1);

        while p + 32 <= len {
            let k1 = u64::from_le_bytes(input[p..p + 8].try_into().unwrap());
            let k2 = u64::from_le_bytes(input[p + 8..p + 16].try_into().unwrap());
            let k3 = u64::from_le_bytes(input[p + 16..p + 24].try_into().unwrap());
            let k4 = u64::from_le_bytes(input[p + 24..p + 32].try_into().unwrap());
            v1 = xxh64_round(v1, k1);
            v2 = xxh64_round(v2, k2);
            v3 = xxh64_round(v3, k3);
            v4 = xxh64_round(v4, k4);
            p += 32;
        }

        h64 = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = PRIME64_5;
    }

    h64 = h64.wrapping_add(len as u64);

    while p + 8 <= len {
        let k1 = u64::from_le_bytes(input[p..p + 8].try_into().unwrap());
        let k1 = xxh64_round(0, k1);
        h64 ^= k1;
        h64 = h64
            .rotate_left(27)
            .wrapping_mul(PRIME64_1)
            .wrapping_add(PRIME64_4);
        p += 8;
    }

    if p + 4 <= len {
        let k1 = u32::from_le_bytes(input[p..p + 4].try_into().unwrap()) as u64;
        h64 ^= k1.wrapping_mul(PRIME64_1);
        h64 = h64
            .rotate_left(23)
            .wrapping_mul(PRIME64_2)
            .wrapping_add(PRIME64_3);
        p += 4;
    }

    while p < len {
        let k1 = input[p] as u64;
        h64 ^= k1.wrapping_mul(PRIME64_5);
        h64 = h64.rotate_left(11).wrapping_mul(PRIME64_1);
        p += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(PRIME64_2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(PRIME64_3);
    h64 ^= h64 >> 32;
    h64
}

pub(super) fn token_hash(name: &[u8], value: &[u8]) -> u64 {
    let len = name.len() + 1 + value.len();
    if len <= 256 {
        let mut buf = [0u8; 256];
        buf[..name.len()].copy_from_slice(name);
        buf[name.len() + 1..len].copy_from_slice(value);
        return xxh64(&buf[..len]);
    }
    let mut buf = Vec::with_capacity(len);
    buf.extend_from_slice(name);
    buf.push(0);
    buf.extend_from_slice(value);
    xxh64(&buf)
}

pub(super) fn hash_tagged(tag: u8, s: &[u8]) -> u64 {
    if s.len() <= 62 {
        let mut buf = [0u8; 64];
        buf[0] = tag;
        buf[2..2 + s.len()].copy_from_slice(s);
        xxh64(&buf[..2 + s.len()])
    } else {
        let mut buf = Vec::with_capacity(2 + s.len());
        buf.push(tag);
        buf.push(0);
        buf.extend_from_slice(s);
        xxh64(&buf)
    }
}

#[inline]
pub(super) fn hash_token(w: &[u8]) -> u64 {
    hash_tagged(b'w', w)
}

#[inline]
pub(super) fn hash_trigram(g: &[u8]) -> u64 {
    hash_tagged(b'3', g)
}







pub(super) fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_ieee_parts(&[data])
}

/// CRC-32 (IEEE) of `parts` concatenated.
pub fn crc32_ieee_parts(parts: &[&[u8]]) -> u32 {
    crc32_ieee_resume(0, parts)
}

/// Slicing-by-8 tables: routing pages run to a megabyte per object and every WAL record is summed.
pub(super) const T: [[u32; 256]; 8] = {
        let mut t = [[0u32; 256]; 8];
        let mut i = 0;
        while i < 256 {
            let mut crc = i as u32;
            let mut k = 0;
            while k < 8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
                k += 1;
            }
            t[0][i] = crc;
            i += 1;
        }
        let mut j = 1;
        while j < 8 {
            let mut i = 0;
            while i < 256 {
                t[j][i] = (t[j - 1][i] >> 8) ^ t[0][(t[j - 1][i] & 0xff) as usize];
                i += 1;
            }
            j += 1;
        }
        t
};

/// Continues a CRC-32 (IEEE) over more `parts`; `crc` is a previous result or 0 to start.
pub fn crc32_ieee_resume(crc: u32, parts: &[&[u8]]) -> u32 {
    parts.iter().fold(crc, |crc, p| {
        #[cfg(target_arch = "x86_64")]
        if p.len() >= 128 && std::is_x86_feature_detected!("pclmulqdq") && std::is_x86_feature_detected!("sse4.1") {
            // SAFETY: the features were detected above.
            return unsafe { clmul::resume(crc, p) };
        }
        crc32_table(crc, p)
    })
}

pub(crate) fn crc32_table(crc: u32, p: &[u8]) -> u32 {
    let byte = |crc: u32, b: u8| (crc >> 8) ^ T[0][((crc ^ b as u32) & 0xff) as usize];
    let mut crc = !crc;
    let mut words = p.chunks_exact(8);
    for w in &mut words {
        let lo = u32::from_le_bytes([w[0], w[1], w[2], w[3]]) ^ crc;
        let hi = u32::from_le_bytes([w[4], w[5], w[6], w[7]]);
        crc = T[7][(lo & 0xff) as usize] ^ T[6][(lo >> 8 & 0xff) as usize] ^ T[5][(lo >> 16 & 0xff) as usize] ^ T[4][(lo >> 24) as usize]
            ^ T[3][(hi & 0xff) as usize] ^ T[2][(hi >> 8 & 0xff) as usize] ^ T[1][(hi >> 16 & 0xff) as usize] ^ T[0][(hi >> 24) as usize];
    }
    !words.remainder().iter().fold(crc, |crc, &b| byte(crc, b))
}

/// Carry-less multiply folding (Intel, "Fast CRC Computation for Generic Polynomials Using
/// PCLMULQDQ", bit-reflected): a tenth of the table version's instructions per byte.
#[cfg(target_arch = "x86_64")]
mod clmul {
    use std::arch::x86_64::*;

    const K1: i64 = 0x1_5444_2bd4;
    const K2: i64 = 0x1_c6e4_1596;
    const K3: i64 = 0x1_7519_97d0;
    const K4: i64 = 0x0_ccaa_009e;
    const K5: i64 = 0x1_63cd_6124;
    const P_X: i64 = 0x1_db71_0641;
    const U_PRIME: i64 = 0x1_f701_1641;

    #[target_feature(enable = "pclmulqdq,sse4.1")]
    fn fold(a: __m128i, b: __m128i, k: __m128i) -> __m128i {
        _mm_xor_si128(_mm_xor_si128(b, _mm_clmulepi64_si128(a, k, 0x00)), _mm_clmulepi64_si128(a, k, 0x11))
    }

    /// `p` must hold at least 64 bytes.
    #[target_feature(enable = "pclmulqdq,sse4.1")]
    pub(super) unsafe fn resume(crc: u32, p: &[u8]) -> u32 {
        let mut chunks = p.chunks_exact(16);
        // SAFETY: each chunk is 16 bytes.
        let mut next = || unsafe { _mm_loadu_si128(chunks.next().unwrap().as_ptr().cast()) };
        let mut x = [next(), next(), next(), next()];
        x[0] = _mm_xor_si128(x[0], _mm_cvtsi32_si128(!crc as i32));
        let k1k2 = _mm_set_epi64x(K2, K1);
        let mut left = p.len() / 16 - 4;
        while left >= 4 {
            for x in &mut x { *x = fold(*x, next(), k1k2); }
            left -= 4;
        }
        let k3k4 = _mm_set_epi64x(K4, K3);
        let mut x = fold(fold(fold(x[0], x[1], k3k4), x[2], k3k4), x[3], k3k4);
        for _ in 0..left { x = fold(x, next(), k3k4); }
        // 128 bits to 64, then a Barrett reduction to 32.
        let low32 = _mm_set_epi32(0, 0, 0, !0);
        let x = _mm_xor_si128(_mm_clmulepi64_si128(x, k3k4, 0x10), _mm_srli_si128(x, 8));
        let x = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(x, low32), _mm_set_epi64x(0, K5), 0x00), _mm_srli_si128(x, 4));
        let pu = _mm_set_epi64x(U_PRIME, P_X);
        let t1 = _mm_clmulepi64_si128(_mm_and_si128(x, low32), pu, 0x10);
        let t2 = _mm_clmulepi64_si128(_mm_and_si128(t1, low32), pu, 0x00);
        let c = _mm_extract_epi32(_mm_xor_si128(x, t2), 1) as u32;
        super::crc32_table(!c, chunks.remainder())
    }
}

#[inline(always)]
pub(super) fn bloom_index(h: u64, i: u32, m: u32) -> u32 {
    let h1 = h as u32;
    let h2 = (h >> 32) as u32;
    h1.wrapping_add(i.wrapping_mul(h2)) % m
}

pub(super) fn bloom_may_contain_max(blob: &[u8], h: u64, max_bits: u64) -> bool {
    let mut pos = 0usize;
    let Ok(m64) = read_uvarint(blob, &mut pos) else {
        return true;
    };
    if m64 == 0 || m64 > max_bits {
        return true;
    }
    let Ok(k64) = read_uvarint(blob, &mut pos) else {
        return true;
    };
    if k64 == 0 || k64 > 64 {
        return true;
    }
    let bitset = &blob[pos..];
    if bitset.len() != ((m64 + 7) / 8) as usize {
        return true;
    }
    let m = m64 as u32;
    let k = k64 as u32;
    for i in 0..k {
        let idx = bloom_index(h, i, m) as usize;
        if (bitset[idx >> 3] & (1 << (idx & 7))) == 0 {
            return false;
        }
    }
    true
}

pub fn bloom_may_contain(blob: &[u8], h: u64) -> bool {
    if blob.is_empty() {
        return true;
    }
    bloom_may_contain_max(blob, h, 1 << 20)
}

pub(super) fn word_register_mask(h: u64) -> u64 {
    (1u64 << (h & 63))
        | (1u64 << ((h >> 6) & 63))
        | (1u64 << ((h >> 12) & 63))
        | (1u64 << ((h >> 18) & 63))
}

pub(super) fn word_bloom_may_contain(blob: &[u8], word: &[u8]) -> bool {
    if blob.is_empty() || blob[0] != 0 {
        return bloom_may_contain(blob, hash_token(word));
    }
    if blob.len() > 3 && blob[1] == b't' && blob[2] == 1 {
        return bloom_may_contain(&blob[3..], hash_token(word));
    }
    if blob.len() < 3 || blob[1] != b'w' || blob[2] != 1 {
        return true;
    }
    let size = blob.len() - 3;
    if !(128..=(128 << 10)).contains(&size) || (size & (size - 1)) != 0 {
        return true;
    }
    let h = xxh64(word);
    let off = (((h >> 32) as usize) & (size / 8 - 1)) * 8;
    let mask = word_register_mask(h);
    let reg = u64::from_le_bytes(blob[3 + off..3 + off + 8].try_into().unwrap());
    (reg & mask) == mask
}

pub(super) fn substr_may_match(tri: &[u8], s: &[u8]) -> bool {
    if s.len() < 3 || tri.is_empty() {
        return true;
    }
    for i in 0..=s.len() - 3 {
        if !bloom_may_contain(tri, hash_trigram(&s[i..i + 3])) {
            return false;
        }
    }
    true
}

// An empty bloom means no indexable token was written, not that no value exists: hex ids, numbers
// and short strings index nothing. Only a needle with a probeable token can be rejected by it.
//
pub fn msg_bloom_may_match(tok: &[u8], tri: &[u8], needle: &[u8], word_mode: bool) -> bool {
    if word_mode {
        // The bloom holds whole words, so it says nothing about punctuation needles.
        !needle.iter().all(|&c| is_word_byte(c)) || word_bloom_may_contain(tok, needle)
    } else {
        substr_may_match(tri, needle)
    }
}

pub(super) fn routing_mix(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

pub(super) fn field_routing_hash(name: &[u8], value: &[u8]) -> u64 {
    routing_mix(token_hash(name, value) ^ 0x6669_656c_6476_3100)
}
