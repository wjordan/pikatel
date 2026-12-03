//! Raw object assembly and streaming input readers. Zform owns stored payload encoding.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::{
    SEC_BLOCKS, SEC_BLOOMS, SEC_INDEX, SEC_NUMRANGE, SEC_PROFILE, SEC_ROUTING,
    Section, crc32_ieee, field_routing_hash, hash_token, hash_trigram,
    routing_mix, token_hash, word_register_mask, xxh64,
};
use super::spool::{columns, BlockRows, RowSpool};

// ---- libz (zlib) FFI for fast streaming gzip decompression ------------------

#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: u32,
    total_in: usize,
    next_out: *mut u8,
    avail_out: u32,
    total_out: usize,
    msg: *const i8,
    state: *mut c_void,
    zalloc: Option<extern "C" fn(*mut c_void, u32, u32) -> *mut c_void>,
    zfree: Option<extern "C" fn(*mut c_void, *mut c_void)>,
    opaque: *mut c_void,
    data_type: i32,
    adler: usize,
    reserved: usize,
}

const Z_OK: i32 = 0;
const Z_STREAM_END: i32 = 1;
const Z_NO_FLUSH: i32 = 0;
const MAX_WBITS: i32 = 15;
const GZIP_WBITS: i32 = MAX_WBITS + 16; // 31: decode gzip header/trailer

unsafe extern "C" {
    fn inflateInit2_(
        strm: *mut ZStream,
        window_bits: i32,
        version: *const i8,
        stream_size: i32,
    ) -> i32;
    fn inflate(strm: *mut ZStream, flush: i32) -> i32;
    fn inflateReset(strm: *mut ZStream) -> i32;
    fn inflateEnd(strm: *mut ZStream) -> i32;
}

pub struct BlockEncoder { pub level: i32 }
impl BlockEncoder {
    pub fn new(level: i32) -> Self { Self { level } }
    pub fn compress(&mut self, src: &[u8]) -> Vec<u8> { zform::bytes::encode(src, self.level) }
    pub fn compress_into(&mut self, src: &[u8], dst: &mut Vec<u8>) { zform::bytes::encode_into(src, self.level, dst); }
}

// ---- Primitive Encoding Helpers ---------------------------------------------

#[inline(always)]
pub fn append_uvarint(buf: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        buf.push((x as u8) | 0x80);
        x >>= 7;
    }
    buf.push(x as u8);
}

#[inline(always)]
pub fn zigzag(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}

#[inline(always)]
pub fn append_varint(buf: &mut Vec<u8>, x: i64) {
    append_uvarint(buf, zigzag(x));
}

#[inline(always)]
pub fn append_bytes(buf: &mut Vec<u8>, b: &[u8]) {
    append_uvarint(buf, b.len() as u64);
    buf.extend_from_slice(b);
}

#[inline(always)]
pub fn append_str(buf: &mut Vec<u8>, s: &str) {
    append_bytes(buf, s.as_bytes());
}

#[inline(always)]
pub fn uvarint_len(mut x: u64) -> usize {
    let mut n = 1usize;
    while x >= 0x80 {
        x >>= 7;
        n += 1;
    }
    n
}

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity((data.len() + 2) / 3 * 4);
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let b0 = data[i] as usize;
        let b1 = data[i + 1] as usize;
        let b2 = data[i + 2] as usize;
        out.push(TABLE[b0 >> 2]);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)]);
        out.push(TABLE[((b1 & 0x0f) << 2) | (b2 >> 6)]);
        out.push(TABLE[b2 & 0x3f]);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let b0 = data[i] as usize;
        out.push(TABLE[b0 >> 2]);
        out.push(TABLE[(b0 & 0x03) << 4]);
        out.push(b'=');
        out.push(b'=');
    } else if rem == 2 {
        let b0 = data[i] as usize;
        let b1 = data[i + 1] as usize;
        out.push(TABLE[b0 >> 2]);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)]);
        out.push(TABLE[(b1 & 0x0f) << 2]);
        out.push(b'=');
    }
    unsafe { String::from_utf8_unchecked(out) }
}

// ---- Fast RFC3339 Timestamp Parser ("YYYY-MM-DDTHH:MM:SSZ") -----------------

#[inline]
pub fn parse_rfc3339_ms(s: &[u8]) -> Option<i64> {
    if s.len() < 20 || s[4] != b'-' || s[7] != b'-' || (s[10] != b'T' && s[10] != b' ') || s[13] != b':' || s[16] != b':' {
        return None;
    }
    #[inline(always)]
    fn d2(b: &[u8], i: usize) -> Option<i64> {
        let c0 = b[i].wrapping_sub(b'0');
        let c1 = b[i + 1].wrapping_sub(b'0');
        if c0 <= 9 && c1 <= 9 {
            Some((c0 as i64) * 10 + (c1 as i64))
        } else {
            None
        }
    }
    let y_hi = d2(s, 0)?;
    let y_lo = d2(s, 2)?;
    let year = y_hi * 100 + y_lo;
    let month = d2(s, 5)?;
    let day = d2(s, 8)?;
    let hour = d2(s, 11)?;
    let min = d2(s, 14)?;
    let sec = d2(s, 17)?;

    // Howard Hinnant civil-to-days algorithm
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;

    let mut ms = ((days * 86400 + hour * 3600 + min * 60 + sec) * 1000) as i64;
    let mut p = 19usize;
    if p < s.len() && s[p] == b'.' {
        p += 1;
        let mut frac = 0i64;
        let mut scale = 100i64;
        while p < s.len() && s[p].is_ascii_digit() {
            if scale > 0 {
                frac += ((s[p] - b'0') as i64) * scale;
                scale /= 10;
            }
            p += 1;
        }
        ms += frac;
    }
    if p < s.len() && (s[p] == b'+' || s[p] == b'-') && p + 6 <= s.len() {
        let sign = if s[p] == b'+' { -1i64 } else { 1i64 };
        let tz_h = d2(s, p + 1)?;
        let tz_m = d2(s, p + 4)?;
        ms += sign * (tz_h * 3600 + tz_m * 60) * 1000;
    }
    Some(ms)
}

// ---- Fast Top-Level GH Archive JSON Extractor & Gzip Streamer ---------------

pub struct GhEvent<'a> {
    pub event_type: &'a [u8],
    pub ts_ms: i64,
    pub actor: &'a [u8],
    pub repo: &'a [u8],
    pub org: &'a [u8],
}

#[inline(always)]
fn swar_skip_json_string(b: &[u8], mut i: usize) -> Option<usize> {
    // Assumes b[i - 1] == b'"'
    let n = b.len();
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const Q: u64 = LO * (b'"' as u64);
    const BS: u64 = LO * (b'\\' as u64);
    while i + 8 <= n {
        let w = unsafe { (b.as_ptr().add(i) as *const u64).read_unaligned() }.to_le();
        let xq = w ^ Q;
        let xb = w ^ BS;
        let mq = (xq.wrapping_sub(LO)) & !xq & HI;
        let mb = (xb.wrapping_sub(LO)) & !xb & HI;
        let m = mq | mb;
        if m != 0 {
            let step = (m.trailing_zeros() >> 3) as usize;
            i += step;
            let c = b[i];
            i += 1;
            if c == b'"' {
                return Some(i);
            }
            // c == b'\\': skip escaped byte
            if i >= n {
                return None;
            }
            i += 1;
            continue;
        }
        i += 8;
    }
    while i < n {
        let c = b[i];
        i += 1;
        if c == b'"' {
            return Some(i);
        }
        if c == b'\\' {
            if i >= n {
                return None;
            }
            i += 1;
        }
    }
    None
}

#[inline(always)]
fn skip_json_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i] <= b' ' {
        i += 1;
    }
    i
}

// Fast skip of an arbitrary JSON value (used to skip "payload":{...} without building tokens)
#[inline]
fn skip_json_value(b: &[u8], mut i: usize) -> Option<usize> {
    i = skip_json_ws(b, i);
    if i >= b.len() {
        return None;
    }
    match b[i] {
        b'"' => swar_skip_json_string(b, i + 1),
        b'{' | b'[' => {
            let mut depth = 1u32;
            i += 1;
            let n = b.len();
            const LO: u64 = 0x0101_0101_0101_0101;
            const HI: u64 = 0x8080_8080_8080_8080;
            const Q: u64 = LO * (b'"' as u64);
            while i < n {
                let c = b[i];
                i += 1;
                match c {
                    b'"' => {
                        i = swar_skip_json_string(b, i)?;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => {
                        // Fast-forward non-structural ASCII runs if no quote/brace/bracket in 8 bytes
                        while i + 8 <= n {
                            let w = unsafe { (b.as_ptr().add(i) as *const u64).read_unaligned() }.to_le();
                            let xq = w ^ Q;
                            let xo = w ^ (LO * (b'{' as u64));
                            let xc = w ^ (LO * (b'}' as u64));
                            let xa = w ^ (LO * (b'[' as u64));
                            let xz = w ^ (LO * (b']' as u64));
                            let m = ((xq.wrapping_sub(LO)) & !xq
                                | (xo.wrapping_sub(LO)) & !xo
                                | (xc.wrapping_sub(LO)) & !xc
                                | (xa.wrapping_sub(LO)) & !xa
                                | (xz.wrapping_sub(LO)) & !xz)
                                & HI;
                            if m != 0 {
                                i += (m.trailing_zeros() >> 3) as usize;
                                break;
                            }
                            i += 8;
                        }
                    }
                }
            }
            None
        }
        _ => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            Some(i)
        }
    }
}

// Extracts a specific string member from a small JSON object (like actor.login, repo.name, org.login)
#[inline]
fn extract_sub_member<'a>(b: &'a [u8], mut i: usize, target_key: &[u8]) -> Option<(usize, &'a [u8])> {
    i = skip_json_ws(b, i);
    if i >= b.len() || b[i] != b'{' {
        return Some((skip_json_value(b, i)?, &[]));
    }
    i += 1;
    let mut found: &'a [u8] = &[];
    loop {
        i = skip_json_ws(b, i);
        if i >= b.len() {
            return None;
        }
        if b[i] == b'}' {
            return Some((i + 1, found));
        }
        if b[i] == b',' {
            i = skip_json_ws(b, i + 1);
        }
        if i >= b.len() || b[i] != b'"' {
            return None;
        }
        let k_start = i + 1;
        i = swar_skip_json_string(b, k_start)?;
        let key = &b[k_start..i - 1];
        i = skip_json_ws(b, i);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i = skip_json_ws(b, i + 1);
        if key == target_key && i < b.len() && b[i] == b'"' {
            let v_start = i + 1;
            i = swar_skip_json_string(b, v_start)?;
            found = &b[v_start..i - 1];
        } else {
            i = skip_json_value(b, i)?;
        }
    }
}

#[inline]
pub fn extract_gh_event<'a>(line: &'a [u8]) -> Option<GhEvent<'a>> {
    let mut i = skip_json_ws(line, 0);
    if i >= line.len() || line[i] != b'{' {
        return None;
    }
    i += 1;
    let mut event_type: &'a [u8] = &[];
    let mut created_at: &'a [u8] = &[];
    let mut actor: &'a [u8] = &[];
    let mut repo: &'a [u8] = &[];
    let mut org: &'a [u8] = &[];

    loop {
        i = skip_json_ws(line, i);
        if i >= line.len() {
            return None;
        }
        if line[i] == b'}' {
            break;
        }
        if line[i] == b',' {
            i = skip_json_ws(line, i + 1);
        }
        if i >= line.len() || line[i] != b'"' {
            return None;
        }
        let k_start = i + 1;
        i = swar_skip_json_string(line, k_start)?;
        let key = &line[k_start..i - 1];
        i = skip_json_ws(line, i);
        if i >= line.len() || line[i] != b':' {
            return None;
        }
        i = skip_json_ws(line, i + 1);
        match key {
            b"type" if i < line.len() && line[i] == b'"' => {
                let v_start = i + 1;
                i = swar_skip_json_string(line, v_start)?;
                event_type = &line[v_start..i - 1];
            }
            b"created_at" if i < line.len() && line[i] == b'"' => {
                let v_start = i + 1;
                i = swar_skip_json_string(line, v_start)?;
                created_at = &line[v_start..i - 1];
            }
            b"actor" => {
                let (next_i, v) = extract_sub_member(line, i, b"login")?;
                i = next_i;
                actor = v;
            }
            b"repo" => {
                let (next_i, v) = extract_sub_member(line, i, b"name")?;
                i = next_i;
                repo = v;
            }
            b"org" => {
                let (next_i, v) = extract_sub_member(line, i, b"login")?;
                i = next_i;
                org = v;
            }
            _ => {
                i = skip_json_value(line, i)?;
            }
        }
    }
    let ts_ms = parse_rfc3339_ms(created_at)?;
    Some(GhEvent {
        event_type,
        ts_ms,
        actor,
        repo,
        org,
    })
}

pub fn stream_gzip_lines<F>(gz_path: &Path, on_line: F) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let compressed = fs::read(gz_path)
        .map_err(|e| format!("failed to read {}: {}", gz_path.display(), e))?;
    stream_gzip_bytes_lines(&compressed, on_line)
}

/// Inflates gzip `compressed` (multi-member allowed) and calls `on_line` per non-empty line.
pub fn stream_gzip_bytes_lines<F>(compressed: &[u8], mut on_line: F) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    if compressed.is_empty() {
        return Ok(());
    }
    let mut strm: ZStream = unsafe { std::mem::zeroed() };
    let zver = b"1.2.11\0";
    let rc = unsafe {
        inflateInit2_(
            &mut strm,
            GZIP_WBITS,
            zver.as_ptr() as *const i8,
            std::mem::size_of::<ZStream>() as i32,
        )
    };
    if rc != Z_OK {
        return Err(format!("inflateInit2_ failed with {}", rc));
    }

    strm.next_in = compressed.as_ptr();
    strm.avail_in = compressed.len() as u32;

    let mut chunk = vec![0u8; 4 << 20];
    let mut carry = Vec::with_capacity(64 << 10);

    loop {
        strm.next_out = chunk.as_mut_ptr();
        strm.avail_out = chunk.len() as u32;
        let ret = unsafe { inflate(&mut strm, Z_NO_FLUSH) };
        if ret != Z_OK && ret != Z_STREAM_END {
            unsafe { inflateEnd(&mut strm) };
            return Err(format!("zlib inflate error: {}", ret));
        }
        let produced = chunk.len() - (strm.avail_out as usize);
        if produced > 0 {
            let mut slice = &chunk[..produced];
            if !carry.is_empty() {
                if let Some(nl) = slice.iter().position(|&b| b == b'\n') {
                    carry.extend_from_slice(&slice[..nl]);
                    let mut line = &carry[..];
                    if line.last() == Some(&b'\r') {
                        line = &line[..line.len() - 1];
                    }
                    if !line.is_empty() {
                        on_line(line)?;
                    }
                    carry.clear();
                    slice = &slice[nl + 1..];
                } else {
                    carry.extend_from_slice(slice);
                    slice = &[];
                }
            }
            let mut start = 0usize;
            for idx in 0..slice.len() {
                if unsafe { *slice.get_unchecked(idx) } == b'\n' {
                    let mut line = &slice[start..idx];
                    if line.last() == Some(&b'\r') {
                        line = &line[..line.len() - 1];
                    }
                    if !line.is_empty() {
                        on_line(line)?;
                    }
                    start = idx + 1;
                }
            }
            if start < slice.len() {
                carry.extend_from_slice(&slice[start..]);
            }
        }
        if ret == Z_STREAM_END {
            if strm.avail_in > 0 {
                // Multi-member gzip stream
                let next_in = strm.next_in;
                let avail_in = strm.avail_in;
                unsafe { inflateReset(&mut strm) };
                strm.next_in = next_in;
                strm.avail_in = avail_in;
                continue;
            }
            break;
        }
        if strm.avail_in == 0 && produced == 0 {
            break;
        }
    }
    unsafe { inflateEnd(&mut strm) };
    if !carry.is_empty() {
        let mut line = &carry[..];
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        if !line.is_empty() {
            on_line(line)?;
        }
    }
    Ok(())
}

// ---- Timestamps & Unplanned Column Encoding ---------------------------------

pub fn compress_timestamps(ts: &[i64], _zenc: &mut BlockEncoder) -> Vec<u8> {
    zform::numeric::encode_i64(ts)
}

pub fn frame_column(mode: u8, payload: &[u8], _zenc: &mut BlockEncoder) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + payload.len());
    out.push(mode);
    out.extend_from_slice(payload);
    out
}

pub fn encode_raw_column(values: &[&[u8]], zenc: &mut BlockEncoder) -> (u8, Vec<u8>) {
    let payload = zform::column::Encoder::fast().encode(values);
    (super::COL_GRAPH, frame_column(super::COL_GRAPH, &payload, zenc))
}

/// Time and process counters often repeat across adjacent rows. Compress their shared
/// prefix separately so changes in a header do not interrupt matches in the body.
fn encode_numeric_prefix(messages: &[&[u8]]) -> Option<(u8, Vec<u8>)> {
    use zform::payload::graph::GraphBuilder;
    fn field(line: &[u8]) -> Option<(&[u8], &[u8])> {
        if !line.first()?.is_ascii_digit() { return None; }
        let n = line.iter().take(21).position(|b| !b.is_ascii_digit())?;
        (line[n] == b' ').then(|| (&line[..n], &line[n + 1..]))
    }
    if messages.len() < 64 { return None; }
    let mut rest = messages[0];
    let mut fields = 0;
    while fields < 4 {
        let Some((_, tail)) = field(rest) else { break };
        fields += 1;
        rest = tail;
    }
    if fields < 2 { return None; }
    let mut headers = Vec::with_capacity(messages.len());
    let mut bodies = Vec::with_capacity(messages.len());
    for &line in messages {
        let mut body = line;
        for _ in 0..fields { body = field(body)?.1; }
        headers.push(&line[..line.len() - body.len()]);
        bodies.push(body);
    }
    // A single header cell preserves adjacent counter combinations, and only one boundary
    // per row has to be reconstructed when compaction reads the messages back.
    let mut graph = GraphBuilder::new(messages.len());
    let header = graph.add_dict_cells(&headers);
    let body = zform::payload::graph::with_encode_opts(zform::EntropyBackend::Zstd, 1,
        || graph.add_dict_cells(&bodies));
    let root = graph.add_template(&[b"", b"", b""], vec![header, body], messages.len());
    let mut out = vec![super::COL_GRAPH];
    out.extend_from_slice(&graph.finish(root).encode());
    Some((super::COL_GRAPH, out))
}

// ---- Bloom Filters, Field Routing, Index, ColumnDir, SectionDir -------------

/// Routing and token hashes are already uniform, so their sets mix them with one multiply
/// instead of rehashing. The per-process key stops crafted values from colliding on purpose;
/// a bare XOR would keep equal low bits equal, so the key goes through the fold.
#[derive(Default)]
pub struct MixedHasher(u64);

fn mixed_hasher_key() -> u64 {
    static KEY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KEY.get_or_init(|| std::hash::BuildHasher::hash_one(&std::collections::hash_map::RandomState::new(), 0u64))
}

impl std::hash::Hasher for MixedHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.write_u64(xxh64(bytes));
    }
    fn write_u64(&mut self, n: u64) {
        let full = ((n ^ mixed_hasher_key()) as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = (full as u64) ^ (full >> 64) as u64;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

pub type HashSet64 = HashSet<u64, std::hash::BuildHasherDefault<MixedHasher>>;

pub fn build_bloom_with_floor<S>(hashes: &HashSet<u64, S>, floor_bits: u32, max_bits: u32) -> Vec<u8> {
    let n = hashes.len();
    if n == 0 {
        return Vec::new();
    }
    let ln2 = std::f64::consts::LN_2;
    let raw_m = (-(n as f64) * (0.01f64).ln() / (ln2 * ln2)).ceil() as u64;
    let m32 = raw_m.clamp(floor_bits.max(1) as u64, max_bits as u64) as u32;
    let raw_k = (((m32 as f64) / (n as f64)) * ln2).round() as u32;
    let k = raw_k.clamp(1, 30);
    let bytes = ((m32 + 7) / 8) as usize;
    let mut out = Vec::with_capacity(10 + bytes);
    append_uvarint(&mut out, m32 as u64);
    append_uvarint(&mut out, k as u64);
    let hdr_len = out.len();
    out.resize(hdr_len + bytes, 0);
    let bits = &mut out[hdr_len..];
    for &h in hashes {
        let h1 = h as u32;
        let h2 = (h >> 32) as u32;
        for i in 0..k {
            let bit = h1.wrapping_add(i.wrapping_mul(h2)) % m32;
            bits[(bit >> 3) as usize] |= 1 << (bit & 7);
        }
    }
    out
}

pub fn build_bloom<S>(hashes: &HashSet<u64, S>) -> Vec<u8> {
    build_bloom_with_floor(hashes, 1, 1 << 20)
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub fn build_field_bloom(values: &[&[u8]], text_mode: bool) -> (Vec<u8>, Vec<u8>) {
    let mut tokens = HashSet64::with_capacity_and_hasher(values.len().min(1024), Default::default());
    let mut previous = None;
    for &s in values {
        if previous == Some(s) {
            continue;
        }
        previous = Some(s);
        tokens.insert(xxh64(s));
        if text_mode {
            let mut i = 0usize;
            while i < s.len() {
                if !is_word_byte(s[i]) {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < s.len() && is_word_byte(s[i]) {
                    i += 1;
                }
                tokens.insert(hash_token(&s[start..i]));
            }
        }
    }
    (build_bloom(&tokens), Vec::new())
}

pub fn build_message_word_bloom(values: &[&[u8]]) -> Vec<u8> {
    let mut total_bytes = 0usize;
    for &s in values {
        total_bytes += s.len();
    }
    let mut size = 128usize;
    while size < total_bytes / 128 && size < (128 << 10) {
        size *= 2;
    }
    let n_regs = size / 8;
    let mut out = vec![0u8; 3 + size];
    out[0] = 0;
    out[1] = b'w';
    out[2] = 1;
    for &s in values {
        let mut i = 0usize;
        while i < s.len() {
            if !is_word_byte(s[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < s.len() && is_word_byte(s[i]) {
                i += 1;
            }
            let h = xxh64(&s[start..i]);
            let reg_idx = ((h >> 32) as usize) & (n_regs - 1);
            let off = 3 + reg_idx * 8;
            let mask = word_register_mask(h);
            let cur = u64::from_le_bytes(out[off..off + 8].try_into().unwrap());
            out[off..off + 8].copy_from_slice(&(cur | mask).to_le_bytes());
        }
    }
    out
}

pub fn build_legacy_msg_blooms(values: &[&[u8]]) -> (Vec<u8>, Vec<u8>) {
    let mut words = HashSet::new();
    let mut trigrams = HashSet::new();
    for &s in values {
        let mut i = 0usize;
        while i < s.len() {
            if !is_word_byte(s[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < s.len() && is_word_byte(s[i]) {
                i += 1;
            }
            words.insert(hash_token(&s[start..i]));
        }
        if s.len() >= 3 {
            for j in 0..=s.len() - 3 {
                trigrams.insert(hash_trigram(&s[j..j + 3]));
            }
        }
    }
    let wb = build_bloom(&words);
    let tok = if wb.is_empty() {
        Vec::new()
    } else {
        let mut t = Vec::with_capacity(3 + wb.len());
        t.extend_from_slice(&[0, b't', 1]);
        t.extend_from_slice(&wb);
        t
    };
    (tok, build_bloom(&trigrams))
}

#[derive(Clone, Debug)]
pub struct BlockBloom {
    pub col: String,
    pub tok: Vec<u8>,
    pub tri: Vec<u8>,
    /// The column's numeric span when every value parses (`numeric_range`).
    pub num: Option<(f64, f64)>,
}

/// SEC_NUMRANGE body: (block, column, min, max) per spanned column; empty when none is.
fn encode_num_ranges(block_blooms: &[Vec<BlockBloom>], cols: &[String]) -> Vec<u8> {
    let col_index: HashMap<&str, usize> = cols.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    let (mut body, mut n) = (Vec::new(), 0u64);
    for (b, bbs) in block_blooms.iter().enumerate() {
        for bb in bbs {
            let Some((lo, hi)) = bb.num else { continue };
            append_uvarint(&mut body, b as u64);
            append_uvarint(&mut body, col_index[bb.col.as_str()] as u64);
            body.extend_from_slice(&lo.to_le_bytes());
            body.extend_from_slice(&hi.to_le_bytes());
            n += 1;
        }
    }
    let mut out = Vec::new();
    if n > 0 {
        append_uvarint(&mut out, n);
        out.extend_from_slice(&body);
    }
    out
}

pub fn append_bloom_section(
    dst: &mut Vec<u8>,
    base: usize,
    entries: &[BuiltStreamEntry],
    block_blooms: &[Vec<BlockBloom>],
) -> (Option<Section>, Vec<u8>, Vec<String>) {
    let mut col_set: BTreeMap<String, usize> = BTreeMap::new();
    for bbs in block_blooms {
        for bb in bbs {
            col_set.entry(bb.col.clone()).or_insert(0);
        }
    }
    let cols: Vec<String> = col_set.keys().cloned().collect();
    for (i, c) in cols.iter().enumerate() {
        col_set.insert(c.clone(), i);
    }

    let start = dst.len();
    let mut dir = Vec::with_capacity(64 + entries.len() * cols.len() * 2);
    append_uvarint(&mut dir, cols.len() as u64);
    for c in &cols {
        append_str(&mut dir, c);
    }
    append_uvarint(&mut dir, (base + start) as u64);

    // Each block's first bloom per column, found once instead of by a scan per column and pass.
    let at: Vec<Vec<Option<&BlockBloom>>> = block_blooms.iter().map(|bbs| {
        let mut row = vec![None; cols.len()];
        for bb in bbs {
            row[col_set[&bb.col]].get_or_insert(bb);
        }
        row
    }).collect();
    // Column-major in SEC_BLOOMS: for each col c, all tok then all tri
    for c in 0..cols.len() {
        for bb in at.iter().filter_map(|row| row[c]) {
            dst.extend_from_slice(&bb.tok);
        }
        for bb in at.iter().filter_map(|row| row[c]) {
            dst.extend_from_slice(&bb.tri);
        }
    }

    for (i, row) in at.iter().enumerate() {
        let e = &entries[i];
        let flags = u64::from(e.unique) | (u64::from(e.plain_field_paths) << 1);
        append_uvarint(&mut dir, flags);
        for bb in row {
            if let Some(bb) = bb {
                append_uvarint(&mut dir, (bb.tok.len() + 1) as u64);
                append_uvarint(&mut dir, bb.tri.len() as u64);
            } else {
                append_uvarint(&mut dir, 0);
            }
        }
    }

    let sec = if dst.len() > start {
        Some(Section {
            kind: SEC_BLOOMS,
            version: 1,
            required: false,
            off: base + start,
            len: dst.len() - start,
        })
    } else {
        None
    };
    (sec, dir, cols)
}

pub fn encode_field_routing_summary(
    section_off: u64,
    pages: u32,
    page_bytes: u32,
    total_len: u64,
) -> [u8; 40] {
    let mut b = [0u8; 40];
    b[0..8].copy_from_slice(b"TSLFR001");
    b[8..16].copy_from_slice(&section_off.to_le_bytes());
    b[16..20].copy_from_slice(&pages.to_le_bytes());
    b[20..24].copy_from_slice(&page_bytes.to_le_bytes());
    b[24..32].copy_from_slice(&total_len.to_le_bytes());
    b[32..36].copy_from_slice(&7u32.to_le_bytes());
    let crc = crc32_ieee(&b[0..36]);
    b[36..40].copy_from_slice(&crc.to_le_bytes());
    b
}

pub fn append_field_routing_section<S>(
    dst: &mut Vec<u8>,
    base: usize,
    object_bytes: usize,
    routing_hashes: &HashSet<u64, S>,
) -> (Option<Section>, Vec<u8>) {
    if routing_hashes.is_empty() {
        return (None, Vec::new());
    }
    let estimate = routing_hashes.len() as f64;
    let desired = estimate * 1.1 * 10.0 / 8.0;
    let mut payload = 64u32;
    while (payload as f64) < desired && payload < (1 << 20) {
        payload *= 2;
    }
    // Only whole-directory scans probe this filter; on a small object its fixed cost dwarfs
    // what it saves, so objects under 16x the filter go without.
    if payload as usize > object_bytes / 16 {
        return (None, Vec::new());
    }
    if (1.0 - (-7.0 * estimate / ((payload * 8) as f64)).exp()).powi(7) > 0.05 {
        return (None, Vec::new());
    }
    let mut pages = 1u32;
    while pages < 256 && payload / pages > 1024 {
        pages *= 2;
    }
    let page_bytes = (payload / pages) as usize;
    let pages_usize = pages as usize;

    let mut page_bufs = vec![vec![0u8; page_bytes]; pages_usize];
    let mask = (page_bytes * 8 - 1) as u64;
    for &h in routing_hashes {
        let p_idx = (h as usize) & (pages_usize - 1);
        let page = &mut page_bufs[p_idx];
        let mut pos = routing_mix(h ^ 0x7061_6765_6269_7473);
        let step = routing_mix(h ^ 0x626c_6f6f_6d73_7465) | 1;
        for _ in 0..7 {
            let bit = (pos & mask) as usize;
            page[bit >> 3] |= 1 << (bit & 7);
            pos = pos.wrapping_add(step);
        }
    }
    for page in &page_bufs {
        let occupied: u32 = page.iter().map(|b| b.count_ones()).sum();
        if ((occupied as f64) / ((page_bytes * 8) as f64)).powi(7) > 0.05 {
            return (None, Vec::new());
        }
    }

    let sec_off = base + dst.len();
    let total_len = pages_usize * (page_bytes + 4) + 40;
    dst.reserve(total_len);
    for page in &page_bufs {
        dst.extend_from_slice(page);
        let crc = crc32_ieee(page);
        dst.extend_from_slice(&crc.to_le_bytes());
    }
    let summary = encode_field_routing_summary(
        sec_off as u64,
        pages,
        page_bytes as u32,
        total_len as u64,
    );
    dst.extend_from_slice(&summary);
    (
        Some(Section {
            kind: SEC_ROUTING,
            version: 1,
            required: false,
            off: sec_off,
            len: total_len,
        }),
        summary.to_vec(),
    )
}

// ---- Index, ColumnDir, SectionDir & TSL3 Footer -----------------------------

#[derive(Clone, Debug)]
pub struct EncodedCol {
    pub name: String,
    pub mode: u8,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct EncodedBlock {
    pub labels: Vec<(String, String)>,
    pub min_t: i64,
    pub max_t: i64,
    pub count: usize,
    pub unique: bool,
    pub plain_field_paths: bool,
    pub fields_stored: bool,
    pub ts: Vec<u8>,
    pub cols: Vec<EncodedCol>,
    pub blooms: Vec<BlockBloom>,
}

#[derive(Clone, Debug)]
pub struct BuiltStreamEntry {
    pub labels: Vec<(String, String)>,
    pub block_off: usize,
    pub block_len: usize,
    pub min_t: i64,
    pub max_t: i64,
    pub count: usize,
    pub unique: bool,
    pub plain_field_paths: bool,
    pub ts_off: usize,
    pub ts_len: usize,
    pub col_ranges: BTreeMap<String, (usize, usize, u8)>, // name -> (off, len, mode)
}

pub fn encode_index_and_col_dir(
    dst: &mut Vec<u8>,
    base: usize,
    entries: &[BuiltStreamEntry],
    bloom_dir: &[u8],
    bloom_cols: &[String],
    zenc: &mut BlockEncoder,
) -> Section {
    let mut body = Vec::with_capacity(4096 + bloom_dir.len());
    let mut syms_list: Vec<String> = Vec::new();
    let mut syms_idx: HashMap<String, usize> = HashMap::new();
    let mut intern = |s: &str| -> usize {
        if let Some(&i) = syms_idx.get(s) {
            i
        } else {
            let i = syms_list.len();
            syms_list.push(s.to_string());
            syms_idx.insert(s.to_string(), i);
            i
        }
    };

    let mut post_order: Vec<(usize, usize)> = Vec::new();
    let mut post_lists: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut label_ids: Vec<Vec<(usize, usize)>> = Vec::with_capacity(entries.len());

    for (ord, e) in entries.iter().enumerate() {
        let mut lids = Vec::with_capacity(e.labels.len());
        for (k, v) in &e.labels {
            let ki = intern(k);
            let vi = intern(v);
            lids.push((ki, vi));
            let pair = (ki, vi);
            if let Some(list) = post_lists.get_mut(&pair) {
                list.push(ord as u32);
            } else {
                post_order.push(pair);
                post_lists.insert(pair, vec![ord as u32]);
            }
        }
        label_ids.push(lids);
    }

    append_uvarint(&mut body, syms_list.len() as u64);
    for s in &syms_list {
        append_str(&mut body, s);
    }
    append_uvarint(&mut body, entries.len() as u64);
    for (idx, e) in entries.iter().enumerate() {
        let lids = &label_ids[idx];
        append_uvarint(&mut body, lids.len() as u64);
        for &(ki, vi) in lids {
            append_uvarint(&mut body, ki as u64);
            append_uvarint(&mut body, vi as u64);
        }
        append_uvarint(&mut body, e.block_off as u64);
        append_uvarint(&mut body, e.block_len as u64);
        append_varint(&mut body, e.min_t);
        append_varint(&mut body, e.max_t);
        append_uvarint(&mut body, e.count as u64);
    }

    append_uvarint(&mut body, post_order.len() as u64);
    for pair in &post_order {
        let ords = &post_lists[pair];
        append_uvarint(&mut body, pair.0 as u64);
        append_uvarint(&mut body, pair.1 as u64);
        append_uvarint(&mut body, ords.len() as u64);
        let mut prev = 0u32;
        for (i, &o) in ords.iter().enumerate() {
            if i == 0 {
                append_uvarint(&mut body, o as u64);
            } else {
                append_uvarint(&mut body, (o - prev) as u64);
            }
            prev = o;
        }
    }

    // Bloom directory
    body.extend_from_slice(bloom_dir);

    // Column directory (`appendColumnDirectory` in logs/column_index.go)
    for e in entries {
        append_uvarint(&mut body, (e.ts_off - e.block_off) as u64);
        append_uvarint(&mut body, e.ts_len as u64);
        for name in bloom_cols {
            if let Some(&(off, ln, mode)) = e.col_ranges.get(name) {
                append_uvarint(&mut body, (off - e.block_off) as u64);
                append_uvarint(&mut body, ln as u64);
                append_uvarint(&mut body, mode as u64);
            }
        }
    }

    let sec_off = base + dst.len();
    let compressed = zenc.compress(&body);
    dst.extend_from_slice(&compressed);

    Section {
        kind: SEC_INDEX,
        version: 1,
        required: true,
        off: sec_off,
        len: base + dst.len() - sec_off,
    }
}

pub fn append_section_directory_and_footer(
    dst: &mut Vec<u8>,
    sections: &[Section],
    index_region_off: usize,
) -> usize {
    let start = dst.len();
    dst.push(1); // sectionDirVersion = 1
    dst.extend_from_slice(&(sections.len() as u16).to_le_bytes());
    for s in sections {
        dst.extend_from_slice(&s.kind.to_le_bytes());
        dst.extend_from_slice(&s.version.to_le_bytes());
        dst.push(if s.required { 1 } else { 0 });
        dst.extend_from_slice(&(s.off as u64).to_le_bytes());
        dst.extend_from_slice(&(s.len as u64).to_le_bytes());
    }
    let dir_len = (dst.len() - start) as u32;
    dst.extend_from_slice(&dir_len.to_le_bytes());
    let index_len = dst.len() - index_region_off;
    dst.extend_from_slice(&(index_len as u64).to_le_bytes());
    dst.extend_from_slice(b"TSL3");
    index_len
}


pub fn assemble_tslog_object<S>(
    encoded_blocks: Vec<EncodedBlock>,
    routing_hashes: &HashSet<u64, S>,
    profile_hash: Option<&str>,
    zenc: &mut BlockEncoder,
) -> (Vec<u8>, usize, Vec<u8>) {
    let mut asm = ObjectAssembler::new(Vec::with_capacity(4 << 20));
    for blk in encoded_blocks {
        asm.add_block(blk).expect("writing to a Vec cannot fail");
    }
    let (out, _, idx_len, routing_summary) = asm
        .finish(routing_hashes, profile_hash, zenc)
        .expect("writing to a Vec cannot fail");
    (out, idx_len, routing_summary)
}

/// Writes an object as its blocks are encoded, so block bytes never accumulate in memory.
pub struct ObjectAssembler<W: Write> {
    sink: W,
    written: usize,
    buf: Vec<u8>,
    built_entries: Vec<BuiltStreamEntry>,
    block_blooms: Vec<Vec<BlockBloom>>,
    identifiers: Vec<Vec<u8>>,
    terms: Option<super::term_index::RowTokens>,
    ranked: Option<super::ranked_index::FieldBuilders>,
    /// The lines' zform file: its data region in a spool at (offset, length), and its index.
    lines: Option<(super::spool::Spool, u64, u64, Vec<u8>)>,
    field_names: Option<Vec<String>>,
    fields_stored: bool,
}

impl<W: Write> ObjectAssembler<W> {
    pub fn new(sink: W) -> Self {
        ObjectAssembler {
            sink,
            written: 0,
            buf: Vec::new(),
            built_entries: Vec::new(),
            block_blooms: Vec::new(),
            identifiers: Vec::new(),
            terms: None,
            ranked: None,
            lines: None,
            field_names: None,
            fields_stored: true,
        }
    }

    /// Call only with a complete catalog; stored columns alone omit message-derived fields.
    pub fn set_field_names(&mut self, mut names: Vec<String>) {
        names.sort_unstable();
        names.dedup();
        self.field_names = Some(names);
    }

    /// Writes a term index of the rows `terms` was fed, as the object's term-index section.
    pub fn set_term_index(&mut self, terms: super::term_index::RowTokens) {
        self.terms = Some(terms);
    }

    pub(super) fn set_ranked_index(&mut self, ranked: super::ranked_index::FieldBuilders) {
        self.ranked = Some(ranked);
    }

    /// Writes the zform file whose data region is `len` bytes at `off` of `spool` as the object's
    /// line sections.
    pub fn set_lines(&mut self, spool: super::spool::Spool, off: u64, len: u64, index: Vec<u8>) {
        self.lines = Some((spool, off, len, index));
    }

    fn flush_buf(&mut self) -> Result<(), String> {
        self.sink.write_all(&self.buf).map_err(|e| super::spool::io_msg("object write", e))?;
        self.written += self.buf.len();
        self.buf.clear();
        Ok(())
    }

    pub fn add_identifiers(&mut self, messages: &[&[u8]]) {
        self.identifiers.push(super::ident_index::encode(messages));
    }

    pub fn add_block(&mut self, blk: EncodedBlock) -> Result<(), String> {
        self.fields_stored &= blk.fields_stored;
        let base = self.written;
        let out = &mut self.buf;
        let block_off = base + out.len();
        append_uvarint(out, blk.count as u64);
        append_uvarint(out, blk.ts.len() as u64);
        let ts_off = base + out.len();
        out.extend_from_slice(&blk.ts);
        let ts_len = blk.ts.len();
        append_uvarint(out, blk.cols.len() as u64);

        let mut col_ranges = BTreeMap::new();

        for col in blk.cols {
            append_str(out, &col.name);
            append_uvarint(out, 0); // inline bloomLen = 0
            append_uvarint(out, 0); // inline trigramLen = 0
            append_uvarint(out, col.data.len() as u64);
            let col_off = base + out.len();
            out.extend_from_slice(&col.data);
            col_ranges.insert(col.name, (col_off, col.data.len(), col.mode));
        }
        let block_len = base + out.len() - block_off;
        self.built_entries.push(BuiltStreamEntry {
            labels: blk.labels,
            block_off,
            block_len,
            min_t: blk.min_t,
            max_t: blk.max_t,
            count: blk.count,
            unique: blk.unique,
            plain_field_paths: blk.plain_field_paths,
            ts_off,
            ts_len,
            col_ranges,
        });
        self.block_blooms.push(blk.blooms);
        self.flush_buf()
    }

    /// Returns the sink, the object's length, the index length and the routing summary.
    pub fn finish<S>(
        mut self,
        routing_hashes: &HashSet<u64, S>,
        profile_hash: Option<&str>,
        zenc: &mut BlockEncoder,
    ) -> Result<(W, usize, usize, Vec<u8>), String> {
        let base = self.written;
        let mut sections = vec![Section {
            kind: SEC_BLOCKS,
            version: 1,
            required: true,
            off: 0,
            len: base,
        }];
        let built_entries = std::mem::take(&mut self.built_entries);
        let block_blooms = std::mem::take(&mut self.block_blooms);

        // Routing and then the term index go first so readers that never probe them
        // (`store_view::meta_bounds`) skip them.
        // An object's lines count toward its size wherever they are kept.
        let sized = base + self.lines.as_ref().map_or(0, |l| l.2 as usize);
        let (rsec, routing_summary) = append_field_routing_section(&mut self.buf, base, sized, routing_hashes);
        if let Some(rsec) = rsec {
            sections.push(rsec);
        }
        if let Some(terms) = self.terms.take() {
            self.flush_buf()?;
            let len = terms.write(&mut self.sink)?;
            sections.push(Section { kind: super::term_index::SECTION, version: super::term_index::SECTION_VERSION, required: false, off: self.written, len });
            self.written += len;
        }
        // Readers predating ranked search fetch unfamiliar sections eagerly. Keep only a
        // 16-byte descriptor in the directory; the payload is a gap before the lazy lines.
        let ranked_range = if let Some(ranked) = self.ranked.take() {
            self.flush_buf()?;
            Some(ranked.write(&mut self.sink, &mut self.written)?)
        } else { None };
        // Lines follow for the same reason: a reader fetches the parts of them it needs.
        let mut line_root = Vec::new();
        if let Some((mut spool, off, len, index)) = self.lines.take() {
            self.flush_buf()?;
            let (pages, root) = super::lines::split_index(&index)?;
            let mut chunk = vec![0u8; 1 << 20];
            let mut at = 0u64;
            while at < len {
                let n = ((len - at) as usize).min(chunk.len());
                spool.read(off + at, &mut chunk[..n])?;
                self.sink.write_all(&chunk[..n]).map_err(|e| super::spool::io_msg("object write", e))?;
                at += n as u64;
            }
            self.sink.write_all(pages).map_err(|e| super::spool::io_msg("object write", e))?;
            sections.push(Section { kind: super::SEC_ZLINES, version: 1, required: true, off: self.written, len: len as usize });
            sections.push(Section { kind: super::SEC_ZINDEX, version: 1, required: true, off: self.written + len as usize, len: pages.len() });
            self.written += len as usize + pages.len();
            line_root = root.to_vec();
        }
        let base = self.written;
        let out = &mut self.buf;
        if self.identifiers.len() == built_entries.len() && !self.identifiers.is_empty() {
            let off = base + out.len();
            append_uvarint(out, self.identifiers.len() as u64);
            for block in &self.identifiers {
                append_bytes(out, block);
            }
            sections.push(Section { kind: super::ident_index::SECTION, version: super::ident_index::VERSION, required: false, off, len: base + out.len() - off });
        }

        // The footer's index region starts here, so an open's tail read includes the directory.
        let index_region_off = out.len();
        if let Some(ranked) = ranked_range {
            use super::ranked_index::Descriptor;
            match ranked {
                Descriptor::Aggregate { offset, len } => {
                    sections.push(Section { kind: super::format::SEC_RANKED, version: 1, required: false, off: base + out.len(), len: 16 });
                    out.extend_from_slice(&(offset as u64).to_le_bytes());
                    out.extend_from_slice(&(len as u64).to_le_bytes());
                }
                Descriptor::Fields(dir) => {
                    sections.push(Section { kind: super::format::SEC_RANKED_FIELDS, version: 1, required: false, off: base + out.len(), len: dir.len() });
                    out.extend_from_slice(&dir);
                }
            }
        }
        // Readers open the block filters with the directory and fetch identifiers on demand.
        let (bsec, bloom_dir, bloom_cols) =
            append_bloom_section(out, base, &built_entries, &block_blooms);
        let num_ranges = encode_num_ranges(&block_blooms, &bloom_cols);
        drop(block_blooms);
        if let Some(bsec) = bsec {
            sections.push(bsec);
        }
        if !line_root.is_empty() {
            sections.push(Section { kind: super::SEC_ZROOT, version: 1, required: true, off: base + out.len(), len: line_root.len() });
            out.extend_from_slice(&line_root);
        }



        if !num_ranges.is_empty() {
            sections.push(Section { kind: SEC_NUMRANGE, version: 1, required: false, off: base + out.len(), len: num_ranges.len() });
            out.extend_from_slice(&num_ranges);
        }

        if let Some(phash) = profile_hash && !phash.is_empty() {
            sections.push(Section {
                kind: SEC_PROFILE,
                version: 1,
                required: false,
                off: base + out.len(),
                len: phash.len(),
            });
            out.extend_from_slice(phash.as_bytes());
        }

        if let Some(names) = self.field_names.take() {
            let off = base + out.len();
            append_uvarint(out, names.len() as u64);
            for name in names { append_str(out, &name); }
            sections.push(Section { kind: super::SEC_FIELDS, version: if self.fields_stored { 2 } else { 1 }, required: false,
                off, len: base + out.len() - off });
        }

        // Counts read the block index and the trailing directory in one range. Keep the
        // field catalog, numeric bounds and profile outside that range.
        let idx_sec = encode_index_and_col_dir(out, base, &built_entries, &bloom_dir, &bloom_cols, zenc);
        sections.push(idx_sec);
        let idx_len = append_section_directory_and_footer(out, &sections, index_region_off);
        self.flush_buf()?;
        let total = self.written;
        Ok((self.sink, total, idx_len, routing_summary))
    }
}

// ---- Block Splitting, Unplanned Blocks, Object Install & Manifest v3 --------

pub const MAX_BLOCK_ROWS: usize = 64 << 10;
pub const MAX_BLOCK_BYTES: usize = 8 << 20;
#[cfg(any(test, feature = "test-support"))]
thread_local! { static TEST_BLOCK_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(MAX_BLOCK_BYTES) }; }
#[cfg(any(test, feature = "test-support"))]
pub struct TestBlockBytes(usize);
#[cfg(any(test, feature = "test-support"))]
impl Drop for TestBlockBytes {
    fn drop(&mut self) { TEST_BLOCK_BYTES.with(|v| v.set(self.0)); }
}
#[cfg(any(test, feature = "test-support"))]
pub fn test_block_bytes(bytes: usize) -> TestBlockBytes {
    TestBlockBytes(TEST_BLOCK_BYTES.with(|v| v.replace(bytes)))
}

pub(super) fn block_byte_limit() -> usize {
    #[cfg(any(test, feature = "test-support"))]
    return TEST_BLOCK_BYTES.with(|v| v.get());
    #[cfg(not(any(test, feature = "test-support")))]
    MAX_BLOCK_BYTES
}

pub fn split_block_ranges(
    n: usize,
    ts: impl Fn(usize) -> i64,
    block_bytes: impl Fn(usize) -> usize,
) -> Vec<std::ops::Range<usize>> {
    let max_bytes = block_byte_limit();
    let mut blocks = Vec::new();
    let mut start = 0usize;
    let mut bytes = 0usize;
    for i in 0..n {
        if i > start
            && ts(i) != ts(i - 1)
            && (i - start >= MAX_BLOCK_ROWS || bytes >= max_bytes)
        {
            blocks.push(start..i);
            start = i;
            bytes = 0;
        }
        bytes += block_bytes(i);
    }
    if start < n {
        blocks.push(start..n);
    }
    blocks
}

/// `_msg` first, then one column per field name in byte order, each with its bloom; non-empty field
/// values go into `routing_hashes`.
pub fn encode_raw_block<S: std::hash::BuildHasher>(
    labels: &[(String, String)],
    block: &BlockRows,
    zenc: &mut BlockEncoder,
    no_text_blooms: bool,
    word_bloom: bool,
    routing_hashes: &mut HashSet<u64, S>,
) -> EncodedBlock {
    let msg_slices = block.msgs();
    let field_slices: Vec<Vec<&[u8]>> = (0..block.names.len()).map(|c| block.col(c)).collect();
    encode_raw_block_slices(labels, &block.ts, &block.names, &msg_slices, &field_slices,
        zenc, no_text_blooms, word_bloom, routing_hashes)
}

/// Only root JSON objects can contribute derived fields. Most lines can decide this by
/// their first byte. The slow case follows the row parser's Unicode whitespace rules.
pub(super) fn stored_only(messages: &[&[u8]]) -> bool {
    messages.iter().all(|m| match m.first() {
        None => true,
        Some(b'{') => false,
        Some(c) if c.is_ascii_graphic() => true,
        _ => std::str::from_utf8(m).is_ok_and(|s| !s.trim_start().starts_with('{')),
    })
}

/// Borrows resident rows directly, avoiding a serialize-to-spool and reload pass.
pub fn encode_raw_block_slices<S: std::hash::BuildHasher>(
    labels: &[(String, String)], ts: &[i64], names: &[String], msg_slices: &[&[u8]],
    field_slices: &[Vec<&[u8]>], zenc: &mut BlockEncoder, no_text_blooms: bool,
    word_bloom: bool, routing_hashes: &mut HashSet<u64, S>,
) -> EncodedBlock {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let n = ts.len();
    let mut seen = HashSet::new();
    let mut unique = true;
    let mut first = 0;
    while first < n {
        let mut end = first + 1;
        while end < n && ts[end] == ts[first] { end += 1; }
        seen.clear();
        for i in first..end {
            if end - first < 2 { continue; }
            let mut h = DefaultHasher::new();
            msg_slices[i].hash(&mut h);
            for col in field_slices { col[i].hash(&mut h); }
            if !seen.insert(h.finish()) && (first..i).any(|j| msg_slices[i] == msg_slices[j]
                && field_slices.iter().all(|col| col[i] == col[j])) { unique = false; break; }
        }
        if !unique { break; }
        first = end;
    }
    for (name, vals) in names.iter().zip(field_slices) {
        let mut previous = None;
        for v in vals.iter().filter(|v| !v.is_empty()) {
            if previous == Some(v) {
                continue;
            }
            previous = Some(v);
            routing_hashes.insert(field_routing_hash(name.as_bytes(), v));
        }
    }

    let ts_bytes = compress_timestamps(ts, zenc);
    let mut cols = Vec::with_capacity(1 + field_slices.len());
    let mut blooms = Vec::with_capacity(1 + field_slices.len());

    // `_msg` always gets a bloom entry, even an empty one, so BloomDir/ColDir list it.
    let (msg_mode, msg_data) = encode_numeric_prefix(msg_slices).unwrap_or_else(|| encode_raw_column(msg_slices, zenc));
    cols.push(EncodedCol {
        name: "_msg".to_string(),
        mode: msg_mode,
        data: msg_data,
    });
    let (msg_tok, msg_tri) = if no_text_blooms && word_bloom {
        (build_message_word_bloom(&msg_slices), Vec::new())
    } else if !no_text_blooms {
        build_legacy_msg_blooms(&msg_slices)
    } else {
        (Vec::new(), Vec::new())
    };
    blooms.push(BlockBloom {
        col: "_msg".to_string(),
        tok: msg_tok,
        tri: msg_tri,
        num: None,
    });

    for (name, slices) in names.iter().zip(field_slices) {
        let (tok, tri) = build_field_bloom(slices, !no_text_blooms);
        blooms.push(BlockBloom {
            col: name.clone(),
            tok,
            tri,
            num: super::numeric_range(slices),
        });
        let data = super::columns::hex_or_graph(slices, || encode_raw_column(slices, zenc).1);
        let mode = data[0];
        cols.push(EncodedCol {
            name: name.clone(),
            mode,
            data,
        });
    }

    EncodedBlock {
        labels: labels.to_vec(),
        min_t: ts[0],
        max_t: ts[n - 1],
        count: n,
        unique,
        plain_field_paths: false,
        fields_stored: stored_only(msg_slices),
        ts: ts_bytes,
        cols,
        blooms,
    }
}

/// Encodes every stream in memory spool `rows` as one unplanned object, blocks split by time and
/// size, and empties `rows`.
pub fn encode_raw_object(
    rows: &mut RowSpool,
    zenc: &mut BlockEncoder,
    no_text_blooms: bool,
    word_bloom: bool,
) -> Result<Option<RawEncodedObject>, String> {
    let field_names = rows.field_names.take();
    let streams = std::mem::take(&mut rows.streams);
    let (spool, keys) = (&mut rows.spool, &rows.keys);
    let mut min_t = i64::MAX;
    let mut max_t = i64::MIN;
    let mut encoded_blocks = Vec::new();
    let mut identifiers = Vec::new();
    let mut routing_hashes = HashSet64::with_capacity_and_hasher(4096, Default::default());
    let mut summary_tokens = HashSet::with_capacity(32);

    for (_, mut stream) in streams {
        if stream.rows.is_empty() {
            continue;
        }
        stream.rows.sort_by_key(|r| r.ts);
        min_t = min_t.min(stream.rows[0].ts);
        max_t = max_t.max(stream.rows[stream.rows.len() - 1].ts);
        for (k, v) in &stream.labels {
            summary_tokens.insert(token_hash(k.as_bytes(), v.as_bytes()));
        }
        let cols = columns(keys, &stream);
        let rs = &stream.rows;
        for range in split_block_ranges(rs.len(), |i| rs[i].ts, |i| rs[i].block_bytes()) {
            let block = BlockRows::load(&rs[range], &cols, spool)?;
            identifiers.push(super::ident_index::encode(&block.msgs()));
            encoded_blocks.push(encode_raw_block(
                &stream.labels,
                &block,
                zenc,
                no_text_blooms,
                word_bloom,
                &mut routing_hashes,
            ));
        }
    }
    rows.clear();
    if encoded_blocks.is_empty() {
        return Ok(None);
    }
    // Assembling after encoding keeps the encoded blocks live across block loads; streaming
    // them freed heap that the allocator returned to the kernel and refaulted per block.
    let mut asm = ObjectAssembler::new(Vec::with_capacity(4 << 20));
    if let Some(names) = field_names { asm.set_field_names(names); }
    asm.identifiers = identifiers;
    for blk in encoded_blocks {
        asm.add_block(blk)?;
    }
    let summary_bloom = build_bloom(&summary_tokens);
    let (data, _, idx_len, routing_summary) =
        asm.finish(&routing_hashes, None, zenc)?;
    Ok(Some(RawEncodedObject { data, idx_len, min_t, max_t, summary_bloom, routing_summary }))
}

pub struct RawEncodedObject {
    pub data: Vec<u8>,
    pub idx_len: usize,
    pub min_t: i64,
    pub max_t: i64,
    pub summary_bloom: Vec<u8>,
    pub routing_summary: Vec<u8>,
}

#[cfg(test)]
mod column_tests {
    use super::*;

    #[test]
    fn numeric_prefix_preserves_complete_messages() {
        let mut msgs = vec![&b"0000 002 3 body"[..]; 65];
        msgs[64] = b"1 0003 00  \x1f\x00\xfa";
        let (_, bytes) = encode_numeric_prefix(&msgs).unwrap();
        let col = zform::column::decode(&bytes[1..], msgs.len(), &[], &zform::DecodeBudget::default()).unwrap();
        for (i, &msg) in msgs.iter().enumerate() {
            assert_eq!(col.get(i, &mut Vec::new()).unwrap(), msg);
        }
        msgs[64] = b"1 two remainder";
        assert!(encode_numeric_prefix(&msgs).is_none());
    }

    #[test]
    fn repeated_fields_do_not_change_blooms() {
        for text in [false, true] {
            assert_eq!(build_field_bloom(&[b"", b"", b"a b", b"a b", b"c", b"a b"], text),
                build_field_bloom(&[b"", b"a b", b"c"], text));
        }
    }
}

pub fn collect_gz_files(data_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for entry in fs::read_dir(data_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|s| s.ends_with(".json.gz"))
        {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no .json.gz files in {}", data_dir.display()));
    }
    Ok(files)
}
