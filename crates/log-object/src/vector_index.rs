//! Object-local quantized chunk vector index (`VEC1`) for immutable log rows.
//!
//! Each indexed field (`""` for the message, or a named field) is stored as one
//! contiguous `VEC1` payload before the object's index tail, and referenced from
//! the compact `SEC_VECTOR_FIELDS` directory in the metadata tail so ordinary
//! telemetry reads pay zero extra bytes.
//!
//! Binary layout of a `VEC1` payload (all little-endian):
//! - Header (20 B): magic `b"VEC1"`, `dim: u16`, `flags: u16` (0), `chunk_chars: u32`,
//!   `rows: u32`, `chunks: u32`.
//! - Chunk spans (`chunks * 12 B`): `(row_id: u32, byte_start: u32, byte_len: u32)`.
//! - Affine int8 metadata (`chunks * 12 B`): `(min_val: f32, scale: f32, sum_x: i32)`.
//! - Quantized vectors (`chunks * dim` bytes of `i8`, row-major).
//! - Trailing IEEE CRC-32 (`4 B`) covering all preceding bytes.

use crate::text_search::{crc32_ieee, crc32_ieee_resume};
use crate::wire::{read_count, read_string, read_uvarint};
use resource_budget::{Budget, Reservation};
use std::{
    collections::BTreeMap,
    io::{self, Write},
    mem::size_of,
    sync::Arc,
};

const MAGIC: &[u8; 4] = b"VEC1";
const ROW_BYOV_MAGIC: &[u8; 4] = b"BV1\0";
const HEADER: usize = 20;
const CHECKSUM: usize = 4;

/// Reserved column name carrying quantized per-row BYOV chunk vectors in raw objects and spools.
/// Compaction moves these chunks into `VEC1` and strips this column from compacted zform blocks.
pub const BYOV_COLUMN: &str = "\u{1}vec";

pub const DEFAULT_CHUNK_CHARS: u32 = 1024;
pub const MIN_CHUNK_CHARS: u32 = 16;
pub const MAX_CHUNK_CHARS: u32 = 65_536;

/// One pre-quantized chunk vector belonging to a single field of a log row.
#[derive(Clone, Copy, Debug)]
pub struct ByovChunk<'a> {
    pub field: &'a str,
    pub byte_start: u32,
    pub byte_len: u32,
    pub min_val: f32,
    pub scale: f32,
    pub sum_x: i32,
    pub q_bytes: &'a [u8],
}

/// Encodes client-supplied `f32` chunk vectors for one row into a compact affine-`int8` `BV1` blob.
/// Field name `""` or `"_msg"` denotes the message line.
pub fn encode_row_byov(dim: u16, chunks: &[(&str, u32, u32, &[f32])]) -> Result<Vec<u8>, String> {
    if dim == 0 {
        return Err("vector dimension must be nonzero".into());
    }
    let d = dim as usize;
    let mut out = Vec::with_capacity(8 + chunks.len() * (24 + d));
    out.extend_from_slice(ROW_BYOV_MAGIC);
    out.extend_from_slice(&dim.to_le_bytes());
    crate::ingest_raw::append_uvarint(&mut out, chunks.len() as u64);
    let mut q_buf = Vec::with_capacity(d);
    for &(field, start, len, vec) in chunks {
        if vec.len() != d {
            return Err(format!("vector has {} dimensions, expected {d}", vec.len()));
        }
        if vec.iter().any(|x| !x.is_finite()) {
            return Err("vector elements must be finite numbers".into());
        }
        let key = if field == "_msg" { "" } else { field };
        crate::ingest_raw::append_bytes(&mut out, key.as_bytes());
        crate::ingest_raw::append_uvarint(&mut out, start as u64);
        crate::ingest_raw::append_uvarint(&mut out, len as u64);
        q_buf.clear();
        let (min_val, scale, sum_x) = quantize_f32_i8(vec, &mut q_buf);
        out.extend_from_slice(&min_val.to_le_bytes());
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(&sum_x.to_le_bytes());
        for &b in &q_buf {
            out.push(b as u8);
        }
    }
    Ok(out)
}

/// Re-encodes already-quantized `ByovChunk`s into a `BV1` blob without re-quantizing.
pub fn encode_row_byov_quantized(dim: u16, chunks: &[ByovChunk<'_>]) -> Result<Vec<u8>, String> {
    if dim == 0 {
        return Err("vector dimension must be nonzero".into());
    }
    let d = dim as usize;
    let mut out = Vec::with_capacity(8 + chunks.len() * (24 + d));
    out.extend_from_slice(ROW_BYOV_MAGIC);
    out.extend_from_slice(&dim.to_le_bytes());
    crate::ingest_raw::append_uvarint(&mut out, chunks.len() as u64);
    for c in chunks {
        if c.q_bytes.len() != d {
            return Err("quantized BYOV chunk dimension mismatch".into());
        }
        let key = if c.field == "_msg" { "" } else { c.field };
        crate::ingest_raw::append_bytes(&mut out, key.as_bytes());
        crate::ingest_raw::append_uvarint(&mut out, c.byte_start as u64);
        crate::ingest_raw::append_uvarint(&mut out, c.byte_len as u64);
        out.extend_from_slice(&c.min_val.to_le_bytes());
        out.extend_from_slice(&c.scale.to_le_bytes());
        out.extend_from_slice(&c.sum_x.to_le_bytes());
        out.extend_from_slice(c.q_bytes);
    }
    Ok(out)
}

/// Decodes a per-row `BV1` blob into `(dim, chunks)` without copying vector bytes.
pub fn decode_row_byov(bytes: &[u8]) -> Result<(u16, Vec<ByovChunk<'_>>), String> {
    if bytes.len() < 7 || &bytes[0..4] != ROW_BYOV_MAGIC {
        return Err(corrupt());
    }
    let dim = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if dim == 0 {
        return Err(corrupt());
    }
    let d = dim as usize;
    let mut pos = 6usize;
    let n = read_count(bytes, &mut pos)?;
    let mut chunks = Vec::with_capacity(n);
    for _ in 0..n {
        let name_bytes = crate::wire::read_bytes(bytes, &mut pos)?;
        let field = std::str::from_utf8(name_bytes).map_err(|_| corrupt())?;
        let byte_start = u32::try_from(read_uvarint(bytes, &mut pos)?).map_err(|_| corrupt())?;
        let byte_len = u32::try_from(read_uvarint(bytes, &mut pos)?).map_err(|_| corrupt())?;
        let need = pos.checked_add(12).and_then(|p| p.checked_add(d)).ok_or_else(corrupt)?;
        if need > bytes.len() {
            return Err(corrupt());
        }
        let min_val = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let scale = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        let sum_x = i32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
        if !min_val.is_finite() || !scale.is_finite() {
            return Err(corrupt());
        }
        let q_bytes = &bytes[pos + 12..need];
        pos = need;
        chunks.push(ByovChunk {
            field,
            byte_start,
            byte_len,
            min_val,
            scale,
            sum_x,
            q_bytes,
        });
    }
    if pos != bytes.len() {
        return Err(corrupt());
    }
    Ok((dim, chunks))
}

/// Returns the vector dimension encoded in a `BV1` blob without decoding chunks.
pub fn peek_row_byov_dim(bytes: &[u8]) -> Result<u16, String> {
    if bytes.len() < 7 || &bytes[0..4] != ROW_BYOV_MAGIC {
        return Err(corrupt());
    }
    let dim = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if dim == 0 {
        return Err(corrupt());
    }
    Ok(dim)
}

/// Scores a single row's `BV1` blob against `query` for `field` (`""` for message), returning MaxSim.
pub fn score_row_byov(
    bytes: &[u8],
    field: &str,
    query: &QuantizedQuery,
) -> Result<Option<(f64, (u32, u32))>, String> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let (dim, chunks) = decode_row_byov(bytes)?;
    let key = if field == "_msg" { "" } else { field };
    let mut best = f32::NEG_INFINITY;
    let mut best_span = (0u32, 0u32);
    let mut saw_field = false;
    for c in chunks {
        if c.field != key {
            continue;
        }
        saw_field = true;
        if dim as usize != query.dim {
            return Err(format!(
                "vector query dimension {} does not match row vector dimension {dim}",
                query.dim
            ));
        }
        let sim = query.cosine(c.min_val, c.scale, c.sum_x, c.q_bytes);
        if sim > best {
            best = sim;
            best_span = (c.byte_start, c.byte_len);
        }
    }
    if !saw_field || !best.is_finite() || best <= 0.0 {
        return Ok(None);
    }
    Ok(Some((best as f64, best_span)))
}

fn corrupt() -> String {
    "corrupt vector log index".into()
}

fn too_large() -> String {
    "vector log index exceeds its 32-bit object limit".into()
}

/// Splits UTF-8 `text` into overlapping windows of `chars` Unicode scalar values
/// with stride `chars - chars / 4`, aligning the final window to the end of `text`.
/// Returns `(byte_start, byte_len)` pairs valid for slicing `text`.
pub fn chunk_spans(text: &str, chars: usize) -> Vec<(usize, usize)> {
    if text.is_empty() || chars == 0 {
        return Vec::new();
    }
    let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let n = offsets.len();
    offsets.push(text.len());
    if n <= chars {
        return vec![(0, text.len())];
    }
    let step = (chars - chars / 4).max(1);
    let mut spans = Vec::with_capacity((n - chars).div_ceil(step) + 1);
    let mut pos = 0usize;
    while pos + chars < n {
        let start = offsets[pos];
        let end = offsets[pos + chars];
        spans.push((start, end - start));
        pos += step;
    }
    let start = offsets[n - chars];
    spans.push((start, text.len() - start));
    spans
}

/// L2-normalizes `vec` and encodes it into per-vector affine `int8` quantization
/// (`x_hat = (min_val + 127 * scale) + q * scale`), returning `(min_val, scale, sum_x)`.
pub fn quantize_f32_i8(vec: &[f32], out_q: &mut Vec<i8>) -> (f32, f32, i32) {
    if vec.is_empty() {
        return (0.0, 1.0, 0);
    }
    let mut norm_sq = 0.0f32;
    for &x in vec {
        norm_sq += x * x;
    }
    let inv_norm = if norm_sq > 1e-12 {
        1.0f32 / norm_sq.sqrt()
    } else {
        1.0f32
    };
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &raw_x in vec {
        let x = raw_x * inv_norm;
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let span = (max_v - min_v).max(1e-9);
    let scale = span / 254.0f32;
    let inv_scale = 254.0f32 / span;
    let mut sum_x = 0i32;
    out_q.reserve(vec.len());
    for &raw_x in vec {
        let x = raw_x * inv_norm;
        let q = ((x - min_v) * inv_scale - 127.0).round().clamp(-127.0, 127.0) as i8;
        sum_x += q as i32;
        out_q.push(q);
    }
    (min_v, scale, sum_x)
}

/// Pre-quantized query vector for fast `int8` cosine scoring.
pub struct QuantizedQuery {
    pub dim: usize,
    pub min_val: f32,
    pub scale: f32,
    pub sum_x: i32,
    pub q: Vec<i8>,
}

impl QuantizedQuery {
    pub fn from_f32(vec: &[f32]) -> Self {
        let mut q = Vec::with_capacity(vec.len());
        let (min_val, scale, sum_x) = quantize_f32_i8(vec, &mut q);
        Self {
            dim: vec.len(),
            min_val,
            scale,
            sum_x,
            q,
        }
    }

    #[inline(always)]
    pub fn cosine(&self, min_val: f32, scale: f32, sum_x: i32, bytes: &[u8]) -> f32 {
        let d = self.dim.min(bytes.len());
        if d == 0 {
            return 0.0;
        }
        let mut dot0 = 0i32;
        let mut dot1 = 0i32;
        let mut dot2 = 0i32;
        let mut dot3 = 0i32;
        let mut i = 0usize;
        while i + 16 <= d {
            for k in (0..16).step_by(4) {
                dot0 += (bytes[i + k] as i8 as i32) * (self.q[i + k] as i32);
                dot1 += (bytes[i + k + 1] as i8 as i32) * (self.q[i + k + 1] as i32);
                dot2 += (bytes[i + k + 2] as i8 as i32) * (self.q[i + k + 2] as i32);
                dot3 += (bytes[i + k + 3] as i8 as i32) * (self.q[i + k + 3] as i32);
            }
            i += 16;
        }
        while i < d {
            dot0 += (bytes[i] as i8 as i32) * (self.q[i] as i32);
            i += 1;
        }
        let dot_ii = dot0 + dot1 + dot2 + dot3;
        let ax = min_val + 127.0 * scale;
        let aq = self.min_val + 127.0 * self.scale;
        (scale * self.scale) * (dot_ii as f32)
            + scale * aq * (sum_x as f32)
            + self.scale * ax * (self.sum_x as f32)
            + (d as f32) * ax * aq
    }
}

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
                .map_err(|e| format!("resource exhausted: vector index build: {e}"))?;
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

#[derive(Default)]
struct FieldChunks {
    spans: Vec<(u32, u32, u32)>,
    meta: Vec<(f32, f32, i32)>,
    q_bytes: Vec<i8>,
}

/// Builds per-field `VEC1` sections during object compaction under a memory budget.
pub struct VectorFieldBuilders {
    dim: u16,
    chunk_chars: u32,
    model_fingerprint: u64,
    fields: BTreeMap<String, FieldChunks>,
    rows: u32,
    scratch: Vec<f32>,
    memory: BuilderMemory,
}

impl VectorFieldBuilders {
    pub fn new(
        budget: &Arc<Budget>,
        names: &[String],
        dim: u16,
        chunk_chars: u32,
        model_fingerprint: u64,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("vector index dimension must be nonzero".into());
        }
        if !(MIN_CHUNK_CHARS..=MAX_CHUNK_CHARS).contains(&chunk_chars) {
            return Err(format!(
                "vector chunk size must be between {MIN_CHUNK_CHARS} and {MAX_CHUNK_CHARS}"
            ));
        }
        let mut memory = BuilderMemory {
            budget: Some(budget.clone()),
            charge: None,
        };
        let mut fields = BTreeMap::new();
        for name in names {
            let key = if name == "_msg" { "" } else { name.as_str() };
            if !fields.contains_key(key) {
                memory.reserve(size_of::<(String, FieldChunks)>() + key.len())?;
                fields.insert(key.to_owned(), FieldChunks::default());
            }
        }
        let scratch = vec![0.0f32; dim as usize];
        memory.reserve(scratch.capacity() * size_of::<f32>())?;
        Ok(Self {
            dim,
            chunk_chars,
            model_fingerprint,
            fields,
            rows: 0,
            scratch,
            memory,
        })
    }

    /// Feeds one row from an optional BYOV `BV1` blob and/or an optional built-in embedder.
    /// Any field present in `byov` uses the client-supplied quantized chunks directly; remaining
    /// configured fields are embedded with `embed` when supplied.
    pub fn push_projected_with_byov(
        &mut self,
        line: &str,
        fields: &BTreeMap<String, String>,
        byov: Option<&[u8]>,
        embed: Option<&dyn Fn(&str, &mut [f32]) -> bool>,
    ) -> Result<(), String> {
        let row_id = self.rows;
        self.rows = self.rows.checked_add(1).ok_or_else(too_large)?;
        let dim = self.dim as usize;
        let mut byov_fields: Vec<&str> = Vec::new();
        if let Some(blob) = byov.filter(|b| !b.is_empty()) {
            let (bdim, chunks) = decode_row_byov(blob)?;
            if bdim != self.dim {
                return Err(format!(
                    "row BYOV vector dimension {bdim} does not match object dimension {}",
                    self.dim
                ));
            }
            for c in chunks {
                let entry = match self.fields.get_mut(c.field) {
                    Some(f) => f,
                    None => {
                        self.memory
                            .reserve(size_of::<(String, FieldChunks)>() + c.field.len())?;
                        self.fields.entry(c.field.to_owned()).or_default()
                    }
                };
                self.memory.grow(&mut entry.spans, 1)?;
                self.memory.grow(&mut entry.meta, 1)?;
                self.memory.grow(&mut entry.q_bytes, dim)?;
                entry.spans.push((row_id, c.byte_start, c.byte_len));
                entry.meta.push((c.min_val, c.scale, c.sum_x));
                for &b in c.q_bytes {
                    entry.q_bytes.push(b as i8);
                }
                if !byov_fields.contains(&c.field) {
                    byov_fields.push(c.field);
                }
            }
        }
        let Some(embed) = embed else {
            return Ok(());
        };
        let chars = self.chunk_chars as usize;
        for (name, chunks) in &mut self.fields {
            if byov_fields.contains(&name.as_str()) {
                continue;
            }
            let text = if name.is_empty() {
                line
            } else {
                match fields.get(name.as_str()) {
                    Some(v) if !v.is_empty() => v.as_str(),
                    _ => continue,
                }
            };
            for (byte_start, byte_len) in chunk_spans(text, chars) {
                let slice = &text[byte_start..byte_start + byte_len];
                if !embed(slice, &mut self.scratch) {
                    continue;
                }
                let start_u32 = u32::try_from(byte_start).map_err(|_| too_large())?;
                let len_u32 = u32::try_from(byte_len).map_err(|_| too_large())?;
                self.memory.grow(&mut chunks.spans, 1)?;
                self.memory.grow(&mut chunks.meta, 1)?;
                self.memory.grow(&mut chunks.q_bytes, dim)?;
                let meta = quantize_f32_i8(&self.scratch, &mut chunks.q_bytes);
                chunks.spans.push((row_id, start_u32, len_u32));
                chunks.meta.push(meta);
            }
        }
        Ok(())
    }

    pub fn push_projected(
        &mut self,
        line: &str,
        fields: &BTreeMap<String, String>,
        embed: &dyn Fn(&str, &mut [f32]) -> bool,
    ) -> Result<(), String> {
        self.push_projected_with_byov(line, fields, None, Some(embed))
    }

    /// Writes each field's `VEC1` payload consecutively to `sink` and returns the
    /// compact `SEC_VECTOR_FIELDS` directory bytes.
    pub(crate) fn write(self, sink: &mut impl Write, at: &mut usize) -> Result<Vec<u8>, String> {
        let start = *at;
        let mut dir = Vec::with_capacity(64 + self.fields.len() * 24);
        dir.extend_from_slice(&(start as u64).to_le_bytes());
        dir.extend_from_slice(&self.dim.to_le_bytes());
        dir.extend_from_slice(&self.chunk_chars.to_le_bytes());
        dir.extend_from_slice(&self.model_fingerprint.to_le_bytes());
        crate::ingest_raw::append_uvarint(&mut dir, self.fields.len() as u64);

        let dim = self.dim as usize;
        for (name, chunks) in self.fields {
            let n_chunks = u32::try_from(chunks.spans.len()).map_err(|_| too_large())?;
            let payload_len = HEADER
                .checked_add((n_chunks as usize).checked_mul(24 + dim).ok_or_else(too_large)?)
                .and_then(|n| n.checked_add(CHECKSUM))
                .ok_or_else(too_large)?;

            let mut checked = CheckedWriter {
                inner: &mut *sink,
                crc: 0,
            };
            let mut hdr = [0u8; HEADER];
            hdr[0..4].copy_from_slice(MAGIC);
            hdr[4..6].copy_from_slice(&self.dim.to_le_bytes());
            hdr[6..8].copy_from_slice(&0u16.to_le_bytes());
            hdr[8..12].copy_from_slice(&self.chunk_chars.to_le_bytes());
            hdr[12..16].copy_from_slice(&self.rows.to_le_bytes());
            hdr[16..20].copy_from_slice(&n_chunks.to_le_bytes());
            checked.write_all(&hdr).map_err(|e| format!("vector index header: {e}"))?;

            let mut buf = [0u8; 12];
            for &(row_id, byte_start, byte_len) in &chunks.spans {
                buf[0..4].copy_from_slice(&row_id.to_le_bytes());
                buf[4..8].copy_from_slice(&byte_start.to_le_bytes());
                buf[8..12].copy_from_slice(&byte_len.to_le_bytes());
                checked.write_all(&buf).map_err(|e| format!("vector index spans: {e}"))?;
            }
            for &(min_val, scale, sum_x) in &chunks.meta {
                buf[0..4].copy_from_slice(&min_val.to_le_bytes());
                buf[4..8].copy_from_slice(&scale.to_le_bytes());
                buf[8..12].copy_from_slice(&sum_x.to_le_bytes());
                checked.write_all(&buf).map_err(|e| format!("vector index meta: {e}"))?;
            }
            // Safe reinterpret: i8 and u8 have identical layout and alignment.
            let raw_q: &[u8] = unsafe {
                std::slice::from_raw_parts(chunks.q_bytes.as_ptr() as *const u8, chunks.q_bytes.len())
            };
            checked.write_all(raw_q).map_err(|e| format!("vector index vectors: {e}"))?;
            let crc = checked.crc;
            sink.write_all(&crc.to_le_bytes())
                .map_err(|e| format!("vector index crc: {e}"))?;

            crate::ingest_raw::append_bytes(&mut dir, name.as_bytes());
            crate::ingest_raw::append_uvarint(&mut dir, payload_len as u64);
            *at = at.checked_add(payload_len).ok_or_else(too_large)?;
        }
        dir.extend_from_slice(&crc32_ieee(&dir).to_le_bytes());
        Ok(dir)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorFieldRange {
    pub offset: usize,
    pub len: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VectorDirectory {
    pub dim: u16,
    pub chunk_chars: u32,
    pub model_fingerprint: u64,
    pub fields: BTreeMap<String, VectorFieldRange>,
}

impl VectorDirectory {
    pub fn decode(bytes: &[u8], start: usize, bound: usize) -> Result<Self, String> {
        if bytes.len() < 8 + 2 + 4 + 8 + 4 {
            return Err(corrupt());
        }
        let body = &bytes[..bytes.len() - 4];
        let want_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != want_crc {
            return Err(corrupt());
        }
        let mut pos = 8; // caller already validated base offset == start
        let dim = u16::from_le_bytes(body[pos..pos + 2].try_into().unwrap());
        pos += 2;
        let chunk_chars = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let model_fingerprint = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
        pos += 8;
        if dim == 0 || !(MIN_CHUNK_CHARS..=MAX_CHUNK_CHARS).contains(&chunk_chars) {
            return Err(corrupt());
        }
        let n_fields = read_count(body, &mut pos)?;
        let mut fields = BTreeMap::new();
        let mut cursor = start;
        for _ in 0..n_fields {
            let name = read_string(body, &mut pos)?;
            let len = usize::try_from(read_uvarint(body, &mut pos)?).map_err(|_| corrupt())?;
            let end = cursor.checked_add(len).ok_or_else(corrupt)?;
            if len < HEADER + CHECKSUM || end > bound {
                return Err(corrupt());
            }
            if fields
                .insert(name, VectorFieldRange { offset: cursor, len })
                .is_some()
            {
                return Err(corrupt());
            }
            cursor = end;
        }
        if pos != body.len() {
            return Err(corrupt());
        }
        Ok(Self {
            dim,
            chunk_chars,
            model_fingerprint,
            fields,
        })
    }
}

/// Zero-copy validated reader for one field's `VEC1` payload.
pub struct VectorIndex<'a> {
    bytes: &'a [u8],
    dim: usize,
    chunk_chars: u32,
    rows: usize,
    chunks: usize,
    meta_off: usize,
    vec_off: usize,
}

impl<'a> VectorIndex<'a> {
    pub fn open(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < HEADER + CHECKSUM || &bytes[0..4] != MAGIC {
            return Err(corrupt());
        }
        let body = &bytes[..bytes.len() - CHECKSUM];
        let want_crc = u32::from_le_bytes(bytes[bytes.len() - CHECKSUM..].try_into().unwrap());
        if crc32_ieee(body) != want_crc {
            return Err(corrupt());
        }
        let dim = u16::from_le_bytes(body[4..6].try_into().unwrap()) as usize;
        let flags = u16::from_le_bytes(body[6..8].try_into().unwrap());
        let chunk_chars = u32::from_le_bytes(body[8..12].try_into().unwrap());
        let rows = u32::from_le_bytes(body[12..16].try_into().unwrap()) as usize;
        let chunks = u32::from_le_bytes(body[16..20].try_into().unwrap()) as usize;
        if dim == 0 || flags != 0 {
            return Err(corrupt());
        }
        let spans_bytes = chunks.checked_mul(12).ok_or_else(corrupt)?;
        let meta_off = HEADER.checked_add(spans_bytes).ok_or_else(corrupt)?;
        let vec_off = meta_off.checked_add(spans_bytes).ok_or_else(corrupt)?;
        let vec_bytes = chunks.checked_mul(dim).ok_or_else(corrupt)?;
        if vec_off.checked_add(vec_bytes) != Some(body.len()) {
            return Err(corrupt());
        }
        Ok(Self {
            bytes: body,
            dim,
            chunk_chars,
            rows,
            chunks,
            meta_off,
            vec_off,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn chunk_chars(&self) -> u32 {
        self.chunk_chars
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn chunks(&self) -> usize {
        self.chunks
    }

    /// Iterates every stored chunk in `(row_id, ByovChunk)` form for lossless re-compaction.
    pub fn iter_chunks(&'a self, field: &'a str) -> impl Iterator<Item = (usize, ByovChunk<'a>)> {
        (0..self.chunks).map(move |c| {
            let so = HEADER + c * 12;
            let row_id = u32::from_le_bytes(self.bytes[so..so + 4].try_into().unwrap()) as usize;
            let byte_start = u32::from_le_bytes(self.bytes[so + 4..so + 8].try_into().unwrap());
            let byte_len = u32::from_le_bytes(self.bytes[so + 8..so + 12].try_into().unwrap());
            let mo = self.meta_off + c * 12;
            let min_val = f32::from_le_bytes(self.bytes[mo..mo + 4].try_into().unwrap());
            let scale = f32::from_le_bytes(self.bytes[mo + 4..mo + 8].try_into().unwrap());
            let sum_x = i32::from_le_bytes(self.bytes[mo + 8..mo + 12].try_into().unwrap());
            let vo = self.vec_off + c * self.dim;
            (
                row_id,
                ByovChunk {
                    field,
                    byte_start,
                    byte_len,
                    min_val,
                    scale,
                    sum_x,
                    q_bytes: &self.bytes[vo..vo + self.dim],
                },
            )
        })
    }

    /// Scores every chunk whose row satisfies `allow(row_id)` and aggregates by
    /// per-row MaxSim, returning `(row_id, best_score, (byte_start, byte_len))`.
    pub fn score_rows(
        &self,
        query: &QuantizedQuery,
        mut allow: impl FnMut(usize) -> bool,
    ) -> Result<Vec<(usize, f32, (u32, u32))>, String> {
        if query.dim != self.dim {
            return Err(format!(
                "vector query dimension {} does not match index dimension {}",
                query.dim, self.dim
            ));
        }
        if self.chunks == 0 {
            return Ok(Vec::new());
        }
        // Chunks are pushed in monotonic row_id order during compaction, so we can
        // aggregate MaxSim in streaming O(1) extra memory per row.
        let mut out: Vec<(usize, f32, (u32, u32))> = Vec::new();
        let mut cur_row: Option<usize> = None;
        let mut cur_allowed = false;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_span = (0u32, 0u32);

        for c in 0..self.chunks {
            let so = HEADER + c * 12;
            let row_id = u32::from_le_bytes(self.bytes[so..so + 4].try_into().unwrap()) as usize;
            if cur_row != Some(row_id) {
                if let Some(prev) = cur_row {
                    if cur_allowed && best_score.is_finite() {
                        out.push((prev, best_score, best_span));
                    }
                }
                cur_row = Some(row_id);
                cur_allowed = row_id < self.rows && allow(row_id);
                best_score = f32::NEG_INFINITY;
                best_span = (0, 0);
            }
            if !cur_allowed {
                continue;
            }
            let mo = self.meta_off + c * 12;
            let min_val = f32::from_le_bytes(self.bytes[mo..mo + 4].try_into().unwrap());
            let scale = f32::from_le_bytes(self.bytes[mo + 4..mo + 8].try_into().unwrap());
            let sum_x = i32::from_le_bytes(self.bytes[mo + 8..mo + 12].try_into().unwrap());
            let vo = self.vec_off + c * self.dim;
            let score = query.cosine(min_val, scale, sum_x, &self.bytes[vo..vo + self.dim]);
            if score > best_score {
                best_score = score;
                let byte_start =
                    u32::from_le_bytes(self.bytes[so + 4..so + 8].try_into().unwrap());
                let byte_len =
                    u32::from_le_bytes(self.bytes[so + 8..so + 12].try_into().unwrap());
                best_span = (byte_start, byte_len);
            }
        }
        if let Some(prev) = cur_row {
            if cur_allowed && best_score.is_finite() {
                out.push((prev, best_score, best_span));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_spans_respect_utf8_and_stride() {
        let s = "αβγδεζηθικλμ"; // 12 chars, 24 bytes
        let spans = chunk_spans(s, 8);
        assert_eq!(spans.len(), 2);
        assert_eq!(&s[spans[0].0..spans[0].0 + spans[0].1], "αβγδεζηθ");
        assert_eq!(&s[spans[1].0..spans[1].0 + spans[1].1], "εζηθικλμ");
        assert!(chunk_spans("", 8).is_empty());
        assert_eq!(chunk_spans("short", 16), vec![(0, 5)]);
    }

    #[test]
    fn vec1_round_trip_scores_best_chunk_and_detects_corruption() {
        let budget = Arc::new(Budget::new(1 << 20));
        let mut builder =
            VectorFieldBuilders::new(&budget, &["_msg".into(), "user".into()], 4, 16, 0xABCD)
                .unwrap();
        let embed = |text: &str, out: &mut [f32]| -> bool {
            out.fill(0.0);
            if text.contains("coffee") {
                out[0] = 1.0;
                true
            } else if text.contains("deploy") {
                out[1] = 1.0;
                true
            } else {
                out[2] = 1.0;
                true
            }
        };
        let mut f0 = BTreeMap::new();
        f0.insert("user".into(), "switching coffee beans today".into());
        builder
            .push_projected("noise noise noise noise deploy failure", &f0, &embed)
            .unwrap();
        let mut f1 = BTreeMap::new();
        f1.insert("user".into(), "unrelated weather note".into());
        builder
            .push_projected("unrelated message text", &f1, &embed)
            .unwrap();

        let mut payload = Vec::new();
        let mut at = 128usize;
        let dir_bytes = builder.write(&mut payload, &mut at).unwrap();
        assert_eq!(at, 128 + payload.len());

        let dir = VectorDirectory::decode(&dir_bytes, 128, at).unwrap();
        assert_eq!((dir.dim, dir.chunk_chars, dir.model_fingerprint), (4, 16, 0xABCD));
        assert_eq!(dir.fields.len(), 2);

        let user_range = dir.fields["user"];
        let user_bytes = &payload[user_range.offset - 128..user_range.offset - 128 + user_range.len];
        let idx = VectorIndex::open(user_bytes).unwrap();
        assert_eq!(idx.rows(), 2);
        let q = QuantizedQuery::from_f32(&[1.0, 0.0, 0.0, 0.0]);
        let scores = idx.score_rows(&q, |_| true).unwrap();
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0].0, 0);
        assert!(scores[0].1 > 0.99);
        assert!(scores[1].1.abs() < 0.05);

        let mut broken = user_bytes.to_vec();
        broken[20] ^= 1;
        assert!(VectorIndex::open(&broken).is_err());
    }
}
