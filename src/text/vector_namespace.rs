use std::cmp::Ordering;
use super::platform::MmapBytes;
use super::text_search::{contains_subslice, contains_word_bytes, xxh64};
use super::wire::{read_bytes, read_string, read_uvarint};
use super::json::{JsonVal, parse_json_val};
use super::search_ext::{HeapCandidate, VEC_DIM, embed_text_128d, project_hash_into_128f, score_text_bm25_terms, stem_ascii_word, tokenize_query_terms};
use super::ingest_raw;
use std::collections::{BinaryHeap, HashMap};
use std::path::{Path, PathBuf};
use std::fs;
use std::sync::Arc;
use crate::storage::{ObjectStore, StoreError};

// ============================================================================
// GAP 1A: Zero-Dependency `Model2Vec` `.safetensors` + `tokenizer.json` Loader
// ============================================================================

#[inline]
pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    } else if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (mant << 13))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SafetensorDtype {
    F32,
    F16,
}

pub struct Model2VecWeights {
    pub(super) mmap: MmapBytes,
    pub(super) data_offset: usize,
    pub vocab_size: usize,
    pub dim: usize,
    pub dtype: SafetensorDtype,
    pub(super) vocab_hash_map: HashMap<u64, u32>,
}

impl Model2VecWeights {
    pub fn load_dir(dir: &Path) -> Result<Self, String> {
        let st_path = dir.join("model.safetensors");
        let tok_path = dir.join("tokenizer.json");
        Self::load_files(&st_path, &tok_path)
    }

    pub fn load_files(safetensors_path: &Path, tokenizer_path: &Path) -> Result<Self, String> {
        let mmap = MmapBytes::open(safetensors_path)?;
        if mmap.len() < 8 {
            return Err("safetensors file too small (< 8 bytes)".into());
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > mmap.len() {
            return Err("safetensors header length exceeds file size".into());
        }
        let hdr_bytes = &mmap[8..8 + hdr_len];
        let mut pos = 0usize;
        let hdr_json = parse_json_val(hdr_bytes, &mut pos)?;
        let obj = hdr_json
            .as_obj()
            .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;

        // Prefer "embeddings" tensor or first 2D tensor [vocab_size, dim]
        let mut chosen_meta: Option<&HashMap<String, JsonVal>> = None;
        if let Some(v) = obj.get("embeddings").and_then(|v| v.as_obj()) {
            chosen_meta = Some(v);
        } else {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                if let Some(m) = v.as_obj() {
                    if let Some(JsonVal::Arr(sh)) = m.get("shape") {
                        if sh.len() == 2 {
                            chosen_meta = Some(m);
                            break;
                        }
                    }
                }
            }
        }
        let meta = chosen_meta.ok_or_else(|| "no 2D embedding tensor found in safetensors".to_string())?;
        let dtype_str = meta
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing dtype in safetensors tensor".to_string())?;
        let dtype = match dtype_str {
            "F32" => SafetensorDtype::F32,
            "F16" => SafetensorDtype::F16,
            other => return Err(format!("unsupported safetensors dtype: {}", other)),
        };

        let (vocab_size, dim) = match meta.get("shape") {
            Some(JsonVal::Arr(arr)) if arr.len() == 2 => {
                let v = arr[0].as_i64().unwrap_or(0) as usize;
                let d = arr[1].as_i64().unwrap_or(0) as usize;
                (v, d)
            }
            _ => return Err("invalid shape in safetensors metadata".into()),
        };

        let (start_off, end_off) = match meta.get("data_offsets") {
            Some(JsonVal::Arr(arr)) if arr.len() == 2 => {
                let s = arr[0].as_i64().unwrap_or(0) as usize;
                let e = arr[1].as_i64().unwrap_or(0) as usize;
                (s, e)
            }
            _ => return Err("invalid data_offsets in safetensors metadata".into()),
        };

        let data_offset = 8 + hdr_len + start_off;
        let elem_bytes = match dtype {
            SafetensorDtype::F32 => 4,
            SafetensorDtype::F16 => 2,
        };
        let expected_bytes = vocab_size * dim * elem_bytes;
        if end_off - start_off < expected_bytes || data_offset + expected_bytes > mmap.len() {
            return Err("safetensors tensor data out of bounds".into());
        }

        // Parse tokenizer.json vocabulary map
        let tok_bytes = fs::read(tokenizer_path).map_err(|e| e.to_string())?;
        let mut tpos = 0usize;
        let tok_json = parse_json_val(&tok_bytes, &mut tpos)?;
        let mut vocab_hash_map: HashMap<u64, u32> = HashMap::with_capacity(vocab_size * 2);

        if let Some(root) = tok_json.as_obj() {
            let vocab_obj = root
                .get("model")
                .and_then(|m| m.as_obj())
                .and_then(|m| m.get("vocab"))
                .and_then(|v| v.as_obj())
                .or_else(|| root.get("vocab").and_then(|v| v.as_obj()));

            if let Some(vmap) = vocab_obj {
                for (tok_str, id_val) in vmap {
                    if let Some(id) = id_val.as_i64() {
                        let tid = id as u32;
                        if (tid as usize) < vocab_size {
                            vocab_hash_map.insert(xxh64(tok_str.as_bytes()), tid);
                        }
                    }
                }
            }
            if let Some(JsonVal::Arr(arr)) = root
                .get("model")
                .and_then(|m| m.as_obj())
                .and_then(|m| m.get("vocab"))
            {
                for (idx, item) in arr.iter().enumerate() {
                    if idx >= vocab_size {
                        break;
                    }
                    if let JsonVal::Arr(pair) = item {
                        if let Some(s) = pair.first().and_then(|x| x.as_str()) {
                            vocab_hash_map.insert(xxh64(s.as_bytes()), idx as u32);
                        }
                    } else if let Some(s) = item.as_str() {
                        vocab_hash_map.insert(xxh64(s.as_bytes()), idx as u32);
                    }
                }
            }
        }

        Ok(Self {
            mmap,
            data_offset,
            vocab_size,
            dim,
            dtype,
            vocab_hash_map,
        })
    }

    #[inline(always)]
    pub(super) fn add_token_row(&self, token_id: u32, weight: f32, acc: &mut [f32]) {
        let tid = token_id as usize;
        if tid >= self.vocab_size {
            return;
        }
        let d_len = self.dim.min(acc.len());
        match self.dtype {
            SafetensorDtype::F32 => {
                let row_byte_off = self.data_offset + tid * self.dim * 4;
                let bytes = &self.mmap[row_byte_off..row_byte_off + d_len * 4];
                for d in 0..d_len {
                    let v = f32::from_le_bytes([
                        bytes[d * 4],
                        bytes[d * 4 + 1],
                        bytes[d * 4 + 2],
                        bytes[d * 4 + 3],
                    ]);
                    acc[d] += v * weight;
                }
            }
            SafetensorDtype::F16 => {
                let row_byte_off = self.data_offset + tid * self.dim * 2;
                let bytes = &self.mmap[row_byte_off..row_byte_off + d_len * 2];
                for d in 0..d_len {
                    let bits = u16::from_le_bytes([bytes[d * 2], bytes[d * 2 + 1]]);
                    acc[d] += f16_bits_to_f32(bits) * weight;
                }
            }
        }
    }

    pub fn embed_f32(&self, text: &[u8], out: &mut [f32]) {
        for x in out.iter_mut() {
            *x = 0.0;
        }
        let limit = text.len().min(512);
        let mut word_buf = [0u8; 64];
        let mut sub_buf = [0u8; 66];
        sub_buf[0] = b'#';
        sub_buf[1] = b'#';
        let mut i = 0usize;
        let mut matched_tokens = 0usize;

        while i < limit {
            while i < limit && !text[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let mut wlen = 0usize;
            while i < limit && text[i].is_ascii_alphanumeric() {
                if wlen < word_buf.len() {
                    word_buf[wlen] = text[i].to_ascii_lowercase();
                    wlen += 1;
                }
                i += 1;
            }
            if wlen < 2 {
                continue;
            }
            let w = &word_buf[..wlen];
            let h = xxh64(w);
            if let Some(&tid) = self.vocab_hash_map.get(&h) {
                let sif = 1.0f32 / (1.0f32 + 1e-3f32 * (tid as f32));
                self.add_token_row(tid, sif, out);
                matched_tokens += 1;
                continue;
            }
            // Subword prefix / stem / character trigram fallback inside vocab_hash_map
            let stem = stem_ascii_word(w);
            if stem.len() >= 3 && stem.len() != w.len() {
                if let Some(&tid) = self.vocab_hash_map.get(&xxh64(stem)) {
                    let sif = 0.9f32 / (1.0f32 + 1e-3f32 * (tid as f32));
                    self.add_token_row(tid, sif, out);
                    matched_tokens += 1;
                    continue;
                }
            }
            if wlen >= 4 {
                for k in 0..wlen - 2 {
                    sub_buf[2] = w[k];
                    sub_buf[3] = w[k + 1];
                    sub_buf[4] = w[k + 2];
                    let sh = xxh64(&sub_buf[..5]);
                    if let Some(&tid) = self.vocab_hash_map.get(&sh) {
                        self.add_token_row(tid, 0.35, out);
                        matched_tokens += 1;
                    } else if self.vocab_size > 0 {
                        let fallback_tid = (sh as usize % self.vocab_size) as u32;
                        self.add_token_row(fallback_tid, 0.15, out);
                        matched_tokens += 1;
                    }
                }
            }
        }

        if matched_tokens == 0 {
            return;
        }
        let mut norm_sq = 0.0f32;
        for &x in out.iter() {
            norm_sq += x * x;
        }
        if norm_sq > 1e-12 {
            let inv = 1.0f32 / norm_sq.sqrt();
            for x in out.iter_mut() {
                *x *= inv;
            }
        }
    }

    pub fn embed_i8_128(&self, text: &[u8]) -> [i8; VEC_DIM] {
        let mut buf = [0.0f32; VEC_DIM];
        self.embed_f32(text, &mut buf);
        let mut out = [0i8; VEC_DIM];
        for d in 0..VEC_DIM {
            out[d] = (buf[d] * 127.0).round().clamp(-127.0, 127.0) as i8;
        }
        out
    }
}

pub fn init_model2vec_bundle(out_dir: &Path) -> Result<(PathBuf, PathBuf, usize, usize), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let st_path = out_dir.join("model.safetensors");
    let tok_path = out_dir.join("tokenizer.json");

    // Build a deterministic 4096-token x 128D F32 Model2Vec vocabulary bundle covering:
    // - domain concepts (database, crash, security, UI, performance, network, git, build)
    // - common software/GitHub words
    // - subword trigrams `##abc`
    let dim = VEC_DIM;
    let mut tokens: Vec<String> = Vec::with_capacity(4096);
    let seed_words = [
        "[PAD]", "[UNK]", "clickhouse", "database", "sql", "olap", "postgres", "mysql", "sqlite",
        "duckdb", "query", "table", "column", "index", "storage", "parquet", "flutter", "crash",
        "android", "ios", "dart", "exception", "panic", "segfault", "bug", "error", "fix", "null",
        "pointer", "abort", "dependency", "dependencies", "dependacies", "security", "vulnerability",
        "cve", "exploit", "xss", "auth", "token", "secret", "advisory", "patch", "memory", "leak",
        "oom", "alloc", "heap", "garbage", "buffer", "overflow", "performance", "latency", "slow",
        "throughput", "benchmark", "simd", "cache", "http", "grpc", "socket", "timeout", "tls",
        "dns", "proxy", "request", "response", "server", "client", "docker", "kubernetes", "ci",
        "build", "compile", "test", "release", "deploy", "workflow", "action", "commit", "merge",
        "branch", "pull", "issue", "review", "react", "vue", "css", "html", "widget", "render",
    ];
    for w in seed_words {
        tokens.push(w.to_string());
    }
    let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789";
    'outer: for &a in alphabet {
        for &b in alphabet {
            for &c in alphabet {
                if tokens.len() >= 4096 {
                    break 'outer;
                }
                let s = format!("##{}{}{}", a as char, b as char, c as char);
                tokens.push(s);
            }
        }
    }
    let vocab_size = tokens.len();

    // Generate float32 weights [vocab_size, 128] using our concept/subword basis
    let mut weights_bytes = Vec::with_capacity(vocab_size * dim * 4);
    for tok in &tokens {
        let clean = tok.strip_prefix("##").unwrap_or(tok.as_str());
        let qv = embed_text_128d(clean.as_bytes());
        let mut row = [0.0f32; VEC_DIM];
        let mut any = false;
        for d in 0..VEC_DIM {
            if qv[d] != 0 {
                any = true;
            }
            row[d] = (qv[d] as f32) / 127.0;
        }
        if !any {
            project_hash_into_128f(&mut row, xxh64(tok.as_bytes()), 0.25);
        }
        for d in 0..VEC_DIM {
            weights_bytes.extend_from_slice(&row[d].to_le_bytes());
        }
    }

    let data_len = weights_bytes.len();
    let header_str = format!(
        "{{\"__metadata__\":{{\"format\":\"pt\",\"model_type\":\"model2vec\"}},\"embeddings\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[0,{}]}}}}",
        vocab_size, dim, data_len
    );
    let mut header_bytes = header_str.into_bytes();
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut st_file = Vec::with_capacity(8 + header_bytes.len() + data_len);
    st_file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_file.extend_from_slice(&header_bytes);
    st_file.extend_from_slice(&weights_bytes);
    fs::write(&st_path, &st_file).map_err(|e| e.to_string())?;

    // Write HuggingFace `tokenizer.json`
    let mut vocab_entries = Vec::with_capacity(vocab_size);
    for (idx, tok) in tokens.iter().enumerate() {
        vocab_entries.push(format!("    {:?}: {}", tok, idx));
    }
    let tok_json = format!(
        "{{\n  \"version\": \"1.0\",\n  \"model\": {{\n    \"type\": \"Unigram\",\n    \"vocab\": {{\n{}\n    }}\n  }}\n}}\n",
        vocab_entries.join(",\n")
    );
    fs::write(&tok_path, tok_json).map_err(|e| e.to_string())?;

    Ok((st_path, tok_path, vocab_size, dim))
}

// ============================================================================
// GAP 1B: Bring-Your-Own-Vectors (`COL_VECTOR` / `.byov`) + Tombstones (`.tomb`)
// ============================================================================

pub const COL_VECTOR: u8 = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RowAddr {
    pub segment_id: u32,
    pub block_idx: u32,
    pub row_idx: u32,
}

#[derive(Clone, Debug, Default)]
pub struct TombstoneIndex {
    pub id_to_addr: HashMap<String, RowAddr>,
    // Keyed by (segment_id, block_idx) -> 64-bit word bitset of deleted rows
    pub deleted_masks: HashMap<(u32, u32), Vec<u64>>,
    pub total_tombstoned: usize,
}

fn count(bytes: &[u8], pos: &mut usize) -> Result<usize, String> {
    let n = usize::try_from(read_uvarint(bytes, pos)?).map_err(|_| "namespace count overflow")?;
    if n > bytes.len() - *pos { return Err("namespace count exceeds remaining bytes".into()); }
    Ok(n)
}

fn fixed<const N: usize>(bytes: &[u8], pos: &mut usize) -> Result<[u8; N], String> {
    let (value, _) = bytes[*pos..].split_first_chunk().ok_or("truncated namespace snapshot")?;
    *pos += N;
    Ok(*value)
}

impl TombstoneIndex {
    pub fn tomb_path(base_path: &Path) -> PathBuf {
        let mut s = base_path.as_os_str().to_os_string();
        s.push(".tomb");
        PathBuf::from(s)
    }

    /// Best-effort lookup for callers inspecting a legacy sidecar. Namespace recovery uses `load`.
    pub fn load_or_default(base_path: &Path) -> Self {
        Self::load(base_path).unwrap_or_default()
    }

    pub fn load(base_path: &Path) -> Result<Self, String> {
        let bytes = fs::read(Self::tomb_path(base_path)).map_err(|e| format!("read legacy namespace tombstones: {e}"))?;
        Self::deserialize(&bytes)
    }

    pub fn save(&self, base_path: &Path) -> Result<(), String> {
        let p = Self::tomb_path(base_path);
        let bytes = self.serialize();
        fs::write(&p, bytes).map_err(|e| e.to_string())
    }

    #[inline(always)]
    pub fn mark_tombstone(&mut self, addr: RowAddr) {
        let key = (addr.segment_id, addr.block_idx);
        let word_idx = (addr.row_idx as usize) >> 6;
        let bit = 1u64 << (addr.row_idx & 63);
        let mask = self.deleted_masks.entry(key).or_insert_with(Vec::new);
        if mask.len() <= word_idx {
            mask.resize(word_idx + 1, 0u64);
        }
        if (mask[word_idx] & bit) == 0 {
            mask[word_idx] |= bit;
            self.total_tombstoned += 1;
        }
    }

    #[inline(always)]
    pub fn upsert_id(&mut self, id: String, new_addr: RowAddr) -> bool {
        if let Some(old_addr) = self.id_to_addr.insert(id, new_addr) {
            if old_addr != new_addr {
                self.mark_tombstone(old_addr);
                return true;
            }
        }
        false
    }

    pub fn delete_ids(&mut self, ids: &[String]) -> usize {
        let mut deleted = 0usize;
        for id in ids {
            if let Some(addr) = self.id_to_addr.remove(id) {
                self.mark_tombstone(addr);
                deleted += 1;
            }
        }
        deleted
    }

    #[inline(always)]
    pub fn is_tombstoned(&self, segment_id: u32, block_idx: u32, row_idx: u32) -> bool {
        let Some(mask) = self.deleted_masks.get(&(segment_id, block_idx)) else {
            return false;
        };
        let w = (row_idx as usize) >> 6;
        if w >= mask.len() {
            return false;
        }
        (mask[w] & (1u64 << (row_idx & 63))) != 0
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.id_to_addr.len() * 24);
        out.extend_from_slice(b"TSTB");
        ingest_raw::append_uvarint(&mut out, self.total_tombstoned as u64);
        ingest_raw::append_uvarint(&mut out, self.id_to_addr.len() as u64);
        for (id, addr) in &self.id_to_addr {
            ingest_raw::append_bytes(&mut out, id.as_bytes());
            ingest_raw::append_uvarint(&mut out, addr.segment_id as u64);
            ingest_raw::append_uvarint(&mut out, addr.block_idx as u64);
            ingest_raw::append_uvarint(&mut out, addr.row_idx as u64);
        }
        ingest_raw::append_uvarint(&mut out, self.deleted_masks.len() as u64);
        for (&(seg, blk), words) in &self.deleted_masks {
            ingest_raw::append_uvarint(&mut out, seg as u64);
            ingest_raw::append_uvarint(&mut out, blk as u64);
            ingest_raw::append_uvarint(&mut out, words.len() as u64);
            for &w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    pub fn deserialize(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 || &bytes[0..4] != b"TSTB" {
            return Err("bad TSTB magic".into());
        }
        let mut pos = 4usize;
        let total_tombstoned = read_uvarint(bytes, &mut pos)? as usize;
        let n_ids = read_uvarint(bytes, &mut pos)? as usize;
        if n_ids > (bytes.len() - pos) / 4 { return Err("invalid TSTB id count".into()); }
        let mut id_to_addr = HashMap::with_capacity(n_ids);
        for _ in 0..n_ids {
            let id = read_string(bytes, &mut pos)?;
            let segment_id = read_uvarint(bytes, &mut pos)? as u32;
            let block_idx = read_uvarint(bytes, &mut pos)? as u32;
            let row_idx = read_uvarint(bytes, &mut pos)? as u32;
            id_to_addr.insert(
                id,
                RowAddr {
                    segment_id,
                    block_idx,
                    row_idx,
                },
            );
        }
        let n_masks = read_uvarint(bytes, &mut pos)? as usize;
        if n_masks > (bytes.len() - pos) / 3 { return Err("invalid TSTB mask count".into()); }
        let mut deleted_masks = HashMap::with_capacity(n_masks);
        for _ in 0..n_masks {
            let seg = read_uvarint(bytes, &mut pos)? as u32;
            let blk = read_uvarint(bytes, &mut pos)? as u32;
            let nw = read_uvarint(bytes, &mut pos)? as usize;
            if nw > (bytes.len() - pos) / 8 { return Err("truncated TSTB mask words".into()); }
            let mut words = Vec::with_capacity(nw);
            for _ in 0..nw {
                if pos + 8 > bytes.len() {
                    return Err("truncated TSTB mask words".into());
                }
                words.push(u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            deleted_masks.insert((seg, blk), words);
        }
        if pos != bytes.len() { return Err("trailing TSTB bytes".into()); }
        Ok(Self {
            id_to_addr,
            deleted_masks,
            total_tombstoned,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ByovRecordInput {
    pub id: String,
    pub vector: Option<Vec<f32>>,
    pub text: String,
    pub attributes: HashMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct QuantizedVecEntry {
    pub min_val: f32,
    pub scale: f32,
    pub sum_x: i32,
    pub q_bytes: Vec<i8>,
}

impl QuantizedVecEntry {
    pub fn from_parts(min_val: f32, scale: f32, q_bytes: Vec<i8>) -> Self {
        let sum_x: i32 = q_bytes.iter().map(|&b| b as i32).sum();
        Self {
            min_val,
            scale,
            sum_x,
            q_bytes,
        }
    }

    pub fn from_f32_slice(vec: &[f32]) -> Self {
        if vec.is_empty() {
            return Self {
                min_val: 0.0,
                scale: 1.0,
                sum_x: 0,
                q_bytes: Vec::new(),
            };
        }
        // L2-normalize at ingest so dot product equals cosine similarity regardless of input magnitude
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
        let mut q_bytes = Vec::with_capacity(vec.len());
        let mut sum_x = 0i32;
        for &raw_x in vec {
            let x = raw_x * inv_norm;
            let q = ((x - min_v) * inv_scale - 127.0).round().clamp(-127.0, 127.0) as i8;
            sum_x += q as i32;
            q_bytes.push(q);
        }
        Self {
            min_val: min_v,
            scale,
            sum_x,
            q_bytes,
        }
    }

    /// Fast quantized cosine similarity using pre-computed `sum_x` on both vectors.
    #[inline(always)]
    pub fn cosine_quantized(&self, q: &QuantizedVecEntry) -> f32 {
        let d = self.q_bytes.len().min(q.q_bytes.len());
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
                dot0 += (self.q_bytes[i + k] as i32) * (q.q_bytes[i + k] as i32);
                dot1 += (self.q_bytes[i + k + 1] as i32) * (q.q_bytes[i + k + 1] as i32);
                dot2 += (self.q_bytes[i + k + 2] as i32) * (q.q_bytes[i + k + 2] as i32);
                dot3 += (self.q_bytes[i + k + 3] as i32) * (q.q_bytes[i + k + 3] as i32);
            }
            i += 16;
        }
        while i < d {
            dot0 += (self.q_bytes[i] as i32) * (q.q_bytes[i] as i32);
            i += 1;
        }
        let dot_ii = dot0 + dot1 + dot2 + dot3;
        let ax = self.min_val + 127.0 * self.scale;
        let aq = q.min_val + 127.0 * q.scale;
        (self.scale * q.scale) * (dot_ii as f32)
            + self.scale * aq * (self.sum_x as f32)
            + q.scale * ax * (q.sum_x as f32)
            + (d as f32) * ax * aq
    }

    #[inline(always)]
    pub fn cosine_or_dot_f32(&self, query: &[f32], q_i8: &[i8], q_min: f32, q_scale: f32) -> f32 {
        let d = self.q_bytes.len().min(q_i8.len());
        if d == 0 {
            return 0.0;
        }
        let mut dot_ii = 0i32;
        let mut sum_q = 0i32;
        let mut i = 0usize;
        while i + 16 <= d {
            for k in 0..16 {
                let xi = self.q_bytes[i + k] as i32;
                let qi = q_i8[i + k] as i32;
                dot_ii += xi * qi;
                sum_q += qi;
            }
            i += 16;
        }
        while i < d {
            let xi = self.q_bytes[i] as i32;
            let qi = q_i8[i] as i32;
            dot_ii += xi * qi;
            sum_q += qi;
            i += 1;
        }
        let _ = query;
        let ax = self.min_val + 127.0 * self.scale;
        let aq = q_min + 127.0 * q_scale;
        (self.scale * q_scale) * (dot_ii as f32)
            + self.scale * aq * (self.sum_x as f32)
            + q_scale * ax * (sum_q as f32)
            + (d as f32) * ax * aq
    }
}

pub const BYOV_TAIL_COMPACT_THRESHOLD: usize = 512;

#[derive(Clone)]
struct BucketSnapshot {
    bucket: Arc<dyn ObjectStore>,
    key: String,
    tag: Option<String>,
}

#[derive(Clone)]
pub struct ByovNamespaceStore {
    remote: Option<BucketSnapshot>,
    committed: bool,
    needs_reload: bool,
    pub dir: PathBuf,
    pub dim: usize,
    pub ids: Vec<String>,
    pub texts: Vec<String>,
    pub attrs: Vec<HashMap<String, String>>,
    pub vectors: Vec<QuantizedVecEntry>,
    pub centroids: Vec<QuantizedVecEntry>,
    pub clusters: Vec<Vec<u32>>,
    pub tail_rows: Vec<u32>,
    pub attr_index: HashMap<(String, String), Vec<u32>>,
    pub payload_offsets: Vec<u64>,
    pub payload_section_offset: u64,
    pub tombstones: TombstoneIndex,
}

impl ByovNamespaceStore {
    pub fn open_or_create(dir: &Path, default_dim: usize) -> Result<Self, String> {
        Ok(Self::open_existing(dir)?.unwrap_or_else(|| Self::empty(dir, default_dim)))
    }

    pub(crate) fn empty(dir: &Path, dim: usize) -> Self {
        Self {
            dir: dir.to_owned(), dim, ids: Vec::new(), texts: Vec::new(), attrs: Vec::new(),
            vectors: Vec::new(), centroids: Vec::new(), clusters: Vec::new(), tail_rows: Vec::new(),
            attr_index: HashMap::new(), payload_offsets: Vec::new(), payload_section_offset: 0,
            tombstones: TombstoneIndex::default(), remote: None, committed: false, needs_reload: false,
        }
    }

    pub(crate) fn open_existing(dir: &Path) -> Result<Option<Self>, String> {
        let path = dir.join("namespace.byov");
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
        Self::read_snapshot(dir, &bytes, || TombstoneIndex::load(&path)).map(Some)
    }

    pub(crate) fn open_bucket(
        dir: &Path, bucket: &Arc<dyn ObjectStore>, key: &str, create_dim: Option<usize>,
    ) -> Result<Option<Self>, String> {
        let (mut store, tag) = match bucket.get_tagged(key) {
            Ok((bytes, tag)) => {
                let store = Self::read_snapshot(dir, &bytes, || {
                    TombstoneIndex::deserialize(&bucket.get(&format!("{key}.tomb"))?)
                })?;
                (store, Some(tag))
            }
            Err(StoreError::NotFound(_)) => match create_dim {
                Some(dim) => (Self::empty(dir, dim), None),
                None => return Ok(None),
            },
            Err(e) => return Err(e.to_string()),
        };
        store.remote = Some(BucketSnapshot { bucket: bucket.clone(), key: key.to_owned(), tag });
        Ok(Some(store))
    }

    fn read_snapshot(dir: &Path, bytes: &[u8], legacy: impl FnOnce() -> Result<TombstoneIndex, String>) -> Result<Self, String> {
        let tombstones = if bytes.starts_with(b"BYV2") || bytes.starts_with(b"BYOV") {
            legacy()?
        } else {
            TombstoneIndex::default()
        };
        Self::decode_bytes(dir, bytes, tombstones)
    }

    pub(crate) fn is_committed(&self) -> bool { self.committed }

    pub(crate) fn refresh_if_needed(&mut self) -> Result<(), String> {
        if self.needs_reload {
            let remote = self.remote.as_ref().expect("only bucket snapshots need reload");
            *self = Self::open_bucket(&self.dir, &remote.bucket, &remote.key, Some(self.dim))?
                .expect("a creation dimension guarantees a namespace handle");
        }
        Ok(())
    }

    // Only expose a mutation after its complete snapshot has been published.
    fn commit(&mut self, mut next: Self) -> Result<(), String> {
        if let Err(error) = next.persist() {
            if self.remote.is_some() {
                // A timeout may follow a committed PUT, or another writer may have won a CAS.
                self.needs_reload = true;
                if let Err(refresh) = self.refresh_if_needed() {
                    return Err(format!("{error} (namespace reload failed: {refresh})"));
                }
            } else if let Ok(Some(current)) = Self::open_existing(&self.dir) {
                *self = current;
            }
            return Err(error.to_string());
        }
        *self = next;
        Ok(())
    }

    pub fn upsert_batch(
        &mut self,
        records: Vec<ByovRecordInput>,
        m2v: Option<&Model2VecWeights>,
    ) -> Result<(usize, usize), String> {
        self.refresh_if_needed()?;
        let dim = if self.ids.is_empty() {
            records.iter().find_map(|r| r.vector.as_ref().map(Vec::len)).unwrap_or(self.dim)
        } else {
            self.dim
        };
        if self.ids.len().saturating_add(records.len()) > u32::MAX as usize {
            return Err("namespace exceeds u32 row addresses".into());
        }
        for v in records.iter().filter_map(|r| r.vector.as_ref()) {
            if v.iter().any(|n| !n.is_finite()) { return Err("vector elements must be finite numbers".into()); }
            if v.is_empty() || v.len() != dim {
                return Err(format!("upsert vector has {} dimensions, namespace expects {dim}", v.len()));
            }
        }
        if records.is_empty() { return Ok((0, 0)); }
        let mut next = self.clone();
        next.dim = dim;
        let mut inserted = 0usize;
        let mut updated = 0usize;
        for rec in records {
            let fvec: Vec<f32> = if let Some(v) = rec.vector {
                v
            } else {
                if next.dim == 0 {
                    next.dim = VEC_DIM;
                }
                let mut v = vec![0.0f32; next.dim];
                if let Some(weights) = m2v {
                    weights.embed_f32(rec.text.as_bytes(), &mut v);
                } else {
                    let qv = embed_text_128d(rec.text.as_bytes());
                    for d in 0..next.dim.min(VEC_DIM) {
                        v[d] = (qv[d] as f32) / 127.0;
                    }
                }
                v
            };

            let row_idx = next.ids.len() as u32;
            let addr = RowAddr {
                segment_id: 0,
                block_idx: 0,
                row_idx,
            };
            if next.tombstones.upsert_id(rec.id.clone(), addr) {
                updated += 1;
            } else {
                inserted += 1;
            }
            for (k, v) in &rec.attributes {
                next.attr_index
                    .entry((k.clone(), v.clone()))
                    .or_default()
                    .push(row_idx);
            }
            next.ids.push(rec.id);
            next.texts.push(rec.text);
            next.attrs.push(rec.attributes);
            next.vectors.push(QuantizedVecEntry::from_f32_slice(&fvec));
            next.tail_rows.push(row_idx);
        }
        // Incremental tail buffer: only rebuild IVF when initial index is empty or tail exceeds threshold
        if next.centroids.is_empty() || next.tail_rows.len() >= BYOV_TAIL_COMPACT_THRESHOLD {
            next.rebuild_ivf_index();
        }
        self.commit(next)?;
        Ok((inserted, updated))
    }

    /// Forces full compaction of any unindexed `tail_rows` into the IVF centroid clusters.
    pub fn compact_ivf(&mut self) -> Result<(), String> {
        self.refresh_if_needed()?;
        if !self.tail_rows.is_empty() {
            let mut next = self.clone();
            next.rebuild_ivf_index();
            self.commit(next)?;
        }
        Ok(())
    }

    pub fn delete_ids(&mut self, ids: &[String]) -> Result<usize, String> {
        self.refresh_if_needed()?;
        if !ids.iter().any(|id| self.tombstones.id_to_addr.contains_key(id)) { return Ok(0); }
        let mut next = self.clone();
        let n = next.tombstones.delete_ids(ids);
        self.commit(next)?;
        Ok(n)
    }

    pub fn active_rows(&self) -> usize {
        self.ids.len().saturating_sub(self.tombstones.total_tombstoned)
    }

    /// Rebuilds the IVF index using dynamic `sqrt(N)` centroid scaling and subsampled Lloyd k-means.
    pub fn rebuild_ivf_index(&mut self) {
        let n = self.vectors.len();
        if n == 0 || self.dim == 0 {
            self.centroids.clear();
            self.clusters.clear();
            self.tail_rows.clear();
            return;
        }
        let active_indices: Vec<usize> = (0..n)
            .filter(|&r| !self.tombstones.is_tombstoned(0, 0, r as u32))
            .collect();
        let n_active = active_indices.len();
        if n_active == 0 {
            self.centroids.clear();
            self.clusters.clear();
            self.tail_rows.clear();
            return;
        }

        // Dynamic sqrt(N) centroid scaling (clamped between 1 and 1024)
        let n_cent = ((n_active as f64).sqrt().round() as usize)
            .clamp(1, 1024)
            .min(n_active);
        let mut centroids = Vec::with_capacity(n_cent);
        for c in 0..n_cent {
            let idx = active_indices[(c * n_active) / n_cent];
            centroids.push(self.vectors[idx].clone());
        }

        // Refine centroids via 3 iterations of subsampled Lloyd k-means over at most 1,024 sampled vectors
        if n_cent > 1 && n_active >= 16 {
            let max_sample = 1024usize;
            let sample_step = (n_active / max_sample).max(1);
            let mut sums = vec![vec![0.0f32; self.dim]; n_cent];
            let mut counts = vec![0usize; n_cent];
            for _iter in 0..2 {
                for c in 0..n_cent {
                    sums[c].fill(0.0);
                    counts[c] = 0;
                }
                let mut s_idx = 0usize;
                while s_idx < n_active {
                    let v = &self.vectors[active_indices[s_idx]];
                    let mut best_c = 0usize;
                    let mut best_sim = f32::NEG_INFINITY;
                    for (c, cent) in centroids.iter().enumerate() {
                        let sim = v.cosine_quantized(cent);
                        if sim > best_sim {
                            best_sim = sim;
                            best_c = c;
                        }
                    }
                    counts[best_c] += 1;
                    let d_len = self.dim.min(v.q_bytes.len());
                    let base = v.min_val + 127.0 * v.scale;
                    for d in 0..d_len {
                        sums[best_c][d] += base + (v.q_bytes[d] as f32) * v.scale;
                    }
                    s_idx += sample_step;
                }
                for c in 0..n_cent {
                    if counts[c] > 0 {
                        centroids[c] = QuantizedVecEntry::from_f32_slice(&sums[c]);
                    }
                }
            }
        }

        let mut clusters: Vec<Vec<u32>> = vec![Vec::new(); n_cent];
        for &idx in &active_indices {
            let v = &self.vectors[idx];
            let mut best_c = 0usize;
            let mut best_sim = f32::NEG_INFINITY;
            for (c, cent) in centroids.iter().enumerate() {
                let s = v.cosine_quantized(cent);
                if s > best_sim {
                    best_sim = s;
                    best_c = c;
                }
            }
            clusters[best_c].push(idx as u32);
        }
        self.centroids = centroids;
        self.clusters = clusters;
        self.tail_rows.clear();
    }

    /// Encodes the vectors, payloads and deletion state together as a `BYV3` snapshot.
    /// 1. Hot Vector & IVF Cluster Section (contiguous quantized vectors + IVF clusters + tail rows)
    /// 2. Cold Payload Section (`id`, `text`, `attrs` separated at the end with per-row byte offsets
    ///    so vector search can mmap/range-read hot clusters without touching cold payload bytes).
    pub fn encode_bytes(&mut self) -> Vec<u8> {
        let n_rows = self.ids.len();
        let mut out = Vec::with_capacity(256 + n_rows * (self.dim + 64));
        out.extend_from_slice(b"BYV3");
        out.push(COL_VECTOR);
        ingest_raw::append_uvarint(&mut out, self.dim as u64);
        ingest_raw::append_uvarint(&mut out, n_rows as u64);

        // Section 1A: Contiguous quantized vector array
        for i in 0..n_rows {
            let qv = &self.vectors[i];
            out.extend_from_slice(&qv.min_val.to_le_bytes());
            out.extend_from_slice(&qv.scale.to_le_bytes());
            out.extend_from_slice(&qv.sum_x.to_le_bytes());
            ingest_raw::append_uvarint(&mut out, qv.q_bytes.len() as u64);
            for &b in &qv.q_bytes {
                out.push(b as u8);
            }
        }

        // Section 1B: Contiguous IVF centroids & cluster posting lists
        ingest_raw::append_uvarint(&mut out, self.centroids.len() as u64);
        for c in 0..self.centroids.len() {
            let cent = &self.centroids[c];
            out.extend_from_slice(&cent.min_val.to_le_bytes());
            out.extend_from_slice(&cent.scale.to_le_bytes());
            out.extend_from_slice(&cent.sum_x.to_le_bytes());
            ingest_raw::append_uvarint(&mut out, cent.q_bytes.len() as u64);
            for &b in &cent.q_bytes {
                out.push(b as u8);
            }
            ingest_raw::append_uvarint(&mut out, self.clusters[c].len() as u64);
            for &row_id in &self.clusters[c] {
                ingest_raw::append_uvarint(&mut out, row_id as u64);
            }
        }

        // Section 1C: Uncompacted tail row IDs
        ingest_raw::append_uvarint(&mut out, self.tail_rows.len() as u64);
        for &row_id in &self.tail_rows {
            ingest_raw::append_uvarint(&mut out, row_id as u64);
        }

        // Section 2: Cold Payload Section (separated from hot vector data, with per-row offset directory)
        let payload_sec_off = out.len() as u64;
        let mut payload_buf = Vec::with_capacity(n_rows * 48);
        let mut payload_offsets = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            payload_offsets.push(payload_buf.len() as u64);
            ingest_raw::append_bytes(&mut payload_buf, self.ids[i].as_bytes());
            ingest_raw::append_bytes(&mut payload_buf, self.texts[i].as_bytes());
            ingest_raw::append_uvarint(&mut payload_buf, self.attrs[i].len() as u64);
            for (k, v) in &self.attrs[i] {
                ingest_raw::append_bytes(&mut payload_buf, k.as_bytes());
                ingest_raw::append_bytes(&mut payload_buf, v.as_bytes());
            }
        }
        for &off in &payload_offsets {
            ingest_raw::append_uvarint(&mut out, off);
        }
        let actual_payload_start = out.len() as u64;
        out.extend_from_slice(&payload_buf);
        // Footer with payload section start offset for direct range-read access
        out.extend_from_slice(&actual_payload_start.to_le_bytes());
        out.extend_from_slice(&payload_sec_off.to_le_bytes());

        out.extend_from_slice(&self.tombstones.serialize());
        self.payload_offsets = payload_offsets;
        self.payload_section_offset = actual_payload_start;
        out
    }

    pub fn save_to_disk(&mut self) -> Result<(), String> {
        self.persist().map_err(|e| e.to_string())
    }

    fn persist(&mut self) -> Result<(), StoreError> {
        let bytes = self.encode_bytes();
        if let Some(remote) = &mut self.remote {
            remote.tag = Some(remote.bucket.put_if(&remote.key, &bytes, remote.tag.as_deref())?);
        } else {
            fs::create_dir_all(&self.dir).map_err(|e| StoreError::Io(e.to_string()))?;
            let path = self.dir.join("namespace.byov");
            super::rows::write_atomic_synced(&path, &bytes).map_err(|e| StoreError::Io(e.to_string()))?;
        }
        self.committed = true;
        Ok(())
    }

    /// Lazily reads a single row's `(id, text, attrs)` from the cold payload section on disk
    /// using the pre-recorded byte offset (enabling range-cached payload materialization).
    pub fn materialize_row_from_disk(
        &self,
        row_idx: usize,
    ) -> Result<(String, String, HashMap<String, String>), String> {
        if self.remote.is_some() || row_idx >= self.payload_offsets.len() || self.payload_section_offset == 0 {
            if row_idx < self.ids.len() {
                return Ok((
                    self.ids[row_idx].clone(),
                    self.texts[row_idx].clone(),
                    self.attrs[row_idx].clone(),
                ));
            }
            return Err("row_idx out of bounds".into());
        }
        let byov_path = self.dir.join("namespace.byov");
        let Ok(mmap) = MmapBytes::open(&byov_path) else {
            if row_idx < self.ids.len() {
                return Ok((
                    self.ids[row_idx].clone(),
                    self.texts[row_idx].clone(),
                    self.attrs[row_idx].clone(),
                ));
            }
            return Err("row_idx out of bounds".into());
        };
        let start = (self.payload_section_offset + self.payload_offsets[row_idx]) as usize;
        if start >= mmap.len() {
            return Err("payload offset out of bounds".into());
        }
        let mut pos = start;
        let id = read_string(&mmap, &mut pos)?;
        let text = read_string(&mmap, &mut pos)?;
        let na = read_uvarint(&mmap, &mut pos)? as usize;
        let mut map = HashMap::with_capacity(na);
        for _ in 0..na {
            let k = read_string(&mmap, &mut pos)?;
            let v = read_string(&mmap, &mut pos)?;
            map.insert(k, v);
        }
        Ok((id, text, map))
    }

    pub fn decode_bytes(dir: &Path, bytes: &[u8], tombstones: TombstoneIndex) -> Result<Self, String> {
        let version = match bytes.get(..5) {
            Some([b'B', b'Y', b'O', b'V', COL_VECTOR]) => 1,
            Some([b'B', b'Y', b'V', b'2', COL_VECTOR]) => 2,
            Some([b'B', b'Y', b'V', b'3', COL_VECTOR]) => 3,
            _ => return Err("invalid BYOV file magic".into()),
        };
        let mut pos = 5;
        let dim = read_uvarint(bytes, &mut pos)? as usize;
        let rows = count(bytes, &mut pos)?;
        let mut ns = Self::empty(dir, dim);

        let read_vector = |pos: &mut usize| -> Result<QuantizedVecEntry, String> {
            let min = f32::from_le_bytes(fixed(bytes, pos)?);
            let scale = f32::from_le_bytes(fixed(bytes, pos)?);
            let sum = if version >= 2 { Some(i32::from_le_bytes(fixed(bytes, pos)?)) } else { None };
            let data = read_bytes(bytes, pos)?;
            // Legacy writers accepted different dimensions per row. Keep their encoded lengths on migration.
            if !min.is_finite() || !scale.is_finite() {
                return Err("invalid BYOV vector".into());
            }
            let entry = QuantizedVecEntry::from_parts(min, scale, data.iter().map(|&b| b as i8).collect());
            if sum.is_some_and(|sum| sum != entry.sum_x) { return Err("invalid BYOV vector sum".into()); }
            Ok(entry)
        };
        let read_rows = |pos: &mut usize| -> Result<Vec<u32>, String> {
            (0..count(bytes, pos)?).map(|_| {
                let row = read_uvarint(bytes, pos)?;
                if row >= rows as u64 { return Err("BYOV posting outside namespace".into()); }
                u32::try_from(row).map_err(|_| "BYOV row exceeds u32".into())
            }).collect()
        };
        if version == 1 {
            for row in 0..rows {
                ns.read_payload(bytes, &mut pos, row)?;
                ns.vectors.push(read_vector(&mut pos)?);
            }
        } else {
            for _ in 0..rows { ns.vectors.push(read_vector(&mut pos)?); }
        }
        for _ in 0..count(bytes, &mut pos)? {
            ns.centroids.push(read_vector(&mut pos)?);
            ns.clusters.push(read_rows(&mut pos)?);
        }
        if version >= 2 {
            ns.tail_rows = read_rows(&mut pos)?;
            let directory = pos as u64;
            for _ in 0..rows { ns.payload_offsets.push(read_uvarint(bytes, &mut pos)?); }
            ns.payload_section_offset = pos as u64;
            for row in 0..rows {
                if ns.payload_offsets[row] != pos as u64 - ns.payload_section_offset {
                    return Err("invalid BYOV payload offset".into());
                }
                ns.read_payload(bytes, &mut pos, row)?;
            }
            if u64::from_le_bytes(fixed(bytes, &mut pos)?) != ns.payload_section_offset
                || u64::from_le_bytes(fixed(bytes, &mut pos)?) != directory {
                return Err("invalid BYOV payload footer".into());
            }
        }
        ns.tombstones = if version == 3 {
            TombstoneIndex::deserialize(&bytes[pos..])?
        } else {
            if pos != bytes.len() { return Err("trailing BYOV bytes".into()); }
            tombstones
        };
        let active = ns.tombstones.id_to_addr.len();
        if ns.tombstones.total_tombstoned.checked_add(active) != Some(rows) {
            return Err("namespace tombstones do not match row count".into());
        }
        let mut deleted = 0;
        for (row, id) in ns.ids.iter().enumerate() {
            let addr = RowAddr { segment_id: 0, block_idx: 0, row_idx: row as u32 };
            if ns.tombstones.is_tombstoned(0, 0, addr.row_idx) {
                deleted += 1;
            } else if ns.tombstones.id_to_addr.get(id) != Some(&addr) {
                return Err("namespace tombstones do not match row IDs".into());
            }
        }
        if deleted != ns.tombstones.total_tombstoned { return Err("namespace deletion mask disagrees with tombstone count".into()); }
        ns.committed = true;
        Ok(ns)
    }

    fn read_payload(&mut self, bytes: &[u8], pos: &mut usize, row: usize) -> Result<(), String> {
        self.ids.push(read_string(bytes, pos)?);
        self.texts.push(read_string(bytes, pos)?);
        let mut attrs = HashMap::new();
        for _ in 0..count(bytes, pos)? {
            let key = read_string(bytes, pos)?;
            let value = read_string(bytes, pos)?;
            self.attr_index.entry((key.clone(), value.clone())).or_default().push(row as u32);
            attrs.insert(key, value);
        }
        self.attrs.push(attrs);
        Ok(())
    }

    /// Resolves a `VectorFilter` predicate into a list of active (non-tombstoned) candidate `row_id`s,
    /// accelerating equality and `IN` predicates via the `attr_index` inverted index.
    pub fn resolve_filter_candidates(&self, expr: &VectorFilter) -> Vec<u32> {
        // Missing attributes compare as empty strings. Prefixed keys may also have a literal "$." alias.
        let indexed = |col: &str| !matches!(col, "id" | "_id" | "_msg" | "text") && !col.starts_with("$.");
        match expr {
            VectorFilter::CmpStr {
                col,
                op: CmpOp::Eq,
                val,
            } if indexed(col) && !val.is_empty() => {
                let Some(rows) = self.attr_index.get(&(col.clone(), val.clone())) else {
                    return Vec::new();
                };
                rows.iter()
                    .copied()
                    .filter(|&r| !self.tombstones.is_tombstoned(0, 0, r))
                    .collect()
            }
            VectorFilter::InList { col, vals }
                if indexed(col) && !vals.iter().any(String::is_empty) =>
            {
                let mut out = Vec::new();
                for v in vals {
                    if let Some(rows) = self.attr_index.get(&(col.clone(), v.clone())) {
                        for &r in rows {
                            if !self.tombstones.is_tombstoned(0, 0, r) {
                                out.push(r);
                            }
                        }
                    }
                }
                out.sort_unstable();
                out.dedup();
                out
            }
            VectorFilter::And(children) if !children.is_empty() => {
                // Evaluate the first/most selective child and filter remaining clauses
                let mut cands = self.resolve_filter_candidates(&children[0]);
                for child in &children[1..] {
                    cands.retain(|&r| {
                        let idx = r as usize;
                        eval_pred_on_byov_row(child, &self.ids[idx], &self.texts[idx], &self.attrs[idx])
                    });
                }
                cands
            }
            _ => (0..self.ids.len() as u32)
                .filter(|&r| {
                    if self.tombstones.is_tombstoned(0, 0, r) {
                        return false;
                    }
                    let idx = r as usize;
                    eval_pred_on_byov_row(expr, &self.ids[idx], &self.texts[idx], &self.attrs[idx])
                })
                .collect(),
        }
    }

    pub fn query_ann(
        &self,
        query_vec: &[f32],
        top_k: usize,
        n_probe: usize,
        pred: Option<&VectorFilter>,
    ) -> Vec<(usize, f32)> {
        let top_k = top_k.min(self.ids.len());
        if self.vectors.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_quant = QuantizedVecEntry::from_f32_slice(query_vec);
        let n_cent = self.centroids.len();
        let probes = n_probe.min(n_cent).max(1);

        // Cost-based Pre-Filter vs. Post-Filter Execution Plan:
        // When a filter predicate is present, resolve matching active rows first.
        // If the filter is selective (matching rows <= average rows scanned by IVF probing),
        // skip IVF cluster probing and score the matching candidates directly (100% recall!).
        let mut allowed_mask: Option<Vec<u64>> = None;
        if let Some(p) = pred {
            let cands = self.resolve_filter_candidates(p);
            if cands.is_empty() {
                return Vec::new();
            }
            let avg_cluster_rows = self.active_rows() / n_cent.max(1);
            let probe_budget = (probes * avg_cluster_rows + self.tail_rows.len()).max(256);
            if cands.len() <= probe_budget || n_cent == 0 {
                let mut heap: BinaryHeap<HeapCandidate> = BinaryHeap::with_capacity(top_k + 1);
                for row_u32 in cands {
                    let r = row_u32 as usize;
                    let sim = self.vectors[r].cosine_quantized(&q_quant);
                    if heap.len() < top_k {
                        heap.push(HeapCandidate {
                            score: sim,
                            obj_idx: 0,
                            block_idx: 0,
                            row_idx: r,
                        });
                    } else if let Some(min_top) = heap.peek() {
                        if sim > min_top.score {
                            heap.pop();
                            heap.push(HeapCandidate {
                                score: sim,
                                obj_idx: 0,
                                block_idx: 0,
                                row_idx: r,
                            });
                        }
                    }
                }
                let mut out: Vec<(usize, f32)> = heap
                    .into_vec()
                    .into_iter()
                    .map(|h| (h.row_idx, h.score))
                    .collect();
                out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                return out;
            }
            // Broad filter: build a 64-bit word bitmap for O(1) bit-test during IVF cluster probing
            let words = (self.ids.len() + 63) / 64;
            let mut mask = vec![0u64; words];
            for r in cands {
                mask[(r as usize) >> 6] |= 1u64 << (r & 63);
            }
            allowed_mask = Some(mask);
        }

        let mut cent_order: Vec<(usize, f32)> = (0..n_cent)
            .map(|c| (c, self.centroids[c].cosine_quantized(&q_quant)))
            .collect();
        cent_order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

        let mut heap: BinaryHeap<HeapCandidate> = BinaryHeap::with_capacity(top_k + 1);
        let mut score_row = |row_u32: u32| {
            if self.tombstones.is_tombstoned(0, 0, row_u32) {
                return;
            }
            let r = row_u32 as usize;
            if let Some(ref mask) = allowed_mask {
                if (mask[r >> 6] & (1u64 << (r & 63))) == 0 {
                    return;
                }
            }
            let sim = self.vectors[r].cosine_quantized(&q_quant);
            if heap.len() < top_k {
                heap.push(HeapCandidate {
                    score: sim,
                    obj_idx: 0,
                    block_idx: 0,
                    row_idx: r,
                });
            } else if let Some(min_top) = heap.peek() {
                if sim > min_top.score {
                    heap.pop();
                    heap.push(HeapCandidate {
                        score: sim,
                        obj_idx: 0,
                        block_idx: 0,
                        row_idx: r,
                    });
                }
            }
        };

        for &(c, _) in &cent_order[..probes.min(cent_order.len())] {
            for &row_u32 in &self.clusters[c] {
                score_row(row_u32);
            }
        }
        // Also scan any uncompacted tail rows for instant write freshness
        for &row_u32 in &self.tail_rows {
            score_row(row_u32);
        }

        let mut out: Vec<(usize, f32)> = heap
            .into_vec()
            .into_iter()
            .map(|h| (h.row_idx, h.score))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        out
    }

    pub fn query_bm25(
        &self,
        query_str: &str,
        top_k: usize,
        pred: Option<&VectorFilter>,
    ) -> Vec<(usize, f32)> {
        let top_k = top_k.min(self.ids.len());
        let terms = tokenize_query_terms(query_str);
        if terms.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let idfs = vec![2.5f32; terms.len()];
        let mut heap: BinaryHeap<HeapCandidate> = BinaryHeap::with_capacity(top_k + 1);
        if let Some(p) = pred {
            for row_u32 in self.resolve_filter_candidates(p) {
                let r = row_u32 as usize;
                let sc = score_text_bm25_terms(self.texts[r].as_bytes(), &terms, &idfs, 32.0);
                if sc <= 0.0 {
                    continue;
                }
                if heap.len() < top_k {
                    heap.push(HeapCandidate {
                        score: sc,
                        obj_idx: 0,
                        block_idx: 0,
                        row_idx: r,
                    });
                } else if let Some(min_top) = heap.peek() {
                    if sc > min_top.score {
                        heap.pop();
                        heap.push(HeapCandidate {
                            score: sc,
                            obj_idx: 0,
                            block_idx: 0,
                            row_idx: r,
                        });
                    }
                }
            }
        } else {
            for r in 0..self.ids.len() {
                if self.tombstones.is_tombstoned(0, 0, r as u32) {
                    continue;
                }
                let sc = score_text_bm25_terms(self.texts[r].as_bytes(), &terms, &idfs, 32.0);
                if sc <= 0.0 {
                    continue;
                }
                if heap.len() < top_k {
                    heap.push(HeapCandidate {
                        score: sc,
                        obj_idx: 0,
                        block_idx: 0,
                        row_idx: r,
                    });
                } else if let Some(min_top) = heap.peek() {
                    if sc > min_top.score {
                        heap.pop();
                        heap.push(HeapCandidate {
                            score: sc,
                            obj_idx: 0,
                            block_idx: 0,
                            row_idx: r,
                        });
                    }
                }
            }
        }
        let mut out: Vec<(usize, f32)> = heap
            .into_vec()
            .into_iter()
            .map(|h| (h.row_idx, h.score))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        out
    }
}

// ============================================================================
// Vector namespace query filters
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

#[derive(Clone, Debug)]
pub enum VectorFilter {
    And(Vec<VectorFilter>),
    Or(Vec<VectorFilter>),
    Not(Box<VectorFilter>),
    CmpStr { col: String, op: CmpOp, val: String },
    CmpNum { col: String, op: CmpOp, val: f64 },
    InList { col: String, vals: Vec<String> },
    Like { col: String, pattern: String },
    Regex { col: String, pattern: String },
    Word(String),
    Contains(String),
}

#[inline]
pub fn match_wildcard_like_bytes(text: &[u8], pat: &[u8]) -> bool {
    let mut ti = 0usize;
    let mut pi = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < text.len() {
        if pi < pat.len() && (pat[pi] == b'_' || pat[pi].eq_ignore_ascii_case(&text[ti])) {
            ti += 1;
            pi += 1;
        } else if pi < pat.len() && pat[pi] == b'%' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'%' {
        pi += 1;
    }
    pi == pat.len()
}

/// Lightweight regex matcher supporting `^`, `$`, `.*`, `.+`, `.`, alternation `a|b`, and case-insensitive substring/glob patterns.
/// Dictionary-backed columns evaluate this once per distinct value.
pub fn match_lightweight_regex_bytes(text: &[u8], pattern: &str) -> bool {
    if pattern.contains('|') && !pattern.contains('(') {
        return pattern
            .split('|')
            .any(|alt| match_lightweight_regex_bytes(text, alt));
    }
    let anchored_start = pattern.starts_with('^');
    let anchored_end = pattern.ends_with('$');
    let s1 = pattern.strip_prefix('^').unwrap_or(pattern);
    let core = s1.strip_suffix('$').unwrap_or(s1);

    // Convert regex `.*` to wildcard `%` and `.` to `_`
    let mut like_pat = Vec::with_capacity(core.len() + 4);
    if !anchored_start {
        like_pat.push(b'%');
    }
    let bytes = core.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'.' && (bytes[i + 1] == b'*' || bytes[i + 1] == b'+') {
            if bytes[i + 1] == b'+' {
                like_pat.push(b'_');
            }
            like_pat.push(b'%');
            i += 2;
        } else if bytes[i] == b'.' {
            like_pat.push(b'_');
            i += 1;
        } else if bytes[i] == b'\\' && i + 1 < bytes.len() {
            like_pat.push(bytes[i + 1]);
            i += 2;
        } else {
            like_pat.push(bytes[i]);
            i += 1;
        }
    }
    if !anchored_end {
        like_pat.push(b'%');
    }
    match_wildcard_like_bytes(text, &like_pat)
}

pub fn eval_pred_on_byov_row(
    expr: &VectorFilter,
    id: &str,
    text: &str,
    attrs: &HashMap<String, String>,
) -> bool {
    let get_col = |c: &str| -> String {
        if c == "id" || c == "_id" {
            return id.to_string();
        }
        if c == "_msg" || c == "text" {
            return text.to_string();
        }
        let key = c.strip_prefix("$.").unwrap_or(c);
        attrs.get(key).or_else(|| attrs.get(c)).cloned().unwrap_or_default()
    };

    match expr {
        VectorFilter::And(list) => list.iter().all(|e| eval_pred_on_byov_row(e, id, text, attrs)),
        VectorFilter::Or(list) => list.iter().any(|e| eval_pred_on_byov_row(e, id, text, attrs)),
        VectorFilter::Not(inner) => !eval_pred_on_byov_row(inner, id, text, attrs),
        VectorFilter::CmpStr { col, op, val } => {
            let v = get_col(col);
            match op {
                CmpOp::Eq => v == *val,
                CmpOp::Ne => v != *val,
                CmpOp::Gt => v > *val,
                CmpOp::Ge => v >= *val,
                CmpOp::Lt => v < *val,
                CmpOp::Le => v <= *val,
            }
        }
        VectorFilter::CmpNum { col, op, val } => {
            let v = get_col(col);
            let Some(num) = v.trim().parse::<f64>().ok() else {
                return false;
            };
            match op {
                CmpOp::Eq => (num - *val).abs() < 1e-9,
                CmpOp::Ne => (num - *val).abs() >= 1e-9,
                CmpOp::Gt => num > *val,
                CmpOp::Ge => num >= *val,
                CmpOp::Lt => num < *val,
                CmpOp::Le => num <= *val,
            }
        }
        VectorFilter::InList { col, vals } => {
            let v = get_col(col);
            vals.iter().any(|x| x == &v)
        }
        VectorFilter::Like { col, pattern } => {
            let v = get_col(col);
            match_wildcard_like_bytes(v.as_bytes(), pattern.as_bytes())
        }
        VectorFilter::Regex { col, pattern } => {
            let v = get_col(col);
            match_lightweight_regex_bytes(v.as_bytes(), pattern)
        }
        VectorFilter::Word(w) => contains_word_bytes(text.as_bytes(), w.as_bytes()),
        VectorFilter::Contains(s) => contains_subslice(text.as_bytes(), s.as_bytes()),
    }
}

pub fn try_run_vector_cli(args: &[String]) -> Option<Result<(), String>> {
    if args.get(1).map(String::as_str) != Some("init-model2vec") {
        return None;
    }
    let out_dir = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/rust-native-exp4/model2vec_bundle"));
    Some(init_model2vec_bundle(&out_dir).and_then(|(st, tok, vs, dim)| {
        let w = Model2VecWeights::load_dir(&out_dir)?;
        let v = w.embed_i8_128(b"clickhouse database query engine");
        println!(
            "Initialized Model2Vec bundle at {}: safetensors={} tokenizer={} vocab={} dim={} sample_v0={}",
            out_dir.display(),
            st.display(),
            tok.display(),
            vs,
            dim,
            v[0]
        );
        Ok(())
    }))
}
