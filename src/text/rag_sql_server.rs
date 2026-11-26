use std::cmp::Ordering;
use super::platform::{MmapBytes, BlockDecoder, cpu_seconds};
use super::text_search::{bloom_may_contain, contains_subslice, contains_word_bytes, msg_bloom_may_match, xxh64};
use super::wire::{read_string, read_uvarint};
use super::catalog::{load_store_objects};
use super::json::{JsonVal, parse_json_val};
use super::object::{TslogObject};
use super::columns::decode_any_column;
use super::scan::block_needle_rows;
use super::projection::{first_field_value};
use super::queries::unquote_json_scalar;
use super::search_ext::{HeapCandidate, VEC_DIM, embed_text_128d, project_hash_into_128f, run_bm25_query, run_hybrid_search, run_vector_search, score_text_bm25_terms, stem_ascii_word, tokenize_query_terms};
use super::ingest_raw;
use std::sync::{Mutex};
use std::collections::{BinaryHeap, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Instant};
use std::fs;

// ---- RAG, SQL, RangeCache & HTTP Server Extensions (`rag_sql_server.rs`) -----
//
// Implements:
//   1. Gap 1A: Zero-Dependency `Model2Vec` `.safetensors` + `tokenizer.json` Loader (`Model2VecWeights`)
//   2. Gap 1B: Bring-Your-Own-Vectors (`COL_VECTOR` / `.byov`) + Primary-Key Upsert & Tombstones (`.tomb`)
//   3. Gap 2:  Composable SQL + Turbopuffer JSON Query Planner with Dictionary-Domain Regex & Numeric Pushdown
//   4. Gap 3/4: Two-Tier Range Cache (`RangeCache`) + Multi-Threaded HTTP/1.1 Server (`serve`)

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;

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
// GAP 3: Two-Tier Range Cache (`RangeCache`) for Object Store Byte Ranges
// ============================================================================

pub struct RangeCache {
    pub(super) cache_dir: PathBuf,
    pub(super) mem_entries: Mutex<HashMap<(String, usize, usize), Arc<Vec<u8>>>>,
    pub(super) mem_capacity_bytes: usize,
    pub(super) mem_used_bytes: AtomicU64,
    pub mem_hits: AtomicU64,
    pub disk_hits: AtomicU64,
    pub misses: AtomicU64,
    pub bytes_fetched: AtomicU64,
}

impl RangeCache {
    pub fn new(cache_dir: &Path, mem_capacity_bytes: usize) -> Result<Self, String> {
        fs::create_dir_all(cache_dir).map_err(|e| e.to_string())?;
        Ok(Self {
            cache_dir: cache_dir.to_path_buf(),
            mem_entries: Mutex::new(HashMap::new()),
            mem_capacity_bytes,
            mem_used_bytes: AtomicU64::new(0),
            mem_hits: AtomicU64::new(0),
            disk_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_fetched: AtomicU64::new(0),
        })
    }

    pub(super) fn disk_range_path(&self, key: &str, off: usize, len: usize) -> PathBuf {
        let safe_key: String = key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' })
            .collect();
        self.cache_dir
            .join(format!("{}_{}_{}.range", safe_key, off, len))
    }

    pub fn get_or_fetch(&self, obj_path: &Path, off: usize, len: usize) -> Result<Arc<Vec<u8>>, String> {
        let key = obj_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("obj")
            .to_string();
        let map_key = (key.clone(), off, len);

        if let Some(hit) = self.mem_entries.lock().unwrap().get(&map_key).cloned() {
            self.mem_hits.fetch_add(1, AtomicOrdering::Relaxed);
            return Ok(hit);
        }

        let dpath = self.disk_range_path(&key, off, len);
        if dpath.exists() {
            if let Ok(bytes) = fs::read(&dpath) {
                if bytes.len() == len {
                    self.disk_hits.fetch_add(1, AtomicOrdering::Relaxed);
                    let arc = Arc::new(bytes);
                    self.insert_mem(map_key, arc.clone());
                    return Ok(arc);
                }
            }
        }

        self.misses.fetch_add(1, AtomicOrdering::Relaxed);
        self.bytes_fetched.fetch_add(len as u64, AtomicOrdering::Relaxed);
        let mmap = MmapBytes::open(obj_path)?;
        if off + len > mmap.len() {
            return Err("range out of object bounds".into());
        }
        let slice = mmap[off..off + len].to_vec();
        let _ = fs::write(&dpath, &slice);
        let arc = Arc::new(slice);
        self.insert_mem(map_key, arc.clone());
        Ok(arc)
    }

    pub(super) fn insert_mem(&self, map_key: (String, usize, usize), val: Arc<Vec<u8>>) {
        let mut guard = self.mem_entries.lock().unwrap();
        let vlen = val.len() as u64;
        if (self.mem_used_bytes.load(AtomicOrdering::Relaxed) + vlen) as usize > self.mem_capacity_bytes {
            guard.clear();
            self.mem_used_bytes.store(0, AtomicOrdering::Relaxed);
        }
        self.mem_used_bytes.fetch_add(vlen, AtomicOrdering::Relaxed);
        guard.insert(map_key, val);
    }

    pub fn stats_json(&self) -> String {
        let mh = self.mem_hits.load(AtomicOrdering::Relaxed);
        let dh = self.disk_hits.load(AtomicOrdering::Relaxed);
        let m = self.misses.load(AtomicOrdering::Relaxed);
        let bf = self.bytes_fetched.load(AtomicOrdering::Relaxed);
        let tot = (mh + dh + m).max(1);
        let hit_rate = ((mh + dh) as f64) / (tot as f64);
        format!(
            "{{\"mem_hits\":{},\"disk_hits\":{},\"misses\":{},\"bytes_fetched\":{},\"hit_rate\":{:.4}}}",
            mh, dh, m, bf, hit_rate
        )
    }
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

impl TombstoneIndex {
    pub fn tomb_path(base_path: &Path) -> PathBuf {
        let mut s = base_path.as_os_str().to_os_string();
        s.push(".tomb");
        PathBuf::from(s)
    }

    pub fn load_or_default(base_path: &Path) -> Self {
        let p = Self::tomb_path(base_path);
        if !p.exists() {
            return Self::default();
        }
        let Ok(bytes) = fs::read(&p) else {
            return Self::default();
        };
        Self::deserialize(&bytes).unwrap_or_default()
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
        let mut deleted_masks = HashMap::with_capacity(n_masks);
        for _ in 0..n_masks {
            let seg = read_uvarint(bytes, &mut pos)? as u32;
            let blk = read_uvarint(bytes, &mut pos)? as u32;
            let nw = read_uvarint(bytes, &mut pos)? as usize;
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

pub struct ByovNamespaceStore {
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
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let byov_path = dir.join("namespace.byov");
        let tombstones = TombstoneIndex::load_or_default(&byov_path);
        if !byov_path.exists() {
            return Ok(Self {
                dir: dir.to_path_buf(),
                dim: default_dim,
                ids: Vec::new(),
                texts: Vec::new(),
                attrs: Vec::new(),
                vectors: Vec::new(),
                centroids: Vec::new(),
                clusters: Vec::new(),
                tail_rows: Vec::new(),
                attr_index: HashMap::new(),
                payload_offsets: Vec::new(),
                payload_section_offset: 0,
                tombstones,
            });
        }
        Self::load_from_disk(dir, &byov_path, tombstones)
    }

    pub fn upsert_batch(
        &mut self,
        records: Vec<ByovRecordInput>,
        m2v: Option<&Model2VecWeights>,
    ) -> Result<(usize, usize), String> {
        let mut inserted = 0usize;
        let mut updated = 0usize;
        for rec in records {
            let fvec: Vec<f32> = if let Some(v) = rec.vector {
                if self.dim == 0 || (self.ids.is_empty() && v.len() != self.dim) {
                    self.dim = v.len();
                }
                v
            } else {
                if self.dim == 0 {
                    self.dim = VEC_DIM;
                }
                let mut v = vec![0.0f32; self.dim];
                if let Some(weights) = m2v {
                    weights.embed_f32(rec.text.as_bytes(), &mut v);
                } else {
                    let qv = embed_text_128d(rec.text.as_bytes());
                    for d in 0..self.dim.min(VEC_DIM) {
                        v[d] = (qv[d] as f32) / 127.0;
                    }
                }
                v
            };

            let row_idx = self.ids.len() as u32;
            let addr = RowAddr {
                segment_id: 0,
                block_idx: 0,
                row_idx,
            };
            if self.tombstones.upsert_id(rec.id.clone(), addr) {
                updated += 1;
            } else {
                inserted += 1;
            }
            for (k, v) in &rec.attributes {
                self.attr_index
                    .entry((k.clone(), v.clone()))
                    .or_default()
                    .push(row_idx);
            }
            self.ids.push(rec.id);
            self.texts.push(rec.text);
            self.attrs.push(rec.attributes);
            self.vectors.push(QuantizedVecEntry::from_f32_slice(&fvec));
            self.tail_rows.push(row_idx);
        }
        // Incremental tail buffer: only rebuild IVF when initial index is empty or tail exceeds threshold
        if self.centroids.is_empty() || self.tail_rows.len() >= BYOV_TAIL_COMPACT_THRESHOLD {
            self.rebuild_ivf_index();
        }
        self.save_to_disk()?;
        Ok((inserted, updated))
    }

    /// Forces full compaction of any unindexed `tail_rows` into the IVF centroid clusters.
    pub fn compact_ivf(&mut self) -> Result<(), String> {
        if !self.tail_rows.is_empty() || self.centroids.is_empty() {
            self.rebuild_ivf_index();
            self.save_to_disk()?;
        }
        Ok(())
    }

    pub fn delete_ids(&mut self, ids: &[String]) -> Result<usize, String> {
        let n = self.tombstones.delete_ids(ids);
        let byov_path = self.dir.join("namespace.byov");
        self.tombstones.save(&byov_path)?;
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

    /// Encodes the segmented `BYV2` layout into a byte vector:
    /// 1. Hot Vector & IVF Cluster Section (contiguous quantized vectors + IVF clusters + tail rows)
    /// 2. Cold Payload Section (`id`, `text`, `attrs` separated at the end with per-row byte offsets
    ///    so vector search can mmap/range-read hot clusters without touching cold payload bytes).
    pub fn encode_bytes(&mut self) -> Vec<u8> {
        let n_rows = self.ids.len();
        let mut out = Vec::with_capacity(256 + n_rows * (self.dim + 64));
        out.extend_from_slice(b"BYV2");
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

        self.payload_offsets = payload_offsets;
        self.payload_section_offset = actual_payload_start;
        out
    }

    pub fn save_to_disk(&mut self) -> Result<(), String> {
        let byov_path = self.dir.join("namespace.byov");
        let out = self.encode_bytes();
        if let Some(parent) = byov_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&byov_path, &out).map_err(|e| e.to_string())?;
        self.tombstones.save(&byov_path)?;
        Ok(())
    }

    /// Lazily reads a single row's `(id, text, attrs)` from the cold payload section on disk
    /// using the pre-recorded byte offset (enabling range-cached payload materialization).
    pub fn materialize_row_from_disk(
        &self,
        row_idx: usize,
    ) -> Result<(String, String, HashMap<String, String>), String> {
        if row_idx >= self.payload_offsets.len() || self.payload_section_offset == 0 {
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

    pub(super) fn load_from_disk(dir: &Path, byov_path: &Path, tombstones: TombstoneIndex) -> Result<Self, String> {
        let bytes = fs::read(byov_path).map_err(|e| e.to_string())?;
        Self::decode_bytes(dir, &bytes, tombstones)
    }

    pub fn decode_bytes(dir: &Path, bytes: &[u8], tombstones: TombstoneIndex) -> Result<Self, String> {
        if bytes.len() < 5 || bytes[4] != COL_VECTOR {
            return Err("invalid BYOV file magic".into());
        }
        let is_v2 = &bytes[0..4] == b"BYV2";
        if !is_v2 && &bytes[0..4] != b"BYOV" {
            return Err("invalid BYOV file magic".into());
        }

        let mut pos = 5usize;
        let dim = read_uvarint(&bytes, &mut pos)? as usize;
        let n_rows = read_uvarint(&bytes, &mut pos)? as usize;
        let mut ids = Vec::with_capacity(n_rows);
        let mut texts = Vec::with_capacity(n_rows);
        let mut attrs = Vec::with_capacity(n_rows);
        let mut vectors = Vec::with_capacity(n_rows);
        let mut attr_index: HashMap<(String, String), Vec<u32>> = HashMap::new();
        let mut tail_rows = Vec::new();
        let mut payload_offsets = Vec::with_capacity(n_rows);
        let mut payload_section_offset = 0u64;

        if is_v2 {
            for _ in 0..n_rows {
                let min_val = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                let scale = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                let sum_x = i32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
                pos += 12;
                let vlen = read_uvarint(&bytes, &mut pos)? as usize;
                let mut q_bytes = Vec::with_capacity(vlen);
                for &b in &bytes[pos..pos + vlen] {
                    q_bytes.push(b as i8);
                }
                pos += vlen;
                vectors.push(QuantizedVecEntry {
                    min_val,
                    scale,
                    sum_x,
                    q_bytes,
                });
            }
            let n_cent = read_uvarint(&bytes, &mut pos)? as usize;
            let mut centroids = Vec::with_capacity(n_cent);
            let mut clusters = Vec::with_capacity(n_cent);
            for _ in 0..n_cent {
                let min_val = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                let scale = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                let sum_x = i32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
                pos += 12;
                let vlen = read_uvarint(&bytes, &mut pos)? as usize;
                let mut q_bytes = Vec::with_capacity(vlen);
                for &b in &bytes[pos..pos + vlen] {
                    q_bytes.push(b as i8);
                }
                pos += vlen;
                centroids.push(QuantizedVecEntry {
                    min_val,
                    scale,
                    sum_x,
                    q_bytes,
                });
                let clen = read_uvarint(&bytes, &mut pos)? as usize;
                let mut cl = Vec::with_capacity(clen);
                for _ in 0..clen {
                    cl.push(read_uvarint(&bytes, &mut pos)? as u32);
                }
                clusters.push(cl);
            }
            let n_tail = read_uvarint(&bytes, &mut pos)? as usize;
            tail_rows.reserve(n_tail);
            for _ in 0..n_tail {
                tail_rows.push(read_uvarint(&bytes, &mut pos)? as u32);
            }
            for _ in 0..n_rows {
                payload_offsets.push(read_uvarint(&bytes, &mut pos)?);
            }
            payload_section_offset = pos as u64;
            for r in 0..n_rows {
                let id = read_string(&bytes, &mut pos)?;
                let text = read_string(&bytes, &mut pos)?;
                let na = read_uvarint(&bytes, &mut pos)? as usize;
                let mut map = HashMap::with_capacity(na);
                for _ in 0..na {
                    let k = read_string(&bytes, &mut pos)?;
                    let v = read_string(&bytes, &mut pos)?;
                    attr_index
                        .entry((k.clone(), v.clone()))
                        .or_default()
                        .push(r as u32);
                    map.insert(k, v);
                }
                ids.push(id);
                texts.push(text);
                attrs.push(map);
            }
            return Ok(Self {
                dir: dir.to_path_buf(),
                dim,
                ids,
                texts,
                attrs,
                vectors,
                centroids,
                clusters,
                tail_rows,
                attr_index,
                payload_offsets,
                payload_section_offset,
                tombstones,
            });
        }

        // Legacy BYOV v1 format backwards compatibility
        for r in 0..n_rows {
            ids.push(read_string(&bytes, &mut pos)?);
            texts.push(read_string(&bytes, &mut pos)?);
            let na = read_uvarint(&bytes, &mut pos)? as usize;
            let mut map = HashMap::with_capacity(na);
            for _ in 0..na {
                let k = read_string(&bytes, &mut pos)?;
                let v = read_string(&bytes, &mut pos)?;
                attr_index
                    .entry((k.clone(), v.clone()))
                    .or_default()
                    .push(r as u32);
                map.insert(k, v);
            }
            attrs.push(map);
            let min_val = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let scale = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            pos += 8;
            let vlen = read_uvarint(&bytes, &mut pos)? as usize;
            let mut q_bytes = Vec::with_capacity(vlen);
            for &b in &bytes[pos..pos + vlen] {
                q_bytes.push(b as i8);
            }
            pos += vlen;
            vectors.push(QuantizedVecEntry::from_parts(min_val, scale, q_bytes));
        }
        let n_cent = read_uvarint(&bytes, &mut pos)? as usize;
        let mut centroids = Vec::with_capacity(n_cent);
        let mut clusters = Vec::with_capacity(n_cent);
        for _ in 0..n_cent {
            let min_val = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let scale = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            pos += 8;
            let vlen = read_uvarint(&bytes, &mut pos)? as usize;
            let mut q_bytes = Vec::with_capacity(vlen);
            for &b in &bytes[pos..pos + vlen] {
                q_bytes.push(b as i8);
            }
            pos += vlen;
            centroids.push(QuantizedVecEntry::from_parts(min_val, scale, q_bytes));
            let clen = read_uvarint(&bytes, &mut pos)? as usize;
            let mut cl = Vec::with_capacity(clen);
            for _ in 0..clen {
                cl.push(read_uvarint(&bytes, &mut pos)? as u32);
            }
            clusters.push(cl);
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            dim,
            ids,
            texts,
            attrs,
            vectors,
            centroids,
            clusters,
            tail_rows,
            attr_index,
            payload_offsets,
            payload_section_offset,
            tombstones,
        })
    }

    /// Resolves a `SqlExpr` predicate into a list of active (non-tombstoned) candidate `row_id`s,
    /// accelerating equality and `IN` predicates via the `attr_index` inverted index.
    pub fn resolve_filter_candidates(&self, expr: &SqlExpr) -> Vec<u32> {
        match expr {
            SqlExpr::CmpStr {
                col,
                op: CmpOp::Eq,
                val,
            } if col != "id" && col != "_id" && col != "_msg" && col != "text" => {
                let key = col.strip_prefix("$.").unwrap_or(col.as_str());
                let Some(rows) = self
                    .attr_index
                    .get(&(key.to_string(), val.clone()))
                    .or_else(|| self.attr_index.get(&(col.clone(), val.clone())))
                else {
                    return Vec::new();
                };
                rows.iter()
                    .copied()
                    .filter(|&r| !self.tombstones.is_tombstoned(0, 0, r))
                    .collect()
            }
            SqlExpr::InList { col, vals }
                if col != "id" && col != "_id" && col != "_msg" && col != "text" =>
            {
                let key = col.strip_prefix("$.").unwrap_or(col.as_str());
                let mut out = Vec::new();
                for v in vals {
                    if let Some(rows) = self
                        .attr_index
                        .get(&(key.to_string(), v.clone()))
                        .or_else(|| self.attr_index.get(&(col.clone(), v.clone())))
                    {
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
            SqlExpr::And(children) if !children.is_empty() => {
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
        pred: Option<&SqlExpr>,
    ) -> Vec<(usize, f32)> {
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
        pred: Option<&SqlExpr>,
    ) -> Vec<(usize, f32)> {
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
// GAP 2: Composable SQL + Turbopuffer JSON Query Planner & Pushdown Engine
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
pub enum SqlExpr {
    And(Vec<SqlExpr>),
    Or(Vec<SqlExpr>),
    Not(Box<SqlExpr>),
    CmpStr { col: String, op: CmpOp, val: String },
    CmpNum { col: String, op: CmpOp, val: f64 },
    InList { col: String, vals: Vec<String> },
    Like { col: String, pattern: String },
    Regex { col: String, pattern: String },
    Word(String),
    Contains(String),
}

#[derive(Clone, Debug)]
pub enum SelectItem {
    CountStar,
    Score,
    Field(String),
}

#[derive(Clone, Debug)]
pub enum OrderBySpec {
    None,
    CountDesc,
    FieldAsc(String),
    FieldDesc(String),
    Bm25Desc(String),
    VectorSimDesc(String),
    HybridDesc(String),
}

#[derive(Clone, Debug)]
pub struct SqlQueryPlan {
    pub select: Vec<SelectItem>,
    pub filter: Option<SqlExpr>,
    pub group_by: Option<String>,
    pub order_by: OrderBySpec,
    pub limit: usize,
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

#[inline]
pub fn parse_fast_f64(raw: &[u8]) -> Option<f64> {
    let s = unquote_json_scalar(raw);
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<f64>().ok()
}

pub fn eval_pred_on_byov_row(
    expr: &SqlExpr,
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
        SqlExpr::And(list) => list.iter().all(|e| eval_pred_on_byov_row(e, id, text, attrs)),
        SqlExpr::Or(list) => list.iter().any(|e| eval_pred_on_byov_row(e, id, text, attrs)),
        SqlExpr::Not(inner) => !eval_pred_on_byov_row(inner, id, text, attrs),
        SqlExpr::CmpStr { col, op, val } => {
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
        SqlExpr::CmpNum { col, op, val } => {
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
        SqlExpr::InList { col, vals } => {
            let v = get_col(col);
            vals.iter().any(|x| x == &v)
        }
        SqlExpr::Like { col, pattern } => {
            let v = get_col(col);
            match_wildcard_like_bytes(v.as_bytes(), pattern.as_bytes())
        }
        SqlExpr::Regex { col, pattern } => {
            let v = get_col(col);
            match_lightweight_regex_bytes(v.as_bytes(), pattern)
        }
        SqlExpr::Word(w) => contains_word_bytes(text.as_bytes(), w.as_bytes()),
        SqlExpr::Contains(s) => contains_subslice(text.as_bytes(), s.as_bytes()),
    }
}

// ---- SQL Tokenizer & Recursive-Descent Parser -------------------------------

#[derive(Clone, Debug, PartialEq)]
pub(super) enum SqlTok {
    Ident(String),
    StrLit(String),
    NumLit(f64),
    Comma,
    LParen,
    RParen,
    Star,
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    Tilde,
}

pub(super) fn tokenize_sql(sql: &str) -> Result<Vec<SqlTok>, String> {
    let mut out = Vec::new();
    let bytes = sql.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() || c == b';' {
            i += 1;
            continue;
        }
        match c {
            b',' => {
                out.push(SqlTok::Comma);
                i += 1;
            }
            b'(' => {
                out.push(SqlTok::LParen);
                i += 1;
            }
            b')' => {
                out.push(SqlTok::RParen);
                i += 1;
            }
            b'*' => {
                out.push(SqlTok::Star);
                i += 1;
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    i += 2;
                } else {
                    i += 1;
                }
                out.push(SqlTok::Eq);
            }
            b'!' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(SqlTok::Ne);
                    i += 2;
                } else {
                    return Err("unexpected '!' in SQL".into());
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(SqlTok::Ge);
                    i += 2;
                } else {
                    out.push(SqlTok::Gt);
                    i += 1;
                }
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(SqlTok::Le);
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    out.push(SqlTok::Ne);
                    i += 2;
                } else {
                    out.push(SqlTok::Lt);
                    i += 1;
                }
            }
            b'~' => {
                out.push(SqlTok::Tilde);
                i += 1;
            }
            b'\'' | b'"' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                while i < bytes.len() && bytes[i] != quote {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                    }
                    s.push(bytes[i] as char);
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
                out.push(SqlTok::StrLit(s));
            }
            _ if c.is_ascii_digit() || (c == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) => {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i]).map_err(|e| e.to_string())?;
                let num = s.parse::<f64>().map_err(|e| e.to_string())?;
                out.push(SqlTok::NumLit(num));
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric()
                        || matches!(bytes[i], b'_' | b'$' | b'.' | b'-' | b'/'))
                {
                    i += 1;
                }
                if i == start {
                    return Err(format!("unexpected character in SQL: {:?}", c as char));
                }
                let ident = std::str::from_utf8(&bytes[start..i]).unwrap().to_string();
                out.push(SqlTok::Ident(ident));
            }
        }
    }
    Ok(out)
}

pub(super) fn is_kw(tok: Option<&SqlTok>, kw: &str) -> bool {
    match tok {
        Some(SqlTok::Ident(s)) => s.eq_ignore_ascii_case(kw),
        _ => false,
    }
}

pub(super) fn parse_sql_expr_or(toks: &[SqlTok], pos: &mut usize) -> Result<SqlExpr, String> {
    let mut left = parse_sql_expr_and(toks, pos)?;
    let mut list = vec![left];
    while is_kw(toks.get(*pos), "OR") {
        *pos += 1;
        list.push(parse_sql_expr_and(toks, pos)?);
    }
    if list.len() == 1 {
        Ok(list.pop().unwrap())
    } else {
        left = SqlExpr::Or(list);
        Ok(left)
    }
}

pub(super) fn parse_sql_expr_and(toks: &[SqlTok], pos: &mut usize) -> Result<SqlExpr, String> {
    let left = parse_sql_expr_unary(toks, pos)?;
    let mut list = vec![left];
    while is_kw(toks.get(*pos), "AND") {
        *pos += 1;
        list.push(parse_sql_expr_unary(toks, pos)?);
    }
    if list.len() == 1 {
        Ok(list.pop().unwrap())
    } else {
        Ok(SqlExpr::And(list))
    }
}

pub(super) fn parse_sql_expr_unary(toks: &[SqlTok], pos: &mut usize) -> Result<SqlExpr, String> {
    if is_kw(toks.get(*pos), "NOT") {
        *pos += 1;
        let inner = parse_sql_expr_unary(toks, pos)?;
        return Ok(SqlExpr::Not(Box::new(inner)));
    }
    if toks.get(*pos) == Some(&SqlTok::LParen) {
        *pos += 1;
        let inner = parse_sql_expr_or(toks, pos)?;
        if toks.get(*pos) == Some(&SqlTok::RParen) {
            *pos += 1;
        }
        return Ok(inner);
    }
    parse_sql_expr_atom(toks, pos)
}

pub(super) fn parse_sql_expr_atom(toks: &[SqlTok], pos: &mut usize) -> Result<SqlExpr, String> {
    let Some(SqlTok::Ident(col)) = toks.get(*pos).cloned() else {
        return Err(format!("expected column or function in WHERE at token {:?}", toks.get(*pos)));
    };
    *pos += 1;

    // Function predicates: WORD('...'), CONTAINS('...')
    if toks.get(*pos) == Some(&SqlTok::LParen) {
        *pos += 1;
        let arg = match toks.get(*pos) {
            Some(SqlTok::StrLit(s)) | Some(SqlTok::Ident(s)) => s.clone(),
            _ => return Err("expected string literal in function predicate".into()),
        };
        *pos += 1;
        if toks.get(*pos) == Some(&SqlTok::RParen) {
            *pos += 1;
        }
        if col.eq_ignore_ascii_case("WORD") {
            return Ok(SqlExpr::Word(arg));
        } else if col.eq_ignore_ascii_case("CONTAINS") {
            return Ok(SqlExpr::Contains(arg));
        }
        return Err(format!("unknown predicate function: {}", col));
    }

    if is_kw(toks.get(*pos), "LIKE") {
        *pos += 1;
        let pat = match toks.get(*pos) {
            Some(SqlTok::StrLit(s)) => s.clone(),
            _ => return Err("expected pattern string after LIKE".into()),
        };
        *pos += 1;
        return Ok(SqlExpr::Like { col, pattern: pat });
    }

    if is_kw(toks.get(*pos), "REGEXP") || toks.get(*pos) == Some(&SqlTok::Tilde) {
        *pos += 1;
        let pat = match toks.get(*pos) {
            Some(SqlTok::StrLit(s)) => s.clone(),
            _ => return Err("expected regex string after ~ / REGEXP".into()),
        };
        *pos += 1;
        return Ok(SqlExpr::Regex { col, pattern: pat });
    }

    if is_kw(toks.get(*pos), "IN") {
        *pos += 1;
        if toks.get(*pos) != Some(&SqlTok::LParen) {
            return Err("expected '(' after IN".into());
        }
        *pos += 1;
        let mut vals = Vec::new();
        while *pos < toks.len() && toks[*pos] != SqlTok::RParen {
            match &toks[*pos] {
                SqlTok::StrLit(s) | SqlTok::Ident(s) => vals.push(s.clone()),
                SqlTok::NumLit(n) => vals.push(n.to_string()),
                SqlTok::Comma => {}
                other => return Err(format!("unexpected token in IN list: {:?}", other)),
            }
            *pos += 1;
        }
        if toks.get(*pos) == Some(&SqlTok::RParen) {
            *pos += 1;
        }
        return Ok(SqlExpr::InList { col, vals });
    }

    let op = match toks.get(*pos) {
        Some(SqlTok::Eq) => CmpOp::Eq,
        Some(SqlTok::Ne) => CmpOp::Ne,
        Some(SqlTok::Gt) => CmpOp::Gt,
        Some(SqlTok::Ge) => CmpOp::Ge,
        Some(SqlTok::Lt) => CmpOp::Lt,
        Some(SqlTok::Le) => CmpOp::Le,
        other => return Err(format!("expected comparison operator after {}, got {:?}", col, other)),
    };
    *pos += 1;

    match toks.get(*pos) {
        Some(SqlTok::StrLit(s)) => {
            let val = s.clone();
            *pos += 1;
            Ok(SqlExpr::CmpStr { col, op, val })
        }
        Some(SqlTok::Ident(s)) => {
            let val = s.clone();
            *pos += 1;
            Ok(SqlExpr::CmpStr { col, op, val })
        }
        Some(SqlTok::NumLit(n)) => {
            let val = *n;
            *pos += 1;
            Ok(SqlExpr::CmpNum { col, op, val })
        }
        other => Err(format!("expected literal value after operator, got {:?}", other)),
    }
}

pub fn parse_where_expr(sql_where: &str) -> Result<SqlExpr, String> {
    let toks = tokenize_sql(sql_where)?;
    let mut pos = 0usize;
    parse_sql_expr_or(&toks, &mut pos)
}

pub fn parse_sql_query(sql: &str) -> Result<SqlQueryPlan, String> {
    let toks = tokenize_sql(sql)?;
    let mut pos = 0usize;
    if !is_kw(toks.get(pos), "SELECT") {
        return Err("SQL must start with SELECT".into());
    }
    pos += 1;

    let mut select = Vec::new();
    while pos < toks.len() && !is_kw(toks.get(pos), "FROM") {
        if toks[pos] == SqlTok::Comma {
            pos += 1;
            continue;
        }
        if is_kw(toks.get(pos), "COUNT") && toks.get(pos + 1) == Some(&SqlTok::LParen) {
            pos += 2;
            if toks.get(pos) == Some(&SqlTok::Star) {
                pos += 1;
            }
            if toks.get(pos) == Some(&SqlTok::RParen) {
                pos += 1;
            }
            if is_kw(toks.get(pos), "AS") {
                pos += 2;
            }
            select.push(SelectItem::CountStar);
        } else if let SqlTok::Ident(id) = &toks[pos] {
            if id.eq_ignore_ascii_case("_score") || id.eq_ignore_ascii_case("score") {
                select.push(SelectItem::Score);
            } else {
                select.push(SelectItem::Field(id.clone()));
            }
            pos += 1;
            if is_kw(toks.get(pos), "AS") {
                pos += 2;
            }
        } else if toks[pos] == SqlTok::Star {
            select.push(SelectItem::Field("*".to_string()));
            pos += 1;
        } else {
            return Err(format!("unexpected token in SELECT list: {:?}", toks[pos]));
        }
    }

    if is_kw(toks.get(pos), "FROM") {
        pos += 1;
        if pos < toks.len() {
            pos += 1; // table name (e.g. `logs`)
        }
    }

    let filter = if is_kw(toks.get(pos), "WHERE") {
        pos += 1;
        Some(parse_sql_expr_or(&toks, &mut pos)?)
    } else {
        None
    };

    let group_by = if is_kw(toks.get(pos), "GROUP") && is_kw(toks.get(pos + 1), "BY") {
        pos += 2;
        match toks.get(pos) {
            Some(SqlTok::Ident(g)) => {
                pos += 1;
                Some(g.clone())
            }
            _ => return Err("expected column/path after GROUP BY".into()),
        }
    } else {
        None
    };

    let mut order_by = OrderBySpec::None;
    if is_kw(toks.get(pos), "ORDER") && is_kw(toks.get(pos + 1), "BY") {
        pos += 2;
        if let Some(SqlTok::Ident(name)) = toks.get(pos).cloned() {
            pos += 1;
            if toks.get(pos) == Some(&SqlTok::LParen) {
                pos += 1;
                let q = match toks.get(pos) {
                    Some(SqlTok::StrLit(s)) | Some(SqlTok::Ident(s)) => s.clone(),
                    _ => String::new(),
                };
                pos += 1;
                if toks.get(pos) == Some(&SqlTok::RParen) {
                    pos += 1;
                }
                if is_kw(toks.get(pos), "DESC") || is_kw(toks.get(pos), "ASC") {
                    pos += 1;
                }
                if name.eq_ignore_ascii_case("BM25") {
                    order_by = OrderBySpec::Bm25Desc(q);
                } else if name.eq_ignore_ascii_case("VECTOR_SIM") || name.eq_ignore_ascii_case("ANN") {
                    order_by = OrderBySpec::VectorSimDesc(q);
                } else if name.eq_ignore_ascii_case("HYBRID") {
                    order_by = OrderBySpec::HybridDesc(q);
                }
            } else {
                let mut desc = true;
                if is_kw(toks.get(pos), "ASC") {
                    desc = false;
                    pos += 1;
                } else if is_kw(toks.get(pos), "DESC") {
                    desc = true;
                    pos += 1;
                }
                if name.eq_ignore_ascii_case("count") {
                    order_by = OrderBySpec::CountDesc;
                } else if desc {
                    order_by = OrderBySpec::FieldDesc(name);
                } else {
                    order_by = OrderBySpec::FieldAsc(name);
                }
            }
        }
    }

    let mut limit = 20usize;
    if is_kw(toks.get(pos), "LIMIT") {
        pos += 1;
        if let Some(SqlTok::NumLit(n)) = toks.get(pos) {
            limit = (*n as usize).max(1);
        }
    }

    Ok(SqlQueryPlan {
        select,
        filter,
        group_by,
        order_by,
        limit,
    })
}

// ---- Dictionary-Domain & Numeric Leaf Predicate Pushdown --------------------

#[inline]
pub(super) fn eval_scalar_predicate_bytes(raw: &[u8], expr: &SqlExpr) -> bool {
    let clean = unquote_json_scalar(raw);
    let cb = clean.as_bytes();
    match expr {
        SqlExpr::CmpStr { op, val, .. } => {
            let vb = val.as_bytes();
            match op {
                CmpOp::Eq => cb == vb,
                CmpOp::Ne => cb != vb,
                CmpOp::Gt => cb > vb,
                CmpOp::Ge => cb >= vb,
                CmpOp::Lt => cb < vb,
                CmpOp::Le => cb <= vb,
            }
        }
        SqlExpr::CmpNum { op, val, .. } => {
            let Some(num) = parse_fast_f64(raw) else {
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
        SqlExpr::InList { vals, .. } => vals.iter().any(|x| x.as_bytes() == cb),
        SqlExpr::Like { pattern, .. } => match_wildcard_like_bytes(cb, pattern.as_bytes()),
        SqlExpr::Regex { pattern, .. } => match_lightweight_regex_bytes(cb, pattern),
        _ => false,
    }
}


pub(super) fn eval_column_predicate_mask(raw: &[u8], rows: usize, expr: &SqlExpr, _zdec: &mut BlockDecoder) -> Result<Vec<bool>, String> {
    super::columns::predicate_mask(raw, rows, |value| eval_scalar_predicate_bytes(value, expr))
}

pub(super) fn project_json_path_vec(
    json_path: &str,
    b: usize,
    obj: &mut TslogObject<'_>,
    zdec: &mut BlockDecoder,
) -> Result<Vec<Vec<u8>>, String> {
    let rows = obj.entries[b].count;
    let Some(cr) = obj.entries[b].col_ranges.get("_msg").copied() else {
        return Ok(vec![Vec::new(); rows]);
    };
    if let Some(lines) = &obj.lines {
        let mut values = Vec::with_capacity(rows);
        lines.each_value(json_path, &lines.rows(b, None), |value| {
            values.push(value.unwrap_or_default().to_vec());
        })?;
        return Ok(values);
    }
    let mut scratch = Vec::new();
    let raw = obj.column(b, cr, &mut scratch)?;

    let dense = decode_any_column(raw, rows, zdec)?;
    let mut out = Vec::with_capacity(rows);
    for v in &dense {
        out.push(first_field_value(v, json_path).unwrap_or_default());
    }
    Ok(out)
}

pub(super) fn eval_sql_expr_on_block(
    expr: &SqlExpr,
    b: usize,
    obj: &mut TslogObject<'_>,
    zdec: &mut BlockDecoder,
) -> Result<Option<Vec<bool>>, String> {
    let rows = obj.entries[b].count;
    match expr {
        SqlExpr::And(list) => {
            let mut mask: Option<Vec<bool>> = None;
            for item in list {
                let Some(sub_mask) = eval_sql_expr_on_block(item, b, obj, zdec)? else {
                    return Ok(None);
                };
                if !sub_mask.iter().any(|&x| x) {
                    return Ok(None);
                }
                if let Some(cur) = &mut mask {
                    let mut any = false;
                    for i in 0..rows {
                        cur[i] = cur[i] && sub_mask[i];
                        if cur[i] {
                            any = true;
                        }
                    }
                    if !any {
                        return Ok(None);
                    }
                } else {
                    mask = Some(sub_mask);
                }
            }
            Ok(mask)
        }
        SqlExpr::Or(list) => {
            let mut mask = vec![false; rows];
            let mut any = false;
            for item in list {
                if let Some(sub_mask) = eval_sql_expr_on_block(item, b, obj, zdec)? {
                    for i in 0..rows {
                        if sub_mask[i] {
                            mask[i] = true;
                            any = true;
                        }
                    }
                }
            }
            if any {
                Ok(Some(mask))
            } else {
                Ok(None)
            }
        }
        SqlExpr::Not(inner) => {
            let sub = eval_sql_expr_on_block(inner, b, obj, zdec)?
                .unwrap_or_else(|| vec![false; rows]);
            let inv: Vec<bool> = sub.into_iter().map(|x| !x).collect();
            if inv.iter().any(|&x| x) {
                Ok(Some(inv))
            } else {
                Ok(None)
            }
        }
        SqlExpr::Word(w) | SqlExpr::Contains(w) => {
            let word_mode = matches!(expr, SqlExpr::Word(_));
            let needle = w.as_bytes();
            if let Some(bd) = &obj.bloom_dir {
                if let Some((tok, tri)) = bd.get_blooms(obj.data, b, "_msg") {
                    if !msg_bloom_may_match(tok, tri, needle, word_mode) {
                        return Ok(None);
                    }
                }
            }
            let hits = block_needle_rows(
                obj, b, needle, word_mode, false,
                zdec, &mut Vec::new(),
            )?;
            if hits.is_empty() {
                return Ok(None);
            }
            let mut mask = vec![false; rows];
            for row in hits {
                mask[row] = true;
            }
            Ok(Some(mask))
        }
        SqlExpr::CmpStr { col, .. }
        | SqlExpr::CmpNum { col, .. }
        | SqlExpr::InList { col, .. }
        | SqlExpr::Like { col, .. }
        | SqlExpr::Regex { col, .. } => {
            if col == "type" {
                let tl = obj.entries[b].type_label.as_bytes();
                if eval_scalar_predicate_bytes(tl, expr) {
                    return Ok(Some(vec![true; rows]));
                } else {
                    return Ok(None);
                }
            }
            if col.starts_with("$.") {
                let vals = project_json_path_vec(col, b, obj, zdec)?;
                let mut mask = Vec::with_capacity(rows);
                let mut any = false;
                for v in &vals {
                    let m = !v.is_empty() && eval_scalar_predicate_bytes(v, expr);
                    if m {
                        any = true;
                    }
                    mask.push(m);
                }
                return if any { Ok(Some(mask)) } else { Ok(None) };
            }
            // Promoted column (actor, repo, org, etc.)
            if let SqlExpr::CmpStr {
                op: CmpOp::Eq,
                val,
                ..
            } = expr
            {
                if let Some(bd) = &obj.bloom_dir {
                    if let Some((tok, _)) = bd.get_blooms(obj.data, b, col) {
                        if !bloom_may_contain(tok, xxh64(val.as_bytes())) {
                            return Ok(None);
                        }
                    } else {
                        return Ok(None);
                    }
                }
            }
            let Some(cr) = obj.entries[b].col_ranges.get(col.as_str()).copied() else {
                return Ok(None);
            };
            if let SqlExpr::CmpStr { op: CmpOp::Eq, val, .. } = expr {
                if let Some(hits) = obj.line_term_rows(b, cr, val.as_bytes()) {
                    let mut mask = vec![false; rows];
                    for row in hits? {
                        mask[row] = true;
                    }
                    return Ok(mask.iter().any(|&hit| hit).then_some(mask));
                }
            }
            let mut scratch = Vec::new();
            let raw = obj.column(b, cr, &mut scratch)?;
            let mask = eval_column_predicate_mask(raw, rows, expr, zdec)?;
            if mask.iter().any(|&x| x) {
                Ok(Some(mask))
            } else {
                Ok(None)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct SqlQueryResult {
    pub sql: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub matched_rows: u64,
    pub scanned_blocks: usize,
    pub wall_ms: f64,
    pub cpu_s: f64,
}

impl SqlQueryResult {
    pub fn to_json(&self) -> String {
        let cols_json: Vec<String> = self.columns.iter().map(|c| format!("{:?}", c)).collect();
        let mut rows_json = Vec::with_capacity(self.rows.len());
        for r in &self.rows {
            let cells: Vec<String> = r.iter().map(|v| format!("{:?}", v)).collect();
            rows_json.push(format!("[{}]", cells.join(",")));
        }
        format!(
            "{{\"sql\":{:?},\"matched_rows\":{},\"scanned_blocks\":{},\"wall_ms\":{:.4},\"cpu_s\":{:.6},\"columns\":[{}],\"rows\":[{}]}}",
            self.sql,
            self.matched_rows,
            self.scanned_blocks,
            self.wall_ms,
            self.cpu_s,
            cols_json.join(","),
            rows_json.join(",")
        )
    }
}

pub(super) fn extract_equality_filter(expr: &Option<SqlExpr>, target_col: &str) -> Option<String> {
    let Some(e) = expr else {
        return None;
    };
    match e {
        SqlExpr::CmpStr {
            col,
            op: CmpOp::Eq,
            val,
        } if col == target_col => Some(val.clone()),
        SqlExpr::And(list) => {
            for item in list {
                if let SqlExpr::CmpStr {
                    col,
                    op: CmpOp::Eq,
                    val,
                } = item
                {
                    if col == target_col {
                        return Some(val.clone());
                    }
                }
            }
            None
        }
        _ => None,
    }
}

pub(super) fn eval_field_for_block_rows(
    col: &str,
    b: usize,
    obj: &mut TslogObject<'_>,
    zdec: &mut BlockDecoder,
) -> Result<Vec<String>, String> {
    let rows = obj.entries[b].count;
    if col == "type" {
        return Ok(vec![obj.entries[b].type_label.clone(); rows]);
    }
    if col.starts_with("$.") {
        let raw_vec = project_json_path_vec(col, b, obj, zdec)?;
        return Ok(raw_vec
            .into_iter()
            .map(|v| unquote_json_scalar(&v))
            .collect());
    }
    let Some(cr) = obj.entries[b].col_ranges.get(col).copied() else {
        return Ok(vec![String::new(); rows]);
    };
    let mut scratch = Vec::new();
    let raw = obj.column(b, cr, &mut scratch)?;
    let vals = decode_any_column(raw, rows, zdec)?;
    Ok(vals
        .into_iter()
        .map(|v| String::from_utf8_lossy(&v).into_owned())
        .collect())
}

pub fn run_sql_query(
    store_or_obj: &Path,
    sql_str: &str,
    only_1d: bool,
) -> Result<SqlQueryResult, String> {
    let c0 = cpu_seconds();
    let t0 = Instant::now();
    let plan = parse_sql_query(sql_str)?;
    let objs = load_store_objects(store_or_obj, only_1d)?;

    // Check if ORDER BY is BM25 / VECTOR_SIM / HYBRID ranking
    match &plan.order_by {
        OrderBySpec::Bm25Desc(q) | OrderBySpec::VectorSimDesc(q) | OrderBySpec::HybridDesc(q) => {
            let tf = extract_equality_filter(&plan.filter, "type");
            let rf = extract_equality_filter(&plan.filter, "repo");
            let hits = match &plan.order_by {
                OrderBySpec::Bm25Desc(_) => {
                    run_bm25_query(&objs, q, plan.limit, tf.as_deref(), rf.as_deref())?.hits
                }
                OrderBySpec::VectorSimDesc(_) => {
                    run_vector_search(&objs, q, plan.limit, 8, tf.as_deref(), rf.as_deref())?.hits
                }
                OrderBySpec::HybridDesc(_) => {
                    run_hybrid_search(&objs, q, plan.limit, 8, tf.as_deref(), rf.as_deref())?.hits
                }
                _ => unreachable!(),
            };
            let mut cols = Vec::new();
            for s in &plan.select {
                match s {
                    SelectItem::CountStar => cols.push("count".to_string()),
                    SelectItem::Score => cols.push("_score".to_string()),
                    SelectItem::Field(f) => cols.push(f.clone()),
                }
            }
            let mut out_rows = Vec::with_capacity(hits.len());
            let mut projections: HashMap<(usize, usize, String), Vec<String>> = HashMap::new();
            let mut zdec = BlockDecoder::new();
            for h in &hits {
                let mut r = Vec::with_capacity(plan.select.len());
                for s in &plan.select {
                    match s {
                        SelectItem::Score => r.push(format!("{:.5}", h.score)),
                        SelectItem::Field(f) => {
                            let key = (h.obj_idx, h.block_idx, f.clone());
                            if !projections.contains_key(&key) {
                                let data = MmapBytes::open(&objs[h.obj_idx].path)?;
                                let mut obj = TslogObject::open(&data, &mut zdec)?;
                                let values = eval_field_for_block_rows(f, h.block_idx, &mut obj, &mut zdec)?;
                                projections.insert(key.clone(), values);
                            }
                            r.push(projections[&key].get(h.row_idx).cloned().unwrap_or_default());
                        }
                        SelectItem::CountStar => r.push("1".to_string()),
                    }
                }
                out_rows.push(r);
            }
            return Ok(SqlQueryResult {
                sql: sql_str.to_string(),
                columns: cols,
                matched_rows: out_rows.len() as u64,
                scanned_blocks: objs.len(),
                rows: out_rows,
                wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cpu_s: (cpu_seconds() - c0).max(0.0),
            });
        }
        _ => {}
    }

    let mut zdec = BlockDecoder::new();
    let mut matched_rows = 0u64;
    let mut scanned_blocks = 0usize;
    let mut group_counts: HashMap<String, u64> = HashMap::new();
    let mut projected_rows: Vec<Vec<String>> = Vec::new();

    let is_count_only =
        plan.group_by.is_none() && plan.select.len() == 1 && matches!(plan.select[0], SelectItem::CountStar);

    for (seg_idx, meta) in objs.iter().enumerate() {
        let tomb = TombstoneIndex::load_or_default(&meta.path);
        let has_tomb = tomb.total_tombstoned > 0;
        let data = MmapBytes::open(&meta.path)?;
        let mut obj = TslogObject::open(&data, &mut zdec)?;

        for b in 0..obj.entries.len() {
            let rows = obj.entries[b].count;
            let mask_opt = if let Some(expr) = &plan.filter {
                let Some(m) = eval_sql_expr_on_block(expr, b, &mut obj, &mut zdec)? else {
                    continue;
                };
                Some(m)
            } else {
                None
            };

            scanned_blocks += 1;

            if is_count_only {
                if let Some(m) = &mask_opt {
                    for (r, &hit) in m.iter().enumerate() {
                        if hit && (!has_tomb || !tomb.is_tombstoned(seg_idx as u32, b as u32, r as u32)) {
                            matched_rows += 1;
                        }
                    }
                } else if !has_tomb {
                    matched_rows += rows as u64;
                } else {
                    for r in 0..rows {
                        if !tomb.is_tombstoned(seg_idx as u32, b as u32, r as u32) {
                            matched_rows += 1;
                        }
                    }
                }
                continue;
            }

            if let Some(gcol) = &plan.group_by {
                let gvals = eval_field_for_block_rows(gcol, b, &mut obj, &mut zdec)?;
                for r in 0..rows {
                    if let Some(m) = &mask_opt {
                        if !m[r] {
                            continue;
                        }
                    }
                    if has_tomb && tomb.is_tombstoned(seg_idx as u32, b as u32, r as u32) {
                        continue;
                    }
                    matched_rows += 1;
                    let key = &gvals[r];
                    if !key.is_empty() && key != "null" {
                        *group_counts.entry(key.clone()).or_insert(0) += 1;
                    }
                }
                continue;
            }

            // Tabular SELECT projection
            let mut col_vecs: Vec<Vec<String>> = Vec::with_capacity(plan.select.len());
            for item in &plan.select {
                match item {
                    SelectItem::Field(f) => {
                        col_vecs.push(eval_field_for_block_rows(f, b, &mut obj, &mut zdec)?);
                    }
                    SelectItem::CountStar | SelectItem::Score => {
                        col_vecs.push(Vec::new());
                    }
                }
            }
            for r in 0..rows {
                if let Some(m) = &mask_opt {
                    if !m[r] {
                        continue;
                    }
                }
                if has_tomb && tomb.is_tombstoned(seg_idx as u32, b as u32, r as u32) {
                    continue;
                }
                matched_rows += 1;
                if projected_rows.len() < plan.limit {
                    let mut row_cells = Vec::with_capacity(plan.select.len());
                    for (ci, item) in plan.select.iter().enumerate() {
                        match item {
                            SelectItem::Field(_) => row_cells.push(col_vecs[ci][r].clone()),
                            SelectItem::CountStar => row_cells.push("1".to_string()),
                            SelectItem::Score => row_cells.push("0.0".to_string()),
                        }
                    }
                    projected_rows.push(row_cells);
                }
            }
        }
    }

    let mut columns = Vec::new();
    for s in &plan.select {
        match s {
            SelectItem::CountStar => columns.push("count".to_string()),
            SelectItem::Score => columns.push("_score".to_string()),
            SelectItem::Field(f) => columns.push(f.clone()),
        }
    }

    let out_rows = if is_count_only {
        vec![vec![matched_rows.to_string()]]
    } else if plan.group_by.is_some() {
        let mut pairs: Vec<(String, u64)> = group_counts.into_iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(plan.limit);
        pairs
            .into_iter()
            .map(|(k, c)| vec![k, c.to_string()])
            .collect()
    } else {
        projected_rows
    };

    Ok(SqlQueryResult {
        sql: sql_str.to_string(),
        columns,
        rows: out_rows,
        matched_rows,
        scanned_blocks,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        cpu_s: (cpu_seconds() - c0).max(0.0),
    })
}

// ---- Turbopuffer-Compatible JSON Filter & Query Planner ---------------------

pub fn parse_tpuf_filter_val(val: &JsonVal) -> Option<SqlExpr> {
    let JsonVal::Arr(arr) = val else {
        return None;
    };
    if arr.len() < 2 {
        return None;
    }
    let first = arr[0].as_str().unwrap_or("");
    if first.eq_ignore_ascii_case("And") {
        if let Some(JsonVal::Arr(children)) = arr.get(1) {
            let list: Vec<SqlExpr> = children.iter().filter_map(parse_tpuf_filter_val).collect();
            return Some(SqlExpr::And(list));
        }
        let list: Vec<SqlExpr> = arr[1..].iter().filter_map(parse_tpuf_filter_val).collect();
        return Some(SqlExpr::And(list));
    }
    if first.eq_ignore_ascii_case("Or") {
        if let Some(JsonVal::Arr(children)) = arr.get(1) {
            let list: Vec<SqlExpr> = children.iter().filter_map(parse_tpuf_filter_val).collect();
            return Some(SqlExpr::Or(list));
        }
        let list: Vec<SqlExpr> = arr[1..].iter().filter_map(parse_tpuf_filter_val).collect();
        return Some(SqlExpr::Or(list));
    }
    if first.eq_ignore_ascii_case("Not") {
        let inner = parse_tpuf_filter_val(&arr[1])?;
        return Some(SqlExpr::Not(Box::new(inner)));
    }
    if arr.len() >= 3 {
        let col = first.to_string();
        let op_str = arr[1].as_str().unwrap_or("Eq");
        let rhs = &arr[2];
        if op_str.eq_ignore_ascii_case("In") {
            if let JsonVal::Arr(items) = rhs {
                let vals = items
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect();
                return Some(SqlExpr::InList { col, vals });
            }
        }
        if op_str.eq_ignore_ascii_case("Glob") || op_str.eq_ignore_ascii_case("Like") {
            let pat = rhs.as_str().unwrap_or("").replace('*', "%");
            return Some(SqlExpr::Like { col, pattern: pat });
        }
        if op_str.eq_ignore_ascii_case("Regex") || op_str == "~" {
            let pat = rhs.as_str().unwrap_or("").to_string();
            return Some(SqlExpr::Regex { col, pattern: pat });
        }
        let op = match op_str {
            "Eq" | "=" | "==" => CmpOp::Eq,
            "NotEq" | "!=" => CmpOp::Ne,
            "Gt" | ">" => CmpOp::Gt,
            "Gte" | ">=" => CmpOp::Ge,
            "Lt" | "<" => CmpOp::Lt,
            "Lte" | "<=" => CmpOp::Le,
            _ => CmpOp::Eq,
        };
        if let Some(s) = rhs.as_str() {
            return Some(SqlExpr::CmpStr {
                col,
                op,
                val: s.to_string(),
            });
        }
        if let Some(n) = rhs.as_i64() {
            return Some(SqlExpr::CmpNum {
                col,
                op,
                val: n as f64,
            });
        }
    }
    None
}

pub(super) fn parse_f32_array_from_raw(raw_json: &str, key: &str) -> Option<Vec<f32>> {
    let idx = raw_json.find(key)?;
    let rest = &raw_json[idx + key.len()..];
    let lb = rest.find('[')?;
    let after_lb = &rest[lb + 1..];
    // Find matching ']' for 1D float array
    let rb = after_lb.find(']')?;
    let inner = &after_lb[..rb];
    let mut vec = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = t.parse::<f32>() {
            vec.push(v);
        } else {
            return None;
        }
    }
    if vec.is_empty() {
        None
    } else {
        Some(vec)
    }
}

pub fn run_tpuf_query(store_or_ns: &Path, json_str: &str) -> Result<String, String> {
    let t0 = Instant::now();
    let mut pos = 0usize;
    let jval = parse_json_val(json_str.as_bytes(), &mut pos)?;
    let root = jval.as_obj().ok_or("tpuf query must be a JSON object")?;

    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_i64())
        .unwrap_or(10)
        .max(1) as usize;
    let filter_expr = root.get("filters").and_then(parse_tpuf_filter_val);

    // Check if target is a BYOV namespace directory
    let byov_file = store_or_ns.join("namespace.byov");
    if byov_file.exists() {
        let ns = ByovNamespaceStore::open_or_create(store_or_ns, 0)?;
        let q_vec_opt = parse_f32_array_from_raw(json_str, "\"ANN\"")
            .or_else(|| parse_f32_array_from_raw(json_str, "\"vector\""));
        let bm25_q_opt = root
            .get("rank_by")
            .and_then(|r| match r {
                JsonVal::Arr(a) if a.len() >= 3 => a[2].as_str().map(|s| s.to_string()),
                _ => None,
            })
            .or_else(|| {
                root.get("query")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            });

        let hits: Vec<(usize, f32)> = if let Some(qv) = q_vec_opt {
            ns.query_ann(&qv, top_k, 8, filter_expr.as_ref())
        } else if let Some(q_str) = bm25_q_opt {
            ns.query_bm25(&q_str, top_k, filter_expr.as_ref())
        } else {
            // Filter-only scan
            let mut out = Vec::new();
            for r in 0..ns.ids.len() {
                if ns.tombstones.is_tombstoned(0, 0, r as u32) {
                    continue;
                }
                if let Some(p) = &filter_expr {
                    if !eval_pred_on_byov_row(p, &ns.ids[r], &ns.texts[r], &ns.attrs[r]) {
                        continue;
                    }
                }
                out.push((r, 1.0f32));
                if out.len() >= top_k {
                    break;
                }
            }
            out
        };

        let mut dist_items = Vec::with_capacity(hits.len());
        for (r, sc) in &hits {
            let id = &ns.ids[*r];
            let text = &ns.texts[*r];
            let mut attr_kvs = Vec::new();
            for (k, v) in &ns.attrs[*r] {
                attr_kvs.push(format!("{:?}:{:?}", k, v));
            }
            dist_items.push(format!(
                "{{\"id\":{:?},\"dist\":{:.5},\"text\":{:?},\"attributes\":{{{}}}}}",
                id,
                sc,
                text,
                attr_kvs.join(",")
            ));
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return Ok(format!(
            "{{\"status\":\"ok\",\"active_rows\":{},\"tombstoned_rows\":{},\"wall_ms\":{:.4},\"data\":[{}]}}",
            ns.active_rows(),
            ns.tombstones.total_tombstoned,
            wall_ms,
            dist_items.join(",")
        ));
    }

    // Otherwise execute over `.tslog` store
    let mut mode = "hybrid";
    let mut query_text = String::new();
    if let Some(JsonVal::Arr(arr)) = root.get("rank_by") {
        if arr.len() >= 3 {
            let m = arr[1].as_str().unwrap_or("BM25");
            if m.eq_ignore_ascii_case("BM25") {
                mode = "bm25";
            } else if m.eq_ignore_ascii_case("ANN") || m.eq_ignore_ascii_case("VECTOR") {
                mode = "vector";
            } else {
                mode = "hybrid";
            }
            query_text = arr[2].as_str().unwrap_or("").to_string();
        }
    }
    if query_text.is_empty() {
        query_text = root
            .get("query")
            .and_then(|v| v.as_str())
            .unwrap_or("clickhouse")
            .to_string();
    }

    let objs = load_store_objects(store_or_ns, true)?;
    let tf = extract_equality_filter(&filter_expr, "type");
    let rf = extract_equality_filter(&filter_expr, "repo");
    let hits = match mode {
        "bm25" => run_bm25_query(&objs, &query_text, top_k, tf.as_deref(), rf.as_deref())?.hits,
        "vector" => {
            run_vector_search(&objs, &query_text, top_k, 8, tf.as_deref(), rf.as_deref())?.hits
        }
        _ => run_hybrid_search(&objs, &query_text, top_k, 8, tf.as_deref(), rf.as_deref())?.hits,
    };
    let mut items = Vec::with_capacity(hits.len());
    for h in &hits {
        items.push(format!(
            "{{\"id\":\"{}:{}:{}\",\"score\":{:.5},\"type\":{:?},\"repo\":{:?},\"actor\":{:?}}}",
            h.obj_idx, h.block_idx, h.row_idx, h.score, h.type_label, h.repo, h.actor
        ));
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(format!(
        "{{\"status\":\"ok\",\"mode\":{:?},\"wall_ms\":{:.4},\"data\":[{}]}}",
        mode,
        wall_ms,
        items.join(",")
    ))
}

pub fn parse_tpuf_upsert_json(json_str: &str) -> Result<Vec<ByovRecordInput>, String> {
    let mut pos = 0usize;
    let val = parse_json_val(json_str.as_bytes(), &mut pos)?;
    let root = val.as_obj().ok_or("upsert payload must be JSON object")?;
    let Some(JsonVal::Arr(upserts)) = root.get("upserts").or_else(|| root.get("rows")) else {
        return Err("missing 'upserts' or 'rows' array in upsert payload".into());
    };

    // Also extract float vectors from raw JSON per item if present
    let mut raw_vecs: Vec<Option<Vec<f32>>> = Vec::new();
    let mut search_from = 0usize;
    while let Some(vpos) = json_str[search_from..].find("\"vector\"") {
        let abs = search_from + vpos;
        let sub = &json_str[abs..];
        let v = parse_f32_array_from_raw(sub, "\"vector\"");
        raw_vecs.push(v);
        search_from = abs + 8;
    }

    let mut out = Vec::with_capacity(upserts.len());
    for (idx, item) in upserts.iter().enumerate() {
        let Some(obj) = item.as_obj() else {
            continue;
        };
        let id = obj
            .get("id")
            .and_then(|v| match v {
                JsonVal::Str(s) => Some(s.clone()),
                JsonVal::Num(n, _, _) => Some(n.to_string()),
                _ => None,
            })
            .unwrap_or_else(|| idx.to_string());
        let mut text = obj
            .get("text")
            .or_else(|| obj.get("_msg"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut attributes = HashMap::new();
        if let Some(JsonVal::Obj(attrs)) = obj.get("attributes") {
            for (k, v) in attrs {
                let sv = match v {
                    JsonVal::Str(s) => s.clone(),
                    JsonVal::Num(n, _, _) => n.to_string(),
                    JsonVal::Bool(b) => b.to_string(),
                    _ => String::new(),
                };
                if text.is_empty() && (k == "text" || k == "body" || k == "title") {
                    text = sv.clone();
                }
                attributes.insert(k.clone(), sv);
            }
        }
        let vector = raw_vecs.get(idx).cloned().flatten();
        out.push(ByovRecordInput {
            id,
            vector,
            text,
            attributes,
        });
    }
    Ok(out)
}

// ============================================================================
// GAP 4: Multi-Threaded HTTP/1.1 Server (`serve`)
// ============================================================================

pub struct ServerState {
    pub store_dir: PathBuf,
    pub ns_root: PathBuf,
    pub range_cache: RangeCache,
    pub namespaces: Mutex<HashMap<String, ByovNamespaceStore>>,
    pub requests_served: AtomicU64,
}

impl ServerState {
    pub fn new(store_dir: &Path) -> Result<Arc<Self>, String> {
        let ns_root = store_dir.join("namespaces");
        let cache_dir = store_dir.join("range_cache");
        fs::create_dir_all(&ns_root).map_err(|e| e.to_string())?;
        let range_cache = RangeCache::new(&cache_dir, 64 << 20)?;
        Ok(Arc::new(Self {
            store_dir: store_dir.to_path_buf(),
            ns_root,
            range_cache,
            namespaces: Mutex::new(HashMap::new()),
            requests_served: AtomicU64::new(0),
        }))
    }
}

pub fn handle_http_request(state: &Arc<ServerState>, mut stream: TcpStream) {
    let mut buf = vec![0u8; 65536];
    let mut total_read = 0usize;
    let mut header_end = None;
    let mut content_len = 0usize;

    loop {
        match stream.read(&mut buf[total_read..]) {
            Ok(0) => break,
            Ok(n) => {
                total_read += n;
                if header_end.is_none() {
                    if let Some(pos) = buf[..total_read]
                        .windows(4)
                        .position(|w| w == b"\r\n\r\n")
                    {
                        let hend = pos + 4;
                        header_end = Some(hend);
                        let hdr_str = String::from_utf8_lossy(&buf[..hend]);
                        for line in hdr_str.lines() {
                            let lower = line.to_ascii_lowercase();
                            if let Some(rest) = lower.strip_prefix("content-length:") {
                                content_len = rest.trim().parse::<usize>().unwrap_or(0);
                            }
                        }
                        if hend + content_len > buf.len() {
                            buf.resize(hend + content_len + 1024, 0u8);
                        }
                    }
                }
                if let Some(hend) = header_end {
                    if total_read >= hend + content_len {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }

    let Some(hend) = header_end else {
        return;
    };
    state.requests_served.fetch_add(1, AtomicOrdering::Relaxed);
    let hdr_str = String::from_utf8_lossy(&buf[..hend]);
    let first_line = hdr_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");
    let body_bytes = &buf[hend..total_read.min(hend + content_len)];
    let body_str = String::from_utf8_lossy(body_bytes);

    let (status, resp_json) = dispatch_http_route(state, method, path, &body_str);
    let http_resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        resp_json.len(),
        resp_json
    );
    let _ = stream.write_all(http_resp.as_bytes());
    let _ = stream.flush();
}

pub(super) fn dispatch_http_route(
    state: &Arc<ServerState>,
    method: &str,
    path: &str,
    body: &str,
) -> (&'static str, String) {
    if method == "GET" && path == "/v1/stats" {
        let reqs = state.requests_served.load(AtomicOrdering::Relaxed);
        let ns_guard = state.namespaces.lock().unwrap();
        let mut active = 0usize;
        let mut tomb = 0usize;
        for ns in ns_guard.values() {
            active += ns.active_rows();
            tomb += ns.tombstones.total_tombstoned;
        }
        let body = format!(
            "{{\"status\":\"ok\",\"requests_served\":{},\"ns_active_rows\":{},\"ns_tombstoned_rows\":{},\"range_cache\":{}}}",
            reqs,
            active,
            tomb,
            state.range_cache.stats_json()
        );
        return ("200 OK", body);
    }

    if method == "POST" && path == "/v1/sql" {
        let mut sql_str = body.trim().to_string();
        if sql_str.starts_with('{') {
            let mut pos = 0usize;
            if let Ok(j) = parse_json_val(sql_str.as_bytes(), &mut pos) {
                if let Some(s) = j.as_obj().and_then(|o| o.get("sql")).and_then(|v| v.as_str()) {
                    sql_str = s.to_string();
                }
            }
        }
        // Populate range cache header check for first object in store
        if let Ok(objs) = load_store_objects(&state.store_dir, true) {
            if let Some(first) = objs.first() {
                let len = (first.size as usize).min(4096);
                let _ = state.range_cache.get_or_fetch(&first.path, 0, len);
            }
        }
        match run_sql_query(&state.store_dir, &sql_str, true) {
            Ok(res) => return ("200 OK", res.to_json()),
            Err(e) => return ("400 Bad Request", format!("{{\"error\":{:?}}}", e)),
        }
    }

    if method == "POST" && path.starts_with("/v1/namespaces/") {
        let rest = &path["/v1/namespaces/".len()..];
        if let Some(ns_name) = rest.strip_suffix("/upsert") {
            let records = match parse_tpuf_upsert_json(body) {
                Ok(r) => r,
                Err(e) => return ("400 Bad Request", format!("{{\"error\":{:?}}}", e)),
            };
            let mut guard = state.namespaces.lock().unwrap();
            let ns_dir = state.ns_root.join(ns_name);
            let ns = match guard.entry(ns_name.to_string()) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    match ByovNamespaceStore::open_or_create(&ns_dir, 0) {
                        Ok(s) => v.insert(s),
                        Err(e) => return ("500 Internal Server Error", format!("{{\"error\":{:?}}}", e)),
                    }
                }
            };
            match ns.upsert_batch(records, None) {
                Ok((ins, upd)) => {
                    return (
                        "200 OK",
                        format!(
                            "{{\"status\":\"ok\",\"namespace\":{:?},\"inserted\":{},\"updated_tombstones\":{},\"active_rows\":{},\"tombstoned_rows\":{}}}",
                            ns_name,
                            ins,
                            upd,
                            ns.active_rows(),
                            ns.tombstones.total_tombstoned
                        ),
                    );
                }
                Err(e) => return ("500 Internal Server Error", format!("{{\"error\":{:?}}}", e)),
            }
        }
        if let Some(ns_name) = rest.strip_suffix("/query") {
            let ns_dir = state.ns_root.join(ns_name);
            let target_dir = if ns_dir.join("namespace.byov").exists() {
                ns_dir
            } else {
                state.store_dir.clone()
            };
            match run_tpuf_query(&target_dir, body) {
                Ok(resp) => return ("200 OK", resp),
                Err(e) => return ("400 Bad Request", format!("{{\"error\":{:?}}}", e)),
            }
        }
    }

    ("404 Not Found", "{\"error\":\"route not found\"}".to_string())
}

pub fn run_http_server(store_dir: &Path, port: u16, max_requests: Option<usize>) -> Result<(), String> {
    let state = ServerState::new(store_dir)?;
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).map_err(|e| e.to_string())?;
    println!("tslog_native HTTP server listening on http://{}", addr);
    let mut count = 0usize;
    for stream_res in listener.incoming() {
        let Ok(stream) = stream_res else {
            continue;
        };
        let st = state.clone();
        if max_requests.is_some() {
            handle_http_request(&st, stream);
            count += 1;
            if Some(count) == max_requests {
                break;
            }
        } else {
            std::thread::spawn(move || {
                handle_http_request(&st, stream);
            });
        }
    }
    Ok(())
}

// ============================================================================
// Verification, HTTP Self-Test & Full Product Benchmark Suite
// ============================================================================

pub(super) fn http_post_or_get(port: u16, method: &str, path: &str, body: &str) -> Result<String, String> {
    let mut stream = TcpStream::connect(format!("127.0.0.1:{}", port)).map_err(|e| e.to_string())?;
    let req = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        method,
        path,
        port,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    if let Some(idx) = resp.find("\r\n\r\n") {
        Ok(resp[idx + 4..].to_string())
    } else {
        Ok(resp)
    }
}

pub fn run_full_product_benchmark(out_json_path: &Path, runs: usize) -> Result<(), String> {
    // 1. Model2Vec .safetensors + tokenizer.json zero-copy mmap benchmark
    let m2v_dir = Path::new("/tmp/rust-native-exp4/model2vec_bundle");
    let (st_path, tok_path, vocab_sz, dim) = init_model2vec_bundle(m2v_dir)?;
    let st_bytes = fs::metadata(&st_path).map_err(|e| e.to_string())?.len();
    let tok_bytes = fs::metadata(&tok_path).map_err(|e| e.to_string())?.len();
    let weights = Model2VecWeights::load_dir(m2v_dir)?;

    let sample_texts = [
        b"clickhouse database query execution engine columnar compression".as_slice(),
        b"flutter crash on android surface view null pointer exception".as_slice(),
        b"bump dependencies to fix security vulnerability CVE-2026-1024".as_slice(),
        b"memory leak in connection pool buffer allocation under high load".as_slice(),
    ];
    let n_embed_iters = 50_000usize;
    let t0_m2v = Instant::now();
    let mut checksum = 0i64;
    for i in 0..n_embed_iters {
        let v = weights.embed_i8_128(sample_texts[i & 3]);
        checksum += v[0] as i64;
    }
    let m2v_wall_ms = t0_m2v.elapsed().as_secs_f64() * 1000.0;
    let m2v_strings_per_sec = (n_embed_iters as f64) / (m2v_wall_ms / 1000.0);
    println!(
        "[1. Model2Vec .safetensors] vocab={} dim={} safetensors={} B tokenizer={} B | {} embeds in {:.2} ms ({:.0} strings/sec, csum={})",
        vocab_sz, dim, st_bytes, tok_bytes, n_embed_iters, m2v_wall_ms, m2v_strings_per_sec, checksum
    );

    // 2. BYOV 384D Upsert (10,000 vectors) + 500 Tombstone Updates/Deletes + Filtered ANN Query
    let byov_dir = Path::new("/tmp/rust-native-exp4/byov_384d_bench");
    if byov_dir.exists() {
        let _ = fs::remove_dir_all(byov_dir);
    }
    let mut byov = ByovNamespaceStore::open_or_create(byov_dir, 384)?;
    let n_vecs = 10_000usize;
    let vec_dim = 384usize;
    let mut batch = Vec::with_capacity(n_vecs);
    let langs = ["rust", "go", "python", "typescript"];
    for i in 0..n_vecs {
        let mut v = vec![0.0f32; vec_dim];
        let base = ((i % 64) as f32) * 0.05;
        for d in 0..vec_dim {
            v[d] = ((d as f32 * 0.13 + base).sin()) * 0.8 + ((i as f32 * 0.017 + d as f32).cos()) * 0.2;
        }
        let mut attrs = HashMap::new();
        attrs.insert("lang".to_string(), langs[i & 3].to_string());
        attrs.insert("version".to_string(), "v1".to_string());
        batch.push(ByovRecordInput {
            id: format!("doc_{}", i),
            vector: Some(v),
            text: format!("function handler_{} in {} service module", i, langs[i & 3]),
            attributes: attrs,
        });
    }
    let t0_up = Instant::now();
    let (ins_count, _) = byov.upsert_batch(batch, None)?;
    let upsert_10k_ms = t0_up.elapsed().as_secs_f64() * 1000.0;
    let upsert_vecs_per_sec = (n_vecs as f64) / (upsert_10k_ms / 1000.0);

    // Upsert 300 existing IDs (updating version -> "v2") and delete 200 IDs (total 500 tombstones)
    let mut updates = Vec::with_capacity(300);
    for i in 0..300 {
        let mut v = vec![0.5f32; vec_dim];
        v[0] = 1.0;
        let mut attrs = HashMap::new();
        attrs.insert("lang".to_string(), "rust".to_string());
        attrs.insert("version".to_string(), "v2".to_string());
        updates.push(ByovRecordInput {
            id: format!("doc_{}", i),
            vector: Some(v),
            text: format!("updated handler_{} v2", i),
            attributes: attrs,
        });
    }
    let t0_tomb = Instant::now();
    let (_, upd_count) = byov.upsert_batch(updates, None)?;
    let del_ids: Vec<String> = (300..500).map(|i| format!("doc_{}", i)).collect();
    let del_count = byov.delete_ids(&del_ids)?;
    let tomb_update_ms = t0_tomb.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(ins_count, 10_000);
    assert_eq!(upd_count, 300);
    assert_eq!(del_count, 200);
    assert_eq!(byov.tombstones.total_tombstoned, 500);
    assert_eq!(byov.active_rows(), 9_800);

    // Verify tombstone masking: none of deleted doc_300..doc_500 or old v1 of doc_0..doc_300 can appear!
    let mut q_vec = vec![0.5f32; vec_dim];
    q_vec[0] = 1.0;
    let filter_rust = SqlExpr::CmpStr {
        col: "lang".to_string(),
        op: CmpOp::Eq,
        val: "rust".to_string(),
    };
    let mut ann_times = Vec::new();
    let mut ann_hits = Vec::new();
    for _ in 0..runs {
        let t_q = Instant::now();
        ann_hits = byov.query_ann(&q_vec, 10, 8, Some(&filter_rust));
        ann_times.push(t_q.elapsed().as_secs_f64() * 1000.0);
    }
    ann_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ann_med_ms = ann_times[runs / 2];
    for &(row_idx, _) in &ann_hits {
        assert!(!byov.tombstones.is_tombstoned(0, 0, row_idx as u32));
        let id_str = &byov.ids[row_idx];
        if let Some(num) = id_str.strip_prefix("doc_").and_then(|s| s.parse::<usize>().ok()) {
            assert!(!(300..500).contains(&num), "deleted id returned!");
            if num < 300 {
                assert_eq!(byov.attrs[row_idx].get("version").map(|s| s.as_str()), Some("v2"));
            }
        }
    }
    let byov_bytes = fs::metadata(byov_dir.join("namespace.byov"))
        .map_err(|e| e.to_string())?
        .len();
    let tomb_bytes = fs::metadata(byov_dir.join("namespace.byov.tomb"))
        .map_err(|e| e.to_string())?
        .len();
    println!(
        "[2. BYOV 384D + Tombstones] 10k upsert={:.2}ms ({:.0} vecs/s) | 500 tombstones={:.2}ms (active={}, tomb={}) | filtered ANN top-10={:.3}ms | .byov={:.2} MB .tomb={} KB",
        upsert_10k_ms,
        upsert_vecs_per_sec,
        tomb_update_ms,
        byov.active_rows(),
        byov.tombstones.total_tombstoned,
        ann_med_ms,
        (byov_bytes as f64) / 1e6,
        tomb_bytes / 1024
    );

    // 3. Benchmark SQL Queries on 12-13 and 16-17
    let stores = [
        ("12-13", "/tmp/rust-native-exp4/planned-h12-12-13"),
        ("16-17", "/tmp/rust-native-exp4/planned-h12-16-17"),
    ];
    let sql_queries = [
        (
            "sql_q1_group_watch_repo",
            "SELECT repo, COUNT(*) FROM logs WHERE type = 'WatchEvent' GROUP BY repo ORDER BY count DESC LIMIT 10",
        ),
        (
            "sql_q2_pr_lang_flutter_like",
            "SELECT $.payload.pull_request.base.repo.language, COUNT(*) FROM logs WHERE type = 'PullRequestEvent' AND repo LIKE '%flutter%' GROUP BY $.payload.pull_request.base.repo.language LIMIT 10",
        ),
        (
            "sql_q3_push_size_gt_5",
            "SELECT COUNT(*) FROM logs WHERE type = 'PushEvent' AND $.payload.size > 5",
        ),
        (
            "sql_q4_hybrid_issue_comment",
            "SELECT repo, _score FROM logs WHERE type = 'IssueCommentEvent' ORDER BY HYBRID('clickhouse database') DESC LIMIT 5",
        ),
    ];

    let mut sql_json_entries = Vec::new();
    for (s_label, s_dir) in stores {
        println!("=== SQL Benchmarks on Store {} ({}) ===", s_label, s_dir);
        for (q_id, q_sql) in sql_queries {
            // Warmup
            let _ = run_sql_query(Path::new(s_dir), q_sql, true)?;
            let mut times = Vec::new();
            let mut last_res = None;
            for _ in 0..runs {
                let r = run_sql_query(Path::new(s_dir), q_sql, true)?;
                times.push((r.wall_ms, r.cpu_s));
                last_res = Some(r);
            }
            times.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let med = times[runs / 2];
            let res = last_res.unwrap();
            let first_row = res
                .rows
                .first()
                .map(|r| r.join(":"))
                .unwrap_or_else(|| "none".to_string());
            println!(
                "  {:28} | wall={:7.3}ms cpu={:7.4}s | matched={} blks={} top={}",
                q_id, med.0, med.1, res.matched_rows, res.scanned_blocks, first_row
            );
            sql_json_entries.push(format!(
                "    {{\n      \"store\": {:?},\n      \"query_id\": {:?},\n      \"sql\": {:?},\n      \"median_wall_ms\": {:.4},\n      \"median_cpu_s\": {:.6},\n      \"matched_rows\": {},\n      \"scanned_blocks\": {},\n      \"top_row\": {:?}\n    }}",
                s_label, q_id, q_sql, med.0, med.1, res.matched_rows, res.scanned_blocks, first_row
            ));
        }
    }

    // 4. Live HTTP/1.1 Server Self-Test (`POST /v1/sql`, `POST /v1/namespaces/code/upsert`, `POST /v1/namespaces/code/query`, `GET /v1/stats`)
    let port = 18942u16;
    let srv_store = PathBuf::from("/tmp/rust-native-exp4/planned-h12-12-13");
    let srv_handle = std::thread::spawn(move || {
        let _ = run_http_server(&srv_store, port, Some(4));
    });
    std::thread::sleep(std::time::Duration::from_millis(40));

    let t0_http = Instant::now();
    let sql_resp = http_post_or_get(
        port,
        "POST",
        "/v1/sql",
        "{\"sql\":\"SELECT repo, COUNT(*) FROM logs WHERE type = 'WatchEvent' GROUP BY repo ORDER BY count DESC LIMIT 5\"}",
    )?;
    let upsert_resp = http_post_or_get(
        port,
        "POST",
        "/v1/namespaces/code/upsert",
        "{\"upserts\":[{\"id\":\"fn_1\",\"vector\":[0.9,0.1,0.0,0.0],\"attributes\":{\"lang\":\"rust\",\"text\":\"simd bitpacking decoder\"}},{\"id\":\"fn_2\",\"vector\":[0.1,0.9,0.0,0.0],\"attributes\":{\"lang\":\"go\",\"text\":\"http router handler\"}},{\"id\":\"fn_1\",\"vector\":[0.95,0.05,0.0,0.0],\"attributes\":{\"lang\":\"rust\",\"text\":\"simd bitpacking decoder v2\"}}]}",
    )?;
    let query_resp = http_post_or_get(
        port,
        "POST",
        "/v1/namespaces/code/query",
        "{\"rank_by\":[\"vector\",\"ANN\",[0.95,0.05,0.0,0.0]],\"filters\":[\"lang\",\"Eq\",\"rust\"],\"top_k\":5}",
    )?;
    let stats_resp = http_post_or_get(port, "GET", "/v1/stats", "")?;
    let http_total_ms = t0_http.elapsed().as_secs_f64() * 1000.0;
    let _ = srv_handle.join();

    println!(
        "[4. Live HTTP Server] 4 requests completed in {:.2} ms\n  /v1/sql -> {} bytes\n  /v1/namespaces/code/upsert -> {}\n  /v1/namespaces/code/query -> {}\n  /v1/stats -> {}",
        http_total_ms,
        sql_resp.len(),
        upsert_resp,
        query_resp,
        stats_resp
    );

    let full_json = format!(
        "{{\n  \"model2vec_safetensors\": {{\n    \"vocab_size\": {},\n    \"dim\": {},\n    \"safetensors_bytes\": {},\n    \"tokenizer_bytes\": {},\n    \"embed_count\": {},\n    \"wall_ms\": {:.4},\n    \"strings_per_sec\": {:.1}\n  }},\n  \"byov_384d_tombstones\": {{\n    \"vectors_upserted\": {},\n    \"dim\": {},\n    \"upsert_wall_ms\": {:.4},\n    \"upsert_vecs_per_sec\": {:.1},\n    \"tombstones_applied\": {},\n    \"tombstone_update_ms\": {:.4},\n    \"active_rows\": {},\n    \"filtered_ann_top10_ms\": {:.4},\n    \"byov_bytes\": {},\n    \"tomb_bytes\": {}\n  }},\n  \"sql_benchmarks\": [\n{}\n  ],\n  \"http_server_test\": {{\n    \"total_4req_wall_ms\": {:.4},\n    \"upsert_response\": {},\n    \"query_response\": {},\n    \"stats_response\": {}\n  }}\n}}\n",
        vocab_sz,
        dim,
        st_bytes,
        tok_bytes,
        n_embed_iters,
        m2v_wall_ms,
        m2v_strings_per_sec,
        n_vecs,
        vec_dim,
        upsert_10k_ms,
        upsert_vecs_per_sec,
        byov.tombstones.total_tombstoned,
        tomb_update_ms,
        byov.active_rows(),
        ann_med_ms,
        byov_bytes,
        tomb_bytes,
        sql_json_entries.join(",\n"),
        http_total_ms,
        upsert_resp,
        query_resp,
        stats_resp
    );
    fs::write(out_json_path, full_json).map_err(|e| e.to_string())?;
    println!("Saved full product benchmark results to {}", out_json_path.display());
    Ok(())
}

pub fn try_run_rag_sql_server_cli(args: &[String]) -> Option<Result<(), String>> {
    if args.len() < 2 {
        return None;
    }
    match args[1].as_str() {
        "init-model2vec" => {
            let out_dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/rust-native-exp4/model2vec_bundle"));
            let res = init_model2vec_bundle(&out_dir).and_then(|(st, tok, vs, dim)| {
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
            });
            Some(res)
        }
        "sql" => {
            if args.len() < 4 {
                return Some(Err(format!(
                    "Usage: {} sql <store_or_tslog_path> \"<SQL>\" [--1d-only]",
                    args[0]
                )));
            }
            let path = Path::new(&args[2]);
            let sql_str = &args[3];
            let only_1d = args.iter().any(|a| a == "--1d-only");
            let res = run_sql_query(path, sql_str, only_1d).map(|rep| {
                println!("{}", rep.to_json());
            });
            Some(res)
        }
        "tpuf-query" => {
            if args.len() < 4 {
                return Some(Err(format!(
                    "Usage: {} tpuf-query <store_or_ns_path> '<JSON>'",
                    args[0]
                )));
            }
            let path = Path::new(&args[2]);
            let json_str = &args[3];
            let res = run_tpuf_query(path, json_str).map(|out| {
                println!("{}", out);
            });
            Some(res)
        }
        "serve" => {
            if args.len() < 3 {
                return Some(Err(format!(
                    "Usage: {} serve <store_dir> [--port=8080]",
                    args[0]
                )));
            }
            let store_dir = Path::new(&args[2]);
            let mut port = 8080u16;
            for arg in &args[3..] {
                if let Some(p) = arg.strip_prefix("--port=") {
                    port = p.parse().unwrap_or(8080);
                }
            }
            Some(run_http_server(store_dir, port, None))
        }
        "bench-product" => {
            let out_p = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/rust-native-exp4/full_product_bench.json"));
            Some(run_full_product_benchmark(&out_p, 3))
        }
        _ => None,
    }
}
