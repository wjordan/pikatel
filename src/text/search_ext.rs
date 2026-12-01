use super::xxh64;
use super::platform::{BlockDecoder, cpu_seconds};
use super::catalog::{ObjMeta, load_store_objects};
use super::object::TslogObject;
use super::columns::{decode_any_column, match_column_term};
use super::search_index;
use super::sidecars::{SearchObject, postings_sidecar_path};
use std::{cmp::Ordering, collections::{HashMap, HashSet}, path::{Path, PathBuf}, time::Instant, fs};

#[derive(Clone, Debug)]
pub struct PostingsBuildReport {
    pub obj_path: PathBuf,
    pub sidecar_path: PathBuf,
    pub obj_bytes: u64,
    pub sidecar_bytes: u64,
    pub n_blocks: usize,
    pub n_dicts: usize,
    pub total_rows: u64,
    pub wall_ms: f64,
    pub cpu_s: f64,
}

pub fn build_postings_from_existing_object(object: &Path, output: Option<&Path>) -> Result<PostingsBuildReport, String> {
    let start = Instant::now(); let cpu = cpu_seconds();
    let path = output.map(Path::to_path_buf).unwrap_or_else(|| postings_sidecar_path(object));
    let (index, bytes) = search_index::build(object, &path)?;
    Ok(PostingsBuildReport { obj_path: object.to_path_buf(), sidecar_path: path,
        obj_bytes: fs::metadata(object).map_err(|e| e.to_string())?.len(), sidecar_bytes: bytes,
        n_blocks: index.counts.len(), n_dicts: index.values.len(), total_rows: index.rows(),
        wall_ms: start.elapsed().as_secs_f64() * 1000.0, cpu_s: cpu_seconds() - cpu })
}

pub fn build_postings_for_store(
    store_or_obj: &Path,
    only_1d: bool,
) -> Result<Vec<PostingsBuildReport>, String> {
    let objs = load_store_objects(store_or_obj, only_1d)?;
    let mut reports = Vec::with_capacity(objs.len());
    for meta in &objs {
        reports.push(build_postings_from_existing_object(&meta.path, None)?);
    }
    Ok(reports)
}

// ---- Feature 2: Structure-Aware BM25F Lexical Search (`bm25`) ---------------

#[derive(Clone, Debug)]
pub struct SearchHit {
    pub obj_idx: usize,
    pub block_idx: usize,
    pub row_idx: usize,
    pub score: f32,
    pub bm25_score: f32,
    pub vec_score: f32,
    pub type_label: String,
    pub repo: String,
    pub actor: String,
    pub snippet: String,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct HeapCandidate {
    pub(super) score: f32,
    pub(super) obj_idx: usize,
    pub(super) block_idx: usize,
    pub(super) row_idx: usize,
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.obj_idx == other.obj_idx
            && self.block_idx == other.block_idx
            && self.row_idx == other.row_idx
    }
}
impl Eq for HeapCandidate {}

// Min-heap ordering so `peek()` is the smallest score in top-K
impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.obj_idx.cmp(&self.obj_idx))
            .then_with(|| other.block_idx.cmp(&self.block_idx))
            .then_with(|| other.row_idx.cmp(&self.row_idx))
    }
}

#[derive(Clone, Debug)]
pub struct Bm25QueryReport {
    pub query: String,
    pub total_blocks: usize,
    pub candidate_blocks: usize,
    pub evaluated_blocks: usize,
    pub wand_pruned_blocks: usize,
    pub hits: Vec<SearchHit>,
}

pub fn tokenize_query_terms(query_str: &str) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let bytes = query_str.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i - start >= 2 {
            let mut w = Vec::with_capacity(i - start);
            for &b in &bytes[start..i] {
                w.push(b.to_ascii_lowercase());
            }
            if !out.contains(&w) {
                out.push(w);
            }
        }
    }
    out
}

#[inline]
pub(super) fn count_term_tf_case_insensitive(haystack: &[u8], term_lower: &[u8]) -> f32 {
    if term_lower.is_empty() || haystack.len() < term_lower.len() {
        return 0.0;
    }
    let tlen = term_lower.len();
    let first_lo = term_lower[0];
    let first_hi = first_lo.to_ascii_uppercase();
    let mut tf = 0.0f32;
    let mut i = 0usize;
    let limit = haystack.len() - tlen;
    while i <= limit {
        let c = haystack[i];
        if c == first_lo || c == first_hi {
            let mut matched = true;
            for k in 1..tlen {
                if haystack[i + k].to_ascii_lowercase() != term_lower[k] {
                    matched = false;
                    break;
                }
            }
            if matched {
                let before_ok =
                    i == 0 || !(haystack[i - 1].is_ascii_alphanumeric() || haystack[i - 1] == b'_');
                let after_ok = i + tlen == haystack.len()
                    || !(haystack[i + tlen].is_ascii_alphanumeric() || haystack[i + tlen] == b'_');
                if before_ok && after_ok {
                    tf += 1.0;
                } else {
                    tf += 0.35;
                }
                i += tlen;
                continue;
            }
        }
        i += 1;
    }
    tf
}

#[inline]
pub(super) fn score_text_bm25_terms(text: &[u8], terms: &[Vec<u8>], idfs: &[f32], avgdl: f32) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let k1 = 1.2f32;
    let b = 0.75f32;
    let dl = (text.len() as f32).max(4.0);
    let norm = k1 * (1.0 - b + b * (dl / avgdl.max(8.0)));
    let mut total = 0.0f32;
    for (t_idx, term) in terms.iter().enumerate() {
        let tf = count_term_tf_case_insensitive(text, term);
        if tf > 0.0 {
            total += idfs[t_idx] * (tf * (k1 + 1.0)) / (tf + norm);
        }
    }
    total
}

fn materialize_hits_batch(
    sources: &[SearchObject],
    winners: &[HeapCandidate],
    is_bm25: bool,
    zdec: &mut BlockDecoder,
) -> Result<Vec<SearchHit>, String> {
    let mut hits = vec![
        SearchHit {
            obj_idx: 0,
            block_idx: 0,
            row_idx: 0,
            score: 0.0,
            bm25_score: 0.0,
            vec_score: 0.0,
            type_label: String::new(),
            repo: String::new(),
            actor: String::new(),
            snippet: String::new(),
        };
        winners.len()
    ];
    if winners.is_empty() {
        return Ok(hits);
    }
    let mut scratch = Vec::new();
    for (obj_idx, source) in sources.iter().enumerate() {
        if !winners.iter().any(|w| w.obj_idx == obj_idx) {
            continue;
        }
        let obj = TslogObject::open(&source.data, zdec)?;
        let mut blk_cache: HashMap<usize, (Vec<Vec<u8>>, Vec<Vec<u8>>)> = HashMap::new();
        for (idx, w) in winners.iter().enumerate() {
            if w.obj_idx != obj_idx {
                continue;
            }
            let b = w.block_idx;
            let type_label = obj.entries[b].type_label.clone();
            if !blk_cache.contains_key(&b) {
                let rows = obj.entries[b].count;
                let repos = if let Some(&rcr) = obj.entries[b].col_ranges.get("repo") {
                    let rraw = obj.column(b, rcr, &mut scratch)?;
                    decode_any_column(rraw, rows, zdec)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let actors = if let Some(&acr) = obj.entries[b].col_ranges.get("actor") {
                    let araw = obj.column(b, acr, &mut scratch)?;
                    decode_any_column(araw, rows, zdec)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                blk_cache.insert(b, (repos, actors));
            }
            let (repos, actors) = &blk_cache[&b];
            let repo = repos
                .get(w.row_idx)
                .map(|v| String::from_utf8_lossy(v).into_owned())
                .unwrap_or_default();
            let actor = actors
                .get(w.row_idx)
                .map(|v| String::from_utf8_lossy(v).into_owned())
                .unwrap_or_default();
            hits[idx] = SearchHit {
                obj_idx: w.obj_idx,
                block_idx: b,
                row_idx: w.row_idx,
                score: w.score,
                bm25_score: if is_bm25 { w.score } else { 0.0 },
                vec_score: if is_bm25 { 0.0 } else { w.score },
                type_label,
                repo,
                actor,
                snippet: format!("block={} row={}", b, w.row_idx),
            };
        }
    }
    Ok(hits)
}

fn allowed_rows(obj: &mut TslogObject<'_>, type_filter: Option<&str>, repo_filter: Option<&str>, zdec: &mut BlockDecoder) -> Result<Vec<Option<Vec<bool>>>, String> {
    let mut allowed = Vec::new();
    for b in 0..obj.entries.len() {
        let rows = obj.entries[b].count;
        if type_filter.is_some_and(|t| t != obj.entries[b].type_label) { allowed.push(None); continue; }
        let mut mask = vec![true; rows];
        if let Some(repo) = repo_filter {
            let Some(cr) = obj.entries[b].col_ranges.get("repo").copied() else { allowed.push(None); continue; };
            let matched = match obj.line_term_rows(b, cr, repo.as_bytes()) {
                Some(rows) => rows?,
                None => match_column_term(obj.column(b, cr, &mut Vec::new())?, rows, repo.as_bytes(), zdec)?,
            };
            mask.fill(false);
            for r in matched { mask[r] = true; }
        }
        allowed.push(Some(mask));
    }
    Ok(allowed)
}

fn keep_winners(all: &mut Vec<HeapCandidate>, top_k: usize) {
    all.sort_by(|a,b| b.score.total_cmp(&a.score).then(a.obj_idx.cmp(&b.obj_idx)).then(a.block_idx.cmp(&b.block_idx)).then(a.row_idx.cmp(&b.row_idx)));
    all.truncate(top_k);
}

struct SearchObjects<'a> {
    objects: &'a [ObjMeta],
    sources: std::cell::OnceCell<Result<Vec<SearchObject>, String>>,
}

impl<'a> SearchObjects<'a> {
    fn new(objects: &'a [ObjMeta]) -> Self { Self { objects, sources: Default::default() } }

    fn open(&self) -> Result<&[SearchObject], String> {
        self.sources.get_or_init(|| self.objects.iter().map(|meta| SearchObject::open(&meta.path)).collect())
            .as_deref().map_err(Clone::clone)
    }
}

pub fn run_bm25_query(objs: &[ObjMeta], query_str: &str, top_k: usize, type_filter: Option<&str>, repo_filter: Option<&str>) -> Result<Bm25QueryReport, String> {
    bm25_query(&SearchObjects::new(objs), query_str, top_k, type_filter, repo_filter)
}

fn bm25_query(store: &SearchObjects<'_>, query_str: &str, top_k: usize, type_filter: Option<&str>, repo_filter: Option<&str>) -> Result<Bm25QueryReport, String> {
    let terms = tokenize_query_terms(query_str);
    let mut report = Bm25QueryReport { query: query_str.into(), total_blocks: 0, candidate_blocks: 0, evaluated_blocks: 0, wand_pruned_blocks: 0, hits: Vec::new() };
    if terms.is_empty() || top_k == 0 { return Ok(report); }
    let mut zdec = BlockDecoder::new(); let mut winners = Vec::new();
    let sources = store.open()?;
    for (oi, (source, meta)) in sources.iter().zip(store.objects).enumerate() {
        let index = search_index::load(&meta.path, source)?;
        let mut obj = TslogObject::open(&source.data, &mut zdec)?;
        let allowed = allowed_rows(&mut obj, type_filter, repo_filter, &mut zdec)?;
        if index.counts != obj.entries.iter().map(|e| e.count).collect::<Vec<_>>() { return Err("search index does not match object".into()); }
        report.total_blocks += index.counts.len();
        let avgdl = index.values.iter().map(|v| v.text.len() as f32).sum::<f32>() / index.values.len().max(1) as f32;
        let mut dfs = vec![HashSet::new(); terms.len()];
        for value in &index.values {
            for (t, term) in terms.iter().enumerate() {
                if count_term_tf_case_insensitive(&value.text, term) > 0.0 { dfs[t].extend(value.rows.iter().copied()); }
            }
        }
        let n = index.rows().max(1) as f32;
        let idfs: Vec<_> = dfs.iter().map(|df| (1.0 + (n - df.len() as f32 + 0.5) / (df.len() as f32 + 0.5)).ln()).collect();
        let scores: Vec<_> = index.values.iter().map(|v| v.weight * score_text_bm25_terms(&v.text, &terms, &idfs, avgdl)).collect();
        let (hits, candidates, evaluated, pruned) = search_index::rank(&index, &scores, &allowed, top_k);
        report.candidate_blocks += candidates; report.evaluated_blocks += evaluated; report.wand_pruned_blocks += pruned;
        winners.extend(hits.into_iter().map(|(block_idx,row_idx,score)| HeapCandidate { score, obj_idx: oi, block_idx, row_idx }));
        keep_winners(&mut winners, top_k);
    }
    report.hits = materialize_hits_batch(sources, &winners, true, &mut zdec)?;
    Ok(report)
}

pub(super) const VEC_DIM: usize = 128;
pub(super) const IVF_CENTROIDS: usize = 64;

#[inline(always)]
pub fn dot_i8_128(a: &[i8; VEC_DIM], b: &[i8; VEC_DIM]) -> i32 {
    let mut sum0 = 0i32;
    let mut sum1 = 0i32;
    let mut sum2 = 0i32;
    let mut sum3 = 0i32;
    let mut i = 0usize;
    while i < VEC_DIM {
        sum0 += (a[i] as i32) * (b[i] as i32);
        sum1 += (a[i + 1] as i32) * (b[i + 1] as i32);
        sum2 += (a[i + 2] as i32) * (b[i + 2] as i32);
        sum3 += (a[i + 3] as i32) * (b[i + 3] as i32);
        i += 4;
    }
    sum0 + sum1 + sum2 + sum3
}

#[inline]
pub(super) fn stem_ascii_word(w: &[u8]) -> &[u8] {
    let n = w.len();
    if n >= 6 && w.ends_with(b"encies") {
        return &w[..n - 3];
    }
    if n >= 6 && w.ends_with(b"acies") {
        return &w[..n - 3];
    }
    if n >= 6 && w.ends_with(b"ities") {
        return &w[..n - 3];
    }
    if n >= 5 && w.ends_with(b"tions") {
        return &w[..n - 1];
    }
    if n >= 5 && w.ends_with(b"ing") {
        return &w[..n - 3];
    }
    if n >= 4 && w.ends_with(b"ed") {
        return &w[..n - 2];
    }
    if n >= 4 && w.ends_with(b"es") {
        return &w[..n - 2];
    }
    if n >= 4 && w.ends_with(b"s") && !w.ends_with(b"ss") {
        return &w[..n - 1];
    }
    w
}

#[inline]
pub(super) fn concept_group_for_word(w: &[u8]) -> Option<(usize, f32)> {
    match w {
        b"oom" | b"memory" | b"leak" | b"leaks" | b"heap" | b"alloc" | b"allocation"
        | b"malloc" | b"exhaust" | b"exhausted" | b"buffer" | b"outofmemory" => Some((0, 3.2)),
        b"crash" | b"crashed" | b"crashes" | b"panic" | b"segfault" | b"sigsegv"
        | b"exception" | b"fatal" | b"abort" | b"bug" | b"error" | b"stacktrace"
        | b"nullptr" => Some((1, 3.0)),
        b"latency" | b"slow" | b"timeout" | b"timeouts" | b"deadline" | b"bottleneck"
        | b"performance" | b"throughput" | b"hang" | b"stall" | b"lag" => Some((2, 3.0)),
        b"auth" | b"authentication" | b"unauthorized" | b"forbidden" | b"permission"
        | b"denied" | b"token" | b"expired" | b"credentials" | b"security"
        | b"vulnerability" | b"vulnerabilities" | b"cve" | b"exploit" | b"xss"
        | b"dependacies" | b"dependencies" | b"dependency" | b"dependabot" | b"advisory" => {
            Some((3, 3.2))
        }
        b"database" | b"databases" | b"db" | b"sql" | b"clickhouse" | b"postgres"
        | b"postgresql" | b"mysql" | b"sqlite" | b"query" | b"queries" | b"index"
        | b"storage" | b"table" | b"schema" | b"olap" => Some((4, 3.2)),
        b"flutter" | b"android" | b"ios" | b"mobile" | b"widget" | b"widgets" | b"render"
        | b"layout" | b"screen" | b"pixel" | b"animation" | b"dart" => Some((5, 3.0)),
        b"network" | b"http" | b"https" | b"grpc" | b"socket" | b"connection" | b"refused"
        | b"reset" | b"dns" | b"tls" | b"ssl" | b"request" | b"response" | b"proxy" => {
            Some((6, 2.8))
        }
        b"build" | b"compile" | b"compiler" | b"ci" | b"test" | b"testing" | b"deploy"
        | b"release" | b"workflow" | b"docker" | b"container" | b"kubernetes" => Some((7, 2.5)),
        _ => None,
    }
}

#[inline(always)]
pub(super) fn project_hash_into_128f(acc: &mut [f32; VEC_DIM], h: u64, weight: f32) {
    let mut s = h.wrapping_mul(0x9E3779B97F4A7C15);
    for _ in 0..4 {
        s ^= s >> 30;
        s = s.wrapping_mul(0xBF58476D1CE4E5B9);
        let idx = (s as usize) & (VEC_DIM - 1);
        let sign = if (s & 0x80) != 0 { weight } else { -weight };
        acc[idx] += sign;
    }
}

pub fn embed_text_128d(text: &[u8]) -> [i8; VEC_DIM] {
    let mut acc = [0.0f32; VEC_DIM];
    let mut word_buf = [0u8; 48];
    let limit = text.len().min(512);
    let mut i = 0usize;
    let mut n_words = 0usize;

    while i < limit {
        while i < limit && !text[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let _start = i;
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
        if matches!(
            w,
            b"the" | b"and" | b"for" | b"with" | b"from" | b"that" | b"this" | b"are" | b"was"
        ) {
            continue;
        }
        n_words += 1;

        // 1. Curated domain concept basis (dimensions 0..32 + hashed concept basis)
        if let Some((cid, cw)) = concept_group_for_word(w) {
            let base_dim = (cid * 4) & (VEC_DIM - 1);
            acc[base_dim] += cw;
            acc[base_dim + 1] += cw * 0.85;
            acc[base_dim + 2] -= cw * 0.75;
            acc[base_dim + 3] += cw * 0.65;
            project_hash_into_128f(&mut acc, 0xC04CE97000000000u64 ^ (cid as u64), cw * 0.9);
        }

        // 2. Exact word & morphological stem projection
        let stem = stem_ascii_word(w);
        let w_weight = if wlen >= 7 { 1.8f32 } else { 1.25f32 };
        project_hash_into_128f(&mut acc, xxh64(w), w_weight);
        if stem.len() >= 3 && stem.len() != w.len() {
            project_hash_into_128f(&mut acc, xxh64(stem), w_weight * 0.9);
        }

        // 3. Subword character 3-grams and 4-grams (handles typos like "dependacies" & morphology)
        if wlen >= 4 {
            let ng_weight = 0.45f32 / ((wlen - 2) as f32).sqrt();
            for k in 0..wlen - 2 {
                let tri = u32::from_le_bytes([w[k], w[k + 1], w[k + 2], 0x33]) as u64;
                project_hash_into_128f(&mut acc, tri.wrapping_mul(0xD6E8FEB86659FD93), ng_weight);
            }
            if wlen >= 5 {
                for k in 0..wlen - 3 {
                    let quad = u32::from_le_bytes([w[k], w[k + 1], w[k + 2], w[k + 3]]) as u64;
                    project_hash_into_128f(
                        &mut acc,
                        quad.wrapping_mul(0xA5A35625AA38649D),
                        ng_weight * 1.15,
                    );
                }
            }
        }
    }

    let mut out = [0i8; VEC_DIM];
    if n_words == 0 {
        return out;
    }
    let mut norm_sq = 0.0f32;
    for &x in &acc {
        norm_sq += x * x;
    }
    if norm_sq <= 1e-12 {
        return out;
    }
    let scale = 127.0f32 / norm_sq.sqrt();
    for d in 0..VEC_DIM {
        let q = (acc[d] * scale).round().clamp(-127.0, 127.0) as i8;
        out[d] = q;
    }
    out
}

#[inline]
pub(super) fn is_semantic_dict_entry(s: &[u8]) -> bool {
    if s.len() < 16 || s.len() > 96 || !s[0].is_ascii_alphabetic() {
        return false;
    }
    if s.starts_with(b"http://")
        || s.starts_with(b"https://")
        || s.starts_with(b"git://")
        || s.starts_with(b"ssh://")
        || s.starts_with(b"refs/")
        || s.starts_with(b"sha256:")
        || s.starts_with(b"Merge ")
        || s.starts_with(b"Bump ")
    {
        return false;
    }
    let mut spaces = 0usize;
    let mut alpha = 0usize;
    let mut g_to_z = 0usize;
    let mut word_count = 0usize;
    let mut in_word = false;
    for &b in s {
        if matches!(b, b'\n' | b'\r' | b'{' | b'}' | b'<' | b'>' | b'`' | b'@' | b'\\') {
            return false;
        }
        if b == b' ' {
            spaces += 1;
            in_word = false;
        } else if b.is_ascii_alphabetic() {
            alpha += 1;
            let lo = b.to_ascii_lowercase();
            if lo >= b'g' && lo <= b'z' {
                g_to_z += 1;
            }
            if !in_word {
                in_word = true;
                word_count += 1;
            }
        } else if !b.is_ascii_digit() {
            in_word = false;
        }
    }
    spaces >= 3 && spaces <= 14 && word_count >= 4 && alpha >= 16 && g_to_z >= 5
}

#[derive(Clone, Debug)]
pub struct VecBuildReport {
    pub obj_path: PathBuf,
    pub vec_path: PathBuf,
    pub total_rows: u64,
    pub total_dict_entries: usize,
    pub embedded_entries: usize,
    pub reduction_ratio: f64,
    pub vec_sidecar_bytes: u64,
    pub row_128b_equiv_bytes: u64,
    pub row_768f_equiv_bytes: u64,
    pub wall_ms: f64,
    pub cpu_s: f64,
}

pub fn build_dict_vectors_sidecar(object: &Path, output: Option<&Path>) -> Result<VecBuildReport, String> {
    let start = Instant::now(); let cpu = cpu_seconds();
    let path = output.map(Path::to_path_buf).unwrap_or_else(|| postings_sidecar_path(object));
    let (index, bytes) = search_index::build(object, &path)?;
    let embedded = index.values.iter().filter(|v| is_semantic_dict_entry(&v.text)).count();
    let rows = index.rows();
    Ok(VecBuildReport { obj_path: object.to_path_buf(), vec_path: path, total_rows: rows,
        total_dict_entries: index.values.len(), embedded_entries: embedded,
        reduction_ratio: rows as f64 / embedded.max(1) as f64, vec_sidecar_bytes: bytes,
        row_128b_equiv_bytes: rows * 128, row_768f_equiv_bytes: rows * 768 * 4,
        wall_ms: start.elapsed().as_secs_f64() * 1000.0, cpu_s: cpu_seconds() - cpu })
}

pub fn build_vectors_for_store(
    store_or_obj: &Path,
    only_1d: bool,
) -> Result<Vec<VecBuildReport>, String> {
    let objs = load_store_objects(store_or_obj, only_1d)?;
    let mut reports = Vec::with_capacity(objs.len());
    for meta in &objs {
        reports.push(build_dict_vectors_sidecar(&meta.path, None)?);
    }
    Ok(reports)
}

#[derive(Clone, Debug)]
pub struct VectorQueryReport {
    pub query: String,
    pub n_probe: usize,
    pub vectors_scanned: usize,
    pub candidate_blocks: usize,
    pub evaluated_blocks: usize,
    pub hits: Vec<SearchHit>,
}

pub fn run_vector_search(objs: &[ObjMeta], query_str: &str, top_k: usize, n_probe: usize, type_filter: Option<&str>, repo_filter: Option<&str>) -> Result<VectorQueryReport, String> {
    vector_search(&SearchObjects::new(objs), query_str, top_k, n_probe, type_filter, repo_filter)
}

fn vector_search(store: &SearchObjects<'_>, query_str: &str, top_k: usize, n_probe: usize, type_filter: Option<&str>, repo_filter: Option<&str>) -> Result<VectorQueryReport, String> {
    let query = embed_text_128d(query_str.as_bytes());
    let mut report = VectorQueryReport { query: query_str.into(), n_probe, vectors_scanned: 0, candidate_blocks: 0, evaluated_blocks: 0, hits: Vec::new() };
    if top_k == 0 || query.iter().all(|&v| v == 0) { return Ok(report); }
    let mut zdec = BlockDecoder::new(); let mut winners = Vec::new();
    let sources = store.open()?;
    for (oi, (source, meta)) in sources.iter().zip(store.objects).enumerate() {
        let index = search_index::load(&meta.path, source)?;
        let mut obj = TslogObject::open(&source.data, &mut zdec)?;
        if index.counts != obj.entries.iter().map(|e| e.count).collect::<Vec<_>>() { return Err("search index does not match object".into()); }
        let allowed = allowed_rows(&mut obj, type_filter, repo_filter, &mut zdec)?;
        let semantic = index.semantic();
        let mut centroids: Vec<_> = semantic.centroids.iter().enumerate().map(|(c,v)| (c,dot_i8_128(&query, v))).collect();
        centroids.sort_by(|a,b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut entries = Vec::new();
        for &(c, _) in centroids.iter().take(n_probe.max(1)) {
            report.vectors_scanned += semantic.clusters[c].len();
            for &p in &semantic.clusters[c] {
                let (i, vector) = &semantic.entries[p];
                let sim = dot_i8_128(&query, vector) as f32 / (127.0 * 127.0);
                if sim > 0.15 { entries.push((*i, sim)); }
            }
        }
        entries.sort_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))); entries.truncate(48);
        let mut scores = vec![0.0; index.values.len()];
        for (i, sim) in entries { scores[i] = sim * index.values[i].weight; }
        let (hits, candidates, evaluated, _) = search_index::rank(&index, &scores, &allowed, top_k);
        report.candidate_blocks += candidates; report.evaluated_blocks += evaluated;
        winners.extend(hits.into_iter().map(|(block_idx,row_idx,score)| HeapCandidate { score, obj_idx: oi, block_idx, row_idx }));
        keep_winners(&mut winners, top_k);
    }
    report.hits = materialize_hits_batch(sources, &winners, false, &mut zdec)?;
    Ok(report)
}

#[derive(Clone, Debug)]
pub struct HybridQueryReport {
    pub query: String,
    pub bm25_candidates: usize,
    pub vec_candidates: usize,
    pub hits: Vec<SearchHit>,
}

pub fn run_hybrid_search(
    objs: &[ObjMeta],
    query_str: &str,
    top_k: usize,
    n_probe: usize,
    type_filter: Option<&str>,
    repo_filter: Option<&str>,
) -> Result<HybridQueryReport, String> {
    let store = SearchObjects::new(objs);
    let cand_k = if top_k == 0 { 0 } else { top_k.saturating_mul(2).max(16) };
    let bm25_rep = bm25_query(&store, query_str, cand_k, type_filter, repo_filter)?;
    let vec_rep = vector_search(&store, query_str, cand_k, n_probe, type_filter, repo_filter)?;

    let rrf_k = 60.0f32;
    let mut fused: HashMap<(usize, usize, usize), SearchHit> = HashMap::new();

    for (rank, h) in bm25_rep.hits.iter().enumerate() {
        let key = (h.obj_idx, h.block_idx, h.row_idx);
        let rrf = 1.0 / (rrf_k + (rank as f32) + 1.0);
        let mut item = h.clone();
        item.score = rrf;
        item.bm25_score = h.score;
        item.vec_score = 0.0;
        fused.insert(key, item);
    }

    for (rank, h) in vec_rep.hits.iter().enumerate() {
        let key = (h.obj_idx, h.block_idx, h.row_idx);
        let rrf = 1.0 / (rrf_k + (rank as f32) + 1.0);
        if let Some(existing) = fused.get_mut(&key) {
            existing.score += rrf;
            existing.vec_score = h.score;
        } else {
            let mut item = h.clone();
            item.score = rrf;
            item.bm25_score = 0.0;
            item.vec_score = h.score;
            fused.insert(key, item);
        }
    }

    let mut hits: Vec<SearchHit> = fused.into_values().collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(||
        (a.obj_idx, a.block_idx, a.row_idx).cmp(&(b.obj_idx, b.block_idx, b.row_idx))));
    hits.truncate(top_k);

    Ok(HybridQueryReport {
        query: query_str.to_string(),
        bm25_candidates: bm25_rep.hits.len(),
        vec_candidates: vec_rep.hits.len(),
        hits,
    })
}

pub fn try_run_search_ext_cli(args: &[String]) -> Option<Result<(), String>> {
    if args.len() < 2 {
        return None;
    }
    let cmd = args[1].as_str();
    match cmd {
        "build-postings" => {
            if args.len() < 3 {
                return Some(Err(format!(
                    "Usage: {} build-postings <store_or_tslog_path> [--1d-only]",
                    args[0]
                )));
            }
            let path = Path::new(&args[2]);
            let only_1d = args.iter().any(|a| a == "--1d-only");
            let reps = match build_postings_for_store(path, only_1d) {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
            for r in reps {
                println!(
                    "build-postings {}: sidecar {} ({:.2} KB, {} B) from {:.2} MB object ({} blocks, {} {} rows) in {:.2} ms (cpu {:.4}s)",
                    r.obj_path.display(),
                    r.sidecar_path.display(),
                    (r.sidecar_bytes as f64) / 1024.0,
                    r.sidecar_bytes,
                    (r.obj_bytes as f64) / 1e6,
                    r.n_blocks,
                    r.n_dicts,
                    r.total_rows,
                    r.wall_ms,
                    r.cpu_s
                );
            }
            Some(Ok(()))
        }
        "build-vectors" => {
            if args.len() < 3 {
                return Some(Err(format!(
                    "Usage: {} build-vectors <store_or_tslog_path> [--1d-only]",
                    args[0]
                )));
            }
            let path = Path::new(&args[2]);
            let only_1d = args.iter().any(|a| a == "--1d-only");
            let reps = match build_vectors_for_store(path, only_1d) {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
            for r in reps {
                println!(
                    "build-vectors {}: sidecar {} ({:.2} MB, {} B) | rows={} -> vocab={} ({:.1}x reduction) in {:.2} ms (cpu {:.4}s)",
                    r.obj_path.display(),
                    r.vec_path.display(),
                    (r.vec_sidecar_bytes as f64) / 1e6,
                    r.vec_sidecar_bytes,
                    r.total_rows,
                    r.embedded_entries,
                    r.reduction_ratio,
                    r.wall_ms,
                    r.cpu_s
                );
            }
            Some(Ok(()))
        }
        "bm25" | "vector-search" | "hybrid-search" => {
            if args.len() < 4 {
                return Some(Err(format!(
                    "Usage: {} {} <store_or_tslog_path> <query_str> [--top-k=10] [--type=EventType] [--repo=owner/repo] [--1d-only]",
                    args[0], cmd
                )));
            }
            let path = Path::new(&args[2]);
            let query_str = &args[3];
            let mut top_k = 10usize;
            let mut n_probe = 8usize;
            let mut only_1d = false;
            let mut type_filter: Option<String> = None;
            let mut repo_filter: Option<String> = None;
            for arg in &args[4..] {
                if let Some(v) = arg.strip_prefix("--top-k=") {
                    top_k = v.parse().unwrap_or(10);
                } else if let Some(v) = arg.strip_prefix("--n-probe=") {
                    n_probe = v.parse().unwrap_or(8);
                } else if let Some(v) = arg.strip_prefix("--type=") {
                    type_filter = Some(v.to_string());
                } else if let Some(v) = arg.strip_prefix("--repo=") {
                    repo_filter = Some(v.to_string());
                } else if arg == "--1d-only" {
                    only_1d = true;
                }
            }
            let objs = match load_store_objects(path, only_1d) {
                Ok(o) => o,
                Err(e) => return Some(Err(e)),
            };
            let t0 = Instant::now();
            let c0 = cpu_seconds();
            if cmd == "bm25" {
                let rep = match run_bm25_query(
                    &objs,
                    query_str,
                    top_k,
                    type_filter.as_deref(),
                    repo_filter.as_deref(),
                ) {
                    Ok(r) => r,
                    Err(e) => return Some(Err(e)),
                };
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_s = (cpu_seconds() - c0).max(0.0);
                println!(
                    "bm25 {:?}: {} hits (total_blks={}, cand_blks={}, eval_blks={}, wand_pruned={}) | wall={:.3}ms cpu={:.4}s",
                    query_str,
                    rep.hits.len(),
                    rep.total_blocks,
                    rep.candidate_blocks,
                    rep.evaluated_blocks,
                    rep.wand_pruned_blocks,
                    wall_ms,
                    cpu_s
                );
                for (i, h) in rep.hits.iter().enumerate() {
                    println!(
                        "  #{:02} score={:.4} type={} repo={} actor={} ({})",
                        i + 1,
                        h.score,
                        h.type_label,
                        h.repo,
                        h.actor,
                        h.snippet
                    );
                }
            } else if cmd == "vector-search" {
                let rep = match run_vector_search(
                    &objs,
                    query_str,
                    top_k,
                    n_probe,
                    type_filter.as_deref(),
                    repo_filter.as_deref(),
                ) {
                    Ok(r) => r,
                    Err(e) => return Some(Err(e)),
                };
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_s = (cpu_seconds() - c0).max(0.0);
                println!(
                    "vector-search {:?}: {} hits (scanned_vecs={}, cand_blks={}, eval_blks={}) | wall={:.3}ms cpu={:.4}s",
                    query_str,
                    rep.hits.len(),
                    rep.vectors_scanned,
                    rep.candidate_blocks,
                    rep.evaluated_blocks,
                    wall_ms,
                    cpu_s
                );
                for (i, h) in rep.hits.iter().enumerate() {
                    println!(
                        "  #{:02} sim_score={:.4} type={} repo={} actor={} ({})",
                        i + 1,
                        h.score,
                        h.type_label,
                        h.repo,
                        h.actor,
                        h.snippet
                    );
                }
            } else {
                let rep = match run_hybrid_search(
                    &objs,
                    query_str,
                    top_k,
                    n_probe,
                    type_filter.as_deref(),
                    repo_filter.as_deref(),
                ) {
                    Ok(r) => r,
                    Err(e) => return Some(Err(e)),
                };
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_s = (cpu_seconds() - c0).max(0.0);
                println!(
                    "hybrid-search {:?}: {} hits (bm25_cands={}, vec_cands={}) | wall={:.3}ms cpu={:.4}s",
                    query_str,
                    rep.hits.len(),
                    rep.bm25_candidates,
                    rep.vec_candidates,
                    wall_ms,
                    cpu_s
                );
                for (i, h) in rep.hits.iter().enumerate() {
                    println!(
                        "  #{:02} rrf={:.5} (bm25={:.3}, vec={:.3}) type={} repo={} actor={} ({})",
                        i + 1,
                        h.score,
                        h.bm25_score,
                        h.vec_score,
                        h.type_label,
                        h.repo,
                        h.actor,
                        h.snippet
                    );
                }
            }
            Some(Ok(()))
        }
        _ => None,
    }
}
