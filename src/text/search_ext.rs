use super::xxh64;
use std::cmp::Ordering;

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

pub(super) const VEC_DIM: usize = 128;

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
