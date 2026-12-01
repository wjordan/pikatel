//! Vocabulary postings belong to search, independently of the message encoding.
use super::{object::TslogObject, platform::{MmapBytes, BlockDecoder}, columns::decode_block_rows};
use super::search_ext::{VEC_DIM, IVF_CENTROIDS, dot_i8_128, embed_text_128d, is_semantic_dict_entry};
use super::sidecars::{SearchObject, postings_sidecar_path};
use super::rows::write_atomic;
use super::wire::{read_bytes, read_uvarint};
use super::ingest_raw::{append_bytes, append_uvarint};
use std::{collections::{BTreeMap, HashMap}, path::Path, sync::{Arc, OnceLock}};

pub(super) struct Value {
    pub text: Vec<u8>,
    pub weight: f32,
    pub rows: Vec<(usize, usize)>,
}
pub(super) struct Index {
    pub counts: Vec<usize>,
    pub values: Vec<Value>,
    semantic: OnceLock<SemanticIndex>,
}

pub(super) struct SemanticIndex {
    pub entries: Box<[(usize, [i8; VEC_DIM])]>,
    pub centroids: Vec<[i8; VEC_DIM]>,
    pub clusters: Vec<Vec<usize>>,
}

impl Index {
    pub fn rows(&self) -> u64 { self.counts.iter().sum::<usize>() as u64 }

    fn new(counts: Vec<usize>, values: Vec<Value>) -> Self {
        Self { counts, values, semantic: OnceLock::new() }
    }

    fn cache_bytes(&self) -> usize {
        // Reserve the maximum retained size including lazily prepared embeddings.
        let per_value = std::mem::size_of::<Value>() + std::mem::size_of::<(usize, [i8; VEC_DIM])>() + 2 * std::mem::size_of::<usize>();
        self.counts.capacity() * std::mem::size_of::<usize>() + self.values.capacity() * per_value
            + IVF_CENTROIDS * (VEC_DIM + std::mem::size_of::<Vec<usize>>())
            + self.values.iter().map(|v| v.text.capacity() + v.rows.capacity() * std::mem::size_of::<(usize, usize)>()).sum::<usize>()
    }

    pub fn semantic(&self) -> &SemanticIndex {
        self.semantic.get_or_init(|| SemanticIndex::train(&self.values))
    }
}

impl SemanticIndex {
    fn train(values: &[Value]) -> Self {
        let embedded: Box<[_]> = values.iter().enumerate()
            .filter(|(_, v)| is_semantic_dict_entry(&v.text))
            .map(|(i, v)| (i, embed_text_128d(&v.text))).collect();
        let n = IVF_CENTROIDS.min(embedded.len());
        let mut centroids: Vec<_> = (0..n).map(|c| embedded[c * embedded.len() / n].1).collect();
        // Keep the sampled three-pass IVF training used by vocabulary search.
        for _ in 0..3 {
            let mut sums = vec![[0i32; VEC_DIM]; n];
            for (_, v) in embedded.iter().step_by((embedded.len() / 2048).max(1)) {
                let best = centroids.iter().enumerate().max_by_key(|(_, c)| dot_i8_128(v, c)).unwrap().0;
                for d in 0..VEC_DIM { sums[best][d] += v[d] as i32; }
            }
            for (centroid, sum) in centroids.iter_mut().zip(sums) {
                let norm = sum.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
                if norm > 0.0 {
                    for d in 0..VEC_DIM { centroid[d] = (sum[d] as f64 * 127.0 / norm).round().clamp(-127.0, 127.0) as i8; }
                }
            }
        }
        let mut clusters = vec![Vec::new(); n];
        for (position, (_, v)) in embedded.iter().enumerate() {
            let best = centroids.iter().enumerate().max_by_key(|(_, c)| dot_i8_128(v, c)).unwrap().0;
            clusters[best].push(position);
        }
        Self { entries: embedded, centroids, clusters }
    }
}

impl Index {
    fn encode(&self, digest: &[u8; 32]) -> Result<Vec<u8>, String> {
        let mut raw = b"SVI1".to_vec();
        append_uvarint(&mut raw, self.counts.len() as u64);
        for &count in &self.counts { append_uvarint(&mut raw, count as u64); }
        append_uvarint(&mut raw, self.values.len() as u64);
        for value in &self.values {
            append_bytes(&mut raw, &value.text);
            raw.extend_from_slice(&value.weight.to_le_bytes());
            append_uvarint(&mut raw, value.rows.len() as u64);
            for &(block, row) in &value.rows {
                append_uvarint(&mut raw, block as u64);
                append_uvarint(&mut raw, row as u64);
            }
        }
        let len = u32::try_from(raw.len()).map_err(|_| "search index too large")?;
        let input = [len.to_le_bytes().as_slice(), &raw].concat();
        let mut out = [b"SVI2".as_slice(), digest].concat();
        zform::pack(input.as_slice(), &mut out, &zform::PackOptions { framing: zform::FramingSpec::LengthU32Le, ..Default::default() }).map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut raw = Vec::new();
        zform::unpack(bytes, &mut raw).map_err(|e| e.to_string())?;
        if raw.len() < 8 || raw[4..8] != *b"SVI1" || u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize != raw.len() - 4 { return Err("invalid search index".into()); }
        let mut p = 8;
        let number = |p: &mut usize| -> Result<usize, String> {
            usize::try_from(read_uvarint(&raw, p)?).map_err(|_| "search count overflow".into())
        };
        let count = |p: &mut usize| -> Result<usize, String> {
            let n = number(p)?;
            if n > raw.len() { return Err("invalid search count".into()); }
            Ok(n)
        };
        let counts = (0..count(&mut p)?).map(|_| number(&mut p)).collect::<Result<Vec<_>, _>>()?;
        let mut values = Vec::new();
        for _ in 0..count(&mut p)? {
            let text = read_bytes(&raw, &mut p)?.to_vec();
            let weight = f32::from_le_bytes(raw.get(p..p+4).ok_or("truncated search weight")?.try_into().unwrap()); p += 4;
            if !weight.is_finite() || weight <= 0.0 { return Err("invalid search weight".into()); }
            let mut rows = Vec::new();
            for _ in 0..count(&mut p)? {
                let b = number(&mut p)?; let r = number(&mut p)?;
                if counts.get(b).is_none_or(|&n| r >= n) { return Err("search row outside block".into()); }
                rows.push((b, r));
            }
            values.push(Value { text, weight, rows });
        }
        if p != raw.len() { return Err("trailing search index bytes".into()); }
        Ok(Self::new(counts, values))
    }
}

fn field_weight(path: &str) -> f32 {
    if ["title", "body", "message", "description", "comment", "summary"].iter().any(|s| path.ends_with(s)) { 2.5 }
    else if ["name", "ref", "label", "login"].iter().any(|s| path.ends_with(s)) { 1.5 }
    else { 1.0 }
}

fn fields(value: &serde_json::Value, path: &str, f: &mut impl FnMut(&str, Vec<u8>)) {
    use serde_json::Value;
    match value {
        Value::Object(map) => {
            for (key, value) in map { fields(value, &format!("{path}.{key}"), f); }
        }
        Value::Array(values) => for value in values { fields(value, &format!("{path}[]"), f); },
        Value::String(text) => f(path, text.as_bytes().to_vec()),
        Value::Number(n) => f(path, n.to_string().into_bytes()),
        Value::Bool(v) => f(path, v.to_string().into_bytes()),
        Value::Null => {}
    }
}

pub(super) fn build(object: &Path, output: &Path) -> Result<(Index, u64), String> {
    let source = SearchObject::open(object)?;
    let index = index_object(&source)?;
    let bytes = index.encode(&source.digest)?;
    write_atomic(output, &bytes).map_err(|e| e.to_string())?;
    Ok((index, bytes.len() as u64))
}

fn index_object(source: &SearchObject) -> Result<Index, String> {
    let mut zdec = BlockDecoder::new();
    let mut obj = TslogObject::open(&source.data, &mut zdec)?;
    let counts: Vec<_> = obj.entries.iter().map(|e| e.count).collect();
    let mut ids = HashMap::<(String, Vec<u8>), usize>::new();
    let mut values: Vec<Value> = Vec::new();
    for b in 0..counts.len() {
        let (_, messages, _) = decode_block_rows(&mut obj, b, None, Some(&["_msg"]), &mut zdec)?;
        for (r, message) in messages.iter().enumerate() {
            let mut add = |path: &str, text: Vec<u8>| {
                if text.is_empty() { return; }
                let key = (path.to_string(), text);
                let id = *ids.entry(key.clone()).or_insert_with(|| {
                    let id = values.len();
                    values.push(Value { weight: field_weight(path), text: key.1, rows: Vec::new() }); id
                });
                values[id].rows.push((b, r));
            };
            if let Ok(json) = serde_json::from_slice(message) { fields(&json, "$", &mut add); }
            else { add("$.message", message.clone()); }
        }
    }
    Ok(Index::new(counts, values))
}

pub(super) fn load(path: &Path, source: &SearchObject) -> Result<crate::cache::CacheRef<Index>, String> {
    static CACHE: OnceLock<Arc<crate::cache::ObjectCache>> = OnceLock::new();
    let sidecar = postings_sidecar_path(path);
    let cache = CACHE.get_or_init(|| crate::cache::ObjectCache::new(64 << 20));
    let key = format!("{}:{}", crate::digest::sha256_hex(path.as_os_str().as_encoded_bytes()), crate::digest::hex_encode(&source.digest));
    let (index, _) = cache.load_typed(&key, || {
        // Legacy postings have no source identity. Rebuild them from the same mapping the
        // query uses for filtering and returning rows.
        let mapped = if sidecar.try_exists().map_err(|e| e.to_string())? { Some(MmapBytes::open(&sidecar)?) } else { None };
        let index = match mapped {
            Some(bytes) if bytes.starts_with(b"SVI2") && bytes.get(4..36) == Some(&source.digest) => Index::decode(&bytes[36..])?,
            _ => {
                let index = index_object(source)?;
                // A read-only export can still answer from the freshly derived index.
                match write_atomic(&sidecar, &index.encode(&source.digest)?) {
                    Ok(()) => {}
                    Err(e) if matches!(e.kind(), std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem) => {}
                    Err(e) => return Err(e.to_string()),
                }
                index
            }
        };
        let bytes = index.cache_bytes();
        Ok((index, bytes))
    })?;
    Ok(index)
}

/// Sum per-value block maxima: an upper bound even when different values hit different rows.
pub(super) fn rank(
    index: &Index, scores: &[f32], allowed: &[Option<Vec<bool>>], top_k: usize,
) -> (Vec<(usize, usize, f32)>, usize, usize, usize) {
    if top_k == 0 { return (Vec::new(), 0, 0, 0); }
    let mut postings = vec![Vec::new(); index.counts.len()];
    let mut upper = vec![0.0f32; index.counts.len()];
    for (v, &score) in index.values.iter().zip(scores) {
        if score <= 0.0 { continue; }
        let mut maxima = BTreeMap::<usize, f32>::new();
        let mut i = 0;
        while i < v.rows.len() {
            let (b, r) = v.rows[i]; let mut end = i + 1;
            while v.rows.get(end) == Some(&(b,r)) { end += 1; }
            let sc = score * (end - i) as f32;
            if allowed[b].as_ref().is_some_and(|mask| mask[r]) {
                postings[b].push((r, sc));
                maxima.entry(b).and_modify(|m| *m = m.max(sc)).or_insert(sc);
            }
            i = end;
        }
        for (b, max) in maxima { upper[b] += max; }
    }
    let mut blocks: Vec<_> = upper.into_iter().enumerate().filter(|(_, s)| *s > 0.0).collect();
    blocks.sort_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let candidates = blocks.len(); let mut evaluated = 0; let mut pruned = 0;
    let mut winners: Vec<(usize, usize, f32)> = Vec::new();
    for (b, bound) in blocks {
        if winners.len() == top_k && bound < winners.last().unwrap().2 { pruned += 1; continue; }
        evaluated += 1;
        let mut rows = vec![0.0f32; index.counts[b]];
        for &(r, score) in &postings[b] { rows[r] += score; }
        for (r, score) in rows.into_iter().enumerate().filter(|(_, s)| *s > 0.0) { winners.push((b, r, score)); }
        winners.sort_by(|a,b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        winners.truncate(top_k);
    }
    (winners, candidates, evaluated, pruned)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_block_with_mostly_unindexed_rows_round_trips() {
        let index = Index::new(vec![1_000], vec![Value { text: b"word".to_vec(), weight: 1.0, rows: vec![(0, 999)] }]);
        let packed = index.encode(&[0; 32]).unwrap();
        let loaded = Index::decode(&packed[36..]).unwrap();
        assert_eq!(loaded.values[0].rows, [(0, 999)]);
        assert!(loaded.semantic.get().is_none());
    }

    #[test]
    fn block_bounds_match_exhaustive_scores_with_repeated_values_and_filters() {
        let values = vec![
            Value { text: b"rare".to_vec(), weight: 1.0, rows: vec![(0,0),(0,0),(0,1)] },
            Value { text: b"common".to_vec(), weight: 1.0, rows: (0..6).flat_map(|b| (0..3).map(move |r| (b,r))).collect() },
            Value { text: b"other".to_vec(), weight: 1.0, rows: vec![(0,1),(1,1),(2,2)] },
        ];
        let index = Index::new(vec![3; 6], values);
        let scores = [10.0f32, 1.0, 3.0];
        for filtered in [false, true] {
            let mut allowed = vec![Some(vec![true; 3]); 6];
            if filtered { allowed[0].as_mut().unwrap()[0] = false; allowed[2] = None; }
            let mut full = vec![vec![0.0f32; 3]; 6];
            for (v, &score) in index.values.iter().zip(&scores) {
                for &(b,r) in &v.rows { if allowed[b].as_ref().is_some_and(|m| m[r]) { full[b][r] += score; } }
            }
            let mut expected: Vec<_> = full.into_iter().enumerate().flat_map(|(b, rs)| rs.into_iter().enumerate().map(move |(r,s)| (b,r,s))).filter(|v| v.2 > 0.0).collect();
            expected.sort_by(|a,b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
            for k in [1,2,8,99] {
                let (got, _, _, pruned) = rank(&index, &scores, &allowed, k);
                assert_eq!(got, expected[..k.min(expected.len())]);
                if k == 1 { assert!(pruned > 0); }
            }
        }
    }
}
