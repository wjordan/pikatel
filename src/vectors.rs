//! Vector & RAG Engine (`Model2VecWeights` zero-copy `.safetensors` + `tokenizer.json` loader,
//! `ByovNamespaceStore` `COL_VECTOR` `int8` affine quantization + dynamic `sqrt(N)` IVF + `.tomb`
//! primary-key tombstones, and multi-tenant LRU-bounded `VectorStore`).

pub use crate::text::{
    BYOV_TAIL_COMPACT_THRESHOLD, ByovNamespaceStore, ByovRecordInput, CmpOp, Model2VecWeights,
    QuantizedVecEntry, SafetensorDtype, VectorFilter, TombstoneIndex, init_model2vec_bundle,
};
use crate::storage::ObjectStore;

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const DEFAULT_TENANT: &str = "default";
pub const DEFAULT_MAX_RESIDENT_NAMESPACES: usize = 256;

#[derive(Clone, Debug, serde::Serialize)]
pub struct VectorSearchHit {
    pub id: String,
    #[serde(rename = "dist_score")]
    pub score: f32,
    pub text: String,
    pub attributes: HashMap<String, String>,
}

pub(crate) enum VectorRank<'a> {
    Ann(&'a [f32], usize),
    Bm25(&'a str),
    FilterOnly,
}

impl ByovNamespaceStore {
    pub(crate) fn query_hits(
        &self,
        rank: VectorRank<'_>,
        top_k: usize,
        filter: Option<&VectorFilter>,
    ) -> Result<Vec<VectorSearchHit>, String> {
        let rows = match rank {
            VectorRank::Ann(v, probes) => {
                if !self.ids.is_empty() && v.len() != self.dim {
                    return Err(format!(
                        "search vector has {} dimensions, namespace expects {}", v.len(), self.dim
                    ));
                }
                self.query_ann(v, top_k, probes.max(1), filter)
            }
            VectorRank::Bm25(q) => self.query_bm25(q, top_k, filter),
            VectorRank::FilterOnly => (0..self.ids.len())
                .filter(|&i| {
                    !self.tombstones.is_tombstoned(0, 0, i as u32)
                        && filter.is_none_or(|p| {
                            crate::text::eval_pred_on_byov_row(p, &self.ids[i], &self.texts[i], &self.attrs[i])
                        })
                })
                .take(top_k)
                .map(|i| (i, 1.0))
                .collect(),
        };
        Ok(rows.into_iter().map(|(i, score)| VectorSearchHit {
            id: self.ids[i].clone(),
            text: self.texts[i].clone(),
            attributes: self.attrs[i].clone(),
            score,
        }).collect())
    }
}

struct ResidentNamespaceEntry {
    store: Arc<Mutex<ByovNamespaceStore>>,
    last_access_tick: u64,
}

/// Multi-tenant, multi-namespace BYOV vector store managing mutable RAG / code-search namespaces
/// with primary-key upserts, `.tomb` deletion bitmaps, cost-based filtered IVF `int8` ANN search,
/// `ObjectStore` (`S3Bucket` / `FsBucket` / `MemBucket`) persistence, and an LRU-bounded resident
/// namespace cache so a single node can serve arbitrary numbers of tenants.
pub struct VectorStore {
    root_dir: PathBuf,
    bucket: Option<Arc<dyn ObjectStore>>,
    namespaces: Mutex<HashMap<(String, String), ResidentNamespaceEntry>>,
    bucket_namespaces: Mutex<HashMap<String, BTreeSet<String>>>,
    max_resident_namespaces: usize,
    access_clock: AtomicU64,
    evictions: AtomicU64,
    embedder: Option<Arc<Model2VecWeights>>,
}

impl VectorStore {
    pub fn open(
        root_dir: impl AsRef<Path>,
        embedder: Option<Arc<Model2VecWeights>>,
    ) -> Result<Self, String> {
        Self::open_with_capacity(root_dir, embedder, DEFAULT_MAX_RESIDENT_NAMESPACES)
    }

    pub fn open_with_bucket(
        root_dir: impl AsRef<Path>,
        bucket: Arc<dyn ObjectStore>,
        embedder: Option<Arc<Model2VecWeights>>,
    ) -> Result<Self, String> {
        Self::open_with_bucket_and_capacity(
            root_dir,
            Some(bucket),
            embedder,
            DEFAULT_MAX_RESIDENT_NAMESPACES,
        )
    }

    pub fn open_with_capacity(
        root_dir: impl AsRef<Path>,
        embedder: Option<Arc<Model2VecWeights>>,
        max_resident_namespaces: usize,
    ) -> Result<Self, String> {
        Self::open_with_bucket_and_capacity(root_dir, None, embedder, max_resident_namespaces)
    }

    pub fn open_with_bucket_and_capacity(
        root_dir: impl AsRef<Path>,
        bucket: Option<Arc<dyn ObjectStore>>,
        embedder: Option<Arc<Model2VecWeights>>,
        max_resident_namespaces: usize,
    ) -> Result<Self, String> {
        let root = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        Ok(Self {
            root_dir: root,
            bucket,
            namespaces: Mutex::new(HashMap::new()),
            bucket_namespaces: Mutex::new(HashMap::new()),
            max_resident_namespaces: max_resident_namespaces.max(1),
            access_clock: AtomicU64::new(1),
            evictions: AtomicU64::new(0),
            embedder,
        })
    }

    pub fn bucket(&self) -> Option<&Arc<dyn ObjectStore>> {
        self.bucket.as_ref()
    }

    fn bucket_keys(tenant: &str, namespace: &str) -> (String, String) {
        let t = sanitize_ident(if tenant.is_empty() {
            DEFAULT_TENANT
        } else {
            tenant
        });
        let ns = sanitize_ident(namespace);
        (
            format!("vectors/tenants/{}/{}/namespace.byov", t, ns),
            format!("vectors/tenants/{}/{}/namespace.byov.tomb", t, ns),
        )
    }

    fn sync_namespace_to_bucket(
        &self,
        tenant: &str,
        namespace: &str,
        ns: &mut ByovNamespaceStore,
    ) -> Result<(), String> {
        let Some(ref bucket) = self.bucket else {
            return Ok(());
        };
        let (byov_key, tomb_key) = Self::bucket_keys(tenant, namespace);
        let byov_bytes = ns.encode_bytes();
        let tomb_bytes = ns.tombstones.serialize();
        bucket
            .put(&byov_key, &byov_bytes)
            .map_err(|e| e.to_string())?;
        bucket
            .put(&tomb_key, &tomb_bytes)
            .map_err(|e| e.to_string())?;
        let t_clean = sanitize_ident(if tenant.is_empty() { DEFAULT_TENANT } else { tenant });
        let ns_clean = sanitize_ident(namespace);
        if let Some(known) = self.bucket_namespaces.lock().unwrap().get_mut(&t_clean) {
            known.insert(ns_clean);
        }
        Ok(())
    }

    pub fn embedder(&self) -> Option<&Arc<Model2VecWeights>> {
        self.embedder.as_ref()
    }

    pub fn resident_namespaces_count(&self) -> usize {
        self.namespaces.lock().unwrap().len()
    }

    pub fn evictions_count(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    /// Splits a qualified table/namespace identifier (e.g. `"acme.runbooks"` or `"acme/runbooks"`)
    /// into `(tenant, namespace)`, defaulting to `default_tenant` when unqualified.
    pub fn resolve_tenant_and_namespace<'a>(
        default_tenant: &'a str,
        raw_ns: &'a str,
    ) -> (String, String) {
        let t_default = if default_tenant.trim().is_empty() {
            DEFAULT_TENANT
        } else {
            default_tenant.trim()
        };
        if let Some((t, ns)) = raw_ns.split_once('/').or_else(|| raw_ns.split_once('.')) {
            if !t.is_empty() && !ns.is_empty() {
                return ( sanitize_ident(t), sanitize_ident(ns) );
            }
        }
        (sanitize_ident(t_default), sanitize_ident(raw_ns))
    }

    fn namespace_dir(&self, tenant: &str, namespace: &str) -> PathBuf {
        let t = sanitize_ident(if tenant.is_empty() {
            DEFAULT_TENANT
        } else {
            tenant
        });
        let ns = sanitize_ident(namespace);
        if t == DEFAULT_TENANT {
            let legacy_dir = self.root_dir.join(&ns);
            if legacy_dir.join("namespace.byov").exists() {
                return legacy_dir;
            }
        }
        self.root_dir.join("tenants").join(t).join(ns)
    }

    pub fn get_or_create_namespace(
        &self,
        namespace: &str,
        default_dim: usize,
    ) -> Result<Arc<Mutex<ByovNamespaceStore>>, String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(DEFAULT_TENANT, namespace);
        self.get_or_create_tenant_namespace(&t, &ns, default_dim)
    }

    pub fn get_or_create_tenant_namespace(
        &self,
        tenant: &str,
        namespace: &str,
        default_dim: usize,
    ) -> Result<Arc<Mutex<ByovNamespaceStore>>, String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(tenant, namespace);
        let key = (t.clone(), ns.clone());
        let tick = self.access_clock.fetch_add(1, Ordering::Relaxed);
        let mut g = self.namespaces.lock().unwrap();
        if let Some(ent) = g.get_mut(&key) {
            ent.last_access_tick = tick;
            return Ok(ent.store.clone());
        }

        // Evict least-recently-used resident namespace if at capacity
        while g.len() >= self.max_resident_namespaces {
            let lru_key = g
                .iter()
                .min_by_key(|(_, v)| v.last_access_tick)
                .map(|(k, _)| k.clone());
            if let Some(k) = lru_key {
                if let Some(evicted) = g.remove(&k) {
                    if let Ok(mut st) = evicted.store.lock() {
                        let _ = st.compact_ivf();
                        let _ = self.sync_namespace_to_bucket(&k.0, &k.1, &mut st);
                    }
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                break;
            }
        }

        let ns_dir = self.namespace_dir(&t, &ns);
        let store = if !ns_dir.join("namespace.byov").exists() {
            if let Some(ref bucket) = self.bucket {
                let (byov_key, tomb_key) = Self::bucket_keys(&t, &ns);
                if let Ok(byov_bytes) = bucket.get(&byov_key) {
                    let tombstones = bucket
                        .get(&tomb_key)
                        .ok()
                        .and_then(|tb| TombstoneIndex::deserialize(&tb).ok())
                        .unwrap_or_default();
                    let _ = fs::create_dir_all(&ns_dir);
                    let _ = fs::write(ns_dir.join("namespace.byov"), &byov_bytes);
                    let _ = tombstones.save(&ns_dir.join("namespace.byov"));
                    ByovNamespaceStore::decode_bytes(&ns_dir, &byov_bytes, tombstones)?
                } else {
                    ByovNamespaceStore::open_or_create(&ns_dir, default_dim.max(4))?
                }
            } else {
                ByovNamespaceStore::open_or_create(&ns_dir, default_dim.max(4))?
            }
        } else {
            ByovNamespaceStore::open_or_create(&ns_dir, default_dim.max(4))?
        };
        let arc = Arc::new(Mutex::new(store));
        g.insert(
            key,
            ResidentNamespaceEntry {
                store: arc.clone(),
                last_access_tick: tick,
            },
        );
        Ok(arc)
    }

    /// Upserts a batch of records into `namespace` under the default tenant (or `tenant.namespace` if qualified).
    pub fn upsert(
        &self,
        namespace: &str,
        records: Vec<ByovRecordInput>,
    ) -> Result<(usize, usize), String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(DEFAULT_TENANT, namespace);
        self.upsert_for_tenant(&t, &ns, records)
    }

    /// Upserts a batch of records into `(tenant, namespace)` (automatically tombstoning previous versions
    /// of existing primary keys). Returns `(inserted_count, updated_count)`.
    pub fn upsert_for_tenant(
        &self,
        tenant: &str,
        namespace: &str,
        records: Vec<ByovRecordInput>,
    ) -> Result<(usize, usize), String> {
        let (t, ns_name) = Self::resolve_tenant_and_namespace(tenant, namespace);
        let dim = records
            .iter()
            .find_map(|r| r.vector.as_ref().map(|v| v.len()))
            .or_else(|| self.embedder.as_ref().map(|e| e.dim))
            .unwrap_or(128);
        let ns_arc = self.get_or_create_tenant_namespace(&t, &ns_name, dim)?;
        let mut ns = ns_arc.lock().unwrap();
        let res = ns.upsert_batch(records, self.embedder.as_deref())?;
        self.sync_namespace_to_bucket(&t, &ns_name, &mut ns)?;
        Ok(res)
    }

    /// Tombstones a slice of primary-key IDs in `namespace`. Returns number of newly tombstoned rows.
    pub fn delete_ids(&self, namespace: &str, ids: &[String]) -> Result<usize, String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(DEFAULT_TENANT, namespace);
        self.delete_ids_for_tenant(&t, &ns, ids)
    }

    pub fn delete_ids_for_tenant(
        &self,
        tenant: &str,
        namespace: &str,
        ids: &[String],
    ) -> Result<usize, String> {
        let (t, ns_name) = Self::resolve_tenant_and_namespace(tenant, namespace);
        let ns_arc = self.get_or_create_tenant_namespace(&t, &ns_name, 128)?;
        let mut ns = ns_arc.lock().unwrap();
        let n = ns.delete_ids(ids)?;
        self.sync_namespace_to_bucket(&t, &ns_name, &mut ns)?;
        Ok(n)
    }

    /// Runs a filtered IVF `int8` ANN search over `namespace`, skipping tombstoned rows.
    pub fn query_ann(
        &self,
        namespace: &str,
        query_vec: &[f32],
        top_k: usize,
        nprobe: usize,
        filter: Option<&VectorFilter>,
    ) -> Result<Vec<VectorSearchHit>, String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(DEFAULT_TENANT, namespace);
        self.query_ann_for_tenant(&t, &ns, query_vec, top_k, nprobe, filter)
    }

    pub fn query_ann_for_tenant(
        &self,
        tenant: &str,
        namespace: &str,
        query_vec: &[f32],
        top_k: usize,
        nprobe: usize,
        filter: Option<&VectorFilter>,
    ) -> Result<Vec<VectorSearchHit>, String> {
        self.query_for_tenant(tenant, namespace, VectorRank::Ann(query_vec, nprobe), top_k, filter)
    }

    pub fn query_bm25_for_tenant(
        &self,
        tenant: &str,
        namespace: &str,
        query_str: &str,
        top_k: usize,
        filter: Option<&VectorFilter>,
    ) -> Result<Vec<VectorSearchHit>, String> {
        self.query_for_tenant(tenant, namespace, VectorRank::Bm25(query_str), top_k, filter)
    }

    pub(crate) fn query_for_tenant(
        &self,
        tenant: &str,
        namespace: &str,
        rank: VectorRank<'_>,
        top_k: usize,
        filter: Option<&VectorFilter>,
    ) -> Result<Vec<VectorSearchHit>, String> {
        let default_dim = match rank {
            VectorRank::Ann(v, _) => v.len(),
            _ => 128,
        };
        let handle = self.get_or_create_tenant_namespace(tenant, namespace, default_dim)?;
        handle.lock().unwrap().query_hits(rank, top_k, filter)
    }

    pub fn active_rows(&self, namespace: &str) -> Result<usize, String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(DEFAULT_TENANT, namespace);
        self.active_rows_for_tenant(&t, &ns)
    }

    pub fn active_rows_for_tenant(&self, tenant: &str, namespace: &str) -> Result<usize, String> {
        let ns_arc = self.get_or_create_tenant_namespace(tenant, namespace, 128)?;
        let ns = ns_arc.lock().unwrap();
        Ok(ns.active_rows())
    }

    /// Compacts all resident or on-disk/object-store namespaces belonging to `tenant`.
    pub fn maintain_tenant(&self, tenant: &str) -> Result<usize, String> {
        let namespaces = self.list_namespaces(tenant);
        let mut compacted = 0usize;
        for ns_name in namespaces {
            let (t, ns_clean) = Self::resolve_tenant_and_namespace(tenant, &ns_name);
            let ns_arc = self.get_or_create_tenant_namespace(&t, &ns_clean, 128)?;
            let mut ns = ns_arc.lock().unwrap();
            ns.compact_ivf()?;
            self.sync_namespace_to_bucket(&t, &ns_clean, &mut ns)?;
            compacted += 1;
        }
        Ok(compacted)
    }

    /// True if this process has created or loaded any vector namespace for `tenant`.
    pub fn has_loaded_tenant(&self, tenant: &str) -> bool {
        let t = sanitize_ident(if tenant.is_empty() { DEFAULT_TENANT } else { tenant });
        self.namespaces.lock().unwrap().keys().any(|(k, _)| k == &t)
    }

    /// Lists all known tenants with vector namespaces in `ObjectStore`, on disk, or in memory.
    pub fn list_tenants(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        {
            let g = self.namespaces.lock().unwrap();
            for (t, _) in g.keys() {
                set.insert(t.clone());
            }
        }
        if let Some(ref bucket) = self.bucket {
            if let Ok(objs) = bucket.list("vectors/tenants/") {
                for obj in objs {
                    if let Some(rest) = obj.key.strip_prefix("vectors/tenants/") {
                        if let Some((t, _)) = rest.split_once('/') {
                            if !t.is_empty() {
                                set.insert(t.to_string());
                            }
                        }
                    }
                }
            }
        }
        let tenants_root = self.root_dir.join("tenants");
        if let Ok(rd) = fs::read_dir(&tenants_root) {
            for ent in rd.flatten() {
                if ent.path().is_dir() {
                    if let Some(name) = ent.file_name().to_str() {
                        set.insert(name.to_string());
                    }
                }
            }
        }
        if let Ok(rd) = fs::read_dir(&self.root_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() && p.join("namespace.byov").exists() {
                    set.insert(DEFAULT_TENANT.to_string());
                }
            }
        }
        set.into_iter().collect()
    }

    /// Lists all namespaces belonging to `tenant` in `ObjectStore`, on disk, or in memory.
    pub fn list_namespaces(&self, tenant: &str) -> Vec<String> {
        let t = sanitize_ident(if tenant.is_empty() {
            DEFAULT_TENANT
        } else {
            tenant
        });
        let mut set = BTreeSet::new();
        {
            let g = self.namespaces.lock().unwrap();
            for (kt, kns) in g.keys() {
                if kt == &t {
                    set.insert(kns.clone());
                }
            }
        }
        if let Some(ref bucket) = self.bucket {
            let cached = self.bucket_namespaces.lock().unwrap().get(&t).cloned();
            match cached {
                Some(known) => set.extend(known),
                None => {
                    let prefix = format!("vectors/tenants/{}/", t);
                    if let Ok(objs) = bucket.list(&prefix) {
                        let mut found = BTreeSet::new();
                        for obj in objs {
                            if let Some(rest) = obj.key.strip_prefix(&prefix) {
                                if let Some((ns, file)) = rest.split_once('/') {
                                    if file == "namespace.byov" && !ns.is_empty() {
                                        found.insert(ns.to_string());
                                    }
                                }
                            }
                        }
                        set.extend(found.iter().cloned());
                        self.bucket_namespaces.lock().unwrap().insert(t.clone(), found);
                    }
                }
            }
        }
        let t_dir = self.root_dir.join("tenants").join(&t);
        if let Ok(rd) = fs::read_dir(&t_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() && p.join("namespace.byov").exists() {
                    if let Some(name) = ent.file_name().to_str() {
                        set.insert(name.to_string());
                    }
                }
            }
        }
        if t == DEFAULT_TENANT {
            if let Ok(rd) = fs::read_dir(&self.root_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_dir() && p.join("namespace.byov").exists() {
                        if let Some(name) = ent.file_name().to_str() {
                            if name != "tenants" {
                                set.insert(name.to_string());
                            }
                        }
                    }
                }
            }
        }
        set.into_iter().collect()
    }
}

pub(crate) fn valid_namespace_component(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn sanitize_ident(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return DEFAULT_TENANT.to_string();
    }
    trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model2vec_safetensors_and_vector_store_tombstones() {
        let dir = PathBuf::from(format!("/tmp/pikatel_vec_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let m2v_dir = dir.join("m2v");
        let (_, _, vocab_sz, dim) = init_model2vec_bundle(&m2v_dir).unwrap();
        assert_eq!(dim, 128);
        assert!(vocab_sz > 100);

        let weights = Arc::new(Model2VecWeights::load_dir(&m2v_dir).unwrap());
        let mut emb = vec![0.0f32; 128];
        weights.embed_f32(b"clickhouse columnar compression", &mut emb);
        assert_eq!(emb.len(), 128);
        assert!(emb.iter().any(|&x| x != 0.0));

        let vstore = VectorStore::open(dir.join("namespaces"), Some(weights)).unwrap();
        let mut a1 = HashMap::new();
        a1.insert("lang".into(), "rust".into());
        a1.insert("ver".into(), "v1".into());

        let mut a2 = HashMap::new();
        a2.insert("lang".into(), "go".into());
        a2.insert("ver".into(), "v1".into());

        let (ins, upd) = vstore
            .upsert(
                "code",
                vec![
                    ByovRecordInput {
                        id: "doc_1".into(),
                        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                        text: "simd bitpacking v1".into(),
                        attributes: a1,
                    },
                    ByovRecordInput {
                        id: "doc_2".into(),
                        vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                        text: "http handler".into(),
                        attributes: a2,
                    },
                    ByovRecordInput {
                        id: "doc_3".into(),
                        vector: Some(vec![0.9, 0.1, 0.0, 0.0]),
                        text: "to be deleted".into(),
                        attributes: HashMap::from([("lang".into(), "rust".into())]),
                    },
                ],
            )
            .unwrap();
        assert_eq!(ins, 3);
        assert_eq!(upd, 0);

        // Update doc_1 to v2 and delete doc_3
        let (_, upd2) = vstore
            .upsert(
                "code",
                vec![ByovRecordInput {
                    id: "doc_1".into(),
                    vector: Some(vec![0.98, 0.02, 0.0, 0.0]),
                    text: "simd bitpacking v2".into(),
                    attributes: HashMap::from([
                        ("lang".into(), "rust".into()),
                        ("ver".into(), "v2".into()),
                    ]),
                }],
            )
            .unwrap();
        assert_eq!(upd2, 1);

        let del = vstore.delete_ids("code", &["doc_3".to_string()]).unwrap();
        assert_eq!(del, 1);
        assert_eq!(vstore.active_rows("code").unwrap(), 2);

        let filter = VectorFilter::CmpStr {
            col: "lang".into(),
            op: CmpOp::Eq,
            val: "rust".into(),
        };
        let hits = vstore
            .query_ann("code", &[1.0, 0.0, 0.0, 0.0], 5, 4, Some(&filter))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "doc_1");
        assert_eq!(hits[0].attributes.get("ver").map(|s| s.as_str()), Some("v2"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_tenant_isolation_lru_eviction_and_lazy_payload_materialization() {
        let dir = PathBuf::from(format!(
            "/tmp/pikatel_vec_multitenant_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        // Create a VectorStore with a small resident cap (4 namespaces) to verify LRU eviction across 12 tenants
        let vstore = VectorStore::open_with_capacity(&dir, None, 4).unwrap();
        for t_idx in 0..12 {
            let tenant = format!("tenant_{}", t_idx);
            let mut vec = vec![0.0f32; 8];
            vec[t_idx % 8] = 10.0; // Deliberately unnormalized magnitude to verify L2 normalization
            vstore
                .upsert_for_tenant(
                    &tenant,
                    "docs",
                    vec![
                        ByovRecordInput {
                            id: format!("id_{}_a", t_idx),
                            vector: Some(vec.clone()),
                            text: format!("runbook for {}", tenant),
                            attributes: HashMap::from([
                                ("env".into(), "prod".into()),
                                ("owner".into(), tenant.clone()),
                            ]),
                        },
                        ByovRecordInput {
                            id: format!("id_{}_b", t_idx),
                            vector: Some(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                            text: format!("staging notes for {}", tenant),
                            attributes: HashMap::from([("env".into(), "staging".into())]),
                        },
                    ],
                )
                .unwrap();
        }

        // Resident count must stay strictly bounded at <= 4 despite 12 tenants being created
        assert_eq!(vstore.resident_namespaces_count(), 4);
        assert_eq!(vstore.evictions_count(), 8);
        assert_eq!(vstore.list_tenants().len(), 12);

        // Query an evicted tenant ("tenant_0") -> transparently reloads from BYV2 on disk!
        let mut q = vec![0.0f32; 8];
        q[0] = 1.0;
        let filter = VectorFilter::CmpStr {
            col: "env".into(),
            op: CmpOp::Eq,
            val: "prod".into(),
        };
        let hits = vstore
            .query_ann_for_tenant("tenant_0", "docs", &q, 5, 2, Some(&filter))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "id_0_a");
        assert_eq!(
            hits[0].attributes.get("owner").map(|s| s.as_str()),
            Some("tenant_0")
        );

        // Verify lazy payload materialization directly from the cold section on disk
        let ns_arc = vstore
            .get_or_create_tenant_namespace("tenant_0", "docs", 8)
            .unwrap();
        let ns = ns_arc.lock().unwrap();
        let (mat_id, mat_text, mat_attrs) = ns.materialize_row_from_disk(0).unwrap();
        assert_eq!(mat_id, "id_0_a");
        assert_eq!(mat_text, "runbook for tenant_0");
        assert_eq!(mat_attrs.get("env").map(|s| s.as_str()), Some("prod"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_vector_store_object_store_persistence_and_stateless_reload() {
        use crate::storage::MemBucket;

        let bucket = MemBucket::new();
        let dir1 = PathBuf::from(format!("/tmp/pikatel_vec_obj1_{}", std::process::id()));
        let dir2 = PathBuf::from(format!("/tmp/pikatel_vec_obj2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir1);
        let _ = fs::remove_dir_all(&dir2);

        {
            let v1 = VectorStore::open_with_bucket(&dir1, bucket.clone(), None).unwrap();
            v1.upsert_for_tenant(
                "acme",
                "runbooks",
                vec![
                    ByovRecordInput {
                        id: "rb-1".into(),
                        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                        text: "restart primary".into(),
                        attributes: HashMap::from([("sev".into(), "p1".into())]),
                    },
                    ByovRecordInput {
                        id: "rb-2".into(),
                        vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                        text: "clear cache".into(),
                        attributes: HashMap::from([("sev".into(), "p2".into())]),
                    },
                ],
            )
            .unwrap();
            v1.delete_ids_for_tenant("acme", "runbooks", &["rb-2".to_string()])
                .unwrap();
        }
        // Wipe dir1 completely and open a stateless VectorStore on dir2 backed only by `bucket`
        let _ = fs::remove_dir_all(&dir1);
        let v2 = VectorStore::open_with_bucket(&dir2, bucket, None).unwrap();
        assert!(v2.list_tenants().contains(&"acme".to_string()));
        assert!(v2.list_namespaces("acme").contains(&"runbooks".to_string()));
        assert_eq!(v2.active_rows_for_tenant("acme", "runbooks").unwrap(), 1);
        let hits = v2
            .query_ann_for_tenant("acme", "runbooks", &[1.0, 0.0, 0.0, 0.0], 5, 2, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "rb-1");

        let _ = fs::remove_dir_all(&dir2);
    }
}
