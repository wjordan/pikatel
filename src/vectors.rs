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

    fn record(id: &str, text: &str, vector: Option<Vec<f32>>) -> ByovRecordInput {
        ByovRecordInput { id: id.into(), text: text.into(), vector, attributes: HashMap::new() }
    }

    #[test]
    fn text_upserts_use_the_loaded_model() {
        let dir = std::env::temp_dir().join(format!("pikatel-model-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let header = br#"{"embeddings":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}}      "#;
        let mut model = (header.len() as u64).to_le_bytes().to_vec();
        model.extend_from_slice(header);
        for weight in [1f32, 0., 0., 0., 0., 1., 0., 0.] {
            model.extend_from_slice(&weight.to_le_bytes());
        }
        fs::write(dir.join("model.safetensors"), model).unwrap();
        fs::write(dir.join("tokenizer.json"), br#"{"model":{"vocab":{"cache":0,"disk":1}}}"#).unwrap();
        let weights = Model2VecWeights::load_dir(&dir).unwrap();
        let store = VectorStore::open(dir.join("namespaces"), Some(Arc::new(weights))).unwrap();
        store.upsert("docs", vec![record("a", "disk", None), record("b", "cache", None)]).unwrap();
        let hits = store.query_ann("docs", &[1., 0., 0., 0.], 1, 2, None).unwrap();
        assert_eq!(hits[0].id, "b");
        assert!((hits[0].score - 1.).abs() < 1e-5);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn evicted_namespaces_reload_their_own_payloads() {
        let dir = std::env::temp_dir().join(format!("pikatel-vector-lru-{}", std::process::id()));
        let store = VectorStore::open_with_capacity(&dir, None, 2).unwrap();
        for tenant in ["a", "b", "c"] {
            let mut row = record(tenant, "runbook", Some(vec![10., 0., 0., 0.]));
            row.attributes.insert("owner".into(), tenant.into());
            store.upsert_for_tenant(tenant, "docs", vec![row]).unwrap();
        }
        assert_eq!(store.resident_namespaces_count(), 2);
        assert_eq!(store.evictions_count(), 1);
        assert_eq!(store.list_tenants(), ["a", "b", "c"]);
        let handle = store.get_or_create_tenant_namespace("a", "docs", 4).unwrap();
        assert_eq!(store.evictions_count(), 2, "oldest tenant reloaded");
        let (id, text, attrs) = handle.lock().unwrap().materialize_row_from_disk(0).unwrap();
        assert_eq!((id.as_str(), text.as_str(), attrs["owner"].as_str()), ("a", "runbook", "a"));
        fs::remove_dir_all(dir).unwrap();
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
                vec![record("rb-1", "restart primary", Some(vec![1., 0., 0., 0.])),
                     record("rb-2", "clear cache", Some(vec![0., 1., 0., 0.]))],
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
