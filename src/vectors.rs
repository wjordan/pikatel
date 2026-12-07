//! Vector & RAG Engine (`Model2VecWeights` zero-copy `.safetensors` + `tokenizer.json` loader,
//! `ByovNamespaceStore` `COL_VECTOR` `int8` affine quantization + dynamic `sqrt(N)` IVF +
//! primary-key tombstones, and multi-tenant LRU-bounded `VectorStore`).

pub use crate::text::{
    BYOV_TAIL_COMPACT_THRESHOLD, ByovNamespaceStore, ByovRecordInput, CmpOp, Model2VecWeights,
    QuantizedVecEntry, SafetensorDtype, VectorFilter, TombstoneIndex,
};
use crate::storage::ObjectStore;

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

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

type NamespaceHandle = Arc<Mutex<ByovNamespaceStore>>;

#[derive(Default)]
struct NamespaceCache {
    resident: HashMap<(String, String), ResidentNamespaceEntry>,
    borrowed: HashMap<(String, String), Weak<Mutex<ByovNamespaceStore>>>,
}

struct ResidentNamespaceEntry {
    store: Arc<Mutex<ByovNamespaceStore>>,
    last_access_tick: u64,
}

/// Multi-tenant, multi-namespace BYOV vector store managing mutable RAG / code-search namespaces
/// with primary-key upserts, deletion bitmaps, cost-based filtered IVF `int8` ANN search,
/// `ObjectStore` (`S3Bucket` / `FsBucket` / `MemBucket`) persistence, and an LRU-bounded resident
/// namespace cache so a single node can serve arbitrary numbers of tenants.
pub struct VectorStore {
    root_dir: PathBuf,
    bucket: Option<Arc<dyn ObjectStore>>,
    namespaces: Mutex<NamespaceCache>,
    max_resident_namespaces: usize,
    access_clock: AtomicU64,
    evictions: AtomicU64,
    embedder: RwLock<Option<Arc<Model2VecWeights>>>,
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
            namespaces: Mutex::default(),
            max_resident_namespaces: max_resident_namespaces.max(1),
            access_clock: AtomicU64::new(1),
            evictions: AtomicU64::new(0),
            embedder: RwLock::new(embedder),
        })
    }

    pub fn bucket(&self) -> Option<&Arc<dyn ObjectStore>> {
        self.bucket.as_ref()
    }

    pub fn embedder(&self) -> Option<Arc<Model2VecWeights>> {
        self.embedder.read().unwrap().clone()
    }

    pub fn set_embedder(&self, embedder: Option<Arc<Model2VecWeights>>) {
        *self.embedder.write().unwrap() = embedder;
    }

    pub fn resident_namespaces_count(&self) -> usize {
        self.namespaces.lock().unwrap().resident.len()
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

    fn namespace_dir(&self, tenant: &str, namespace: &str) -> Result<PathBuf, String> {
        let t = sanitize_ident(if tenant.is_empty() {
            DEFAULT_TENANT
        } else {
            tenant
        });
        let ns = sanitize_ident(namespace);
        if self.bucket.is_none() && t == DEFAULT_TENANT {
            let legacy_dir = self.root_dir.join(&ns);
            if legacy_dir.join("namespace.byov").try_exists().map_err(|e| e.to_string())? {
                return Ok(legacy_dir);
            }
        }
        Ok(self.root_dir.join("tenants").join(t).join(ns))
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
        self.namespace(tenant, namespace, Some(default_dim))?.ok_or_else(|| "namespace creation failed".into())
    }

    pub(crate) fn find_tenant_namespace(&self, tenant: &str, namespace: &str) -> Result<Option<NamespaceHandle>, String> {
        let Some(handle) = self.namespace(tenant, namespace, None)? else { return Ok(None); };
        {
            let mut store = handle.lock().unwrap();
            store.refresh_if_needed()?;
            if !store.is_committed() { return Ok(None); }
        }
        Ok(Some(handle))
    }

    fn namespace(&self, tenant: &str, namespace: &str, create_dim: Option<usize>) -> Result<Option<NamespaceHandle>, String> {
        let key = Self::resolve_tenant_and_namespace(tenant, namespace);
        let tick = self.access_clock.fetch_add(1, Ordering::Relaxed);
        let mut cache = self.namespaces.lock().unwrap();
        if let Some(entry) = cache.resident.get_mut(&key) {
            entry.last_access_tick = tick;
            return Ok(Some(entry.store.clone()));
        }
        let handle = match cache.borrowed.remove(&key).and_then(|weak| weak.upgrade()) {
            Some(handle) => handle,
            None => {
                let (tenant, name) = &key;
                let dir = self.namespace_dir(tenant, name)?;
                let store = if let Some(bucket) = &self.bucket {
                    let path = format!("vectors/tenants/{tenant}/{name}/namespace.byov");
                    ByovNamespaceStore::open_bucket(&dir, bucket, &path, create_dim)?
                } else {
                    ByovNamespaceStore::open_existing(&dir)?.or_else(|| create_dim.map(|dim| ByovNamespaceStore::empty(&dir, dim)))
                };
                let Some(store) = store else { return Ok(None); };
                Arc::new(Mutex::new(store))
            }
        };
        if cache.resident.len() >= self.max_resident_namespaces {
            let oldest = cache.resident.iter().min_by_key(|(_, e)| e.last_access_tick).unwrap().0.clone();
            let entry = cache.resident.remove(&oldest).unwrap();
            // A caller can still hold this mutex. A later request must join it until the last handle drops.
            cache.borrowed.retain(|_, weak| weak.strong_count() != 0);
            if Arc::strong_count(&entry.store) > 1 {
                cache.borrowed.insert(oldest, Arc::downgrade(&entry.store));
            }
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
        cache.resident.insert(key, ResidentNamespaceEntry { store: handle.clone(), last_access_tick: tick });
        Ok(Some(handle))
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
        let embedder = self.embedder();
        let dim = records
            .iter()
            .find_map(|r| r.vector.as_ref().map(|v| v.len()))
            .or_else(|| embedder.as_ref().map(|e| e.dim))
            .unwrap_or(128);
        let ns_arc = self.get_or_create_tenant_namespace(&t, &ns_name, dim)?;
        let mut ns = ns_arc.lock().unwrap();
        ns.upsert_batch(records, embedder.as_deref())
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
        let Some(handle) = self.find_tenant_namespace(tenant, namespace)? else { return Ok(0); };
        handle.lock().unwrap().delete_ids(ids)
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
        let Some(handle) = self.find_tenant_namespace(tenant, namespace)? else { return Ok(Vec::new()); };
        handle.lock().unwrap().query_hits(rank, top_k, filter)
    }

    pub fn active_rows(&self, namespace: &str) -> Result<usize, String> {
        let (t, ns) = Self::resolve_tenant_and_namespace(DEFAULT_TENANT, namespace);
        self.active_rows_for_tenant(&t, &ns)
    }

    pub fn active_rows_for_tenant(&self, tenant: &str, namespace: &str) -> Result<usize, String> {
        let Some(handle) = self.find_tenant_namespace(tenant, namespace)? else { return Ok(0); };
        Ok(handle.lock().unwrap().active_rows())
    }

    /// Compacts all resident or on-disk/object-store namespaces belonging to `tenant`.
    pub fn maintain_tenant(&self, tenant: &str) -> Result<usize, String> {
        self.maintain_namespaces(tenant, self.try_list_namespaces(tenant)?)
    }

    pub(crate) fn maintain_namespaces(&self, tenant: &str, names: Vec<String>) -> Result<usize, String> {
        let mut compacted = 0;
        for name in names {
            let Some(ns_arc) = self.find_tenant_namespace(tenant, &name)? else { continue; };
            let mut ns = ns_arc.lock().unwrap();
            ns.compact_ivf()?;
            compacted += 1;
        }
        Ok(compacted)
    }

    /// True if this process has created or loaded any vector namespace for `tenant`.
    pub fn has_loaded_tenant(&self, tenant: &str) -> bool {
        let t = sanitize_ident(if tenant.is_empty() { DEFAULT_TENANT } else { tenant });
        self.namespaces.lock().unwrap().resident.keys().any(|(k, _)| k == &t)
    }

    /// Lists all known tenants with vector namespaces in `ObjectStore`, on disk, or in memory.
    pub fn list_tenants(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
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
        if self.bucket.is_some() { return set.into_iter().collect(); }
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

    /// Best-effort catalog lookup for library callers. Use `try_list_namespaces` to report storage failures.
    pub fn list_namespaces(&self, tenant: &str) -> Vec<String> {
        self.try_list_namespaces(tenant).unwrap_or_default()
    }

    /// Lists the namespace snapshots published for a tenant.
    pub fn try_list_namespaces(&self, tenant: &str) -> Result<Vec<String>, String> {
        let tenant = sanitize_ident(tenant);
        let mut names = BTreeSet::new();
        if let Some(bucket) = &self.bucket {
            let prefix = format!("vectors/tenants/{tenant}/");
            for object in bucket.list(&prefix)? {
                if let Some(name) = object.key.strip_prefix(&prefix).and_then(|k| k.strip_suffix("/namespace.byov")) {
                    if valid_namespace_component(name) { names.insert(name.to_owned()); }
                }
            }
        } else {
            let mut list_dir = |dir: &Path| -> Result<(), String> {
                let entries = match fs::read_dir(dir) {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                    Err(e) => return Err(e.to_string()),
                };
                for entry in entries {
                    let entry = entry.map_err(|e| e.to_string())?;
                    if entry.file_type().map_err(|e| e.to_string())?.is_dir()
                        && entry.path().join("namespace.byov").try_exists().map_err(|e| e.to_string())? {
                        if let Some(name) = entry.file_name().to_str() { names.insert(name.to_owned()); }
                    }
                }
                Ok(())
            };
            list_dir(&self.root_dir.join("tenants").join(&tenant))?;
            if tenant == DEFAULT_TENANT { list_dir(&self.root_dir)?; }
        }
        Ok(names.into_iter().collect())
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
    fn evicted_borrowed_handles_share_one_snapshot_and_failed_writes_can_retry() {
        let dir = std::env::temp_dir().join(format!("pikatel-vector-handles-{}", std::process::id()));
        let bucket = crate::storage::MemBucket::new();
        let open = || VectorStore::open_with_bucket_and_capacity(&dir, Some(bucket.clone()), None, 1).unwrap();
        let store = open();
        let row = |text| record(text, text, Some(vec![1., 0.]));
        let write = |store: &VectorStore, ns, id| store.upsert(ns, vec![row(id)]);
        write(&store, "docs", "seed").unwrap();
        let held = store.get_or_create_namespace("docs", 2).unwrap();
        write(&store, "other", "x").unwrap();
        write(&store, "docs", "second").unwrap();
        held.lock().unwrap().upsert_batch(vec![row("first")], None).unwrap();
        assert_eq!(open().active_rows("docs").unwrap(), 3);
        assert_eq!(store.resident_namespaces_count(), 1);
        assert_eq!(held.lock().unwrap().active_rows(), 3);

        let other = open();
        write(&other, "docs", "third").unwrap();
        assert!(write(&store, "docs", "fourth").is_err(), "the snapshot has changed");
        assert_eq!(held.lock().unwrap().active_rows(), 4);
        write(&store, "docs", "fourth").unwrap();
        assert_eq!(open().active_rows("docs").unwrap(), 5);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_namespace_reads_leave_no_state_and_storage_errors_propagate() {
        let dir = std::env::temp_dir().join(format!("pikatel-vector-lookup-{}", std::process::id()));
        let bucket_dir = dir.join("bucket");
        let bucket = crate::storage::FsBucket::open(&bucket_dir).unwrap();
        let store = VectorStore::open_with_bucket(dir.join("local"), bucket, None).unwrap();
        assert_eq!(store.active_rows("docs").unwrap(), 0);
        assert!(store.query_ann("docs", &[1.], 2, 2, None).unwrap().is_empty());
        assert_eq!(store.delete_ids("docs", &["x".into()]).unwrap(), 0);
        assert!(store.try_list_namespaces(DEFAULT_TENANT).unwrap().is_empty());
        assert_eq!(store.resident_namespaces_count(), 0);

        let path = bucket_dir.join("vectors/tenants/default/docs/namespace.byov");
        fs::create_dir_all(&path).unwrap(); // A read error distinct from a missing object.
        assert!(store.upsert("docs", vec![record("x", "", Some(vec![1.]))]).is_err());
        assert!(store.query_ann("docs", &[1.], 1, 1, None).is_err());
        assert_eq!(store.resident_namespaces_count(), 0);

        fs::remove_dir(&path).unwrap();
        store.upsert("docs", vec![record("x", "", Some(vec![1.]))]).unwrap();
        let saved = path.with_extension("saved");
        fs::rename(&path, &saved).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(store.delete_ids("docs", &["x".into()]).is_err());
        assert!(store.active_rows("docs").is_err(), "failed publication and refresh require a fresh read");
        fs::remove_dir(&path).unwrap();
        fs::rename(saved, path).unwrap();
        assert_eq!(store.active_rows("docs").unwrap(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejected_local_write_leaves_the_last_committed_rows_visible() {
        let dir = std::env::temp_dir().join(format!("pikatel-vector-rollback-{}", std::process::id()));
        let mut ns = ByovNamespaceStore::open_or_create(&dir, 2).unwrap();
        let row = |text| record("a", text, Some(vec![1., 0.]));
        ns.upsert_batch(vec![row("old")], None).unwrap();
        let path = dir.join("namespace.byov");
        let saved = dir.join("saved");
        fs::rename(&path, &saved).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(ns.upsert_batch(vec![row("new")], None).is_err());
        assert_eq!(ns.query_bm25("old", 1, None).len(), 1);
        assert!(ns.query_bm25("new", 1, None).is_empty());
        fs::remove_dir(&path).unwrap();
        fs::rename(saved, path).unwrap();
        ns.upsert_batch(vec![row("new")], None).unwrap();
        let reopened = ByovNamespaceStore::open_or_create(&dir, 2).unwrap();
        assert_eq!(reopened.active_rows(), 1);
        assert_eq!(reopened.query_bm25("new", 1, None).len(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_tombstones_are_required_and_migrate_with_the_rows() {
        let dir = std::env::temp_dir().join(format!("pikatel-vector-legacy-{}", std::process::id()));
        let path = dir.join("namespace.byov");
        let mut local = ByovNamespaceStore::open_or_create(&dir, 2).unwrap();
        local.upsert_batch(vec![record("a", "old", Some(vec![1., 0.])),
            record("a", "new", Some(vec![0., 1.]))], None).unwrap();
        let tomb = local.tombstones.serialize();
        // An older writer could accept a differently sized replacement in an existing namespace.
        local.vectors[1] = QuantizedVecEntry::from_f32_slice(&[0., 1., 0.]);
        let mut legacy = local.encode_bytes();
        legacy.truncate(legacy.len() - tomb.len());
        legacy[..4].copy_from_slice(b"BYV2");
        fs::write(&path, &legacy).unwrap();
        let tomb_path = TombstoneIndex::tomb_path(&path);
        assert!(ByovNamespaceStore::open_or_create(&dir, 2).is_err());
        fs::write(&tomb_path, b"bad tombstones").unwrap();
        assert!(ByovNamespaceStore::open_or_create(&dir, 2).is_err());
        fs::write(&tomb_path, &tomb).unwrap();
        let mut restored = ByovNamespaceStore::open_or_create(&dir, 2).unwrap();
        assert_eq!(restored.query_bm25("new", 2, None).len(), 1);
        assert!(restored.query_bm25("old", 2, None).is_empty());
        let peers = (0..15).map(|i| record(&format!("p{i}"), "peer", Some(vec![1., 0.]))).collect();
        restored.upsert_batch(peers, None).unwrap();
        restored.compact_ivf().unwrap(); // 16 active rows exercise centroid refinement.
        assert_eq!(restored.query_ann(&[0., 1.], 1, 16, None)[0].0, 1);
        restored.delete_ids(&["a".into()]).unwrap();
        fs::remove_file(&tomb_path).unwrap();
        assert_eq!(ByovNamespaceStore::open_or_create(&dir, 2).unwrap().active_rows(), 15);

        let bucket = crate::storage::MemBucket::new();
        let key = "vectors/tenants/default/docs/namespace.byov";
        bucket.put(key, &legacy).unwrap();
        let store = VectorStore::open_with_bucket(dir.join("cache"), bucket.clone(), None).unwrap();
        assert!(store.active_rows("docs").is_err());
        bucket.put(&format!("{key}.tomb"), &tomb).unwrap();
        assert_eq!(store.active_rows("docs").unwrap(), 1);
        assert_eq!(store.delete_ids("docs", &["a".into()]).unwrap(), 1);
        assert_eq!(&bucket.get(key).unwrap()[..4], b"BYV3");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_vector_store_object_store_persistence_and_stateless_reload() {
        use crate::storage::MemBucket;

        let bucket = MemBucket::new();
        let dir1 = std::env::temp_dir().join(format!("pikatel_vec_obj1_{}", std::process::id()));
        let dir2 = std::env::temp_dir().join(format!("pikatel_vec_obj2_{}", std::process::id()));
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
