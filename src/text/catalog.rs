use super::rows;
use crate::storage::{decode_manifest_doc, FsBucket, KeyScheme, ObjectStore};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::fs;

// ---- Manifest & Store Discovery ---------------------------------------------

#[derive(Clone, Debug)]
pub struct ObjMeta {
    pub path: PathBuf,
    pub key: String,
    pub size: u64,
}

pub(super) fn load_store_objects(path: &Path, only_1d: bool) -> Result<Vec<ObjMeta>, String> {
    if path.is_file() {
        let meta = fs::metadata(path).map_err(|e| e.to_string())?;
        return Ok(vec![ObjMeta {
            path: path.to_path_buf(),
            key: path.to_string_lossy().into_owned(),
            size: meta.len(),
        }]);
    }
    let bucket = path.join("bucket");
    let root = if bucket.join("logs").is_dir() { bucket.as_path() } else { path };
    if !root.is_dir() { return Err(format!("{} is not a store directory", root.display())); }
    let mut manifests: BTreeSet<_> = rows::discover_manifests(root)?.into_iter()
        .filter(|(prefix, _)| !prefix.starts_with("metrics/") && !prefix.starts_with("traces/"))
        .collect();

    // Deferred server writes can precede an owner's first manifest.
    let log_root = root.join("logs");
    if log_root.is_dir() && !only_1d {
        for tenant in directories(&log_root)? {
            let raw = log_root.join(&tenant).join("raw");
            if raw.is_dir() {
                for owner in directories(&raw)? { manifests.insert((format!("logs/{tenant}"), owner)); }
            }
        }
    }
    if manifests.is_empty() && !log_root.is_dir() {
        return Err(format!("no log manifest found under {}", root.display()));
    }

    let bucket = FsBucket::open(root).map_err(|e| e.to_string())?;
    let keys = KeyScheme { root: "logs".into(), ext: ".tslog".into(), timestamp_unit_ns: 1 };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for (prefix, owner) in manifests {
        let manifest_path = root.join(format!("{prefix}/_manifest/{owner}.json"));
        let data = match fs::read(&manifest_path) {
            Ok(data) => Some(data),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("{}: {e}", manifest_path.display())),
        };
        let mut add = |key: String, level: &str, size| -> Result<(), String> {
            let rel = Path::new(&key);
            if !rel.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
                return Err(format!("invalid manifest object key {key:?}"));
            }
            if rel.extension().is_some_and(|ext| ext == "tslog")
                && (!only_1d || level == "1d") && seen.insert(key.clone()) {
                out.push(ObjMeta { path: root.join(rel), key, size });
            }
            Ok(())
        };
        let doc = match data {
            None => crate::storage::ManifestDoc { tail: true, ..Default::default() },
            Some(data) => match decode_manifest_doc(&data) {
                Ok(doc) => doc,
                Err(server_error) => {
                    let (objects, _) = rows::parse_manifest(&data).map_err(|e|
                        format!("{}: {e} ({server_error})", manifest_path.display()))?;
                    for obj in objects { add(obj.key, &obj.level, obj.size)?; }
                    continue;
                }
            }
        };
        for obj in doc.objects { add(obj.key, &obj.level, obj.size)?; }
        if let Some(tenant) = prefix.strip_prefix("logs/").filter(|_| doc.tail && !only_1d) {
            let retired: HashSet<_> = doc.retired.iter().map(|o| &o.key).collect();
            let raw = bucket.list(&keys.owner_level_prefix(tenant, "raw", &owner)).map_err(|e| e.to_string())?;
            for obj in keys.manifest_from_keys(&raw, &owner) {
                if !retired.contains(&obj.key) { add(obj.key, &obj.level, obj.size)?; }
            }
        }
    }
    Ok(out)
}

fn directories(path: &Path) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for entry in fs::read_dir(path).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{ManifestDoc, RetiredObj, encode_manifest_doc};

    #[test]
    fn discovers_server_logs_across_owners_including_deferred_raw_writes() {
        let data = std::env::temp_dir().join(format!("pikatel-search-discovery-{}", std::process::id()));
        let root = data.join("bucket");
        let bucket = FsBucket::open(&root).unwrap();
        let keys = KeyScheme { root: "logs".into(), ext: ".tslog".into(), timestamp_unit_ns: 1 };
        let live = keys.object_key("tenant", "1d", "a", 1, 2, 0);
        let old = keys.object_key("tenant", "raw", "a", 1, 1, 1);
        let tail = keys.object_key("tenant", "raw", "a", 3, 3, 2);
        let peer = keys.object_key("tenant", "raw", "b", 4, 4, 0);
        for key in [&live, &tail, &old, &peer] { bucket.put(key, b"log").unwrap(); }
        let doc = ManifestDoc {
            objects: keys.manifest_from_keys(&bucket.list("logs/tenant/1d/").unwrap(), "a"),
            retired: vec![RetiredObj { key: old, at: 3 }],
            tail: true, ..Default::default()
        };
        bucket.put(&keys.manifest_key("tenant", "a"), &encode_manifest_doc(&doc)).unwrap();
        bucket.put("metrics/tenant/_manifest/a.json", b"ignored").unwrap();
        let found = |dir: &Path, final_only| load_store_objects(dir, final_only).unwrap()
            .into_iter().map(|o| { assert!(o.path.is_file()); o.key }).collect::<Vec<_>>();
        assert_eq!(found(&data, false), [live.clone(), tail, peer]);
        assert_eq!(found(&root, true), [live]);
        fs::remove_dir_all(data).unwrap();
    }
}
