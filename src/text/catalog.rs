use super::{rows};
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
    // Discover every tenant and owner manifest under the store.
    let manifests = rows::discover_manifests(path)?;
    if manifests.is_empty() {
        return Err(format!("no manifest found under {}", path.display()));
    }
    let mut out = Vec::new();
    for (prefix, owner) in manifests {
        let manifest_path = path.join(format!("{prefix}/_manifest/{owner}.json"));
        let data = fs::read(&manifest_path)
            .map_err(|e| format!("failed to read {}: {}", manifest_path.display(), e))?;
        let (objs, _) = rows::parse_manifest(&data)?;
        for o in objs.into_iter().filter(|o| !only_1d || o.level == "1d") {
            out.push(ObjMeta {
                path: path.join(&o.key),
                key: o.key,
                size: o.size,
            });
        }
    }
    Ok(out)
}
