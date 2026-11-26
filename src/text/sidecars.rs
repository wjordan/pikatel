//! File ownership and publication for the offline search adapters.
use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};
use log_object::platform::MmapBytes;

static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<MmapBytes>>>> = OnceLock::new();

pub(super) fn postings_sidecar_path(object: &Path) -> PathBuf {
    let mut path = object.as_os_str().to_os_string();
    path.push(".postings");
    PathBuf::from(path)
}
pub(super) fn load_sidecar(path: &Path) -> Option<Arc<MmapBytes>> {
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    let len = fs::metadata(path).ok()?.len() as usize;
    if len == 0 {
        return None;
    }
    if let Some(mapped) = cache.get(path).filter(|m| m.len() == len) {
        return Some(mapped.clone());
    }
    let mapped = Arc::new(MmapBytes::open(path).ok()?);
    cache.insert(path.to_path_buf(), mapped.clone());
    Some(mapped)
}

pub(super) fn write_sidecar(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(name);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        file.write_all(bytes).map_err(|e| e.to_string())?;
        // Readers keep their old mapping until their last Arc drops. Never truncate its inode.
        let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
        fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        cache.remove(path);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replacing_a_sidecar_keeps_existing_readers_valid() {
        let path = std::env::temp_dir().join(format!("text-sidecar-{}", std::process::id()));
        write_sidecar(&path, b"old").unwrap();
        let old = load_sidecar(&path).unwrap();
        write_sidecar(&path, b"new").unwrap();
        let new = load_sidecar(&path).unwrap();
        assert_eq!(&old[..], b"old");
        assert_eq!(&new[..], b"new");
        write_sidecar(&path, b"longer").unwrap();
        assert_eq!(&old[..], b"old");
        assert_eq!(&new[..], b"new");
        CACHE.get().unwrap().lock().unwrap().remove(&path);
        fs::remove_file(path).unwrap();
    }
}
