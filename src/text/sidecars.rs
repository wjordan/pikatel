//! File ownership and publication for the offline search adapters.
use std::{
    fs,
    path::{Path, PathBuf},
    os::unix::fs::MetadataExt,
    sync::{Arc, OnceLock},
};
use log_object::platform::MmapBytes;

use crate::cache::ObjectCache;

pub(super) struct SearchObject {
    pub data: MmapBytes,
    pub digest: [u8; 32],
}

impl SearchObject {
    pub fn open(path: &Path) -> Result<Self, String> {
        static DIGESTS: OnceLock<Arc<ObjectCache>> = OnceLock::new();
        let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        let data = MmapBytes::from_file(&file)?;
        // Cache the expensive content hash only while the inode and its change time agree.
        let stamp = format!("{}:{}:{}:{}:{}", meta.dev(), meta.ino(), meta.len(), meta.ctime(), meta.ctime_nsec());
        let cache = DIGESTS.get_or_init(|| ObjectCache::new(1 << 20));
        let (digest, _) = cache.load_typed(&stamp, || Ok((crate::digest::sha256(&data), stamp.len() + 64)))?;
        Ok(Self { data, digest: *digest })
    }
}

pub(super) fn postings_sidecar_path(object: &Path) -> PathBuf {
    let mut path = object.as_os_str().to_os_string();
    path.push(".postings");
    PathBuf::from(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::rows::write_atomic;
    #[test]
    fn replacing_a_sidecar_keeps_existing_readers_valid() {
        let path = std::env::temp_dir().join(format!("text-sidecar-{}", std::process::id()));
        write_atomic(&path, b"old").unwrap();
        let old = MmapBytes::open(&path).unwrap();
        write_atomic(&path, b"new").unwrap();
        let new = MmapBytes::open(&path).unwrap();
        assert_eq!(&old[..], b"old");
        assert_eq!(&new[..], b"new");
        write_atomic(&path, b"longer").unwrap();
        assert_eq!(&old[..], b"old");
        assert_eq!(&new[..], b"new");
        fs::remove_file(path).unwrap();
    }
}
