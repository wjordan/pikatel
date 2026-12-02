//! Object-storage tiering substrate (`ObjectStore`, `MemBucket`, `FsBucket`, `S3Bucket`,
//! `ObjMeta`, `Manifest`, `Engine<C>`, `FixedWindows` & `Adaptive` compaction, `Retire`).

use crate::bloom::{build_bloom, bloom_has, DEFAULT_BLOOM_FLOOR_BITS};
use crate::text::{crc32_ieee_parts, crc32_ieee_resume};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const LEVEL_RAW: &str = "raw";
pub const LEVEL_1H: &str = "1h";
pub const LEVEL_1D: &str = "1d";
/// A compaction output that a later merge will replace (`SignalCodec::drafts`).
pub const LEVEL_DRAFT: &str = "draft";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    NotFound(String),
    Io(String),
    Corrupt(String),
    ResourceExhausted(String),
    /// A conditional write found the object changed by another writer.
    Conflict(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::NotFound(k) => write!(f, "object not found: {}", k),
            StoreError::Io(e) => write!(f, "storage I/O error: {}", e),
            StoreError::ResourceExhausted(e) => write!(f, "resource exhausted: {}", e),
            StoreError::Corrupt(e) => write!(f, "corrupt storage state: {}", e),
            StoreError::Conflict(e) => write!(f, "conflicting write: {}", e),
        }
    }
}

impl From<StoreError> for String {
    fn from(e: StoreError) -> Self {
        e.to_string()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectInfo {
    pub key: String,
    pub size: u64,
    pub etag: String,
}

/// Core object-storage abstraction (satisfied by `MemBucket`, `FsBucket`, and `S3Bucket`).
pub trait ObjectStore: Send + Sync {
    fn stats(&self) -> StoreStats { StoreStats::default() }
    fn disk_cache_stats(&self) -> Option<crate::disk_cache::DiskCacheStats> { None }
    /// Aligned bytes fetched together for a range miss on this object.
    fn range_read_unit(&self, _key: &str, _max_len: u64) -> u64 { 1 }
    fn get(&self, key: &str) -> Result<Vec<u8>, StoreError>;
    fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError>;
    fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError>;
    /// `get`, plus a tag naming this version of the object for `put_if`. Tags are opaque and
    /// compare only with tags from the same store.
    fn get_tagged(&self, key: &str) -> Result<(Vec<u8>, String), StoreError> {
        let data = self.get(key)?;
        let tag = sha256_hex(&data);
        Ok((data, tag))
    }
    /// Writes `data` only if the object is still the version `tag` names (`None`: it does not
    /// exist) and returns the new tag; `Conflict` otherwise. This fallback compares and then
    /// writes, which another writer can slip between; stores with conditional writes override it.
    fn put_if(&self, key: &str, data: &[u8], tag: Option<&str>) -> Result<String, StoreError> {
        let current = match self.get_tagged(key) {
            Ok((_, tag)) => Some(tag),
            Err(StoreError::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        if current.as_deref() != tag {
            return Err(StoreError::Conflict(key.to_string()));
        }
        self.put(key, data)?;
        Ok(sha256_hex(data))
    }
    /// Upload a staging file. Implementations can stream; the fallback admits its buffer first.
    fn put_file(&self, key: &str, path: &Path, memory: &Arc<crate::resources::Budget>) -> Result<(), StoreError> {
        let mut file = File::open(path).map_err(|e| StoreError::Io(e.to_string()))?;
        let len = file.metadata().map_err(|e| StoreError::Io(e.to_string()))?.len();
        let _charge = memory.reserve(len).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
        let len = usize::try_from(len).map_err(|_| StoreError::ResourceExhausted("upload too large".into()))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
        data.resize(len, 0);
        file.read_exact(&mut data).map_err(|e| StoreError::Io(e.to_string()))?;
        self.put(key, &data)
    }
    fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError>;
    /// A complete bounded listing after an exclusive key, or None if unavailable or truncated.
    fn list_small(&self, _prefix: &str, _after: &str, _limit: usize) -> Result<Option<Vec<ObjectInfo>>, StoreError> { Ok(None) }
    /// True only if no key starts with this directory prefix. Stores without a cheap
    /// emptiness check can return false and use the regular recovery listings.
    fn known_empty(&self, _prefix: &str) -> Result<bool, StoreError> { Ok(false) }
    fn delete(&self, key: &str) -> Result<(), StoreError>;
    fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError>;
    fn copy(&self, dst_key: &str, src_key: &str) -> Result<(), StoreError> {
        let data = self.get(src_key)?;
        self.put(dst_key, &data)
    }
}

// ============================================================================
// Pure-Rust SHA-256 & HMAC-SHA256 (for ETags, Adaptive Compaction & AWS SigV4)
// ============================================================================

pub use crate::digest::{sha256, sha256_hex, hex_encode, hex_decode, hmac_sha256};
use crate::digest::Sha256;

// ============================================================================
// Logical store calls, including failures; S3 retries/pagination are additional requests.
#[derive(Clone, Copy, Default, Debug)]
pub struct StoreStats { pub get: u64, pub range_get: u64, pub put: u64, pub list: u64, pub delete: u64, pub head: u64, pub put_bytes: u64, pub get_bytes: u64 }

pub struct MeteredStore { inner: Arc<dyn ObjectStore>, counters: [AtomicU64; 8] }
impl MeteredStore {
    pub fn new(inner: Arc<dyn ObjectStore>) -> Arc<Self> { Arc::new(Self { inner, counters: std::array::from_fn(|_| AtomicU64::new(0)) }) }
    fn add(&self, n: usize, count: u64) { self.counters[n].fetch_add(count, Ordering::Relaxed); }
    fn read(&self, n: usize, result: Result<Vec<u8>, StoreError>) -> Result<Vec<u8>, StoreError> {
        self.add(n, 1); if let Ok(b) = &result { self.add(7, b.len() as u64); } result
    }
}
impl ObjectStore for MeteredStore {
    fn stats(&self) -> StoreStats {
        let n: [u64;8] = std::array::from_fn(|i| self.counters[i].load(Ordering::Relaxed));
        StoreStats { get: n[0], range_get: n[1], put: n[2], list: n[3], delete: n[4], head: n[5], put_bytes: n[6], get_bytes: n[7] }
    }
    fn disk_cache_stats(&self) -> Option<crate::disk_cache::DiskCacheStats> { self.inner.disk_cache_stats() }
    fn range_read_unit(&self, key: &str, max_len: u64) -> u64 { self.inner.range_read_unit(key, max_len) }
    fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.read(0, self.inner.get(k)) }
    fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> { self.read(1, self.inner.get_range(k, o, n)) }
    fn put(&self, k: &str, v: &[u8]) -> Result<(), StoreError> { self.add(2, 1); self.add(6, v.len() as u64); self.inner.put(k,v) }
    fn get_tagged(&self, k: &str) -> Result<(Vec<u8>, String), StoreError> {
        let r = self.inner.get_tagged(k);
        self.add(0, 1); if let Ok((b, _)) = &r { self.add(7, b.len() as u64); } r
    }
    fn put_if(&self, k: &str, v: &[u8], tag: Option<&str>) -> Result<String, StoreError> {
        self.add(2, 1); self.add(6, v.len() as u64); self.inner.put_if(k, v, tag)
    }
    fn put_file(&self, k: &str, path: &Path, memory: &Arc<crate::resources::Budget>) -> Result<(), StoreError> {
        self.add(2, 1); self.add(6, fs::metadata(path).map_or(0, |m| m.len())); self.inner.put_file(k, path, memory)
    }
    fn list_small(&self, prefix: &str, after: &str, limit: usize) -> Result<Option<Vec<ObjectInfo>>, StoreError> {
        self.add(3, 1);
        self.inner.list_small(prefix, after, limit)
    }
    fn known_empty(&self, p: &str) -> Result<bool, StoreError> { self.add(3,1); self.inner.known_empty(p) }
    fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.add(3,1); self.inner.list(p) }
    fn delete(&self, k: &str) -> Result<(), StoreError> { self.add(4,1); self.inner.delete(k) }
    fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> { self.add(5,1); self.inner.stat(k) }
}

// 1. MemBucket: In-Memory ObjectStore
// ============================================================================

#[derive(Default)]
pub struct MemBucket {
    objs: RwLock<BTreeMap<String, Vec<u8>>>,
}

impl MemBucket {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            objs: RwLock::new(BTreeMap::new()),
        })
    }
}

impl ObjectStore for MemBucket {
    fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        let g = self.objs.read().unwrap();
        g.get(key)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(key.to_string()))
    }

    fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        let g = self.objs.read().unwrap();
        let data = g
            .get(key)
            .ok_or_else(|| StoreError::NotFound(key.to_string()))?;
        let start = (off as usize).min(data.len());
        let end = (start + len as usize).min(data.len());
        Ok(data[start..end].to_vec())
    }

    fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> {
        let mut g = self.objs.write().unwrap();
        g.insert(key.to_string(), data.to_vec());
        Ok(())
    }

    fn put_if(&self, key: &str, data: &[u8], tag: Option<&str>) -> Result<String, StoreError> {
        let mut g = self.objs.write().unwrap();
        if g.get(key).map(|cur| sha256_hex(cur)).as_deref() != tag {
            return Err(StoreError::Conflict(key.to_string()));
        }
        g.insert(key.to_string(), data.to_vec());
        Ok(sha256_hex(data))
    }

    fn known_empty(&self, prefix: &str) -> Result<bool, StoreError> {
        Ok(self.objs.read().unwrap().range(prefix.to_owned()..).next().is_none_or(|(k, _)| !k.starts_with(prefix)))
    }
    fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> {
        let g = self.objs.read().unwrap();
        let mut out = Vec::new();
        for (k, v) in g.range(prefix.to_string()..) {
            if !k.starts_with(prefix) {
                break;
            }
            out.push(ObjectInfo {
                key: k.clone(),
                size: v.len() as u64,
                etag: sha256_hex(v),
            });
        }
        Ok(out)
    }

    fn delete(&self, key: &str) -> Result<(), StoreError> {
        let mut g = self.objs.write().unwrap();
        g.remove(key);
        Ok(())
    }

    fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> {
        let g = self.objs.read().unwrap();
        let v = g
            .get(key)
            .ok_or_else(|| StoreError::NotFound(key.to_string()))?;
        Ok(ObjectInfo {
            key: key.to_string(),
            size: v.len() as u64,
            etag: sha256_hex(v),
        })
    }

    fn copy(&self, dst_key: &str, src_key: &str) -> Result<(), StoreError> {
        let mut g = self.objs.write().unwrap();
        let v = g
            .get(src_key)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(src_key.to_string()))?;
        g.insert(dst_key.to_string(), v);
        Ok(())
    }
}

// ============================================================================
// 2. FsBucket: Local Filesystem ObjectStore with Atomic Write-Temp-Rename
// ============================================================================

pub struct FsBucket {
    root: PathBuf,
    tmp_seq: AtomicU64,
}

impl FsBucket {
    pub fn open(dir: impl AsRef<Path>) -> Result<Arc<Self>, StoreError> {
        let root = dir.as_ref().to_path_buf();
        fs::create_dir_all(&root).map_err(|e| StoreError::Io(e.to_string()))?;
        Ok(Arc::new(Self {
            root,
            tmp_seq: AtomicU64::new(1),
        }))
    }

    fn full_path(&self, key: &str) -> Result<PathBuf, StoreError> {
        if key.is_empty() || key.contains("..") || key.starts_with('/') || key.contains('\\') {
            return Err(StoreError::Io(format!("invalid key: {}", key)));
        }
        Ok(self.root.join(key))
    }

    fn walk_dir(&self, dir: &Path, prefix: &str, out: &mut Vec<ObjectInfo>) -> Result<(), StoreError> {
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => return Ok(()),
            Err(e) => return Err(StoreError::Io(e.to_string())),
        };
        for ent in entries {
            let ent = ent.map_err(|e| StoreError::Io(e.to_string()))?;
            let fname = ent.file_name();
            let fname_str = fname.to_string_lossy();
            if fname_str.starts_with(".put-") {
                continue;
            }
            let path = ent.path();
            let ft = ent.file_type().map_err(|e| StoreError::Io(e.to_string()))?;
            if ft.is_dir() {
                self.walk_dir(&path, prefix, out)?;
            } else if ft.is_file() {
                if let Ok(rel) = path.strip_prefix(&self.root) {
                    let key = rel.to_string_lossy().replace('\\', "/");
                    if key.starts_with(prefix) {
                        if let Ok(meta) = ent.metadata() {
                            out.push(ObjectInfo {
                                key,
                                size: meta.len(),
                                etag: String::new(),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl ObjectStore for FsBucket {
    fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        let p = self.full_path(key)?;
        fs::read(&p).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StoreError::NotFound(key.to_string())
            } else {
                StoreError::Io(e.to_string())
            }
        })
    }

    fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        let p = self.full_path(key)?;
        let mut f = File::open(&p).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StoreError::NotFound(key.to_string())
            } else {
                StoreError::Io(e.to_string())
            }
        })?;
        let file_len = f
            .metadata()
            .map_err(|e| StoreError::Io(e.to_string()))?
            .len();
        let start = off.min(file_len);
        let read_len = len.min(file_len.saturating_sub(start)) as usize;
        f.seek(SeekFrom::Start(start))
            .map_err(|e| StoreError::Io(e.to_string()))?;
        let mut buf = vec![0u8; read_len];
        f.read_exact(&mut buf)
            .map_err(|e| StoreError::Io(e.to_string()))?;
        Ok(buf)
    }

    fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> {
        let dst = self.full_path(key)?;
        let parent = dst
            .parent()
            .ok_or_else(|| StoreError::Io("missing parent dir".into()))?;
        fs::create_dir_all(parent).map_err(|e| StoreError::Io(e.to_string()))?;
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".put-{}-{}", std::process::id(), seq));
        {
            let mut f = File::create(&tmp).map_err(|e| StoreError::Io(e.to_string()))?;
            f.write_all(data)
                .map_err(|e| StoreError::Io(e.to_string()))?;
        }
        fs::rename(&tmp, &dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            StoreError::Io(e.to_string())
        })
    }

    fn put_file(&self, key: &str, path: &Path, memory: &Arc<crate::resources::Budget>) -> Result<(), StoreError> {
        let _charge = memory.reserve(64 << 10).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
        let dst = self.full_path(key)?;
        let parent = dst.parent().ok_or_else(|| StoreError::Io("missing parent dir".into()))?;
        fs::create_dir_all(parent).map_err(|e| StoreError::Io(e.to_string()))?;
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".put-{}-{seq}", std::process::id()));
        let mut output = fs::OpenOptions::new().write(true).create_new(true).open(&tmp)
            .map_err(|e| StoreError::Io(e.to_string()))?;
        let result = (|| -> io::Result<()> {
            let mut input = File::open(path)?;
            let mut remaining = input.metadata()?.len();
            let mut buffer = [0u8; 64 << 10];
            while remaining > 0 {
                let n = remaining.min(buffer.len() as u64) as usize;
                input.read_exact(&mut buffer[..n])?;
                output.write_all(&buffer[..n])?;
                remaining -= n as u64;
            }
            drop(output);
            fs::rename(&tmp, &dst)
        })();
        if result.is_err() { let _ = fs::remove_file(tmp); }
        result.map_err(|e| StoreError::Io(e.to_string()))
    }

    fn known_empty(&self, prefix: &str) -> Result<bool, StoreError> {
        match fs::symlink_metadata(self.full_path(prefix)?) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(true),
            Err(e) => Err(StoreError::Io(e.to_string())),
            Ok(_) => Ok(false),
        }
    }

    fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> {
        let mut dir = self.root.clone();
        if !prefix.is_empty() {
            let _ = self.full_path(prefix)?;
            if let Some((parent, _)) = prefix.rsplit_once('/') {
                // Prefixes can end partway through a filename, so only directory
                // components are safe to use as the traversal root.
                for part in parent.split('/').filter(|part| !part.is_empty()) {
                    if part.starts_with(".put-") { return Ok(Vec::new()); }
                    dir.push(part);
                    let meta = match fs::symlink_metadata(&dir) {
                        Ok(meta) => meta,
                        Err(e) if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => return Ok(Vec::new()),
                        Err(e) => return Err(StoreError::Io(e.to_string())),
                    };
                    // The full-tree walker skips symlinks; scoped traversal must
                    // not start following them through a supplied prefix.
                    if !meta.is_dir() || meta.file_type().is_symlink() { return Ok(Vec::new()); }
                }
            }
        }
        let mut out = Vec::new();
        self.walk_dir(&dir, prefix, &mut out)?;
        out.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(out)
    }

    fn delete(&self, key: &str) -> Result<(), StoreError> {
        let p = self.full_path(key)?;
        match fs::remove_file(&p) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(StoreError::Io(e.to_string())),
        }
    }

    fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> {
        let mut file = File::open(self.full_path(key)?).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound { StoreError::NotFound(key.into()) }
            else { StoreError::Io(e.to_string()) }
        })?;
        let size = file.metadata().map_err(|e| StoreError::Io(e.to_string()))?.len();
        let mut hash = Sha256::new();
        let mut bytes = [0u8; 8192];
        loop {
            let n = file.read(&mut bytes).map_err(|e| StoreError::Io(e.to_string()))?;
            if n == 0 { break; }
            hash.update(&bytes[..n]);
        }
        Ok(ObjectInfo { key: key.to_string(), size, etag: hex_encode(&hash.finish()) })
    }
}

// ============================================================================
// 3. S3Bucket: HTTP/1.1 (plain or rustls TLS) + AWS SigV4 ObjectStore
// ============================================================================

#[derive(Clone, Debug)]
pub struct S3Config {
    /// `https://host[:port]`, `http://host[:port]`, or bare `host:port` (plain HTTP).
    pub endpoint: String,
    pub region: String,
    /// Bucket name, optionally followed by a slash and an object key prefix.
    pub bucket: String,
    pub access_key: String,
    pub secret_key: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Endpoint {
    tls: bool,
    host: String, // IPv6 literals stored without brackets
    port: u16,
}

impl Endpoint {
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        let bad = |why: &str| format!("invalid S3 endpoint {s:?}: {why}");
        let (tls, rest) = match s.split_once("://") {
            Some((scheme, rest)) if scheme.eq_ignore_ascii_case("https") => (true, rest),
            Some((scheme, rest)) if scheme.eq_ignore_ascii_case("http") => (false, rest),
            Some(_) => return Err(bad("scheme must be http or https")),
            None => (false, s),
        };
        let authority = rest.strip_suffix('/').unwrap_or(rest);
        if authority.contains('/') {
            return Err(bad("path prefixes are not supported"));
        }
        let (host, port) = match authority.strip_prefix('[') {
            Some(v6) => {
                let (h, after) = v6.split_once(']').ok_or_else(|| bad("unclosed '['"))?;
                let port = match after {
                    "" => None,
                    a => Some(a.strip_prefix(':').ok_or_else(|| bad("junk after ']'"))?),
                };
                (h, port)
            }
            None => match authority.split_once(':') {
                Some((h, p)) => (h, Some(p)),
                None => (authority, None),
            },
        };
        if host.is_empty() {
            return Err(bad("missing host"));
        }
        let port = match port {
            Some(p) => p.parse().map_err(|_| bad("bad port"))?,
            None if tls => 443,
            None => 80,
        };
        Ok(Self { tls, host: host.to_string(), port })
    }

    /// `Host` header value; SigV4 signs it, so it must match what is sent byte-for-byte.
    pub(crate) fn host_header(&self) -> String {
        let h = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == if self.tls { 443 } else { 80 } {
            h
        } else {
            format!("{}:{}", h, self.port)
        }
    }

    fn connect(&self) -> io::Result<Conn> {
        self.connect_timeout(Duration::from_secs(60))
    }

    pub(crate) fn connect_timeout(&self, timeout: Duration) -> io::Result<Conn> {
        use std::net::ToSocketAddrs;
        let until = Instant::now() + timeout;
        let mut last = io::Error::new(io::ErrorKind::NotFound, "endpoint has no addresses");
        let mut connected = None;
        for addr in (self.host.as_str(), self.port).to_socket_addrs()? {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() { break; }
            match TcpStream::connect_timeout(&addr, left) { Ok(s) => { connected = Some(s); break; }, Err(e) => last = e }
        }
        let tcp = connected.ok_or(last)?;
        tcp.set_nodelay(true)?; // headers and body go out as separate writes
        tcp.set_read_timeout(Some(timeout))?;
        tcp.set_write_timeout(Some(timeout))?;
        if !self.tls {
            return Ok(Conn::Plain(tcp));
        }
        let name = rustls::pki_types::ServerName::try_from(self.host.clone())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let conn = rustls::ClientConnection::new(tls_config(), name).map_err(io::Error::other)?;
        Ok(Conn::Tls(Box::new(rustls::StreamOwned::new(conn, tcp))))
    }
}

#[derive(Debug)]
struct NoClientKeys;

impl rustls::crypto::KeyProvider for NoClientKeys {
    fn load_private_key(&self, _: rustls::pki_types::PrivateKeyDer<'static>) -> Result<Arc<dyn rustls::sign::SigningKey>, rustls::Error> {
        Err(rustls::Error::General("client authentication is disabled".into()))
    }
}

fn tls_client_provider() -> Arc<rustls::crypto::CryptoProvider> {
    let mut provider = rustls::crypto::ring::default_provider();
    // This client never signs with a private key; the general loader retains unused signers.
    provider.key_provider = &NoClientKeys;
    Arc::new(provider)
}

fn tls_config() -> Arc<rustls::ClientConfig> {
    static CFG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    CFG.get_or_init(|| {
        let roots = rustls::RootCertStore {
            roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
        };
        // Explicit provider: the process-default lookup panics if a dependent build also enables aws-lc-rs.
        let provider = tls_client_provider();
        Arc::new(
            rustls::ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .expect("ring supports the default TLS versions")
                .with_root_certificates(roots)
                .with_no_client_auth(),
        )
    })
    .clone()
}

pub(crate) enum Conn {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl Conn {
    pub(crate) fn set_timeout(&self, timeout: Duration) -> io::Result<()> {
        let tcp = match self { Self::Plain(t) => t, Self::Tls(t) => &t.sock };
        tcp.set_read_timeout(Some(timeout))?;
        tcp.set_write_timeout(Some(timeout))
    }
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Conn::Plain(s) => s.read(buf),
            Conn::Tls(s) => s.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Conn::Plain(s) => s.write(buf),
            Conn::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Conn::Plain(s) => s.flush(),
            Conn::Tls(s) => s.flush(),
        }
    }
}

fn read_http_line(r: &mut impl BufRead) -> io::Result<String> {
    let mut buf = Vec::new();
    if r.take(8193).read_until(b'\n', &mut buf)? == 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    if buf.len() > 8192 { return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP line exceeds 8 KiB")); }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

#[cfg(test)]
fn read_exact_vec(r: &mut impl BufRead, n: u64, out: &mut Vec<u8>) -> io::Result<()> {
    let start = out.len();
    r.by_ref().take(n).read_to_end(out)?;
    if (out.len() - start) as u64 != n {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated HTTP body"));
    }
    Ok(())
}

fn read_response_bytes(r: &mut impl Read, n: u64, out: &mut Vec<u8>, limit: u64) -> io::Result<()> {
    let size = (out.len() as u64).checked_add(n).filter(|&size| size <= limit)
        .and_then(|size| usize::try_from(size).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::FileTooLarge, "HTTP response exceeds requested size limit"))?;
    let start = out.len();
    out.try_reserve_exact(size - start).map_err(|e| io::Error::other(e.to_string()))?;
    out.resize(size, 0);
    r.read_exact(&mut out[start..])
}

pub(crate) struct HttpResponse {
    pub(crate) status: u16,
    pub(crate) headers: HashMap<String, String>,
    pub(crate) body: Vec<u8>,
    /// Body was framed (not read to EOF) on an HTTP/1.1 response without `Connection: close`.
    pub(crate) keep_alive: bool,
}

/// Reads one HTTP/1.1 response, framing the body by Content-Length or chunked encoding so a
/// TLS peer that closes without close_notify never fails an otherwise complete response.
pub(crate) fn read_http_response(r: &mut impl BufRead, head: bool, max_body: u64) -> io::Result<HttpResponse> {
    let invalid = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let status_line = read_http_line(r)?;
    let mut parts = status_line.split_whitespace();
    let http11 = parts.next() == Some("HTTP/1.1");
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid("malformed HTTP status line"))?;
    let mut headers = HashMap::new();
    let mut header_bytes = status_line.len();
    loop {
        let line = read_http_line(r)?;
        header_bytes += line.len() + 2;
        if header_bytes > 32 << 10 { return Err(invalid("HTTP headers exceed 32 KiB")); }
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let max_body = if status >= 400 { 64 << 10 } else { max_body };
    let mut body = Vec::new();
    let chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let mut keep_alive = http11
        && !headers
            .get("connection")
            .is_some_and(|v| v.to_ascii_lowercase().contains("close"));
    if head || status == 204 || status == 304 {
    } else if chunked {
        loop {
            let line = read_http_line(r)?;
            let size = u64::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16)
                .map_err(|_| invalid("bad chunk size"))?;
            if size == 0 {
                loop {
                    let trailer = read_http_line(r)?;
                    header_bytes += trailer.len() + 2;
                    if header_bytes > 32 << 10 { return Err(invalid("HTTP trailers exceed header limit")); }
                    if trailer.is_empty() { break; }
                }
                break;
            }
            read_response_bytes(r, size, &mut body, max_body)?;
            if !read_http_line(r)?.is_empty() { return Err(invalid("bad chunk terminator")); }
        }
    } else if let Some(n) = headers.get("content-length") {
        let n: u64 = n.parse().map_err(|_| invalid("bad content-length"))?;
        read_response_bytes(r, n, &mut body, max_body)?;
    } else {
        keep_alive = false;
        let mut buffer = [0u8; 8192];
        loop {
            // One extra byte detects an oversized unframed response without retaining it.
            let want = max_body.saturating_sub(body.len() as u64).saturating_add(1).min(buffer.len() as u64) as usize;
            match r.read(&mut buffer[..want]) {
                Ok(0) => break,
                Ok(n) => read_response_bytes(&mut io::Cursor::new(&buffer[..n]), n as u64, &mut body, max_body)?,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
        }
    }
    Ok(HttpResponse { status, headers, body, keep_alive })
}

/// SigV4 URI encoding (S3 flavor, single pass): unreserved `A-Za-z0-9-_.~` kept, `/` kept when
/// `keep_slash`, every other byte as uppercase `%XX`.
fn aws_uri_encode(s: &str, keep_slash: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') || (keep_slash && b == b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Canonical query string, also sent verbatim on the request line so the two cannot diverge.
fn canonical_query(params: &[(&str, &str)]) -> String {
    let mut enc: Vec<(String, String)> = params
        .iter()
        .map(|(k, v)| (aws_uri_encode(k, false), aws_uri_encode(v, false)))
        .collect();
    enc.sort();
    enc.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("&")
}

fn amz_date_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let t = secs.rem_euclid(86400);
    format!(
        "{}T{:02}{:02}{:02}Z",
        format_utc_day(secs, 1_000_000_000),
        t / 3600,
        t / 60 % 60,
        t % 60
    )
}

const S3_POOL_MAX_IDLE: usize = 8;

pub struct S3Bucket {
    cfg: S3Config,
    ep: Endpoint,
    host: String,
    bucket_uri: String,
    object_uri: String,
    prefix: String,
    /// Idle keep-alive connections to `ep`; each sits between complete responses.
    pool: Mutex<Vec<Conn>>,
    /// Whether the endpoint enforces PUT preconditions (`If-None-Match` / `If-Match`).
    /// Assumed true (AWS S3, Tigris, R2, GCS, MinIO, etc.); flipped to false with a warning
    /// if the endpoint rejects conditional headers with 400 or 501.
    conditional: AtomicBool,
}

impl S3Bucket {
    pub fn new(cfg: S3Config) -> Result<Arc<Self>, StoreError> {
        let ep = Endpoint::parse(&cfg.endpoint).map_err(StoreError::Io)?;
        let host = ep.host_header();
        let location = cfg.bucket.strip_suffix('/').unwrap_or(&cfg.bucket);
        let (bucket, prefix) = location.split_once('/').unwrap_or((location, ""));
        if bucket.is_empty() || location.split('/').any(|part| matches!(part, "" | "." | "..")) {
            return Err(StoreError::Io("invalid S3 bucket/prefix".into()));
        }
        let bucket_uri = format!("/{}", aws_uri_encode(bucket, false));
        let prefix = if prefix.is_empty() { String::new() } else { format!("{prefix}/") };
        let object_uri = format!("{bucket_uri}/{}", aws_uri_encode(&prefix, true));
        Ok(Arc::new(Self { cfg, ep, host, bucket_uri, object_uri, prefix, pool: Mutex::new(Vec::new()), conditional: AtomicBool::new(true) }))
    }

    /// Computes AWS Signature Version 4 `Authorization` header value.
    pub fn sign_v4(
        &self,
        method: &str,
        canonical_uri: &str,
        canonical_query: &str,
        amz_date: &str, // e.g. "20261104T120000Z"
        payload_hash: &str,
        extra_headers: &[(&str, &str)],
    ) -> String {
        let date_stamp = &amz_date[..8];
        let mut headers: Vec<(String, String)> = vec![
            ("host".to_string(), self.host.clone()),
            ("x-amz-content-sha256".to_string(), payload_hash.to_string()),
            ("x-amz-date".to_string(), amz_date.to_string()),
        ];
        for &(k, v) in extra_headers {
            headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
        }
        headers.sort_by(|a, b| a.0.cmp(&b.0));

        let mut canonical_headers = String::new();
        let mut signed_names = Vec::new();
        for (k, v) in &headers {
            canonical_headers.push_str(k);
            canonical_headers.push(':');
            canonical_headers.push_str(v);
            canonical_headers.push('\n');
            signed_names.push(k.as_str());
        }
        let signed_headers = signed_names.join(";");

        let canonical_request = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            method,
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_hash
        );
        let cr_hash = sha256_hex(canonical_request.as_bytes());
        let credential_scope = format!("{}/{}/s3/aws4_request", date_stamp, self.cfg.region);
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{}\n{}\n{}",
            amz_date, credential_scope, cr_hash
        );

        let k_secret = format!("AWS4{}", self.cfg.secret_key);
        let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
        let k_region = hmac_sha256(&k_date, self.cfg.region.as_bytes());
        let k_service = hmac_sha256(&k_region, b"s3");
        let k_signing = hmac_sha256(&k_service, b"aws4_request");
        let signature = hex_encode(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

        format!(
            "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders={}, Signature={}",
            self.cfg.access_key, credential_scope, signed_headers, signature
        )
    }

    /// Sends one request; `uri` must already be encoded (see `uri_for_key`). Every S3 call here
    /// is idempotent, so any I/O failure (typically a pooled connection the server closed while
    /// idle) is retried once on a freshly dialed connection.
    fn request(
        &self,
        method: &str,
        uri: &str,
        params: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<(u16, HashMap<String, String>, Vec<u8>), StoreError> {
        self.request_stream(method, uri, params, extra_headers, body.len() as u64,
            &sha256_hex(body), &mut |conn| conn.write_all(body))
    }

    fn request_stream(&self, method: &str, uri: &str, params: &[(&str, &str)],
        extra_headers: &[(&str, &str)], len: u64, payload_hash: &str,
        write_body: &mut dyn FnMut(&mut Conn) -> io::Result<()>,
    ) -> Result<(u16, HashMap<String, String>, Vec<u8>), StoreError> {
        let amz_date = amz_date_now();
        let query = canonical_query(params);
        let auth = self.sign_v4(method, uri, &query, &amz_date, &payload_hash, extra_headers);

        let target = if query.is_empty() {
            uri.to_string()
        } else {
            format!("{}?{}", uri, query)
        };

        let mut req = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nx-amz-date: {}\r\nx-amz-content-sha256: {}\r\nAuthorization: {}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n",
            method,
            target,
            self.host,
            amz_date,
            payload_hash,
            auth,
            len
        );
        for &(k, v) in extra_headers {
            req.push_str(&format!("{}: {}\r\n", k, v));
        }
        req.push_str("\r\n");

        let head = method == "HEAD";
        let range_limit = extra_headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("range"))
            .and_then(|(_, value)| value.strip_prefix("bytes="))
            .and_then(|value| value.split_once('-'))
            .and_then(|(start, end)| Some((start.parse::<u64>().ok()?, end.parse::<u64>().ok()?)))
            .and_then(|(start, end)| end.checked_sub(start)?.checked_add(1));
        let max_body = range_limit.unwrap_or(if method == "GET" && params.is_empty() { u64::MAX } else { 16 << 20 });
        let pooled = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let first = match pooled {
            Some(conn) => self.exchange(conn, req.as_bytes(), write_body, head, max_body),
            None => self.ep.connect().and_then(|c| self.exchange(c, req.as_bytes(), write_body, head, max_body)),
        };
        let resp = match first {
            Ok(r) => r,
            // An over-cap response is deterministic; anything else (rustls reports stale pooled
            // connections as InvalidData) retries once on a fresh connection.
            Err(e) if e.kind() == io::ErrorKind::FileTooLarge => return Err(StoreError::Corrupt(e.to_string())),
            Err(_) => self
                .ep
                .connect()
                .and_then(|c| self.exchange(c, req.as_bytes(), write_body, head, max_body))
                .map_err(|e| {
                    StoreError::Io(format!("S3 {} {} via {}: {}", method, uri, self.cfg.endpoint, e))
                })?,
        };
        Ok((resp.status, resp.headers, resp.body))
    }

    /// One request/response on `conn`; the conn goes back to the pool only when the response
    /// was fully framed and nothing past it was buffered. Errors drop the conn.
    fn exchange(&self, mut conn: Conn, req: &[u8], write_body: &mut dyn FnMut(&mut Conn) -> io::Result<()>, head: bool, max_body: u64) -> io::Result<HttpResponse> {
        conn.write_all(req)?;
        write_body(&mut conn)?;
        conn.flush()?;
        let mut r = BufReader::new(conn);
        let resp = read_http_response(&mut r, head, max_body)?;
        if resp.keep_alive && r.buffer().is_empty() {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < S3_POOL_MAX_IDLE {
                pool.push(r.into_inner());
            }
        }
        Ok(resp)
    }

    /// Path-style URI with each key segment SigV4-encoded; also the request-line path.
    fn uri_for_key(&self, key: &str) -> String {
        format!("{}{}", self.object_uri, aws_uri_encode(key.trim_start_matches('/'), true))
    }
}

fn extract_xml_tag<'a>(s: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let start = s.find(&open)? + open.len();
    let end = s[start..].find(&close)? + start;
    Some(&s[start..end])
}

/// Decodes the five predefined XML entities and numeric character references.
fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let decoded = rest.find(';').and_then(|end| {
            let ent = &rest[1..end];
            let c = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => match ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                    Some(hex) => u32::from_str_radix(hex, 16).ok().and_then(char::from_u32),
                    None => ent.strip_prefix('#').and_then(|d| d.parse().ok()).and_then(char::from_u32),
                },
            }?;
            Some((c, end + 1))
        });
        match decoded {
            Some((c, n)) => {
                out.push(c);
                rest = &rest[n..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_list_entries(xml: &str, prefix: &str, out: &mut Vec<ObjectInfo>) -> Result<(), StoreError> {
    let mut rest = xml;
    while let Some(c_pos) = rest.find("<Contents>") {
        let after_open = &rest[c_pos + "<Contents>".len()..];
        let Some(c_end) = after_open.find("</Contents>") else {
            return Err(StoreError::Io("incomplete S3 listing entry".into()));
        };
        let block = &after_open[..c_end];
        if let Some(k) = extract_xml_tag(block, "Key") {
            let sz = extract_xml_tag(block, "Size")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let etag = xml_unescape(extract_xml_tag(block, "ETag").unwrap_or(""));
            let mut key = xml_unescape(k);
            if !key.starts_with(prefix) {
                return Err(StoreError::Corrupt("S3 listed an object outside the configured prefix".into()));
            }
            key.drain(..prefix.len());
            out.push(ObjectInfo {
                key,
                size: sz,
                etag: etag.trim_matches('"').to_string(),
            });
        }
        rest = &after_open[c_end + "</Contents>".len()..];
    }
    Ok(())
}

impl ObjectStore for S3Bucket {
    fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        let uri = self.uri_for_key(key);
        let (status, _, body) = self.request("GET", &uri, &[], &[], &[])?;
        match status {
            200 | 206 => Ok(body),
            404 => Err(StoreError::NotFound(key.to_string())),
            _ => Err(StoreError::Io(format!("S3 GET {} status {}", key, status))),
        }
    }

    fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let uri = self.uri_for_key(key);
        let end = off.checked_add(len - 1).ok_or_else(|| StoreError::Io("S3 range overflow".into()))?;
        let range_hdr = format!("bytes={off}-{end}");
        let (status, _, body) =
            self.request("GET", &uri, &[], &[("range", &range_hdr)], &[])?;
        match status {
            200 | 206 => Ok(body),
            404 => Err(StoreError::NotFound(key.to_string())),
            _ => Err(StoreError::Io(format!(
                "S3 GET range {} status {}",
                key, status
            ))),
        }
    }

    fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> {
        let uri = self.uri_for_key(key);
        let (status, _, _) = self.request("PUT", &uri, &[], &[], data)?;
        if (200..300).contains(&status) {
            Ok(())
        } else {
            Err(StoreError::Io(format!("S3 PUT {} status {}", key, status)))
        }
    }

    fn get_tagged(&self, key: &str) -> Result<(Vec<u8>, String), StoreError> {
        let (status, headers, body) = self.request("GET", &self.uri_for_key(key), &[], &[], &[])?;
        match status {
            200 => headers.get("etag").map(|tag| (body, tag.clone())).ok_or_else(|| StoreError::Io(format!("S3 GET {key}: no ETag"))),
            404 => Err(StoreError::NotFound(key.to_string())),
            _ => Err(StoreError::Io(format!("S3 GET {} status {}", key, status))),
        }
    }

    fn put_if(&self, key: &str, data: &[u8], tag: Option<&str>) -> Result<String, StoreError> {
        let uri = self.uri_for_key(key);
        if self.conditional.load(Ordering::Relaxed) {
            let cond = [tag.map_or(("if-none-match", "*"), |t| ("if-match", t))];
            // 409: another conditional write to the key was in flight and this one was not judged.
            for _ in 0..3 {
                let (status, headers, _) = self.request("PUT", &uri, &[], &cond, data)?;
                match status {
                    200..=299 => return headers.get("etag").cloned().ok_or_else(|| StoreError::Io(format!("S3 PUT {key}: no ETag"))),
                    // `If-Match` on a key that has since been deleted answers 404.
                    412 | 404 => return Err(StoreError::Conflict(key.to_string())),
                    409 => continue,
                    400 | 501 => {
                        if self.conditional.swap(false, Ordering::Relaxed) {
                            eprintln!("warning: {} does not support conditional writes (HTTP {status}); falling back to read-before-write", self.cfg.endpoint);
                        }
                        break;
                    }
                    _ => return Err(StoreError::Io(format!("S3 PUT {} status {}", key, status))),
                }
            }
            if self.conditional.load(Ordering::Relaxed) {
                return Err(StoreError::Io(format!("S3 PUT {key}: concurrent conditional writes")));
            }
        }
        let current = match self.get_tagged(key) {
            Ok((_, tag)) => Some(tag),
            Err(StoreError::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        if current.as_deref() != tag {
            return Err(StoreError::Conflict(key.to_string()));
        }
        let (status, headers, _) = self.request("PUT", &uri, &[], &[], data)?;
        if (200..300).contains(&status) {
            headers.get("etag").cloned().ok_or_else(|| StoreError::Io(format!("S3 PUT {key}: no ETag")))
        } else {
            Err(StoreError::Io(format!("S3 PUT {} status {}", key, status)))
        }
    }

    fn put_file(&self, key: &str, path: &Path, memory: &Arc<crate::resources::Budget>) -> Result<(), StoreError> {
        let _charge = memory.reserve(64 << 10).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
        let mut file = File::open(path).map_err(|e| StoreError::Io(e.to_string()))?;
        let len = file.metadata().map_err(|e| StoreError::Io(e.to_string()))?.len();
        let mut buffer = [0u8; 64 << 10];
        let mut hash = Sha256::new();
        let mut remaining = len;
        while remaining > 0 {
            let n = remaining.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..n]).map_err(|e| StoreError::Io(e.to_string()))?;
            hash.update(&buffer[..n]);
            remaining -= n as u64;
        }
        let uri = self.uri_for_key(key);
        let (status, _, _) = self.request_stream("PUT", &uri, &[], &[], len,
            &hex_encode(&hash.finish()), &mut |conn| {
                // Retry the entire idempotent PUT, including after a partial socket write.
                file.rewind()?;
                let mut remaining = len;
                while remaining > 0 {
                    let n = remaining.min(buffer.len() as u64) as usize;
                    file.read_exact(&mut buffer[..n])?;
                    conn.write_all(&buffer[..n])?;
                    remaining -= n as u64;
                }
                Ok(())
            })?;
        if (200..300).contains(&status) { Ok(()) }
        else { Err(StoreError::Io(format!("S3 PUT {key} status {status}"))) }
    }

    fn list_small(&self, prefix: &str, after: &str, limit: usize) -> Result<Option<Vec<ObjectInfo>>, StoreError> {
        let prefix = format!("{}{prefix}", self.prefix);
        let limit_text = limit.to_string();
        let after = format!("{}{after}", self.prefix);
        let params = [("list-type", "2"), ("max-keys", limit_text.as_str()), ("prefix", prefix.as_str()), ("start-after", after.as_str())];
        let (status, _, body) = self.request("GET", &self.bucket_uri, &params, &[], &[])?;
        // A store or its prefix policy can support only the narrower listings.
        if matches!(status, 400 | 403 | 501) { return Ok(None); }
        if !(200..300).contains(&status) { return Err(StoreError::Io(format!("S3 LIST status {status}"))); }
        let xml = String::from_utf8_lossy(&body);
        if extract_xml_tag(&xml, "IsTruncated") != Some("false") { return Ok(None); }
        let mut infos = Vec::new();
        parse_list_entries(&xml, &self.prefix, &mut infos)?;
        Ok((infos.len() <= limit).then_some(infos))
    }

    fn known_empty(&self, prefix: &str) -> Result<bool, StoreError> {
        let prefix = format!("{}{prefix}", self.prefix);
        let params = [("list-type", "2"), ("max-keys", "1"), ("prefix", prefix.as_str())];
        let (status, _, body) = self.request("GET", &self.bucket_uri, &params, &[], &[])?;
        if matches!(status, 400 | 403 | 501) { return Ok(false); }
        if !(200..300).contains(&status) { return Err(StoreError::Io(format!("S3 LIST status {status}"))); }
        let xml = String::from_utf8_lossy(&body);
        Ok(extract_xml_tag(&xml, "IsTruncated") == Some("false") && !xml.contains("<Contents"))
    }

    fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> {
        let prefix = format!("{}{prefix}", self.prefix);
        let mut out = Vec::new();
        let mut token: Option<String> = None;
        loop {
            let mut params = vec![("list-type", "2"), ("prefix", prefix.as_str())];
            if let Some(t) = &token {
                params.push(("continuation-token", t));
            }
            let (status, _, body) = self.request("GET", &self.bucket_uri, &params, &[], &[])?;
            if !(200..300).contains(&status) {
                return Err(StoreError::Io(format!("S3 LIST status {}", status)));
            }
            let xml = String::from_utf8_lossy(&body);
            parse_list_entries(&xml, &self.prefix, &mut out)?;
            if extract_xml_tag(&xml, "IsTruncated") != Some("true") {
                break;
            }
            let next = extract_xml_tag(&xml, "NextContinuationToken").map(xml_unescape);
            match next {
                Some(t) if !t.is_empty() && token.as_ref() != Some(&t) => token = Some(t),
                _ => return Err(StoreError::Io("S3 LIST truncated without a new continuation token".into())),
            }
        }
        out.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(out)
    }

    fn delete(&self, key: &str) -> Result<(), StoreError> {
        let uri = self.uri_for_key(key);
        let (status, _, _) = self.request("DELETE", &uri, &[], &[], &[])?;
        if (200..300).contains(&status) || status == 404 {
            Ok(())
        } else {
            Err(StoreError::Io(format!(
                "S3 DELETE {} status {}",
                key, status
            )))
        }
    }

    fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> {
        let uri = self.uri_for_key(key);
        let (status, hdrs, _) = self.request("HEAD", &uri, &[], &[], &[])?;
        match status {
            200 => {
                let size = hdrs
                    .get("content-length")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let etag = hdrs
                    .get("etag")
                    .cloned()
                    .unwrap_or_default()
                    .trim_matches('"')
                    .to_string();
                Ok(ObjectInfo {
                    key: key.to_string(),
                    size,
                    etag,
                })
            }
            404 => Err(StoreError::NotFound(key.to_string())),
            _ => Err(StoreError::Io(format!("S3 HEAD {} status {}", key, status))),
        }
    }

    fn copy(&self, dst_key: &str, src_key: &str) -> Result<(), StoreError> {
        let uri = self.uri_for_key(dst_key);
        let copy_src = self.uri_for_key(src_key); // S3 requires the copy source URL-encoded
        let (status, _, _) =
            self.request("PUT", &uri, &[], &[("x-amz-copy-source", &copy_src)], &[])?;
        match status {
            200..=299 => Ok(()),
            404 => Err(StoreError::NotFound(src_key.to_string())),
            _ => {
                // Fallback if endpoint does not implement x-amz-copy-source
                let data = self.get(src_key)?;
                self.put(dst_key, &data)
            }
        }
    }
}

// ============================================================================
// KeyScheme, ObjMeta, Manifest & Retirement
// ============================================================================

#[derive(Clone, Debug)]
pub struct KeyScheme {
    pub root: String,
    pub ext: String,
    /// Duration of one timestamp tick in nanoseconds (1_000_000 for ms, 1 for ns).
    pub timestamp_unit_ns: i64,
}

impl KeyScheme {
    pub fn tenant_prefix(&self, tenant: &str) -> String {
        format!("{}/{}/", self.root, tenant)
    }

    pub fn owner_level_prefix(&self, tenant: &str, level: &str, owner: &str) -> String {
        format!("{}/{}/{}/{}/", self.root, tenant, level, owner)
    }

    pub fn manifest_prefix(&self, tenant: &str) -> String {
        format!("{}/{}/_manifest/", self.root, tenant)
    }

    pub fn manifest_key(&self, tenant: &str, owner: &str) -> String {
        format!("{}{}.json", self.manifest_prefix(tenant), owner)
    }

    pub fn object_key(
        &self,
        tenant: &str,
        level: &str,
        owner: &str,
        min_t: i64,
        max_t: i64,
        id: u64,
    ) -> String {
        let day = format_utc_day(min_t, self.timestamp_unit_ns);
        format!(
            "{}/{}/{}/{}/{}/{}-{}-{}{}",
            self.root, tenant, level, owner, day, min_t, max_t, id, self.ext
        )
    }

    pub fn parse_object_key(&self, key: &str) -> Option<(String, String, String, i64, i64, u64)> {
        let rest = key.strip_prefix(&format!("{}/", self.root))?;
        let rest = rest.strip_suffix(&self.ext)?;
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() != 5 {
            return None;
        }
        let tenant = parts[0].to_string();
        let level = parts[1].to_string();
        let owner = parts[2].to_string();
        let file = parts[4];
        let (min_t, rem1) = cut_timestamp(file)?;
        let (max_t, rem2) = cut_timestamp(rem1)?;
        let id: u64 = rem2.parse().ok()?;
        Some((tenant, level, owner, min_t, max_t, id))
    }

    pub fn manifest_from_keys(&self, infos: &[ObjectInfo], owner: &str) -> Vec<ObjMeta> {
        let mut out = Vec::new();
        for info in infos {
            if let Some((_t, level, own, min_t, max_t, _id)) = self.parse_object_key(&info.key) {
                if own == owner {
                    out.push(ObjMeta {
                        key: info.key.clone(),
                        level,
                        min_t,
                        max_t,
                        size: info.size,
                        idx_len: 0,
                        count_tail: 0,
                        bloom: Vec::new(),
                        routing: Vec::new(),
                        raw_size: 0,
                    });
                }
            }
        }
        out
    }
}

fn cut_timestamp(s: &str) -> Option<(i64, &str)> {
    let start = if s.starts_with('-') { 1 } else { 0 };
    let idx = s[start..].find('-')? + start;
    let val: i64 = s[..idx].parse().ok()?;
    Some((val, &s[idx + 1..]))
}

fn format_utc_day(ts: i64, unit_ns: i64) -> String {
    let secs = if unit_ns >= 1_000_000_000 {
        ts.saturating_mul(unit_ns / 1_000_000_000)
    } else {
        let div = (1_000_000_000 / unit_ns.max(1)).max(1);
        ts.div_euclid(div)
    };
    let days = secs.div_euclid(86400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}", year.clamp(0, 9999), m, d)
}

pub fn level_rank(level: &str) -> u8 {
    match level {
        LEVEL_RAW => 0,
        LEVEL_1H => 1,
        LEVEL_1D => 2,
        _ => 0,
    }
}

pub fn is_terminal_level(level: &str) -> bool {
    level_rank(level) >= 2
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjMeta {
    pub key: String,
    pub level: String,
    pub min_t: i64,
    pub max_t: i64,
    pub size: u64,
    pub idx_len: u64,
    /// Bytes at the end covering the log count index; zero for an unknown or distant index.
    pub count_tail: u64,
    pub bloom: Vec<u8>,
    pub routing: Vec<u8>,
    /// Uncompressed payload bytes the object holds (logs: `_msg` bytes); 0 when unknown.
    pub raw_size: u64,
}

impl ObjMeta {
    /// `raw_size`, or the stored size when that is unknown.
    pub fn raw_or_size(&self) -> u64 {
        if self.raw_size > 0 { self.raw_size } else { self.size }
    }

    pub fn summary_may_contain(&self, name: &str, value: &str) -> bool {
        bloom_has(&self.bloom, name, value)
    }

    /// Returns `true` if the object's Bloom summary refutes any positive equality matcher `(name, value)`.
    pub fn pruned_by(&self, eq_matchers: &[(&str, &str)]) -> bool {
        if self.bloom.is_empty() {
            return false;
        }
        for &(name, value) in eq_matchers {
            if value.is_empty() {
                continue;
            }
            if !bloom_has(&self.bloom, name, value) {
                return true;
            }
        }
        false
    }
}

/// One owner's view of one tenant, replaced whole by a single PUT. `retired` objects are no
/// longer read but still exist: listing them here is what stops a restart from taking a
/// compacted raw input for an uncommitted flush.
#[derive(Clone, Debug, Default)]
pub struct ManifestDoc {
    /// A random ID per write. Store tags are content hashes, so without it a rewrite of
    /// unchanged bytes would keep the tag another process read and let its write through.
    pub write: u64,
    pub tail: bool,
    pub objects: Vec<ObjMeta>,
    pub retired: Vec<RetiredObj>,
}

/// Encodes a manifest document as clean JSON.
pub fn encode_manifest_doc(doc: &ManifestDoc) -> Vec<u8> {
    let mut s = String::from("{\n");
    s.push_str(&format!("  \"write\": \"{:016x}\",\n  \"tail\": {},\n  \"objects\": [\n", doc.write, doc.tail));
    for (i, o) in doc.objects.iter().enumerate() {
        let comma = if i + 1 < doc.objects.len() { "," } else { "" };
        let mut optional = String::new();
        if o.count_tail != 0 { optional.push_str(&format!(",\"countTail\":{}", o.count_tail)); }
        if !o.routing.is_empty() { optional.push_str(&format!(",\"routing\":\"{}\"", hex_encode(&o.routing))); }
        s.push_str(&format!(
            "    {{\"key\":\"{}\",\"level\":\"{}\",\"minT\":{},\"maxT\":{},\"size\":{},\"idxLen\":{}{},\"bloom\":\"{}\",\"rawSize\":{}}}{}\n",
            escape_json_str(&o.key),
            escape_json_str(&o.level),
            o.min_t,
            o.max_t,
            o.size,
            o.idx_len,
            optional,
            encode_manifest_bloom(&o.bloom),
            o.raw_size,
            comma
        ));
    }
    s.push_str("  ],\n  \"retired\": [\n");
    for (i, r) in doc.retired.iter().enumerate() {
        let comma = if i + 1 < doc.retired.len() { "," } else { "" };
        s.push_str(&format!("    {{\"key\":\"{}\",\"at\":{}}}{}\n", escape_json_str(&r.key), r.at, comma));
    }
    s.push_str("  ]\n}\n");
    s.into_bytes()
}

pub fn decode_manifest_doc(data: &[u8]) -> Result<ManifestDoc, StoreError> {
    use crate::text::{JsonVal, parse_json_val};
    let text = std::str::from_utf8(data).map_err(|e| StoreError::Corrupt(e.to_string()))?;
    let mut pos = 0;
    let v = parse_json_val(text.as_bytes(), &mut pos).map_err(StoreError::Corrupt)?;
    if !text[pos..].trim().is_empty() { return Err(StoreError::Corrupt("trailing manifest bytes".into())); }
    let obj = v.as_obj().ok_or_else(|| StoreError::Corrupt("manifest must be an object".into()))?;
    let rows = obj.get("objects").and_then(JsonVal::as_arr).ok_or_else(|| StoreError::Corrupt("manifest missing objects".into()))?;
    let bad = || StoreError::Corrupt("invalid manifest object".into());
    let mut objects = Vec::with_capacity(rows.len());
    for row in rows {
        let r = row.as_obj().ok_or_else(bad)?;
        let text = |k| r.get(k).and_then(JsonVal::as_str).ok_or_else(bad);
        let num = |k| r.get(k).and_then(JsonVal::as_i64).ok_or_else(bad);
        let key = text("key")?.to_owned();
        let level = text("level")?.to_owned();
        let (min_t, max_t) = (num("minT")?, num("maxT")?);
        let size = num("size")?;
        let idx_len = if r.contains_key("idxLen") { num("idxLen")? } else { 0 };
        let count_tail = if r.contains_key("countTail") { num("countTail")? } else { 0 };
        if min_t > max_t || size < 0 || idx_len < 0 || idx_len > size || count_tail < 0 || count_tail > size { return Err(bad()); }
        objects.push(ObjMeta { key, level, min_t, max_t, size: size as u64, idx_len: idx_len as u64, count_tail: count_tail as u64,
            bloom: r.get("bloom").and_then(JsonVal::as_str).and_then(decode_manifest_bloom).unwrap_or_default(),
            routing: r.get("routing").and_then(JsonVal::as_str).and_then(hex_decode).unwrap_or_default(),
            raw_size: r.get("rawSize").and_then(JsonVal::as_u64).unwrap_or(0) });
    }
    let mut retired = Vec::new();
    for row in obj.get("retired").and_then(JsonVal::as_arr).unwrap_or_default() {
        let r = row.as_obj().ok_or_else(bad)?;
        retired.push(RetiredObj {
            key: r.get("key").and_then(JsonVal::as_str).ok_or_else(bad)?.to_owned(),
            at: r.get("at").and_then(JsonVal::as_i64).ok_or_else(bad)?,
        });
    }
    Ok(ManifestDoc { write: 0, tail: obj.get("tail").and_then(JsonVal::as_bool).unwrap_or(false), objects, retired })
}

// A tagged base64 value saves a third of the manifest's Bloom bytes. Older readers reject
// the tag as invalid hex and conservatively skip Bloom pruning; object visibility is unchanged.
fn encode_manifest_bloom(bytes: &[u8]) -> String {
    if bytes.is_empty() { return String::new(); }
    let compressed;
    let (tag, bytes) = if bytes.len() >= 128 {
        compressed = zform::bytes::encode(bytes, 1);
        if compressed.len().div_ceil(3) < bytes.len().div_ceil(3) { ("blk:", compressed.as_slice()) } else { ("b64:", bytes) }
    } else { ("b64:", bytes) };
    let mut out = String::with_capacity(4 + bytes.len().div_ceil(3) * 4);
    out.push_str(tag);
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for chunk in bytes.chunks(3) {
        let n = ((chunk[0] as u32) << 16) | ((chunk.get(1).copied().unwrap_or(0) as u32) << 8) | chunk.get(2).copied().unwrap_or(0) as u32;
        out.push(TABLE[(n >> 18) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn decode_manifest_bloom(text: &str) -> Option<Vec<u8>> {
    let (text, compressed) = if let Some(raw) = text.strip_prefix("b64:") { (raw, false) }
        else if let Some(raw) = text.strip_prefix("blk:") { (raw, true) }
        else { return hex_decode(text); };
    if text.len() % 4 != 0 { return None; }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    for (i, chunk) in text.as_bytes().chunks_exact(4).enumerate() {
        let padding = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        if padding > 2 || (padding > 0 && (i + 1) * 4 != text.len()) { return None; }
        let mut n = 0u32;
        for &c in &chunk[..4 - padding] {
            let v = match c {
                b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, _ => return None,
            };
            n = (n << 6) | v as u32;
        }
        if (padding == 2 && n & 15 != 0) || (padding == 1 && n & 3 != 0) { return None; }
        n <<= padding * 6;
        out.push((n >> 16) as u8);
        if padding < 2 { out.push((n >> 8) as u8); }
        if padding == 0 { out.push(n as u8); }
    }
    if compressed {
        return zform::bytes::decode(&out, crate::bloom::MAX_BLOOM_BITS as usize / 8 + 10).ok();
    }
    Some(out)
}

/// A replaced or expired object and the maintenance time it left the live set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredObj {
    pub key: String,
    pub at: i64,
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// Drops any object fully covered in time by a higher-level object from the same writer.
/// Sound only for the fixed ladder, where a closed window's inputs are all replaced together.
pub fn apply_precedence(objs: &[ObjMeta]) -> Vec<ObjMeta> {
    let mut out = Vec::with_capacity(objs.len());
    for a in objs {
        let covered = objs.iter().any(|b| {
            level_rank(&b.level) > level_rank(&a.level) && b.min_t <= a.min_t && b.max_t >= a.max_t
        });
        if !covered {
            out.push(a.clone());
        }
    }
    out
}

pub fn overlapping(objs: &[ObjMeta], min_t: i64, max_t: i64) -> Vec<ObjMeta> {
    objs.iter()
        .filter(|o| o.max_t >= min_t && o.min_t <= max_t)
        .cloned()
        .collect()
}

// ============================================================================
// SignalCodec & Compaction Policies (FixedWindow & Adaptive)
// ============================================================================

/// Format-specific seam required by `Engine<C>` for object summaries and compaction.
pub trait SignalCodec: Send + Sync {
    /// Extracts the hashed `"name\x00value"` tokens carried by an encoded object.
    fn summary_tokens(&self, data: &[u8]) -> HashSet<u64>;

    /// Reports the byte length of the object's index region (for single-GET ranged index opens).
    fn index_len(&self, data: &[u8]) -> u64 {
        let _ = data;
        0
    }

    /// Initial reads for the full metadata and for block counts, measured back from the end.
    fn index_read_lengths(&self, data: &[u8]) -> (u64, u64) { (self.index_len(data), 0) }

    /// Merges multiple encoded objects into one deduplicated/compacted object.
    fn generic_merge(&self, raws: &[&[u8]]) -> Result<Option<Vec<u8>>, String>;

    /// Writes the merge of `inputs` to the bucket itself without holding them in memory, and
    /// returns its metadata and the input keys it read (missing inputs are skipped); `Ok(None)`
    /// when none were present. `None` falls back to `generic_merge`.
    fn merge_streaming(
        &self,
        bucket: &Arc<dyn ObjectStore>,
        job: &MergeJob,
        inputs: &[ObjMeta],
    ) -> Option<Result<Option<(ObjMeta, Vec<String>)>, String>> {
        let _ = (bucket, job, inputs);
        None
    }

    /// Whether objects at `level` are in a provisional format that compaction must re-encode
    /// even with nothing to merge them with.
    fn rewrite_singleton(&self, level: &str) -> bool {
        let _ = level;
        false
    }

    /// Whether a merge whose output a later merge will replace should write it at `LEVEL_DRAFT`,
    /// which the codec encodes for less and `rewrite_singleton` reports as provisional.
    fn drafts(&self) -> bool { false }
}

/// How a query reads one object from a store where every request is a round trip: ranges
/// within `gap` bytes of each other merge into one request, and up to `parallelism` requests
/// run at once.
#[derive(Clone, Copy, Debug)]
pub struct FetchPolicy { pub gap: u64, pub parallelism: usize }

/// Longest merged request; bounds the buffer one read holds, and parallel requests carry a
/// large transfer the way they do against an object store.
pub const FETCH_MAX_BYTES: u64 = 2 << 20;
/// How long the calling thread works alone before `FetchPolicy::each` fans out.
const FAN_OUT_DELAY: Duration = Duration::from_micros(200);

impl FetchPolicy {
    /// Groups ranges sorted by offset into requests, returning `(off, len, items)` per request
    /// where `items` indexes the ranges it covers.
    pub fn coalesce(&self, ranges: &[(u64, u64)]) -> Vec<(u64, u64, std::ops::Range<usize>)> {
        let mut out: Vec<(u64, u64, std::ops::Range<usize>)> = Vec::new();
        for (i, &(off, len)) in ranges.iter().enumerate() {
            if let Some(last) = out.last_mut() {
                let end = last.0 + last.1;
                debug_assert!(off >= last.0, "ranges must be sorted by offset");
                if off.saturating_sub(end) <= self.gap && (off + len).max(end) - last.0 <= FETCH_MAX_BYTES {
                    last.1 = (off + len).max(end) - last.0;
                    last.2.end = i + 1;
                    continue;
                }
            }
            out.push((off, len, i..i + 1));
        }
        out
    }

    /// Runs `f` over `items` with up to `parallelism` calls in flight, returning results in order.
    /// The caller works through the items itself; a watcher fans the rest out to threads only
    /// if it is still busy after `FAN_OUT_DELAY`, so items served from cache never pay for
    /// thread spawns while a round trip starts within a fraction of its own time.
    pub fn each<I: Sync, T: Send, E: Send>(&self, items: &[I], f: impl Fn(&I) -> Result<T, E> + Sync) -> Result<Vec<T>, E> {
        if items.len() <= 1 || self.parallelism <= 1 || crate::query_parallel::is_active() { return items.iter().map(&f).collect(); }
        let mut out: Vec<Option<Result<T, E>>> = (0..items.len()).map(|_| None).collect();
        let slots = Mutex::new(out.iter_mut().collect::<Vec<_>>());
        let next = AtomicUsize::new(0);
        let done = AtomicBool::new(false);
        let fill = crate::disk_cache::fill_allowed();
        let work = || {
            let run = || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() { break; }
                let result = f(&items[i]);
                *slots.lock().unwrap()[i] = Some(result);
            };
            if fill { run() } else { crate::disk_cache::without_fill(run) }
        };
        std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                std::thread::park_timeout(FAN_OUT_DELAY);
                if done.load(Ordering::Acquire) { return; }
                for _ in 1..self.parallelism.min(items.len()) { scope.spawn(work); }
            });
            work();
            done.store(true, Ordering::Release);
            watcher.thread().unpark();
        });
        out.into_iter().map(|r| r.unwrap()).collect()
    }
}

/// Where a streaming merge writes: its output key comes from these.
pub struct MergeJob<'a> {
    pub tenant: &'a str,
    pub keys: &'a KeyScheme,
    pub owner: &'a str,
    pub level: &'a str,
    pub id: u64,
    pub spool_dir: &'a Path,
    pub resources: &'a Arc<crate::resources::RuntimeResources>,
    pub bloom_floor_bits: u32,
    pub fetch: FetchPolicy,
}

#[derive(Clone, Debug)]
pub struct AdaptiveCompactionConfig {
    /// Selects the older `raw -> 1h -> 1d` calendar ladder, whose outputs have no size bound.
    pub fixed_windows: bool,
    /// Target object size in bytes (default 64 MiB).
    pub target_bytes: u64,
    /// Maximum span in timestamp ticks for a single adaptive compaction group (default 24h).
    pub max_span: i64,
    /// Maximum attempted merges per `maintain` call (default 4).
    pub max_jobs_per_pass: usize,
}

impl Default for AdaptiveCompactionConfig {
    fn default() -> Self {
        Self {
            fixed_windows: false,
            target_bytes: 64 << 20,
            max_span: 24 * 3600 * 1000,
            max_jobs_per_pass: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveCompactionStats {
    pub attempts: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub owner: String,
    /// Discover peer manifests and stored tenants; explicit fleet owners preload their roster.
    pub read_peers: bool,
    pub ingest_limits: crate::ingestion::IngestLimits,
    pub root: String,
    pub ext: String,
    /// Duration of one timestamp tick in nanoseconds (default 1_000_000 = 1ms; traces use 1 = 1ns).
    pub timestamp_unit_ns: i64,
    /// Compaction grace window in timestamp ticks (a window/object is eligible once `now - max_t >= grace`).
    pub compact_grace: i64,
    /// Per-level retention in timestamp ticks (`0` or absent = keep forever).
    pub retention: HashMap<String, i64>,
    /// Per-signal retention overrides in milliseconds, applied by UnifiedDb.
    pub signal_retention: HashMap<String, i64>,
    /// Minimum Bloom filter size in bits (power of two, default `1 << 14`).
    pub bloom_floor_bits: u32,
    /// Deferred manifest commit interval in timestamp ticks (`0` = commit on every write).
    pub manifest_interval: i64,
    /// Delayed deletion of compacted/expired objects in timestamp ticks (`<= 0` = delete immediately).
    pub retire_delay: i64,
    /// Compaction policy (`fixed_windows: true` for `raw -> 1h -> 1d`, `false` for size-tiered adaptive).
    pub adaptive: AdaptiveCompactionConfig,
    /// Logs/traces head size in heap bytes (entry slot, line, packed fields) at which an append flushes
    /// the tenant head to an object; `0` flushes only on request.
    pub head_flush_bytes: u64,
    /// Scratch directory for streaming merges; keep it on disk, off tmpfs, for large windows.
    pub spool_dir: PathBuf,
    /// Clones share the complete runtime budget tree across signals and jobs.
    pub resources: Arc<crate::resources::RuntimeResources>,
    /// How long a query reuses the last peer-manifest listing before listing the bucket again.
    /// Keep it under `retire_delay`, so a peer's retired object is never planned after deletion.
    pub peer_refresh: Duration,
    /// Reads of one object this close together are merged into one request.
    pub fetch_gap_bytes: u64,
    /// Concurrent object reads per query.
    pub fetch_parallelism: usize,
    /// A read of bytes not held grows to the multiples of this around it, where those bytes are
    /// not held either: what a request carries in a small part of the time its round trip takes,
    /// so that the next read nearby finds its bytes. 0 reads exactly what is asked.
    pub fetch_align_bytes: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            owner: "owner-1".to_string(),
            read_peers: true,
            ingest_limits: Default::default(),
            root: "metrics".to_string(),
            ext: ".tsm".to_string(),
            timestamp_unit_ns: 1_000_000, // milliseconds
            compact_grace: 60_000,        // 60s
            retention: HashMap::new(),
            signal_retention: HashMap::new(),
            bloom_floor_bits: DEFAULT_BLOOM_FLOOR_BITS,
            manifest_interval: 5_000,     // 5s deferred manifest commit interval by default
            retire_delay: 5_000,          // 5s retire grace window before deleting compacted objects
            adaptive: AdaptiveCompactionConfig::default(),
            head_flush_bytes: 128 << 20,
            spool_dir: std::env::temp_dir(),
            resources: crate::resources::RuntimeResources::new(Default::default()),
            peer_refresh: Duration::from_secs(2),
            fetch_gap_bytes: 512 << 10,
            fetch_parallelism: 64,
            fetch_align_bytes: 64 << 10,
        }
    }
}

impl EngineConfig {
    /// Build a fresh runtime before opening stores. Existing runtime handles keep
    /// their original limits; configuration clones share the new tree as a unit.
    pub fn with_resource_limits(mut self, limits: crate::resources::ResourceLimits) -> Self {
        self.resources = crate::resources::RuntimeResources::new(limits);
        self
    }
    pub fn with_temporary_disk_limit(self, bytes: u64) -> Self {
        let limits = crate::resources::ResourceLimits { temporary_disk_bytes: bytes, ..self.resources.limits() };
        self.with_resource_limits(limits)
    }
    pub fn with_memory_limit(self, bytes: u64) -> Self {
        let limits = crate::resources::ResourceLimits { memory_bytes: bytes, ..self.resources.limits() };
        self.with_resource_limits(limits)
    }

    pub fn fetch(&self) -> FetchPolicy { FetchPolicy { gap: self.fetch_gap_bytes, parallelism: self.fetch_parallelism.max(1) } }

    /// Switches to nanosecond ticks, rescaling every tick-denominated duration.
    pub fn with_ns_ticks(mut self) -> Self {
        let k = self.timestamp_unit_ns.max(1);
        self.timestamp_unit_ns = 1;
        self.compact_grace = self.compact_grace.saturating_mul(k);
        self.manifest_interval = self.manifest_interval.saturating_mul(k);
        self.retire_delay = self.retire_delay.saturating_mul(k);
        self.adaptive.max_span = self.adaptive.max_span.saturating_mul(k);
        for v in self.retention.values_mut() {
            *v = v.saturating_mul(k);
        }
        self
    }
}

/// Peer writers' manifests as last listed, kept with their listing entries so an unchanged
/// manifest is not read again.
struct Peers { at: Instant, docs: Vec<(ObjectInfo, Vec<ObjMeta>)> }

struct EngineState {
    man: HashMap<String, Vec<ObjMeta>>,
    peers: HashMap<String, Peers>,
    loaded: HashMap<String, bool>,
    last_commit_at: HashMap<String, i64>,
    pending_since: HashMap<String, i64>,
    retired: HashMap<String, Vec<RetiredObj>>,
    /// Per tenant, the tag of the manifest this process last read or wrote; `None` when the
    /// bucket held none. Every manifest write is conditional on it.
    tags: HashMap<String, Option<String>>,
    /// Per tenant, the hash of a manifest whose write failed without saying whether it landed.
    unsure: HashMap<String, [u8; 32]>,
    /// Set once a manifest write found another writer's manifest: nothing is published after.
    fenced: Option<String>,
    /// Tenants whose prefixes hold no unnamed compaction output, as far as this process knows.
    collected: HashSet<String>,
    revision: u64,
    tenant_revisions: HashMap<String, u64>,
    adaptive_stats: AdaptiveCompactionStats,
    rejected_groups: HashSet<[u8; 32]>,
}

impl EngineState {
    fn advance_revision(&mut self, tenant: &str) {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.tenant_revisions.insert(tenant.to_owned(), self.revision);
    }
    fn tenant_revision(&self, tenant: &str) -> u64 { self.tenant_revisions.get(tenant).copied().unwrap_or(0) }
}

/// Signal-agnostic object-storage tiering engine.
pub struct Engine<C: SignalCodec> {
    bucket: Arc<dyn ObjectStore>,
    codec: Arc<C>,
    cfg: EngineConfig,
    keys: KeyScheme,
    state: Mutex<EngineState>,
    manifest_loads: Mutex<HashMap<(String, bool), Arc<Mutex<()>>>>,
    /// One maintenance pass at a time: two passes planning from the same manifest would
    /// compact an object twice.
    maintain_gate: Mutex<()>,
    next_id: AtomicU64,
}

impl<C: SignalCodec> Engine<C> {
    pub fn new(bucket: Arc<dyn ObjectStore>, codec: Arc<C>, cfg: EngineConfig) -> Self {
        let unit = if cfg.timestamp_unit_ns <= 0 {
            1_000_000
        } else {
            cfg.timestamp_unit_ns
        };
        let keys = KeyScheme {
            root: cfg.root.clone(),
            ext: cfg.ext.clone(),
            timestamp_unit_ns: unit,
        };
        let seed = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1))
            ^ 0x9e3779b97f4a7c15;
        Self {
            bucket,
            codec,
            cfg,
            keys,
            manifest_loads: Mutex::new(HashMap::new()),
            maintain_gate: Mutex::new(()),
            state: Mutex::new(EngineState {
                man: HashMap::new(),
                peers: HashMap::new(),
                loaded: HashMap::new(),
                last_commit_at: HashMap::new(),
                pending_since: HashMap::new(),
                retired: HashMap::new(),
                tags: HashMap::new(),
                unsure: HashMap::new(),
                fenced: None,
                collected: HashSet::new(),
                revision: seed,
                tenant_revisions: HashMap::new(),
                adaptive_stats: AdaptiveCompactionStats::default(),
                rejected_groups: HashSet::new(),
            }),
            next_id: AtomicU64::new(seed),
        }
    }

    pub fn config(&self) -> &EngineConfig { &self.cfg }
    pub fn bucket(&self) -> &Arc<dyn ObjectStore> {
        &self.bucket
    }

    pub fn codec(&self) -> &Arc<C> {
        &self.codec
    }

    pub fn resources(&self) -> &Arc<crate::resources::RuntimeResources> { &self.cfg.resources }

    pub fn keys(&self) -> &KeyScheme {
        &self.keys
    }

    /// Changes whenever the tenant's live object set does.
    pub fn revision(&self, tenant: &str) -> u64 { self.state.lock().unwrap().tenant_revision(tenant) }

    /// Why this engine stopped publishing: another process wrote a manifest under its owner ID.
    pub fn fenced(&self) -> Option<String> { self.state.lock().unwrap().fenced.clone() }

    pub fn adaptive_stats(&self) -> AdaptiveCompactionStats {
        self.state.lock().unwrap().adaptive_stats
    }

    fn alloc_id(&self) -> u64 {
        let v = self.next_id.fetch_add(1, Ordering::Relaxed);
        // SplitMix64 mixer for collision-free random-looking IDs
        let mut z = v.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn summarize(&self, data: &[u8]) -> Vec<u8> {
        let tokens = self.codec.summary_tokens(data);
        build_bloom(&tokens, self.cfg.bloom_floor_bits)
    }

    fn manifest_gate(&self, tenant: &str, peers: bool) -> Arc<Mutex<()>> {
        self.manifest_loads.lock().unwrap().entry((tenant.to_string(), peers))
            .or_insert_with(|| Arc::new(Mutex::new(()))).clone()
    }

    pub(crate) fn ensure_loaded(&self, tenant: &str) -> Result<(), StoreError> {
        self.load_manifest(tenant, false).map(drop)
    }

    /// Loads `tenant` for maintenance, checking prefix emptiness first when deferred manifest
    /// commits are configured so an unused signal costs one empty listing instead of a 404 GET
    /// followed by a listing.
    pub(crate) fn ensure_loaded_for_maintain(&self, tenant: &str) -> Result<(), StoreError> {
        if self.state.lock().unwrap().loaded.get(tenant).copied().unwrap_or(false) {
            return Ok(());
        }
        if self.cfg.manifest_interval > 0 {
            let gate = self.manifest_gate(tenant, false);
            let _load = gate.lock().unwrap();
            if self.state.lock().unwrap().loaded.get(tenant).copied().unwrap_or(false) {
                return Ok(());
            }
            if self.bucket.known_empty(&self.keys.tenant_prefix(tenant))? {
                let mut st = self.state.lock().unwrap();
                if !st.loaded.get(tenant).copied().unwrap_or(false) {
                    st.man.insert(tenant.to_string(), Vec::new());
                    st.retired.insert(tenant.to_string(), Vec::new());
                    st.tags.insert(tenant.to_string(), None);
                    st.loaded.insert(tenant.to_string(), true);
                    st.advance_revision(tenant);
                    st.collected.insert(tenant.to_owned());
                }
                return Ok(());
            }
        }
        self.load_manifest(tenant, false).map(drop)
    }

    fn load_manifest(&self, tenant: &str, read_peers: bool) -> Result<Option<Vec<ObjectInfo>>, StoreError> {
        {
            let st = self.state.lock().unwrap();
            if st.loaded.get(tenant).copied().unwrap_or(false) {
                return Ok(None);
            }
        }
        // Share cold loads per tenant without holding the engine state lock during I/O.
        // Own-manifest and peer-listing gates stay separate so their reads can overlap.
        let gate = self.manifest_gate(tenant, false);
        let _load = gate.lock().unwrap();
        if self.state.lock().unwrap().loaded.get(tenant).copied().unwrap_or(false) { return Ok(None); }
        let mkey = self.keys.manifest_key(tenant, &self.cfg.owner);
        let tenant_prefix = self.keys.tenant_prefix(tenant);
        let manifest_prefix = self.keys.manifest_prefix(tenant);
        // Manifest keys and raw tails sort after the compacted levels, so one page usually
        // holds both. With deferred commits a reader needs that page whatever the manifest
        // says, so it lists beside the manifest read, in the same round.
        let (got, early) = std::thread::scope(|s| {
            let early = (read_peers && self.cfg.manifest_interval > 0)
                .then(|| s.spawn(|| self.bucket.list_small(&tenant_prefix, &manifest_prefix, 64)));
            (self.bucket.get_tagged(&mkey), early.map(|h| h.join().ok().and_then(Result::ok).flatten()))
        });
        let (doc, tag) = match got {
            Ok((bytes, tag)) => (decode_manifest_doc(&bytes)?, Some(tag)),
            Err(StoreError::NotFound(_)) => (ManifestDoc::default(), None),
            Err(e) => return Err(e),
        };
        let mut had_tail = false;
        let mut objs = doc.objects;
        // An empty tenant prefix rules out both deferred raw writes and abandoned compactions.
        let pristine = tag.is_none() && self.cfg.manifest_interval > 0 && self.bucket.known_empty(&tenant_prefix)?;
        let scan_tail = !pristine && (doc.tail || self.cfg.manifest_interval > 0);
        // Larger tenants keep their targeted listings.
        let inventory = match early {
            Some(page) => page,
            None if read_peers && scan_tail && tag.is_some() && objs.len() + doc.retired.len() < 64 =>
                self.bucket.list_small(&tenant_prefix, &manifest_prefix, 64)?,
            None => None,
        };
        if scan_tail {
            let tail = match &inventory {
                Some(infos) => self.unpublished_tail(infos, &self.cfg.owner, &objs, &doc.retired),
                None => self.tail_objects(tenant, &self.cfg.owner, &objs, &doc.retired)?,
            };
            if !tail.is_empty() {
                had_tail = true;
                objs.extend(tail);
            }
        }
        let mut st = self.state.lock().unwrap();
        if !st.loaded.get(tenant).copied().unwrap_or(false) {
            st.man.insert(tenant.to_string(), objs);
            st.retired.insert(tenant.to_string(), doc.retired);
            st.tags.insert(tenant.to_string(), tag);
            st.loaded.insert(tenant.to_string(), true);
            st.advance_revision(tenant);
            if pristine { st.collected.insert(tenant.to_owned()); }
            if had_tail {
                st.pending_since.insert(tenant.to_string(), 1);
            }
        }
        Ok(inventory.map(|infos| infos.into_iter().filter(|i| i.key.starts_with(&manifest_prefix)).collect()))
    }

    /// Lists `{root}/{tenant}/raw/{owner}/` for flushed objects the manifest does not name yet:
    /// neither `listed` as live nor `retired`.
    pub fn tail_objects(&self, tenant: &str, owner: &str, listed: &[ObjMeta], retired: &[RetiredObj]) -> Result<Vec<ObjMeta>, StoreError> {
        let infos = self.bucket.list(&self.keys.owner_level_prefix(tenant, LEVEL_RAW, owner))?;
        Ok(self.unpublished_tail(&infos, owner, listed, retired))
    }

    fn unpublished_tail(&self, infos: &[ObjectInfo], owner: &str, listed: &[ObjMeta], retired: &[RetiredObj]) -> Vec<ObjMeta> {
        let have: HashSet<&str> = listed.iter().map(|o| o.key.as_str()).chain(retired.iter().map(|r| r.key.as_str())).collect();
        self.keys.manifest_from_keys(infos, owner).into_iter()
            .filter(|o| o.level == LEVEL_RAW && !have.contains(o.key.as_str())).collect()
    }

    /// Writes the tenant's live and retired sets as they stand once the gate is held, so a
    /// delayed upload or compactor never overwrites a newer manifest with an older snapshot.
    /// The write is conditional on the manifest this process last read or wrote. Finding any
    /// other means a second process is writing under this owner ID: both believe their
    /// in-memory manifest, so this one stops publishing for good (`fenced`).
    fn persist_manifest(&self, tenant: &str) -> Result<(), StoreError> {
        self.ensure_loaded(tenant)?;
        let gate = self.manifest_gate(tenant, false);
        let _commit = gate.lock().unwrap();
        let (doc, revision, mut tag, mut unsure) = {
            let st = self.state.lock().unwrap();
            if let Some(why) = &st.fenced {
                return Err(StoreError::Conflict(why.clone()));
            }
            (ManifestDoc {
                write: self.alloc_id(),
                tail: self.cfg.manifest_interval > 0,
                objects: st.man.get(tenant).cloned().unwrap_or_default(),
                retired: st.retired.get(tenant).cloned().unwrap_or_default(),
            }, st.tenant_revision(tenant), st.tags.get(tenant).cloned().flatten(), st.unsure.get(tenant).copied())
        };
        let key = self.keys.manifest_key(tenant, &self.cfg.owner);
        let bytes = encode_manifest_doc(&doc);
        let tag = loop {
            match self.bucket.put_if(&key, &bytes, tag.as_deref()) {
                Ok(tag) => break tag,
                Err(StoreError::Conflict(_)) => match self.bucket.get_tagged(&key) {
                    // This write landed and only its reply was lost.
                    Ok((current, tag)) if current == bytes => break tag,
                    // So did an earlier one whose outcome was never learned: go on from it.
                    Ok((current, found)) if unsure.take().is_some_and(|h| h == sha256(&current)) => tag = Some(found),
                    Ok(_) | Err(StoreError::NotFound(_)) => {
                        let why = format!("another process is writing as owner {:?} ({key} changed underneath this one); stop one of them or give it its own owner ID", self.cfg.owner);
                        self.state.lock().unwrap().fenced = Some(why.clone());
                        return Err(StoreError::Conflict(why));
                    }
                    Err(e) => return Err(e),
                },
                Err(e) => {
                    self.state.lock().unwrap().unsure.insert(tenant.to_owned(), sha256(&bytes));
                    return Err(e);
                }
            }
        };
        let mut st = self.state.lock().unwrap();
        st.unsure.remove(tenant);
        st.tags.insert(tenant.to_owned(), Some(tag));
        st.last_commit_at.insert(tenant.to_owned(), self.wall_ticks());
        if st.tenant_revision(tenant) == revision { st.pending_since.remove(tenant); }
        Ok(())
    }

    fn wall_ticks(&self) -> i64 {
        (SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()
            / self.cfg.timestamp_unit_ns.max(1) as u128).min(i64::MAX as u128) as i64
    }

    pub(crate) fn publish_object(&self, tenant: &str, object: ObjMeta) {
        let mut st = self.state.lock().unwrap();
        st.man.entry(tenant.to_owned()).or_default().push(object);
        st.advance_revision(tenant);
        st.pending_since.entry(tenant.to_owned()).or_insert(1);
    }

    pub(crate) fn commit_due(&self, tenant: &str) -> Result<(), StoreError> {
        let st = self.state.lock().unwrap();
        let due = st.pending_since.contains_key(tenant) && (self.cfg.manifest_interval <= 0
            || st.last_commit_at.get(tenant).is_none_or(|last| self.wall_ticks().saturating_sub(*last) >= self.cfg.manifest_interval));
        drop(st);
        if due { self.persist_manifest(tenant)?; }
        Ok(())
    }

    pub(crate) fn manifest_snapshot(&self, tenant: &str, known: u64, budget: &mut crate::fleet::SnapshotBudget) -> Result<(u64, Option<Vec<ObjMeta>>), StoreError> {
        let st = self.state.lock().unwrap();
        let revision = st.tenant_revision(tenant);
        if known == revision { return Ok((revision, None)); }
        if let Some(objects) = st.man.get(tenant) {
            budget.reserve(objects.iter().map(|o| (std::mem::size_of::<ObjMeta>() + o.key.len() + o.level.len() + o.bloom.len() + o.routing.len()) as u64).sum())?;
        }
        Ok((revision, Some(st.man.get(tenant).cloned().unwrap_or_default())))
    }

    pub(crate) fn snapshot_engine(&self, tenant: &str, objects: Vec<ObjMeta>) -> Self {
        let mut cfg = self.cfg.clone();
        cfg.read_peers = false;
        let engine = Self::new(self.bucket.clone(), self.codec.clone(), cfg);
        {
            let mut st = engine.state.lock().unwrap();
            st.loaded.insert(tenant.to_owned(), true);
            st.man.insert(tenant.to_owned(), objects);
            st.advance_revision(tenant);
        }
        engine
    }

    /// Writes a freshly encoded object to the bucket and updates this writer's manifest
    /// (committing immediately or deferring according to `manifest_interval`).
    pub fn write_object(
        &self,
        tenant: &str,
        level: &str,
        data: &[u8],
        min_t: i64,
        max_t: i64,
    ) -> Result<ObjMeta, StoreError> {
        self.write_object_raw(tenant, level, data, min_t, max_t, 0)
    }

    /// `write_object`, recording `raw_size` uncompressed bytes in the manifest.
    pub fn write_object_raw(
        &self,
        tenant: &str,
        level: &str,
        data: &[u8],
        min_t: i64,
        max_t: i64,
        raw_size: u64,
    ) -> Result<ObjMeta, StoreError> {
        let tokens = self.codec.summary_tokens(data);
        self.write_object_summarized(tenant, level, data, min_t, max_t, raw_size, &tokens)
    }

    /// `write_object_raw` with the summary tokens the encoder collected, so the object is not
    /// parsed again for them.
    #[allow(clippy::too_many_arguments)]
    pub fn write_object_summarized(
        &self,
        tenant: &str,
        level: &str,
        data: &[u8],
        min_t: i64,
        max_t: i64,
        raw_size: u64,
        tokens: &HashSet<u64>,
    ) -> Result<ObjMeta, StoreError> {
        let om = self.stage_object(tenant, level, data, min_t, max_t, raw_size, tokens)?;
        self.publish_object(tenant, om.clone());
        self.commit_due(tenant)?;
        Ok(om)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_object(&self, tenant: &str, level: &str, data: &[u8], min_t: i64, max_t: i64,
        raw_size: u64, tokens: &HashSet<u64>) -> Result<ObjMeta, StoreError> {
        self.ensure_loaded(tenant)?;
        let key = self.keys.object_key(tenant, level, &self.cfg.owner, min_t, max_t, self.alloc_id());
        self.bucket.put(&key, data)?;
        let (idx_len, count_tail) = self.codec.index_read_lengths(data);
        Ok(ObjMeta { key, level: level.to_owned(), min_t, max_t, size: data.len() as u64,
            idx_len, count_tail, bloom: build_bloom(tokens, self.cfg.bloom_floor_bits),
            routing: Vec::new(), raw_size })
    }

    /// Commits any deferred manifests across all tenants.
    pub fn commit_manifests(&self) -> Result<(), StoreError> {
        let tenants: Vec<_> = self.state.lock().unwrap().pending_since.keys().cloned().collect();
        for tenant in tenants { self.persist_manifest(&tenant)?; }
        Ok(())
    }

    /// Plans the objects for `tenant` overlapping `[min_t, max_t]`, combining this writer's
    /// authoritative in-memory manifest with any peer writer manifests in `{root}/{tenant}/_manifest/`,
    /// and pruning objects whose Bloom filter refutes any positive equality matcher in `eq_matchers`.
    pub fn plan_objects(
        &self,
        tenant: &str,
        min_t: i64,
        max_t: i64,
        eq_matchers: &[(&str, &str)],
    ) -> Result<Vec<ObjMeta>, StoreError> {
        self.plan_objects_inner(tenant, min_t, max_t, eq_matchers, true)
    }

    /// Query decoders need object locations and bounds, not copies of the potentially large
    /// pruning summaries. Apply those while borrowing the manifest, then copy only read metadata.
    pub(crate) fn plan_read_objects(&self, tenant: &str, min_t: i64, max_t: i64, eq_matchers: &[(&str, &str)]) -> Result<Vec<ObjMeta>, StoreError> {
        self.plan_objects_inner(tenant, min_t, max_t, eq_matchers, false)
    }

    fn plan_objects_inner(&self, tenant: &str, min_t: i64, max_t: i64, eq_matchers: &[(&str, &str)], summaries: bool) -> Result<Vec<ObjMeta>, StoreError> {
        let peer_listing = self.load_manifest(tenant, self.cfg.read_peers)?;
        let mut all = Vec::new();
        let mut seen_keys = HashSet::new();
        let now_t = self.wall_ticks();
        let mut append = |objects: &[ObjMeta], own: bool| {
            for o in objects.iter().filter(|o| o.max_t >= min_t && o.min_t <= max_t) {
                let unseen = seen_keys.insert(o.key.clone());
                // A peer may be gone for good, with nothing left to expire its objects.
                if !own && (!unseen || self.expired(o, now_t)) { continue; }
                if o.pruned_by(eq_matchers) { continue; }
                all.push(if summaries { o.clone() } else { ObjMeta {
                    key: o.key.clone(), level: o.level.clone(), min_t: o.min_t, max_t: o.max_t,
                    size: o.size, idx_len: o.idx_len, count_tail: o.count_tail, raw_size: o.raw_size, bloom: Vec::new(), routing: Vec::new(),
                } });
            }
        };
        {
            let st = self.state.lock().unwrap();
            append(st.man.get(tenant).map(Vec::as_slice).unwrap_or_default(), true);
        }
        self.with_peers(tenant, peer_listing, |docs| {
            for (_, objects) in docs { append(objects, false); }
        })?;
        Ok(all)
    }

    /// Runs `f` over peer writers' manifests under `{root}/{tenant}/_manifest/`. The listing is
    /// reused for `peer_refresh`, and only manifests whose listing entry changed are read again,
    /// so steady-state queries make no bucket requests for planning.
    fn with_peers(&self, tenant: &str, listing: Option<Vec<ObjectInfo>>, f: impl FnOnce(&[(ObjectInfo, Vec<ObjMeta>)])) -> Result<(), StoreError> {
        if !self.cfg.read_peers { f(&[]); return Ok(()); }
        {
            let st = self.state.lock().unwrap();
            if let Some(peers) = st.peers.get(tenant).filter(|p| p.at.elapsed() < self.cfg.peer_refresh) {
                f(&peers.docs);
                return Ok(());
            }
        }
        let gate = self.manifest_gate(tenant, true);
        let _load = gate.lock().unwrap();
        let now = Instant::now();
        let mut st = self.state.lock().unwrap();
        let fresh = st.peers.get(tenant).is_some_and(|p| now.duration_since(p.at) < self.cfg.peer_refresh);
        if !fresh {
            let previous = st.peers.get(tenant).map(|p| p.docs.clone()).unwrap_or_default();
            drop(st);
            let own_mkey = self.keys.manifest_key(tenant, &self.cfg.owner);
            let infos = match listing { Some(infos) => infos, None => self.bucket.list(&self.keys.manifest_prefix(tenant))? };
            let mut docs = Vec::new();
            for info in infos.into_iter().filter(|i| i.key != own_mkey && i.key.ends_with(".json")) {
                if let Some(kept) = previous.iter().find(|(i, _)| *i == info) { docs.push(kept.clone()); continue; }
                let doc = decode_manifest_doc(&self.bucket.get(&info.key)?)?;
                docs.push((info, doc.objects));
            }
            st = self.state.lock().unwrap();
            st.peers.insert(tenant.to_string(), Peers { at: now, docs });
        }
        f(&st.peers[tenant].docs);
        Ok(())
    }

    /// Plans objects overlapping `[min_t, max_t]` and also returns `(overlapping_total, pruned_by_bloom)`
    /// so queries can expose exact Bloom pruning telemetry.
    pub fn plan_objects_with_stats(
        &self,
        tenant: &str,
        min_t: i64,
        max_t: i64,
        eq_matchers: &[(&str, &str)],
    ) -> Result<(Vec<ObjMeta>, usize, usize), StoreError> {
        let mut all = self.plan_objects(tenant, min_t, max_t, &[])?;
        let total_overlapping = all.len();
        if !eq_matchers.is_empty() {
            all.retain(|o| !o.pruned_by(eq_matchers));
        }
        let pruned = total_overlapping.saturating_sub(all.len());
        Ok((all, total_overlapping, pruned))
    }

    /// Returns a snapshot of all live objects for `tenant` (loading the manifest if needed).
    pub fn list_objects(&self, tenant: &str) -> Result<Vec<ObjMeta>, StoreError> {
        self.ensure_loaded(tenant)?;
        let st = self.state.lock().unwrap();
        Ok(st.man.get(tenant).cloned().unwrap_or_default())
    }

    pub fn loaded_tenants(&self) -> Vec<String> { self.state.lock().unwrap().man.keys().cloned().collect() }

    /// Recover idle tenants for this writer after restart, including raw uploads preceding
    /// the first manifest commit. Ignore other owners sharing the bucket.
    pub(crate) fn register_discovered_tenants(&self, include: &impl Fn(&str) -> bool) -> Result<(), StoreError> {
        let root = format!("{}/", self.keys.root);
        let manifest = format!("_manifest/{}.json", self.cfg.owner);
        let raw_prefix = format!("{LEVEL_RAW}/{}/", self.cfg.owner);
        let mut tenants = HashSet::new();
        for info in self.bucket.list(&root)? {
            let Some((tenant, key)) = info.key.strip_prefix(&root).and_then(|k| k.split_once('/')) else { continue };
            if tenants.contains(tenant) { continue; }
            if key == manifest || (key.starts_with(&raw_prefix) && self.keys.parse_object_key(&info.key).is_some()) {
                tenants.insert(tenant.to_string());
            }
        }
        for tenant in tenants {
            if include(&tenant) { self.ensure_loaded(&tenant)?; }
        }
        Ok(())
    }

    /// Returns all known tenants currently loaded in memory or present on the bucket.
    pub fn known_tenants(&self) -> Vec<String> {
        let mut set: HashSet<String> = {
            let st = self.state.lock().unwrap();
            st.man.keys().cloned().collect()
        };
        let root_prefix = format!("{}/", self.cfg.root);
        if let Ok(infos) = self.bucket.list(&root_prefix) {
            for info in infos {
                if let Some(rest) = info.key.strip_prefix(&root_prefix) {
                    if let Some((t, _)) = rest.split_once('/') {
                        if !t.is_empty() {
                            set.insert(t.to_string());
                        }
                    }
                }
            }
        }
        let mut v: Vec<String> = set.into_iter().collect();
        v.sort();
        v
    }

    /// Reconstructs the manifest for `owner` from the self-describing keys under
    /// `{root}/{tenant}/`, keeping the retired list of whatever manifest is still readable.
    /// Without one, retired objects not yet deleted come back live; only the fixed ladder's
    /// aligned windows let a higher level prove a lower object redundant.
    pub fn rebuild_manifest(&self, tenant: &str, owner: &str) -> Result<Vec<ObjMeta>, StoreError> {
        let mkey = self.keys.manifest_key(tenant, owner);
        let (old, tag) = match self.bucket.get_tagged(&mkey) {
            Ok((bytes, tag)) => (decode_manifest_doc(&bytes).ok(), Some(tag)),
            Err(StoreError::NotFound(_)) => (None, None),
            Err(e) => return Err(e),
        };
        let retired = old.map(|d| d.retired).unwrap_or_default();
        let infos = self.bucket.list(&self.keys.tenant_prefix(tenant))?;
        let gone: HashSet<&str> = retired.iter().map(|r| r.key.as_str()).collect();
        let found: Vec<ObjMeta> = self.keys.manifest_from_keys(&infos, owner).into_iter()
            .filter(|o| !gone.contains(o.key.as_str())).collect();
        let objs = if self.cfg.adaptive.fixed_windows { apply_precedence(&found) } else { found };
        let doc = ManifestDoc { write: self.alloc_id(), tail: self.cfg.manifest_interval > 0, objects: objs.clone(), retired };
        // Conditional on the manifest read above, so a writer still live under `owner` either
        // fails this rebuild or is fenced by it.
        let tag = self.bucket.put_if(&mkey, &encode_manifest_doc(&doc), tag.as_deref())?;
        if owner == self.cfg.owner {
            let mut st = self.state.lock().unwrap();
            st.man.insert(tenant.to_string(), objs.clone());
            st.retired.insert(tenant.to_string(), doc.retired);
            st.tags.insert(tenant.to_string(), Some(tag));
            st.loaded.insert(tenant.to_string(), true);
            st.advance_revision(tenant);
        }
        Ok(objs)
    }

    /// Deletes retired objects older than `retire_delay`, then drops them from the manifest.
    /// An object leaves the retired list only once it is gone, so a failed or interrupted
    /// delete is retried instead of leaving a raw object a restart would adopt. Nothing is
    /// deleted on the strength of a retirement the bucket's manifest does not record yet.
    fn sweep_retired(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        if self.state.lock().unwrap().pending_since.contains_key(tenant) {
            self.persist_manifest(tenant)?;
        }
        let due: Vec<String> = {
            let st = self.state.lock().unwrap();
            let live: HashSet<&str> = st.man.get(tenant).map(|objs| objs.iter().map(|o| o.key.as_str()).collect()).unwrap_or_default();
            st.retired.get(tenant).map(Vec::as_slice).unwrap_or_default().iter()
                .filter(|r| now_t.saturating_sub(r.at) >= self.cfg.retire_delay && !live.contains(r.key.as_str()))
                .map(|r| r.key.clone()).collect()
        };
        let deleted = self.cfg.fetch().each(&due, |k| Ok::<_, ()>(self.bucket.delete(k).is_ok())).unwrap_or_default();
        let gone: HashSet<String> = due.into_iter().zip(deleted).filter_map(|(k, ok)| ok.then_some(k)).collect();
        if gone.is_empty() { return Ok(()); }
        self.state.lock().unwrap().retired.entry(tenant.to_owned()).or_default().retain(|r| !gone.contains(&r.key));
        // Once objects are gone from the bucket, leaving a few retired names in the manifest
        // until the next manifest write is harmless (a restart's DELETE on a missing key is a
        // free no-op) and avoids an extra PUT after every compaction.
        if self.cfg.manifest_interval == 0 || gone.len() >= 64 {
            return self.persist_manifest(tenant);
        }
        Ok(())
    }

    /// Runs the configured compaction policy (`FixedWindows` `raw -> 1h -> 1d` or `Adaptive` size-tiered),
    /// retention pruning, deferred manifest commit, and retired object GC for `tenant` at `now_t`.
    pub fn maintain(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        let _pass = self.maintain_gate.lock().unwrap();
        self.ensure_loaded_for_maintain(tenant)?;
        if self.cfg.adaptive.fixed_windows {
            self.compact_fixed_windows(tenant, now_t)?;
            self.expire_tenant(tenant, now_t)?;
        } else {
            self.expire_tenant(tenant, now_t)?;
            self.compact_adaptive(tenant, now_t)?;
        }
        self.commit_manifests()?;
        self.sweep_retired(tenant, now_t)?;
        self.collect_orphans(tenant)
    }

    /// Deletes compaction outputs under this owner's prefixes that no manifest names: a crash
    /// between an output's PUT and its manifest write, or a discarded output whose delete
    /// failed. Runs on a tenant's first pass and again after such a failure. Only keys listed
    /// before a successful manifest write and absent from that manifest are deleted, so a
    /// process that has lost the owner ID is fenced before it removes the new owner's output.
    fn collect_orphans(&self, tenant: &str) -> Result<(), StoreError> {
        if self.state.lock().unwrap().collected.contains(tenant) { return Ok(()); }
        let mut listed = Vec::new();
        for level in [LEVEL_1H, LEVEL_DRAFT, LEVEL_1D] {
            listed.extend(self.bucket.list(&self.keys.owner_level_prefix(tenant, level, &self.cfg.owner))?);
        }
        let orphans = |st: &EngineState| -> Vec<String> {
            let named: HashSet<&str> = st.man.get(tenant).into_iter().flatten().map(|o| o.key.as_str())
                .chain(st.retired.get(tenant).into_iter().flatten().map(|r| r.key.as_str())).collect();
            listed.iter().filter(|i| !named.contains(i.key.as_str())).map(|i| i.key.clone()).collect()
        };
        if !orphans(&self.state.lock().unwrap()).is_empty() {
            self.persist_manifest(tenant)?;
            let orphans = orphans(&self.state.lock().unwrap());
            if !orphans.iter().fold(true, |ok, key| self.bucket.delete(key).is_ok() && ok) { return Ok(()); }
        }
        self.state.lock().unwrap().collected.insert(tenant.to_owned());
        Ok(())
    }

    /// Deletes an output that will never be published; a failure leaves it to `collect_orphans`.
    fn discard(&self, tenant: &str, key: &str) {
        if self.bucket.delete(key).is_err() { self.state.lock().unwrap().collected.remove(tenant); }
    }

    fn ticks_for_seconds(&self, secs: i64) -> i64 {
        let total_ns = secs as i128 * 1_000_000_000i128;
        (total_ns / (self.keys.timestamp_unit_ns.max(1) as i128)) as i64
    }

    fn compact_fixed_windows(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        let hour_ticks = self.ticks_for_seconds(3600);
        let day_ticks = self.ticks_for_seconds(86400);
        self.compact_level(tenant, LEVEL_RAW, LEVEL_1H, hour_ticks, now_t)?;
        self.compact_level(tenant, LEVEL_1H, LEVEL_1D, day_ticks, now_t)?;
        Ok(())
    }

    fn compact_level(
        &self,
        tenant: &str,
        src: &str,
        dst: &str,
        bucket_ticks: i64,
        now_t: i64,
    ) -> Result<(), StoreError> {
        let cutoff = now_t.saturating_sub(self.cfg.compact_grace);
        let objs = {
            let st = self.state.lock().unwrap();
            st.man.get(tenant).cloned().unwrap_or_default()
        };
        let mut groups: BTreeMap<i64, Vec<ObjMeta>> = BTreeMap::new();
        for o in objs {
            if o.level != src {
                continue;
            }
            let ordinal = o.min_t.div_euclid(bucket_ticks);
            let bucket_end = (ordinal + 1).saturating_mul(bucket_ticks);
            if bucket_end > cutoff {
                continue; // window still open
            }
            groups.entry(ordinal).or_default().push(o);
        }

        for (_ord, group) in groups {
            self.merge_group(tenant, dst, &group, None, false, now_t)?;
        }
        Ok(())
    }

    /// Re-encodes each of this owner's objects. The output is a compaction output, so it goes
    /// under `1d`; the fixed ladder plans by level and keeps it.
    pub fn recompact(&self, tenant: &str) -> Result<usize, StoreError> {
        let _pass = self.maintain_gate.lock().unwrap();
        self.ensure_loaded(tenant)?;
        let now_t = self.wall_ticks();
        let objects = self.list_objects(tenant)?;
        for object in &objects {
            let level = if self.cfg.adaptive.fixed_windows { object.level.as_str() } else { LEVEL_1D };
            self.merge_group(tenant, level, std::slice::from_ref(object), None, true, now_t)?;
        }
        self.commit_manifests()?;
        Ok(objects.len())
    }

    /// Merges `group` into one `dst` object and commits the swap. `decide` may reject the
    /// output after seeing its size; `force` rewrites even a lone object.
    fn merge_group(
        &self,
        tenant: &str,
        dst: &str,
        group: &[ObjMeta],
        decide: Option<&mut dyn FnMut(&[ObjMeta], &[ObjMeta]) -> bool>,
        force: bool,
        now_t: i64,
    ) -> Result<(), StoreError> {
        let result = self.try_merge_group(tenant, dst, group, decide, force, now_t);
        if result.is_err() { self.state.lock().unwrap().collected.remove(tenant); }
        result
    }

    fn try_merge_group(
        &self, tenant: &str, dst: &str, group: &[ObjMeta],
        decide: Option<&mut dyn FnMut(&[ObjMeta], &[ObjMeta]) -> bool>, force: bool, now_t: i64,
    ) -> Result<(), StoreError> {
        if group.is_empty() {
            return Ok(());
        }
        if !force && group.len() == 1 && !(decide.is_none() && self.codec.rewrite_singleton(&group[0].level)) {
            if decide.is_some() {
                return Ok(()); // adaptive compaction never copies a singleton
            }
            // Fixed-window single-object zero-copy promotion
            let o = &group[0];
            let new_key = self.keys.object_key(
                tenant,
                dst,
                &self.cfg.owner,
                o.min_t,
                o.max_t,
                self.alloc_id(),
            );
            match self.bucket.copy(&new_key, &o.key) {
                Ok(()) => {}
                Err(StoreError::NotFound(_)) => return Ok(()),
                Err(e) => return Err(e),
            }
            let mut promoted = o.clone();
            promoted.key = new_key;
            promoted.level = dst.to_string();
            return self.commit_replace(tenant, group, &[promoted], now_t);
        }

        let job = MergeJob {
            tenant,
            keys: &self.keys,
            owner: &self.cfg.owner,
            level: dst,
            id: self.alloc_id(),
            spool_dir: &self.cfg.spool_dir,
            resources: &self.cfg.resources,
            bloom_floor_bits: self.cfg.bloom_floor_bits,
            fetch: self.cfg.fetch(),
        };
        if let Some(res) = crate::disk_cache::without_fill(|| self.codec.merge_streaming(&self.bucket, &job, group)) {
            let Some((out, read)) = res.map_err(|e| if e.starts_with("resource exhausted:") {
                StoreError::ResourceExhausted(e)
            } else { StoreError::Corrupt(e) })? else {
                return Ok(());
            };
            let present: Vec<ObjMeta> = group.iter().filter(|o| read.contains(&o.key)).cloned().collect();
            let outputs = [out];
            if let Some(decide_fn) = decide {
                if !decide_fn(&present, &outputs) {
                    self.discard(tenant, &outputs[0].key);
                    return Ok(());
                }
            }
            return self.commit_replace(tenant, &present, &outputs, now_t);
        }

        let mut input_charge = self.cfg.resources.compaction().reserve(0).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
        let mut raw_vecs = Vec::with_capacity(group.len());
        let mut present = Vec::with_capacity(group.len());
        for o in group {
            let charge = self.cfg.resources.compaction().reserve_reclaiming(o.size).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
            match crate::disk_cache::without_fill(|| self.bucket.get_range(&o.key, 0, o.size)) {
                Ok(b) => {
                    if b.len() as u64 != o.size { return Err(StoreError::Corrupt("compaction input size mismatch".into())); }
                    input_charge.absorb(charge);
                    raw_vecs.push(b);
                    present.push(o.clone());
                }
                Err(StoreError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        if raw_vecs.is_empty() {
            return Ok(());
        }
        let slices: Vec<&[u8]> = raw_vecs.iter().map(|v| v.as_slice()).collect();
        let Some(merged_bytes) = self
            .codec
            .generic_merge(&slices)
            .map_err(StoreError::Corrupt)?
        else {
            return Ok(());
        };

        let min_t = present.iter().map(|o| o.min_t).min().unwrap_or(0);
        let max_t = present.iter().map(|o| o.max_t).max().unwrap_or(0);
        let out_key = self.keys.object_key(
            tenant,
            dst,
            &self.cfg.owner,
            min_t,
            max_t,
            self.alloc_id(),
        );
        self.bucket.put(&out_key, &merged_bytes)?;
        let (idx_len, count_tail) = self.codec.index_read_lengths(&merged_bytes);
        let out_meta = ObjMeta {
            key: out_key.clone(),
            level: dst.to_string(),
            min_t,
            max_t,
            size: merged_bytes.len() as u64,
            idx_len, count_tail,
            bloom: self.summarize(&merged_bytes),
            routing: Vec::new(),
            raw_size: present.iter().map(|o| o.raw_size).sum(),
        };
        let outputs = [out_meta];

        if let Some(decide_fn) = decide {
            if !decide_fn(&present, &outputs) {
                self.discard(tenant, &out_key);
                return Ok(());
            }
        }
        self.commit_replace(tenant, &present, &outputs, now_t)
    }

    /// Swaps `inputs` for `outputs` and retires the inputs in the same manifest write, so no
    /// crash leaves an input that is neither live nor retired.
    fn commit_replace(&self, tenant: &str, inputs: &[ObjMeta], outputs: &[ObjMeta], now_t: i64) -> Result<(), StoreError> {
        {
            let mut st = self.state.lock().unwrap();
            let cur = st.man.entry(tenant.to_string()).or_default();
            // An input another pass already replaced would land its rows twice; drop the outputs.
            if inputs.iter().any(|i| !cur.iter().any(|o| o.key == i.key)) {
                drop(st);
                for o in outputs { self.discard(tenant, &o.key); }
                return Ok(());
            }
            *cur = replace_objects(cur, inputs, outputs);
            st.retired.entry(tenant.to_string()).or_default()
                .extend(inputs.iter().map(|o| RetiredObj { key: o.key.clone(), at: now_t }));
            st.advance_revision(tenant);
            st.pending_since.insert(tenant.to_owned(), 1);
        }
        // The pass writes the manifest once for all its swaps; until then the bucket's manifest
        // names the inputs, which stay until a written manifest retires them.
        Ok(())
    }

    fn compact_adaptive(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        let objs = {
            let st = self.state.lock().unwrap();
            st.man.get(tenant).cloned().unwrap_or_default()
        };
        let candidates = self.adaptive_candidates(&objs, now_t);
        let max_jobs = self.cfg.adaptive.max_jobs_per_pass.max(1);
        let mut attempts = 0usize;

        for group in candidates {
            let gkey = adaptive_group_key(&group);
            {
                let st = self.state.lock().unwrap();
                if st.rejected_groups.contains(&gkey) {
                    continue;
                }
            }
            if attempts >= max_jobs {
                break;
            }
            attempts += 1;
            let in_bytes: u64 = group.iter().map(|o| o.size).sum();
            // A group short of the target that can still gain neighbours merges again as soon as
            // its output has three peers, so that output need not be in its lasting form.
            let recent = group.iter().any(|o| o.max_t > self.settled_before(now_t));
            let dst = if self.codec.drafts() && recent && in_bytes < self.cfg.adaptive.target_bytes { LEVEL_DRAFT } else { LEVEL_1D };
            {
                let mut st = self.state.lock().unwrap();
                st.adaptive_stats.attempts += 1;
                st.adaptive_stats.input_bytes += in_bytes;
            }
            // A provisional object is here to change format, whatever that does to its size.
            let must = group.iter().any(|o| self.codec.rewrite_singleton(&o.level));
            let mut accepted = must;
            let mut out_bytes = 0u64;
            let mut decide = |ins: &[ObjMeta], outs: &[ObjMeta]| -> bool {
                out_bytes = outs.iter().map(|o| o.size).sum();
                accepted = adaptive_worthwhile(ins, outs);
                accepted
            };
            let decide: Option<&mut dyn FnMut(&[ObjMeta], &[ObjMeta]) -> bool> = if must { None } else { Some(&mut decide) };
            self.merge_group(tenant, dst, &group, decide, false, now_t)?;
            {
                let mut st = self.state.lock().unwrap();
                st.adaptive_stats.output_bytes += out_bytes;
                if accepted {
                    st.adaptive_stats.accepted += 1;
                } else {
                    st.adaptive_stats.rejected += 1;
                    // Forgetting old rejections costs a retried trial, not correctness.
                    if st.rejected_groups.len() >= 128 { st.rejected_groups.clear(); }
                    st.rejected_groups.insert(gkey);
                }
            }
        }
        Ok(())
    }

    /// A recent group only takes neighbours within `max_span / 8` of it, so one that ends at or
    /// before this time has stopped growing.
    fn settled_before(&self, now_t: i64) -> i64 {
        now_t.saturating_sub((self.cfg.adaptive.max_span / 8).max(1))
    }

    fn adaptive_candidates(&self, objs: &[ObjMeta], now_t: i64) -> Vec<Vec<ObjMeta>> {
        let c = &self.cfg.adaptive;
        let cutoff = now_t.saturating_sub(self.cfg.compact_grace);
        let (settled, cold) = (self.settled_before(now_t), now_t.saturating_sub(c.max_span));
        let gap = now_t.saturating_sub(settled);
        let mut tiers: [Vec<ObjMeta>; 32] = Default::default();
        let mut positions = HashMap::with_capacity(objs.len());
        let mut groups = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            positions.insert(o.key.clone(), i);
            if o.size == 0 || o.min_t > o.max_t || o.max_t > cutoff {
                continue;
            }
            if o.size >= c.target_bytes {
                // Full-size objects are final, unless their format is provisional.
                if self.codec.rewrite_singleton(&o.level) { groups.push(vec![o.clone()]); }
                continue;
            }
            // Recent objects merge within their size class, so a small arrival never rewrites a
            // large neighbour. Once a span is cold its objects share the last tier and consolidate
            // towards the target whatever their sizes and gaps.
            let tier = if o.max_t <= cold { 31 } else { adaptive_size_class(o.size).min(30) };
            tiers[tier].push(o.clone());
        }

        for (class, mut tier) in tiers.into_iter().enumerate() {
            // The rewrite of provisional objects into their lasting form shrinks them, so a group
            // of them takes half a target of extra input: its output is then full-size and final
            // instead of being merged, and encoded, once more. Cold raw flushes also keep their
            // manifest order even when their timestamps overlap. Span and count still apply.
            let provisional = tier.iter().all(|o| self.codec.rewrite_singleton(&o.level));
            let first_rewrite = class == 31 && provisional;
            let target = if provisional { c.target_bytes.saturating_add(c.target_bytes / 2) } else { c.target_bytes };
            if !first_rewrite {
                tier.sort_by(|a, b| {
                    a.min_t
                        .cmp(&b.min_t)
                        .then_with(|| a.max_t.cmp(&b.max_t))
                        .then_with(|| positions[&a.key].cmp(&positions[&b.key]))
                });
            }
            let mut start = 0usize;
            while start < tier.len() {
                let mut first_t = tier[start].min_t;
                let mut end_t = tier[start].max_t;
                let mut size = tier[start].size;
                let mut first_pos = positions[&tier[start].key];
                let mut last_pos = first_pos;
                let mut end = start + 1;

                // A first rewrite reads its inputs one after another and is bounded by their bytes.
                // Stopping it at a count would leave several lasting objects short of the target,
                // to be merged, and encoded, once more.
                while end < tier.len() && (first_rewrite || (end - start) < 32) {
                    let o = &tier[end];
                    let next_size = size.saturating_add(o.size);
                    if first_rewrite && next_size > target { break; }
                    let pos = positions[&o.key];
                    if pos + 1 < first_pos || pos > last_pos + 1 {
                        break;
                    }
                    let latest = end_t.max(o.max_t);
                    let earliest = first_t.min(o.min_t);
                    if latest.saturating_sub(earliest) > c.max_span
                        || (class < 31 && o.min_t.saturating_sub(end_t) > gap)
                    {
                        break;
                    }
                    first_t = earliest;
                    end_t = latest;
                    first_pos = first_pos.min(pos);
                    last_pos = last_pos.max(pos);
                    size = next_size;
                    end += 1;
                    if size >= target {
                        break;
                    }
                }
                let mut group = tier[start..end].to_vec();
                // Between one target and `target`, a growing group waits for the rest.
                let (idle, full) = (end_t <= settled, size >= target);
                if (group.len() >= 4 && (full || size < c.target_bytes)) || (group.len() >= 2 && (full || idle))
                    || (idle && self.codec.rewrite_singleton(&group[0].level)) {
                    group.sort_by_key(|o| positions[&o.key]);
                    groups.push(group);
                }
                start = end;
            }
        }
        groups
    }

    /// Whether every row of `o` is past retention at `now_t`.
    pub fn expired(&self, o: &ObjMeta, now_t: i64) -> bool {
        let level = if self.cfg.adaptive.fixed_windows { o.level.as_str() } else { LEVEL_1D };
        self.cfg.retention.get(level).is_some_and(|&ret| ret > 0 && o.max_t < now_t.saturating_sub(ret))
    }

    /// Drops objects past retention from another owner's manifest, so retention holds for
    /// readers even when that owner is gone and nothing expires its objects.
    pub fn drop_expired(&self, objects: &mut Vec<ObjMeta>) {
        let now_t = self.wall_ticks();
        objects.retain(|o| !self.expired(o, now_t));
    }

    fn expire_tenant(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        let objs = {
            let st = self.state.lock().unwrap();
            st.man.get(tenant).cloned().unwrap_or_default()
        };
        let remove: HashSet<String> = objs.iter().filter(|o| self.expired(o, now_t)).map(|o| o.key.clone()).collect();
        if remove.is_empty() {
            return Ok(());
        }
        {
            let mut st = self.state.lock().unwrap();
            st.man.entry(tenant.to_string()).or_default().retain(|o| !remove.contains(&o.key));
            st.retired.entry(tenant.to_string()).or_default()
                .extend(remove.into_iter().map(|key| RetiredObj { key, at: now_t }));
            st.advance_revision(tenant);
            st.pending_since.insert(tenant.to_owned(), 1);
        }
        self.persist_manifest(tenant)
    }
}

/// Fourfold size classes (`64 KiB` floor) for adaptive size-tiered compaction.
pub fn adaptive_size_class(size: u64) -> usize {
    let clamped = size.max(64 << 10);
    let bits = 64 - clamped.leading_zeros() as usize;
    bits.saturating_sub(17) / 2
}

pub fn adaptive_group_key(group: &[ObjMeta]) -> [u8; 32] {
    let mut buf = Vec::new();
    for o in group {
        buf.extend_from_slice(o.key.as_bytes());
        buf.push(0);
    }
    sha256(&buf)
}

/// Requires at least 10% byte savings or halving object count without growing total bytes.
pub fn adaptive_worthwhile(inputs: &[ObjMeta], outputs: &[ObjMeta]) -> bool {
    if inputs.len() < 2 || outputs.is_empty() {
        return false;
    }
    let before: u64 = inputs.iter().map(|o| o.size).sum();
    let after: u64 = outputs.iter().map(|o| o.size).sum();
    if before == 0 || after > before {
        return false;
    }
    let min_saving = (before + 9) / 10;
    (before - after) >= min_saving || outputs.len() <= inputs.len() / 2
}

/// Replaces `inputs` with `outputs` at the manifest position of the first input.
pub fn replace_objects(cur: &[ObjMeta], inputs: &[ObjMeta], outputs: &[ObjMeta]) -> Vec<ObjMeta> {
    let remove: HashSet<&str> = inputs.iter().map(|o| o.key.as_str()).collect();
    let mut next = Vec::with_capacity(cur.len() + outputs.len());
    let mut inserted = false;
    for o in cur {
        if remove.contains(o.key.as_str()) {
            if !inserted {
                next.extend_from_slice(outputs);
                inserted = true;
            }
            continue;
        }
        next.push(o.clone());
    }
    next
}

// ============================================================================
// Segmented Write-Ahead Log (WAL) with CRC32 Framing & Crash Replay
// ============================================================================

const WAL_MAGIC: [u8; 4] = *b"TWAL";
/// Segment header: magic, sequence (u64 LE), 4 reserved bytes. Frames in such a segment
/// salt their CRC with the sequence, so frames left by an earlier use of the file fail it.
const WAL_SEGMENT_MAGIC: [u8; 4] = *b"TWS1";
const WAL_SEGMENT_HEADER: u64 = 16;
/// Zero bytes written after every frame: replay stops at a zero frame header.
const WAL_TERMINATOR: [u8; 12] = [0; 12];
/// Checkpointed segments kept for reuse; more are unlinked.
const WAL_MAX_SPARES: usize = 32;
const WAL_DEFAULT_MAX_SEGMENT_BYTES: u64 = 16 << 20;
/// Zero-filled segments kept ready while no checkpointed spare exists.
const WAL_PREPARE_AHEAD_BYTES: u64 = 128 << 20;

/// `write(parts, done)` writes from `parts` after `done` bytes of the frame are written.
fn wal_write_parts(mut write: impl FnMut(&[io::IoSlice<'_>], u64) -> io::Result<usize>, mut parts: &mut [io::IoSlice<'_>]) -> io::Result<()> {
    let mut done = 0u64;
    while !parts.is_empty() {
        match write(parts, done) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => { done += n as u64; io::IoSlice::advance_slices(&mut parts, n) }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Positional vectored write: segments are pre-zeroed, so appends overwrite allocated blocks.
fn wal_pwritev(file: &File, off: u64) -> impl FnMut(&[io::IoSlice<'_>], u64) -> io::Result<usize> + '_ {
    use std::os::fd::AsRawFd;
    move |parts, done| {
        // IoSlice is ABI-compatible with iovec on Unix.
        let n = unsafe { libc::pwritev(file.as_raw_fd(), parts.as_ptr().cast(), parts.len().min(1024) as libc::c_int, (off + done) as libc::off_t) };
        if n < 0 { Err(io::Error::last_os_error()) } else { Ok(n as usize) }
    }
}

/// Zero-fills and fsyncs a future segment. An fdatasync after overwriting written blocks skips
/// the journal commit that extending a file or converting unwritten extents costs (~2.4 vs
/// ~8.4 ms on ext4/NVMe), so appends never change the file's metadata.
fn wal_prepare_segment(path: &Path, len: u64) -> io::Result<File> {
    use std::os::unix::fs::FileExt;
    let f = fs::OpenOptions::new().create(true).truncate(true).write(true).open(path)?;
    let zeros = vec![0u8; len.min(1 << 20) as usize];
    let mut off = 0;
    while off < len {
        let n = (len - off).min(zeros.len() as u64) as usize;
        f.write_all_at(&zeros[..n], off)?;
        off += n as u64;
    }
    f.sync_all()?;
    Ok(f)
}

fn wal_segment_is_empty(path: &Path, seq: u64) -> io::Result<bool> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut header = [0u8; WAL_SEGMENT_HEADER as usize];
    match file.read_exact(&mut header) {
        Ok(()) => {},
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
        Err(e) => return Err(e),
    }
    if header[..4] != WAL_SEGMENT_MAGIC || header[4..12] != seq.to_le_bytes() || header[12..] != [0; 4] {
        return Ok(false);
    }
    if len == WAL_SEGMENT_HEADER { return Ok(true); }
    let mut terminator = [0u8; WAL_TERMINATOR.len()];
    match file.read_exact(&mut terminator) {
        Ok(()) => Ok(terminator == WAL_TERMINATOR),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// Segment creations become durable at the next sync that needs them, unlinks at their
/// checkpoint, never under the WAL lock: a directory fsync waits on the filesystem journal
/// behind unrelated dirty data and stalls every writer.
struct WalDir {
    path: PathBuf,
    /// Entry changes so far: segment creations (each segment remembers its number) and unlinks.
    changes: AtomicU64,
    /// Changes covered by a completed directory fsync, and the last one a failed fsync covered.
    synced: Mutex<(u64, u64)>,
}

impl WalDir {
    /// A failed fsync may have dropped any entry it covered, so every change it covered fails;
    /// a creation already covered by an earlier fsync can fail too if asked only afterwards.
    fn sync_covering(&self, change: u64) -> io::Result<()> {
        let mut g = self.synced.lock().unwrap();
        let (synced, failed) = &mut *g;
        if change != 0 && change <= *failed { return Err(io::Error::other("WAL directory failed an earlier sync")); }
        if *synced >= change { return Ok(()); }
        let covered = self.changes.load(Ordering::Acquire);
        File::open(&self.path).and_then(|d| d.sync_all()).inspect_err(|_| *failed = covered)?;
        *synced = covered;
        Ok(())
    }
}

struct WalFile {
    file: File,
    /// Bytes of complete frames; the file itself is longer, padded with zeros.
    written: AtomicU64,
    synced: Mutex<u64>,
    /// Set by a failed sync. Linux reports a writeback error once per file and may drop
    /// the dirty pages, so a later successful sync proves nothing about unsynced bytes.
    failed: AtomicBool,
    dir: Arc<WalDir>,
    created: u64,
}

impl WalFile {
    fn new(file: File, dir: Arc<WalDir>, created: u64) -> Arc<Self> {
        Arc::new(Self { file, written: AtomicU64::new(0), synced: Mutex::new(0), failed: AtomicBool::new(false), dir, created })
    }

    fn failed(&self) -> bool { self.failed.load(Ordering::Relaxed) }

    fn sync_through(&self, end: u64) -> io::Result<()> {
        self.sync_through_with(end, File::sync_data)
    }

    fn sync_through_with(&self, end: u64, sync: impl FnOnce(&File) -> io::Result<()>) -> io::Result<()> {
        let mut synced = self.synced.lock().unwrap();
        if *synced >= end { return Ok(()); }
        if self.failed() { return Err(io::Error::other("WAL segment failed an earlier sync")); }
        // Snapshot before syncing: writes arriving during the syscall may need another sync.
        let covered = self.written.load(Ordering::Acquire);
        if covered < end { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "WAL sync offset exceeds segment length")); }
        // Only the first successful sync needs the directory entry; later ones skip its lock.
        let first = *synced == 0;
        if let Err(e) = sync(&self.file).and_then(|()| if first { self.dir.sync_covering(self.created) } else { Ok(()) }) {
            self.failed.store(true, Ordering::Relaxed);
            return Err(e);
        }
        *synced = covered;
        Ok(())
    }
}

struct WalInner {
    dir: Arc<WalDir>,
    cur_seq: u64,
    cur_file: Option<Arc<WalFile>>,
    cur_len: u64,
    max_segment_bytes: u64,
    max_bytes: u64,
    retained_bytes: u64,
    /// Periodic sync only: rotated segments and their final lengths, until the next sync.
    rotated: Option<Vec<(Arc<WalFile>, u64)>>,
    /// Write order of `append_ordered` records.
    next_ticket: u64,
    /// Checkpointed full-size segments, renamed aside for reuse: their blocks are allocated
    /// and written, so in-place frames sync without a journal commit and no zero-fill.
    spares: Vec<(PathBuf, File)>,
    /// Segments being zero-filled under temporary names by background threads, only while
    /// every write is synced and no spare exists; `WAL_PREPARE_AHEAD_BYTES` of them so a flush stall on the drive
    /// (over a second here) does not reach a rotation, which waits under the WAL lock.
    next: std::collections::VecDeque<(PathBuf, std::thread::JoinHandle<io::Result<File>>)>,
    tmp_seq: u64,
}

impl WalInner {
    fn ensure_prepared(&mut self) {
        let ahead = (WAL_PREPARE_AHEAD_BYTES / self.max_segment_bytes).clamp(2, 8) as usize;
        while self.spares.is_empty() && self.next.len() < ahead {
            self.tmp_seq += 1;
            let (path, len) = (self.dir.path.join(format!("wal-next-{}.tmp", self.tmp_seq)), self.max_segment_bytes);
            let p = path.clone();
            self.next.push_back((path, std::thread::spawn(move || wal_prepare_segment(&p, len))));
        }
    }

    fn open_segment(&mut self, seq: u64) -> Result<(), StoreError> {
        use std::os::unix::fs::FileExt;
        let io = |e: io::Error| StoreError::Io(e.to_string());
        let path = segment_path(&self.dir.path, seq);
        let adopt = |from: PathBuf, f: File| fs::rename(from, &path).ok().map(|()| f);
        // Waiting on an unfinished preparation costs no more than preparing here would.
        let prepared = match self.spares.pop() {
            Some((from, f)) => adopt(from, f),
            None => self.next.pop_front().and_then(|(from, h)| h.join().ok().and_then(Result::ok).and_then(|f| adopt(from, f))),
        };
        // A failed preparation falls back to an empty file: correct, with slower syncs.
        let f = match prepared {
            Some(f) => f,
            None => fs::OpenOptions::new().create(true).truncate(true).write(true).open(&path).map_err(io)?,
        };
        // Recycled frames need an explicit empty marker before any append, including after a restart.
        let mut header = [0u8; WAL_SEGMENT_HEADER as usize + WAL_TERMINATOR.len()];
        header[..4].copy_from_slice(&WAL_SEGMENT_MAGIC);
        header[4..12].copy_from_slice(&seq.to_le_bytes());
        f.write_all_at(&header, 0).map_err(io)?;
        let created = self.dir.changes.fetch_add(1, Ordering::AcqRel) + 1;
        if let (Some(rotated), Some(old)) = (self.rotated.as_mut(), self.cur_file.take()) {
            // A failed segment already reported its error; syncing it again proves nothing.
            if !old.failed() { rotated.push((old, self.cur_len)); }
        }
        let file = WalFile::new(f, self.dir.clone(), created);
        file.written.store(WAL_SEGMENT_HEADER, Ordering::Release);
        self.cur_file = Some(file);
        self.cur_seq = seq;
        self.cur_len = WAL_SEGMENT_HEADER;
        Ok(())
    }
}

impl Drop for WalInner {
    /// A preparation left running could zero a file a reopened WAL in this process adopted.
    fn drop(&mut self) {
        for (_, h) in self.next.drain(..) { let _ = h.join(); }
    }
}

/// Durable segmented write-ahead log (`TWAL` framed records with IEEE CRC-32). Each segment
/// is zero-filled to the segment size before use, so it holds that much disk until its
/// checkpoint, and replay ends a segment at the first zero header.
pub struct SegmentedWal {
    inner: Mutex<WalInner>,
    sync_enabled: AtomicBool,
    /// Tickets whose publish has finished or been skipped, and the waiters for the next one.
    published: Mutex<u64>,
    turn: std::sync::Condvar,
}

/// One `append_ordered` caller's place in WAL write order; dropping it passes the turn on,
/// also when the append failed after writing or the publish panicked.
struct WalTicket<'a> { wal: &'a SegmentedWal, ticket: u64 }

impl WalTicket<'_> {
    fn wait(&self) {
        let mut published = self.wal.published.lock().unwrap();
        while *published != self.ticket { published = self.wal.turn.wait(published).unwrap(); }
    }
}

impl Drop for WalTicket<'_> {
    fn drop(&mut self) {
        self.wait();
        *self.wal.published.lock().unwrap() = self.ticket + 1;
        self.wal.turn.notify_all();
    }
}

impl SegmentedWal {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_with_max_segment(dir, WAL_DEFAULT_MAX_SEGMENT_BYTES)
    }

    pub fn open_with_max_segment(
        dir: impl AsRef<Path>,
        max_segment_bytes: u64,
    ) -> Result<Self, StoreError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| StoreError::Io(e.to_string()))?;
        let segs = list_wal_segments(&dir)?;
        // Never append after a possibly torn tail from an earlier process.
        let cur_seq = segs.last().map(|(seq, _)| seq.checked_add(1)).unwrap_or(Some(1))
            .ok_or_else(|| StoreError::Io("WAL sequence overflow".into()))?;
        let max_segment_bytes = max_segment_bytes.max(WAL_SEGMENT_HEADER + 12);
        let mut empty = Vec::new();
        let mut retained_bytes = 0u64;
        for (seq, path) in &segs {
            if wal_segment_is_empty(path, *seq).map_err(|e| StoreError::Io(e.to_string()))? {
                empty.push(path);
            } else {
                retained_bytes += fs::metadata(path).map_err(|e| StoreError::Io(e.to_string()))?.len();
            }
        }
        // Temporary files never hold records and are never listed for replay: spares of the
        // right size are adopted, unfinished zero-fills removed.
        let mut spares = Vec::new();
        for ent in fs::read_dir(&dir).map_err(|e| StoreError::Io(e.to_string()))?.flatten() {
            let name = ent.file_name();
            let Some(name) = name.to_str() else { continue };
            let full = ent.metadata().is_ok_and(|m| m.len() == max_segment_bytes);
            if name.starts_with("wal-spare-") && name.ends_with(".tmp") && full && spares.len() < WAL_MAX_SPARES {
                if let Ok(f) = fs::OpenOptions::new().write(true).open(ent.path()) { spares.push((ent.path(), f)); continue; }
            }
            if name.starts_with("wal-") && name.ends_with(".tmp") { let _ = fs::remove_file(ent.path()); }
        }
        let dir = Arc::new(WalDir { path: dir, changes: AtomicU64::new(0), synced: Mutex::new((0, 0)) });
        let mut inner = WalInner { max_bytes: u64::MAX, retained_bytes, dir, cur_seq, cur_file: None, cur_len: 0, max_segment_bytes, rotated: None,
            next_ticket: 0, spares, next: Default::default(), tmp_seq: 0 };
        // The first append opens a segment and starts preparing spares: a process that only
        // reads never writes them.
        if !empty.is_empty() {
            inner.open_segment(cur_seq)?;
            // Keep the highest sequence durable before deleting its predecessor: reused files
            // must never encounter an old frame carrying the same sequence salt after a crash.
            inner.cur_file.as_ref().unwrap().sync_through(WAL_SEGMENT_HEADER)
                .map_err(|e| StoreError::Io(e.to_string()))?;
            for path in empty {
                fs::remove_file(path).map_err(|e| StoreError::Io(e.to_string()))?;
                inner.dir.changes.fetch_add(1, Ordering::AcqRel);
            }
            inner.dir.sync_covering(inner.dir.changes.load(Ordering::Acquire))
                .map_err(|e| StoreError::Io(e.to_string()))?;
        }
        Ok(Self { sync_enabled: AtomicBool::new(true), inner: Mutex::new(inner),
            published: Mutex::new(0), turn: std::sync::Condvar::new() })
    }

    pub fn set_max_bytes(&self, bytes: u64) { self.inner.lock().unwrap().max_bytes = bytes; }
    pub fn retained_bytes(&self) -> u64 { self.inner.lock().unwrap().retained_bytes }

    /// Configure before starting writers. Disabled sync acknowledges writes in the OS cache.
    pub fn set_sync_enabled(&self, enabled: bool) {
        self.sync_enabled.store(enabled, Ordering::Relaxed);
    }

    /// Appends a framed record and waits for a sync covering it; queued writers can share a sync.
    pub fn append(&self, tag: u8, tenant: &str, payload: &[u8]) -> Result<u64, StoreError> {
        self.append_with(tag, tenant, &[payload], None)
    }

    /// `append` of the concatenated `parts`, then `publish` in WAL write order among
    /// `append_ordered` callers, so a head that keeps the last of duplicate keys keeps the
    /// same one replay does.
    pub fn append_ordered<R>(&self, tag: u8, tenant: &str, parts: &[&[u8]], publish: impl FnOnce() -> R) -> Result<R, StoreError> {
        let mut ticket = None;
        self.append_with(tag, tenant, parts, Some(&mut ticket))?;
        let ticket = ticket.expect("a written record holds a ticket");
        ticket.wait();
        Ok(publish())
    }

    fn append_with<'a>(&'a self, tag: u8, tenant: &str, parts: &[&[u8]], ticket: Option<&mut Option<WalTicket<'a>>>) -> Result<u64, StoreError> {
        let t_bytes = tenant.as_bytes();
        if t_bytes.len() > u16::MAX as usize {
            return Err(StoreError::Io("tenant name exceeds 64KiB".into()));
        }

        let body_len = parts.iter().try_fold(3usize + t_bytes.len(), |n, p| n.checked_add(p.len()))
            .filter(|&n| n <= 64 << 20)
            .ok_or_else(|| StoreError::ResourceExhausted("WAL record exceeds 64 MiB; split batch".into()))?;
        let frame_len = 12 + body_len;
        let mut header = [0u8; 15];
        header[..4].copy_from_slice(&WAL_MAGIC);
        header[4..8].copy_from_slice(&(body_len as u32).to_le_bytes());
        header[12] = tag;
        header[13..15].copy_from_slice(&(t_bytes.len() as u16).to_le_bytes());
        let mut crc_parts = vec![&header[12..], t_bytes];
        crc_parts.extend_from_slice(parts);
        let crc = crc32_ieee_parts(&crc_parts);

        let mut g = self.inner.lock().unwrap();
        if g.retained_bytes.saturating_add(frame_len as u64) > g.max_bytes {
            return Err(StoreError::ResourceExhausted("WAL backlog limit; retry after upload".into()));
        }
        let failed = g.cur_file.as_ref().is_some_and(|f| f.failed());
        if failed || (g.cur_len > WAL_SEGMENT_HEADER && g.cur_len + frame_len as u64 + WAL_TERMINATOR.len() as u64 > g.max_segment_bytes) {
            let next_seq = g.cur_seq.checked_add(1).ok_or_else(|| StoreError::Io("WAL sequence overflow".into()))?;
            g.open_segment(next_seq)?;
        }
        if g.cur_file.is_none() {
            let seq = g.cur_seq;
            g.open_segment(seq)?;
        }
        // Prepared segments only shorten per-write syncs; a periodic sync commits the journal
        // once per interval, so it appends to plain files instead of writing every byte twice.
        if self.sync_enabled.load(Ordering::Relaxed) { g.ensure_prepared(); }

        let seq = g.cur_seq;
        header[8..12].copy_from_slice(&crc32_ieee_resume(crc, &[&seq.to_le_bytes()]).to_le_bytes());
        let f = g.cur_file.as_ref().unwrap().clone();
        // Borrow the encoded payload instead of allocating another record-sized buffer.
        let mut slices = vec![io::IoSlice::new(&header), io::IoSlice::new(t_bytes)];
        slices.extend(parts.iter().map(|p| io::IoSlice::new(p)));
        slices.push(io::IoSlice::new(&WAL_TERMINATOR));
        let result = wal_write_parts(wal_pwritev(&f.file, g.cur_len), &mut slices);
        if let Err(e) = result {
            // Replay stops at a torn frame, so later records go to a fresh segment.
            let (old, len) = (g.cur_file.take(), g.cur_len);
            if let (Some(r), Some(old)) = (g.rotated.as_mut(), old) { r.push((old, len)); }
            g.cur_seq = seq.checked_add(1).ok_or_else(|| StoreError::Io("WAL sequence overflow".into()))?;
            g.cur_len = 0;
            return Err(StoreError::Io(e.to_string()));
        }
        g.cur_len += frame_len as u64;
        g.retained_bytes += frame_len as u64;
        let end = g.cur_len;
        f.written.store(end, Ordering::Release);
        if let Some(slot) = ticket {
            *slot = Some(WalTicket { wal: self, ticket: g.next_ticket });
            g.next_ticket += 1;
        }
        drop(g);
        // Keep the segment alive across rotation; syncing must not block subsequent appends.
        if self.sync_enabled.load(Ordering::Relaxed) {
            f.sync_through(end).map_err(|e| StoreError::Io(e.to_string()))?;
        }
        Ok(seq)
    }

    /// Replays all valid records across all segments in sequence order.
    /// Any torn tail record at the end of a segment is safely ignored.
    pub fn replay<F>(&self, on_record: F) -> Result<usize, StoreError>
    where F: FnMut(u8, &str, &[u8]) -> Result<(), StoreError> {
        self.replay_with_memory(&crate::resources::Budget::new((64 << 20) + 8192), on_record)
    }

    /// The record reservation remains live through the callback, alongside its decoded output.
    pub fn replay_with_memory<F>(&self, memory: &Arc<crate::resources::Budget>, mut on_record: F) -> Result<usize, StoreError>
    where F: FnMut(u8, &str, &[u8]) -> Result<(), StoreError> {
        let dir = {
            let g = self.inner.lock().unwrap();
            g.dir.path.clone()
        };
        let segs = list_wal_segments(&dir)?;
        let mut count = 0usize;
        for (seq, path) in segs {
            let file = File::open(&path).map_err(|e| StoreError::Io(e.to_string()))?;
            let mut remaining = file.metadata().map_err(|e| StoreError::Io(e.to_string()))?.len();
            let buffer_capacity = (memory.limit() / 16).min(8192) as usize;
            let buffer_charge = memory.reserve_reclaiming(buffer_capacity as u64).ok();
            let mut reader = BufReader::with_capacity(if buffer_charge.is_some() { buffer_capacity } else { 0 }, file);
            // Segments without a header predate the salt and are read with plain CRCs.
            let mut salt: &[u8] = &[];
            let seq_bytes = seq.to_le_bytes();
            loop {
                let mut header = [0u8; 12];
                match reader.read_exact(&mut header) {
                    Ok(()) => {},
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(StoreError::Io(e.to_string())),
                }
                if header[..4] == WAL_SEGMENT_MAGIC && remaining >= WAL_SEGMENT_HEADER && salt.is_empty() {
                    if header[4..12] != seq_bytes || reader.read_exact(&mut [0u8; 4]).is_err() { break; }
                    remaining -= WAL_SEGMENT_HEADER;
                    salt = &seq_bytes;
                    continue;
                }
                if header[..4] != WAL_MAGIC { break; }
                let body_len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
                // A torn tail with a garbage length is a stop, not a startup failure.
                remaining = remaining.saturating_sub(12);
                if body_len as u64 > remaining { break; }
                if body_len > 64 << 20 {
                    return Err(StoreError::ResourceExhausted("WAL replay record exceeds 64 MiB".into()));
                }
                let expected_crc = u32::from_le_bytes(header[8..12].try_into().unwrap());
                let _record_charge = memory.reserve_reclaiming(body_len as u64)
                    .map_err(|e| StoreError::ResourceExhausted(format!("WAL replay record: {e}")))?;
                let mut body = Vec::new();
                body.try_reserve_exact(body_len).map_err(|e| StoreError::ResourceExhausted(e.to_string()))?;
                body.resize(body_len, 0);
                match reader.read_exact(&mut body) {
                    Ok(()) => {},
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(StoreError::Io(e.to_string())),
                }
                remaining -= body_len as u64;
                if crc32_ieee_parts(&[&body, salt]) != expected_crc || body.len() < 3 { break; }
                let tag = body[0];
                let t_len = u16::from_le_bytes([body[1], body[2]]) as usize;
                if 3 + t_len > body.len() {
                    break;
                }
                let Ok(tenant) = std::str::from_utf8(&body[3..3 + t_len]) else {
                    break;
                };
                let payload = &body[3 + t_len..];
                on_record(tag, tenant, payload)?;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Removes all WAL segments once all buffered tenants have been durably flushed to object storage.
    pub fn checkpoint_all(&self) -> Result<(), StoreError> {
        let cut = self.rotate()?;
        self.delete_before(cut)
    }

    /// Starts a new segment unless the current one is empty and returns its sequence:
    /// every record appended before this call lives in a lower segment.
    pub fn rotate(&self) -> Result<u64, StoreError> {
        let mut g = self.inner.lock().unwrap();
        // Segments from before this process stay below one that exists, so the sequence
        // never restarts under a recycled spare's stale frames.
        if g.cur_file.is_none() && g.cur_seq > 1 {
            let seq = g.cur_seq;
            g.open_segment(seq)?;
        } else if g.cur_len > WAL_SEGMENT_HEADER {
            let next_seq = g.cur_seq.checked_add(1).ok_or_else(|| StoreError::Io("WAL sequence overflow".into()))?;
            g.open_segment(next_seq)?;
        }
        Ok(g.cur_seq)
    }

    /// Retires segments below `cut`, keeping full-size ones as spares; the caller guarantees
    /// their records are persisted elsewhere.
    pub fn delete_before(&self, cut: u64) -> Result<(), StoreError> {
        let mut g = self.inner.lock().unwrap();
        let dir = g.dir.clone();
        let mut removed = false;
        let mut result = list_wal_segments(&dir.path)?.into_iter().take_while(|(seq, _)| *seq < cut)
            .try_for_each(|(_, path)| {
                removed = true;
                if g.spares.len() < WAL_MAX_SPARES && fs::metadata(&path).is_ok_and(|m| m.len() == g.max_segment_bytes) {
                    g.tmp_seq += 1;
                    let spare = dir.path.join(format!("wal-spare-{}.tmp", g.tmp_seq));
                    if let Ok(f) = fs::rename(&path, &spare).and_then(|()| fs::OpenOptions::new().write(true).open(&spare)) {
                        g.spares.push((spare, f));
                        return Ok(());
                    }
                }
                fs::remove_file(path)
            });
        g.retained_bytes = list_wal_segments(&dir.path)?.into_iter().map(|(seq, path)| {
            if seq == g.cur_seq { g.cur_len.saturating_sub(WAL_SEGMENT_HEADER) }
            else { fs::metadata(path).map(|m| m.len()).unwrap_or(g.max_segment_bytes) }
        }).sum();
        drop(g);
        // A resurrected segment would replay rows already in objects, so fsync in every mode.
        if removed {
            let change = dir.changes.fetch_add(1, Ordering::AcqRel) + 1;
            result = result.and(dir.sync_covering(change));
        }
        result.map_err(|e| StoreError::Io(e.to_string()))
    }

    /// Syncs every byte written so far, including segments rotated since the last call.
    pub fn sync_written(&self) -> Result<(), StoreError> {
        let (rotated, cur) = {
            let mut g = self.inner.lock().unwrap();
            (g.rotated.as_mut().map(std::mem::take).unwrap_or_default(), g.cur_file.clone().map(|f| (f, g.cur_len)))
        };
        // No retry: a failed segment stays failed and the next append moves to a fresh one.
        let mut result = Ok(());
        for (f, end) in rotated.into_iter().chain(cur.filter(|(f, _)| !f.failed())) {
            if let Err(e) = f.sync_through(end) { result = Err(StoreError::Io(e.to_string())); }
        }
        result
    }

    /// Syncs every segment file, tracked or not, and their directory entries; for process exit.
    pub fn sync_segments(&self) -> Result<(), StoreError> {
        let dir = self.inner.lock().unwrap().dir.clone();
        sync_segment_files(&list_wal_segments(&dir.path)?)?;
        dir.sync_covering(dir.changes.load(Ordering::Acquire)).map_err(|e| StoreError::Io(e.to_string()))
    }

    /// Acknowledges appends without syncing and syncs written bytes every `every` from a
    /// background thread. Dropping the handle stops the thread after a final sync.
    pub fn start_periodic_sync(self: &Arc<Self>, every: Duration) -> WalSyncer {
        self.inner.lock().unwrap().rotated.get_or_insert_with(Vec::new);
        self.set_sync_enabled(false);
        let stop = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let (wal, flag) = (self.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            let (lock, cv) = &*flag;
            let mut stopped = lock.lock().unwrap();
            loop {
                if !*stopped { stopped = cv.wait_timeout(stopped, every).unwrap().0; }
                let last = *stopped;
                drop(stopped);
                if let Err(e) = wal.sync_written() { eprintln!("wal: periodic sync failed: {e}"); }
                if last { return; }
                stopped = lock.lock().unwrap();
            }
        });
        WalSyncer { stop, handle: Some(handle) }
    }

    /// Disk bytes of closed segments plus the records in the current one.
    pub fn active_bytes(&self) -> u64 {
        let g = self.inner.lock().unwrap();
        list_wal_segments(&g.dir.path)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(seq, p)| if seq == g.cur_seq && g.cur_file.is_some() { Some(g.cur_len - WAL_SEGMENT_HEADER) }
                else { fs::metadata(p).ok().map(|m| m.len()) })
            .sum()
    }
}

pub struct WalSyncer {
    stop: Arc<(Mutex<bool>, std::sync::Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for WalSyncer {
    fn drop(&mut self) {
        *self.stop.0.lock().unwrap() = true;
        self.stop.1.notify_all();
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}

/// A checkpoint may delete a listed segment before it is opened; its records are in objects.
fn sync_segment_files(segs: &[(u64, PathBuf)]) -> Result<(), StoreError> {
    for (_, path) in segs {
        match File::open(path).and_then(|f| f.sync_data()) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(StoreError::Io(e.to_string())),
            _ => {}
        }
    }
    Ok(())
}


fn segment_path(dir: &Path, seq: u64) -> PathBuf {
    dir.join(format!("wal-{:08}.log", seq))
}

fn list_wal_segments(dir: &Path) -> Result<Vec<(u64, PathBuf)>, StoreError> {
    let mut out = Vec::new();
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(StoreError::Io(e.to_string())),
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(s) = name.to_str() else { continue };
        if let Some(mid) = s.strip_prefix("wal-").and_then(|x| x.strip_suffix(".log")) {
            if let Ok(seq) = mid.parse::<u64>() {
                out.push((seq, ent.path()));
            }
        }
    }
    out.sort_by_key(|(seq, _)| *seq);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bloom::token_hash;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn each_keeps_order_and_fans_out_blocking_items() {
        let policy = FetchPolicy { gap: 0, parallelism: 64 };
        let items: Vec<u64> = (0..64).collect();
        let started = Instant::now();
        let out = policy.each(&items, |&i| -> Result<u64, String> { thread::sleep(Duration::from_millis(10)); Ok(i * 2) }).unwrap();
        assert_eq!(out, items.iter().map(|i| i * 2).collect::<Vec<_>>());
        assert!(started.elapsed() < Duration::from_millis(300), "{:?}", started.elapsed());
        let hot = policy.each(&items, |&i| if i == 7 { Err(i) } else { Ok(i) });
        assert_eq!(hot, Err(7));
    }

    struct DummyCodec;
    impl SignalCodec for DummyCodec {
        fn summary_tokens(&self, data: &[u8]) -> HashSet<u64> {
            let mut set = HashSet::new();
            if let Ok(s) = std::str::from_utf8(data) {
                for part in s.split(',') {
                    if let Some((k, v)) = part.split_once('=') {
                        set.insert(token_hash(k.trim(), v.trim()));
                    }
                }
            }
            set
        }

        fn generic_merge(&self, raws: &[&[u8]]) -> Result<Option<Vec<u8>>, String> {
            let mut items = Vec::new();
            for r in raws {
                if let Ok(s) = std::str::from_utf8(r) {
                    for part in s.split(',') {
                        let p = part.trim();
                        if !p.is_empty() && !items.contains(&p.to_string()) {
                            items.push(p.to_string());
                        }
                    }
                }
            }
            if items.is_empty() {
                return Ok(None);
            }
            Ok(Some(items.join(",").into_bytes()))
        }
    }

    #[test]
    fn compact_manifest_blooms_preserve_legacy_reads_and_fail_open() {
        for (bytes, encoded) in [(b"f".as_slice(), "b64:Zg=="), (b"fo".as_slice(), "b64:Zm8="), (b"foo".as_slice(), "b64:Zm9v")] {
            assert_eq!(encode_manifest_bloom(bytes), encoded);
            assert_eq!(decode_manifest_bloom(encoded).unwrap(), bytes);
            assert!(hex_decode(encoded).is_none());
        }
        for len in 0..256 {
            let bytes: Vec<_> = (0..len).map(|v| v as u8).collect();
            assert_eq!(decode_manifest_bloom(&encode_manifest_bloom(&bytes)).unwrap(), bytes);
            assert_eq!(decode_manifest_bloom(&hex_encode(&bytes)).unwrap(), bytes);
        }
        for malformed in ["b64:A", "b64:A===", "b64:AB==", "b64:AAF=", "b64:AA==AAAA", "b64:AA?=", "b64:=AAA"] {
            assert!(decode_manifest_bloom(malformed).is_none(), "{malformed}");
        }
        let sparse = [0u8; 2048];
        let encoded = encode_manifest_bloom(&sparse);
        assert!(encoded.starts_with("blk:") && encoded.len() < sparse.len());
        assert_eq!(decode_manifest_bloom(&encoded).unwrap(), sparse);
        assert!(decode_manifest_bloom("blk://///w==").is_none()); // 4 GiB declared
        let bloom = build_bloom(&[token_hash("job", "api")].into_iter().collect(), 1024);
        let doc = ManifestDoc { write: 7, tail: true, objects: vec![ObjMeta {
            key: "metrics/t/raw/owner/1.tsm".into(), level: LEVEL_RAW.into(), min_t: -1, max_t: 2,
            size: 100, idx_len: 20, count_tail: 0, bloom: bloom.clone(), routing: vec![1, 2], raw_size: 200,
        }], retired: vec![RetiredObj { key: "metrics/t/raw/owner/\"0\".tsm".into(), at: -7 }] };
        let encoded = encode_manifest_doc(&doc);
        let decoded = decode_manifest_doc(&encoded).unwrap();
        assert!(decoded.tail);
        assert_eq!(decoded.objects, doc.objects);
        assert_eq!(decoded.retired, doc.retired);
        let legacy = String::from_utf8(encoded).unwrap().replace(&encode_manifest_bloom(&bloom), &hex_encode(&bloom));
        assert_eq!(decode_manifest_doc(legacy.as_bytes()).unwrap().objects, doc.objects);
    }

    #[test]
    fn wal_replay_admits_each_record_and_releases_callback_failures() {
        let dir = std::env::temp_dir().join(format!("wal-replay-memory-{}", std::process::id()));
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(1, "t", b"abc").unwrap();
        wal.append(1, "t", b"def").unwrap();
        let memory = crate::resources::Budget::new(7);
        let count = wal.replay_with_memory(&memory, |_, tenant, payload| {
            assert_eq!(memory.used(), 7);
            assert_eq!(tenant, "t");
            assert_eq!(payload.len(), 3);
            Ok(())
        }).unwrap();
        assert_eq!(count, 2);
        assert_eq!(memory.used(), 0);
        let too_small = crate::resources::Budget::new(6);
        assert!(matches!(wal.replay_with_memory(&too_small, |_, _, _| panic!("must reject before callback")), Err(StoreError::ResourceExhausted(_))));
        assert_eq!(too_small.used(), 0);
        assert!(wal.replay_with_memory(&memory, |_, _, _| Err(StoreError::Io("callback failed".into()))).is_err());
        assert_eq!(memory.used(), 0);
        assert_eq!(wal.replay_with_memory(&memory, |_, _, _| Ok(())).unwrap(), 2);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_vectored_write_handles_short_writes_interrupts_and_zero_progress() {
        struct ShortWriter { bytes: Vec<u8>, interrupt: bool, width: usize }
        impl Write for ShortWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.interrupt { self.interrupt = false; return Err(io::ErrorKind::Interrupted.into()); }
                let n = bytes.len().min(self.width);
                self.bytes.extend_from_slice(&bytes[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let mut writer = ShortWriter { bytes: Vec::new(), interrupt: true, width: 2 };
        wal_write_parts(|parts, _| writer.write_vectored(parts), &mut [io::IoSlice::new(b"head"), io::IoSlice::new(b""),
            io::IoSlice::new(b"tenant"), io::IoSlice::new(b"payload"), io::IoSlice::new(b"")]).unwrap();
        assert_eq!(writer.bytes, b"headtenantpayload");
        writer.width = 0;
        assert_eq!(wal_write_parts(|parts, _| writer.write_vectored(parts), &mut [io::IoSlice::new(b"x")]).err().unwrap().kind(), io::ErrorKind::WriteZero);
        // Values from the bit-at-a-time CRC the WAL used before; existing segments must still verify.
        let all: Vec<u8> = (0..=255).collect();
        for (s, crc) in [(&b""[..], 0), (b"a", 0xe8b7be43), (b"123456789", 0xcbf43926),
            (b"TWAL\x01tenant\x00payload", 0xff6ad552), (&all, 0x29058c73)] {
            assert_eq!(crc32_ieee_parts(&[s]), crc);
        }
        assert_eq!(crc32_ieee_parts(&[b"123", b"", b"456", b"789"]), 0xcbf43926);
        for split in 0..=writer.bytes.len() {
            assert_eq!(crc32_ieee_parts(&[&writer.bytes[..split], &writer.bytes[split..]]), crc32_ieee_parts(&[&writer.bytes]));
        }
    }

    #[test]
    fn response_bounds_cover_every_framing_and_headers() {
        let parse = |bytes: &[u8], limit| read_http_response(&mut io::Cursor::new(bytes), false, limit);
        let declared = b"HTTP/1.1 200 OK\r\nContent-Length: 18446744073709551615\r\n\r\n";
        assert_eq!(parse(declared, 10).err().unwrap().kind(), io::ErrorKind::FileTooLarge);
        let chunked = b"HTTP/1.1 206 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n3\r\ndef\r\n0\r\n\r\n";
        assert!(parse(chunked, 5).is_err());
        assert_eq!(parse(chunked, 6).unwrap().body, b"abcdef");
        let eof = b"HTTP/1.0 200 OK\r\n\r\nabcdef";
        assert!(parse(eof, 5).is_err());
        assert_eq!(parse(eof, 6).unwrap().body, b"abcdef");
        let oversized_line = format!("HTTP/1.1 200 OK\r\nX: {}\r\n\r\n", "a".repeat(8192));
        assert!(parse(oversized_line.as_bytes(), 0).is_err());
        let oversized_headers = format!("HTTP/1.1 200 OK\r\n{}\r\n", "X: a\r\n".repeat(6000));
        assert!(parse(oversized_headers.as_bytes(), 0).is_err());
        let oversized_trailers = format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n{}\r\n", "X: a\r\n".repeat(6000));
        assert!(parse(oversized_trailers.as_bytes(), 0).is_err());
    }

    #[test]
    fn ignored_s3_range_is_rejected_without_reading_or_retrying_body() {
        let calls = Arc::new(AtomicU64::new(0));
        let seen = calls.clone();
        let handler = move |_: &str, _: &str, headers: &HashMap<String, String>, _: &[u8]| {
            assert_eq!(headers["range"], "bytes=10-13");
            seen.fetch_add(1, Ordering::SeqCst);
            (b"HTTP/1.1 200 OK\r\nContent-Length: 1000000000\r\n\r\n".to_vec(), true)
        };
        let (addr, _) = fake_http_server(Arc::new(handler));
        let bucket = S3Bucket::new(test_s3_config(addr)).unwrap();
        assert!(matches!(bucket.get_range("object", 10, 4), Err(StoreError::Corrupt(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(bucket.pool.lock().unwrap().is_empty());
        assert!(bucket.get_range("object", u64::MAX, 2).is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn file_uploads_stream_with_fixed_admission_and_retry_from_start() {
        let dir = std::env::temp_dir().join(format!("stream-upload-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("source");
        let data: Vec<u8> = (0..200000).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &data).unwrap();
        let expected = data.clone();
        let calls = Arc::new(AtomicU64::new(0));
        let seen = calls.clone();
        let handler = move |method: &str, _: &str, headers: &HashMap<String, String>, body: &[u8]| {
            assert_eq!(method, "PUT");
            assert_eq!(body, expected);
            assert_eq!(headers["x-amz-content-sha256"], sha256_hex(body));
            if seen.fetch_add(1, Ordering::SeqCst) == 0 { (Vec::new(), true) }
            else { (http_resp("200 OK", "Connection: close\r\n", b""), true) }
        };
        let (addr, _) = fake_http_server(Arc::new(handler));
        let s3 = S3Bucket::new(test_s3_config(addr)).unwrap();
        let too_small = crate::resources::Budget::new((64 << 10) - 1);
        assert!(matches!(s3.put_file("object", &path, &too_small), Err(StoreError::ResourceExhausted(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let memory = crate::resources::Budget::new(64 << 10);
        s3.put_file("object", &path, &memory).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(memory.peak_used(), 64 << 10);
        assert_eq!(memory.used(), 0);
        assert!(path.exists());

        let fs = FsBucket::open(dir.join("bucket")).unwrap();
        fs.put_file("nested/object", &path, &memory).unwrap();
        assert_eq!(fs.get("nested/object").unwrap(), data);
        assert!(fs.put_file("nested/object", &dir.join("missing"), &memory).is_err());
        assert_eq!(fs.get("nested/object").unwrap(), data);
        assert_eq!(fs::read_dir(dir.join("bucket/nested")).unwrap().count(), 1);
        assert_eq!(memory.used(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_fs_bucket_atomic_put_range_list_delete() {
        let dir = PathBuf::from(format!("/tmp/pikatel_fs_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = FsBucket::open(&dir).unwrap();

        bucket.put("logs/t1/raw/w1/obj1.tslog", b"0123456789abcdef").unwrap();
        assert_eq!(bucket.get("logs/t1/raw/w1/obj1.tslog").unwrap(), b"0123456789abcdef");
        assert_eq!(bucket.get_range("logs/t1/raw/w1/obj1.tslog", 4, 6).unwrap(), b"456789");

        let listed = bucket.list("logs/t1/").unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].key, "logs/t1/raw/w1/obj1.tslog");
        assert_eq!(listed[0].size, 16);

        bucket.put("logs/t1/raw/w1/obj2.tslog", b"other").unwrap();
        bucket.put("logs/t2/deep/unrelated/obj.tslog", b"unrelated").unwrap();
        bucket.put("logs/t1/raw/w10/obj3.tslog", b"sibling").unwrap();
        bucket.put("root-file", b"root").unwrap();
        bucket.put("logs/t1/.put-hidden/obj.tslog", b"hidden").unwrap();
        let keys = |prefix| bucket.list(prefix).unwrap().into_iter().map(|o| o.key).collect::<Vec<_>>();
        assert_eq!(keys("logs/t1/raw/w1/obj1"), ["logs/t1/raw/w1/obj1.tslog"]);
        assert_eq!(keys("logs/t1/raw/w1/"), ["logs/t1/raw/w1/obj1.tslog", "logs/t1/raw/w1/obj2.tslog"]);
        assert_eq!(keys("logs/t1/raw/w1"), ["logs/t1/raw/w1/obj1.tslog", "logs/t1/raw/w1/obj2.tslog", "logs/t1/raw/w10/obj3.tslog"]);
        assert_eq!(keys("root-"), ["root-file"]);
        assert_eq!(keys("").len(), 5);
        assert!(keys("missing/parent/object").is_empty());
        assert!(keys("root-file/").is_empty());
        assert!(keys("root-file/child/").is_empty());
        assert!(keys("logs/t1/.put-hidden/").is_empty());
        for invalid in ["/logs/", "../", "logs/../", "logs\\t1/"] { assert!(bucket.list(invalid).is_err()); }
        #[cfg(unix)] {
            std::os::unix::fs::symlink(dir.join("logs/t2"), dir.join("shortcut")).unwrap();
            assert!(keys("shortcut/").is_empty());
            assert!(keys("shortcut/deep/").is_empty());
            assert_eq!(keys("").len(), 5);
        }

        bucket.delete("logs/t1/raw/w1/obj1.tslog").unwrap();
        assert!(matches!(
            bucket.get("logs/t1/raw/w1/obj1.tslog"),
            Err(StoreError::NotFound(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    type FakeHandler = dyn Fn(&str, &str, &HashMap<String, String>, &[u8]) -> (Vec<u8>, bool) + Send + Sync;

    /// In-process keep-alive HTTP/1.1 server, one thread per connection. The handler gets
    /// (method, raw target, lowercased headers, body) and returns (raw response, close after).
    /// Returns the address and a count of accepted connections.
    fn fake_http_server(handler: Arc<FakeHandler>) -> (String, Arc<AtomicU64>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let accepts = Arc::new(AtomicU64::new(0));
        let counter = accepts.clone();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut w) = stream else { return };
                counter.fetch_add(1, Ordering::SeqCst);
                let h = handler.clone();
                thread::spawn(move || {
                    let mut r = BufReader::new(w.try_clone().unwrap());
                    while let Ok(line) = read_http_line(&mut r) {
                        let mut parts = line.split_whitespace();
                        let (m, t) = (parts.next().unwrap().to_string(), parts.next().unwrap().to_string());
                        let mut hdrs = HashMap::new();
                        loop {
                            let l = read_http_line(&mut r).unwrap();
                            if l.is_empty() {
                                break;
                            }
                            let (k, v) = l.split_once(':').unwrap();
                            hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                        }
                        let n = hdrs.get("content-length").map_or(0, |v| v.parse().unwrap());
                        let mut body = Vec::new();
                        read_exact_vec(&mut r, n, &mut body).unwrap();
                        let (resp, close) = h(&m, &t, &hdrs, &body);
                        if w.write_all(&resp).is_err() || close {
                            return;
                        }
                    }
                });
            }
        });
        (addr, accepts)
    }

    fn http_resp(status: &str, extra_headers: &str, body: &[u8]) -> Vec<u8> {
        let mut out =
            format!("HTTP/1.1 {status}\r\n{extra_headers}Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        out.extend_from_slice(body);
        out
    }

    fn pct_decode(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' {
                out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
        String::from_utf8(out).unwrap()
    }

    fn xml_escape(s: &str) -> String {
        s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
    }

    fn test_s3_config(endpoint: String) -> S3Config {
        S3Config {
            endpoint,
            region: "us-east-1".to_string(),
            bucket: "test-bucket".to_string(),
            access_key: "AKIAIOSFODNN7EXAMPLE".to_string(),
            secret_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string(),
        }
    }

    /// Fake S3: re-signs every request from its raw request line (so the wire path/query must
    /// equal the signed canonical form), stores percent-decoded keys, pages LIST 2 keys at a time.
    #[test]
    fn test_s3_bucket_sigv4_and_mock_http_server() {
        let mem: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());
        let lists = Arc::new(AtomicU64::new(0));
        let lists_srv = lists.clone();
        let handler = move |m: &str, target: &str, h: &HashMap<String, String>, body: &[u8]| {
            let (path, query) = target.split_once('?').unwrap_or((target, ""));
            let auth = &h["authorization"];
            let signed = auth.split("SignedHeaders=").nth(1).unwrap().split(',').next().unwrap();
            let extra: Vec<(&str, &str)> = signed
                .split(';')
                .filter(|n| !matches!(*n, "host" | "x-amz-date" | "x-amz-content-sha256"))
                .map(|n| (n, h[n].as_str()))
                .collect();
            let ph = &h["x-amz-content-sha256"];
            let signer = S3Bucket::new(test_s3_config(h["host"].clone())).unwrap();
            if *ph != sha256_hex(body) || signer.sign_v4(m, path, query, &h["x-amz-date"], ph, &extra) != *auth {
                return (http_resp("403 Forbidden", "", b"SignatureDoesNotMatch"), false);
            }
            let params: HashMap<String, String> = query
                .split('&')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    let (k, v) = p.split_once('=').unwrap();
                    (pct_decode(k), pct_decode(v))
                })
                .collect();
            let mut map = mem.lock().unwrap();
            let key = path.strip_prefix("/test-bucket/").map(pct_decode);
            let resp = match (m, key) {
                ("GET", None) if params.get("list-type").map(String::as_str) == Some("2") => {
                    lists_srv.fetch_add(1, Ordering::SeqCst);
                    let prefix = params["prefix"].as_str();
                    let after = params
                        .get("continuation-token")
                        .map(|t| t.strip_prefix("tok +=/é&<").unwrap().to_string())
                        .or_else(|| params.get("start-after").cloned());
                    let page = params.get("max-keys").map_or(2, |v| v.parse::<usize>().unwrap().min(2));
                    let keys: Vec<_> = map
                        .iter()
                        .filter(|(k, _)| k.starts_with(prefix) && after.as_ref().is_none_or(|a| *k > a))
                        .collect();
                    let mut xml = String::from("<ListBucketResult>");
                    for (k, v) in keys.iter().take(page) {
                        xml.push_str(&format!(
                            "<Contents><Key>{}</Key><Size>{}</Size><ETag>&quot;e1&quot;</ETag></Contents>",
                            xml_escape(k),
                            v.len()
                        ));
                    }
                    if keys.len() > page {
                        let tok = format!("tok +=/é&<{}", keys[page - 1].0);
                        xml.push_str(&format!(
                            "<IsTruncated>true</IsTruncated><NextContinuationToken>{}</NextContinuationToken>",
                            xml_escape(&tok)
                        ));
                    } else {
                        xml.push_str("<IsTruncated>false</IsTruncated>");
                    }
                    xml.push_str("</ListBucketResult>");
                    http_resp("200 OK", "", xml.as_bytes())
                }
                ("PUT", Some(k)) => {
                    let src = h.get("x-amz-copy-source").map(|s| pct_decode(s.strip_prefix("/test-bucket/").unwrap()));
                    let data = match src {
                        Some(s) => map[&s].clone(),
                        None => body.to_vec(),
                    };
                    map.insert(k, data);
                    http_resp("200 OK", "", b"")
                }
                ("GET", Some(k)) => match (map.get(&k), h.get("range")) {
                    (None, _) => http_resp("404 Not Found", "", b""),
                    (Some(v), None) => http_resp("200 OK", "", v),
                    (Some(v), Some(r)) => {
                        let (s, e) = r.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                        let (s, e): (usize, usize) = (s.parse().unwrap(), e.parse().unwrap());
                        http_resp("206 Partial Content", "", &v[s..=e.min(v.len() - 1)])
                    }
                },
                ("HEAD", Some(k)) => match map.get(&k) {
                    // HEAD advertises the object length but sends no body.
                    Some(v) => format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"abc123\"\r\n\r\n", v.len())
                        .into_bytes(),
                    None => http_resp("404 Not Found", "", b""),
                },
                ("DELETE", Some(k)) => {
                    map.remove(&k);
                    b"HTTP/1.1 204 No Content\r\n\r\n".to_vec()
                }
                _ => http_resp("400 Bad Request", "", b""),
            };
            (resp, false)
        };
        let (addr, accepts) = fake_http_server(Arc::new(handler));
        let unscoped = S3Bucket::new(test_s3_config(addr.clone())).unwrap();
        unscoped.put("pg/unrelated", b"private").unwrap();
        let mut cfg = test_s3_config(addr);
        cfg.bucket = "test-bucket/shared/tenant scope".into();
        let s3 = S3Bucket::new(cfg).unwrap();

        s3.put("metrics/t1/raw/o1.tsm", b"hello-s3-object-world").unwrap();
        assert_eq!(s3.get("metrics/t1/raw/o1.tsm").unwrap(), b"hello-s3-object-world");
        assert_eq!(s3.get_range("metrics/t1/raw/o1.tsm", 6, 9).unwrap(), b"s3-object");
        assert_eq!(unscoped.get("shared/tenant scope/metrics/t1/raw/o1.tsm").unwrap(), b"hello-s3-object-world");
        assert!(s3.known_empty("unused/").unwrap());
        assert!(!s3.known_empty("metrics/").unwrap());
        let st = s3.stat("metrics/t1/raw/o1.tsm").unwrap();
        assert_eq!((st.size, st.etag.as_str()), (21, "abc123"));
        assert!(matches!(s3.stat("metrics/missing"), Err(StoreError::NotFound(_))));

        let odd = "pg/a b+c:d=é&<~>.tsm";
        let mut want = vec![odd.to_string()];
        s3.put(odd, b"odd").unwrap();
        for i in 0..4 {
            let k = format!("pg/k{i}");
            s3.put(&k, b"x").unwrap();
            want.push(k);
        }
        s3.copy("pg/k4 copy é", odd).unwrap();
        want.push("pg/k4 copy é".to_string());
        assert_eq!(s3.get("pg/k4 copy é").unwrap(), b"odd");
        lists.store(0, Ordering::SeqCst);
        let listed = s3.list("pg/").unwrap();
        assert_eq!(listed.iter().map(|o| o.key.clone()).collect::<Vec<_>>(), want);
        assert_eq!((listed[0].size, listed[0].etag.as_str()), (3, "e1"));
        assert_eq!(lists.load(Ordering::SeqCst), 3, "6 keys at 2 per page");

        assert!(s3.list_small("pg/", "pg/k0", 1).unwrap().is_none());
        let last = s3.list_small("pg/", "pg/k3", 2).unwrap().unwrap();
        assert_eq!(last, listed[5..]);
        assert_eq!(lists.load(Ordering::SeqCst), 5, "bounded probes read exactly one page");

        s3.delete("metrics/t1/raw/o1.tsm").unwrap();
        assert!(matches!(s3.get("metrics/t1/raw/o1.tsm"), Err(StoreError::NotFound(_))));
        // The first put probes preconditions beside it, possibly on a second connection.
        assert!(accepts.load(Ordering::SeqCst) <= 3, "sequential requests share keep-alive conns");
    }

    #[test]
    fn test_s3_pool_return_and_discard() {
        let handler = |_: &str, target: &str, _: &HashMap<String, String>, _: &[u8]| match target {
            "/b/ok" => (http_resp("200 OK", "", b"ok"), false),
            "/b/close" => (http_resp("200 OK", "Connection: close\r\n", b"ok"), true),
            "/b/eof" => (b"HTTP/1.1 200 OK\r\n\r\nbye".to_vec(), true),
            "/b/http10" => (b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec(), false),
            // Framed and keep-alive by headers, but the server hangs up: the pooled conn goes stale.
            "/b/drop" => (http_resp("200 OK", "", b"ok"), true),
            "/b/slow" => {
                thread::sleep(Duration::from_millis(50));
                (http_resp("200 OK", "", b"ok"), false)
            }
            _ => (http_resp("404 Not Found", "", b""), false),
        };
        let (addr, accepts) = fake_http_server(Arc::new(handler));
        let mut cfg = test_s3_config(addr);
        cfg.bucket = "b".to_string();
        let s3 = S3Bucket::new(cfg).unwrap();
        let state = |s3: &S3Bucket| (s3.pool.lock().unwrap().len(), accepts.load(Ordering::SeqCst));

        let get = |k: &str| s3.get(k).unwrap();
        assert_eq!((get("ok"), get("ok")), (b"ok".to_vec(), b"ok".to_vec()));
        assert_eq!(state(&s3), (1, 1));
        get("close");
        assert_eq!(state(&s3), (0, 1), "Connection: close is not pooled");
        get("ok");
        assert_eq!(state(&s3), (1, 2));
        assert_eq!(get("eof"), b"bye");
        assert_eq!(state(&s3), (0, 2), "body read to EOF is not pooled");
        get("http10");
        assert_eq!(state(&s3), (0, 3), "HTTP/1.0 is not pooled");
        get("drop");
        assert_eq!(state(&s3), (1, 4));
        assert_eq!(get("ok"), b"ok");
        assert_eq!(state(&s3), (1, 5), "stale pooled conn retried once on a fresh dial");

        let barrier = std::sync::Barrier::new(12);
        thread::scope(|sc| {
            for _ in 0..12 {
                sc.spawn(|| {
                    barrier.wait();
                    assert_eq!(s3.get("slow").unwrap(), b"ok");
                });
            }
        });
        assert_eq!(s3.pool.lock().unwrap().len(), S3_POOL_MAX_IDLE, "idle pool is capped");
    }

    #[test]
    fn test_sigv4_uri_encoding_and_aws_vectors() {
        assert_eq!(aws_uri_encode("a b", true), "a%20b");
        assert_eq!(aws_uri_encode("Az09-_.~", true), "Az09-_.~");
        assert_eq!(aws_uri_encode("+", true), "%2B");
        assert_eq!(aws_uri_encode("é", true), "%C3%A9");
        assert_eq!(aws_uri_encode("a/b:c=d$", true), "a/b%3Ac%3Dd%24");
        assert_eq!(aws_uri_encode("a/b", false), "a%2Fb");
        assert_eq!(
            canonical_query(&[("prefix", "a b/é"), ("list-type", "2"), ("continuation-token", "x+y=")]),
            "continuation-token=x%2By%3D&list-type=2&prefix=a%20b%2F%C3%A9"
        );
        assert_eq!(canonical_query(&[("prefix", "")]), "prefix=");

        // AWS S3 SigV4 header-auth examples (examplebucket, 2013-05-24, documented signatures).
        let mut cfg = test_s3_config("https://examplebucket.s3.amazonaws.com".to_string());
        cfg.bucket = "examplebucket".to_string();
        let s3 = S3Bucket::new(cfg).unwrap();
        let sig = |m, uri: &str, q: &str, ph: &str, extra: &[(&str, &str)]| {
            let auth = s3.sign_v4(m, uri, q, "20130524T000000Z", ph, extra);
            auth.rsplit("Signature=").next().unwrap().to_string()
        };
        let empty = sha256_hex(b"");
        assert_eq!(
            sig("GET", "/test.txt", "", &empty, &[("range", "bytes=0-9")]),
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
        assert_eq!(
            sig(
                "PUT",
                &format!("/{}", aws_uri_encode("test$file.text", true)),
                "",
                &sha256_hex(b"Welcome to Amazon S3."),
                &[("date", "Fri, 24 May 2013 00:00:00 GMT"), ("x-amz-storage-class", "REDUCED_REDUNDANCY")]
            ),
            "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"
        );
        assert_eq!(
            sig("GET", "/", &canonical_query(&[("prefix", "J"), ("max-keys", "2")]), &empty, &[]),
            "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
        );
    }

    #[test]
    fn test_xml_unescape() {
        assert_eq!(xml_unescape("plain"), "plain");
        assert_eq!(xml_unescape("a&amp;b&lt;&gt;&quot;&apos;&#233;&#xE9;"), "a&b<>\"'éé");
        assert_eq!(xml_unescape("a & b &bogus; &"), "a & b &bogus; &");
    }

    #[test]
    fn tls_client_verifies_peers_without_loading_private_keys() {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};

        let cert = CertificateDer::from(include_bytes!("../tests/fixtures/tls/localhost.der").to_vec());
        let key = || PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(include_bytes!("../tests/fixtures/tls/localhost.test-key.der").to_vec()));
        let mut roots = rustls::RootCertStore::empty();
        roots.add(CertificateDer::from(include_bytes!("../tests/fixtures/tls/ca.der").to_vec())).unwrap();
        let provider = tls_client_provider();
        assert!(provider.key_provider.load_private_key(key()).is_err());
        let client_config = Arc::new(rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions().unwrap()
            .with_root_certificates(roots).with_no_client_auth());

        let handshake = |config: Arc<rustls::ClientConfig>, server: Arc<rustls::ServerConfig>, name: &'static str| {
            let mut client = rustls::ClientConnection::new(config, ServerName::try_from(name).unwrap()).unwrap();
            let mut server = rustls::ServerConnection::new(server).unwrap();
            for _ in 0..8 {
                let mut wire = Vec::new();
                client.write_tls(&mut wire).unwrap();
                server.read_tls(&mut io::Cursor::new(wire)).unwrap();
                server.process_new_packets()?;
                let mut wire = Vec::new();
                server.write_tls(&mut wire).unwrap();
                client.read_tls(&mut io::Cursor::new(wire)).unwrap();
                client.process_new_packets()?;
                if !client.is_handshaking() && !server.is_handshaking() { return Ok((client, server)); }
            }
            Err(rustls::Error::General("TLS handshake stalled".into()))
        };

        for version in [&rustls::version::TLS12, &rustls::version::TLS13] {
            let server = Arc::new(rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_protocol_versions(&[version]).unwrap().with_no_client_auth()
                .with_single_cert(vec![cert.clone()], key()).unwrap());
            let (mut client, mut peer) = handshake(client_config.clone(), server.clone(), "localhost").unwrap();
            assert_eq!(client.protocol_version(), Some(version.version));
            client.writer().write_all(b"object data").unwrap();
            let mut wire = Vec::new();
            client.write_tls(&mut wire).unwrap();
            peer.read_tls(&mut io::Cursor::new(wire)).unwrap();
            peer.process_new_packets().unwrap();
            let mut data = [0; 11];
            peer.reader().read_exact(&mut data).unwrap();
            assert_eq!(&data, b"object data");
            assert!(matches!(handshake(client_config.clone(), server.clone(), "wrong.invalid"),
                Err(rustls::Error::InvalidCertificate(_))));
            assert!(matches!(handshake(tls_config(), server, "localhost"),
                Err(rustls::Error::InvalidCertificate(_))));
        }
    }

    #[test]
    fn test_s3_endpoint_parse() {
        let ep = |tls, host: &str, port| Endpoint { tls, host: host.to_string(), port };
        let ok = |s| Endpoint::parse(s).unwrap();
        assert_eq!(ok("https://s3.amazonaws.com"), ep(true, "s3.amazonaws.com", 443));
        assert_eq!(ok("HTTPS://r2.example.com/"), ep(true, "r2.example.com", 443));
        assert_eq!(ok("https://minio.local:9443"), ep(true, "minio.local", 9443));
        assert_eq!(ok("http://localhost"), ep(false, "localhost", 80));
        assert_eq!(ok("http://127.0.0.1:9000"), ep(false, "127.0.0.1", 9000));
        assert_eq!(ok("127.0.0.1:9000"), ep(false, "127.0.0.1", 9000));
        assert_eq!(ok("https://[::1]:9443"), ep(true, "::1", 9443));
        assert_eq!(ok("http://[::1]"), ep(false, "::1", 80));
        for bad in ["ftp://x", "https://", "https://h:notaport", "https://h/prefix", "[::1", "https://[::1]x"] {
            assert!(Endpoint::parse(bad).is_err(), "{bad} should not parse");
        }
        assert_eq!(ok("https://s3.amazonaws.com").host_header(), "s3.amazonaws.com");
        assert_eq!(ok("https://h:9443").host_header(), "h:9443");
        assert_eq!(ok("http://h:443").host_header(), "h:443");
        assert_eq!(ok("https://[::1]:9443").host_header(), "[::1]:9443");
        assert_eq!(ok("127.0.0.1:9000").host_header(), "127.0.0.1:9000");
        let d = amz_date_now();
        assert_eq!((d.len(), &d[8..9], &d[15..]), (16, "T", "Z"));
    }

    #[test]
    fn test_read_http_response_framing() {
        let parse = |raw: &[u8], head| {
            let r = read_http_response(&mut io::Cursor::new(raw), head, u64::MAX).unwrap();
            (r.status, r.headers, r.body, r.keep_alive)
        };
        let (st, h, b, ka) = parse(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabcEXTRA", false);
        assert_eq!((st, h["content-length"].as_str(), b.as_slice(), ka), (200, "3", &b"abc"[..], true));
        let (_, _, b, ka) = parse(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4;x=y\r\nWiki\r\n5\r\npedia\r\n0\r\nT: 1\r\n\r\n",
            false,
        );
        assert_eq!((b.as_slice(), ka), (&b"Wikipedia"[..], true));
        let (st, h, b, ka) = parse(b"HTTP/1.1 200 OK\r\nContent-Length: 21\r\nETag: \"e\"\r\n\r\n", true);
        assert_eq!((st, h["content-length"].as_str(), b.len(), ka), (200, "21", 0, true));
        let (_, _, b, ka) = parse(b"HTTP/1.1 200 OK\r\n\r\nuntil-eof", false);
        assert_eq!((b.as_slice(), ka), (&b"until-eof"[..], false));
        let (_, _, _, ka) = parse(b"HTTP/1.1 200 OK\r\nConnection: Close\r\nContent-Length: 0\r\n\r\n", false);
        assert!(!ka);
        let short = b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nabc";
        assert!(read_http_response(&mut io::Cursor::new(&short[..]), false, u64::MAX).is_err());

        // `exchange` pools only when nothing past the response is buffered: trailing bytes
        // would otherwise be parsed as the next response.
        let mut r = BufReader::new(io::Cursor::new(&b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabcEXTRA"[..]));
        assert!(read_http_response(&mut r, false, u64::MAX).unwrap().keep_alive);
        assert_eq!(r.buffer(), b"EXTRA");
    }

    /// Live bucket for the env-gated tests; `None` unless `PIKATEL_S3_TEST_BUCKET` is set.
    /// Endpoint from `PIKATEL_S3_TEST_ENDPOINT` / `AWS_ENDPOINT_URL_S3` / `AWS_ENDPOINT_URL`
    /// (default `https://s3.<region>.amazonaws.com`), creds from `AWS_ACCESS_KEY_ID` /
    /// `AWS_SECRET_ACCESS_KEY`. Returns a fresh per-run key prefix.
    fn live_s3() -> Option<(Arc<S3Bucket>, String)> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let Some(bucket) = var("PIKATEL_S3_TEST_BUCKET") else {
            eprintln!("skipping: PIKATEL_S3_TEST_BUCKET not set");
            return None;
        };
        let region = var("AWS_REGION").unwrap_or_else(|| "us-east-1".to_string());
        let endpoint = var("PIKATEL_S3_TEST_ENDPOINT")
            .or_else(|| var("AWS_ENDPOINT_URL_S3"))
            .or_else(|| var("AWS_ENDPOINT_URL"))
            .unwrap_or_else(|| format!("https://s3.{region}.amazonaws.com"));
        let s3 = S3Bucket::new(S3Config {
            endpoint,
            region,
            bucket,
            access_key: var("AWS_ACCESS_KEY_ID").expect("AWS_ACCESS_KEY_ID"),
            secret_key: var("AWS_SECRET_ACCESS_KEY").expect("AWS_SECRET_ACCESS_KEY"),
        })
        .unwrap();
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        Some((s3, format!("pikatel-s3-test/{}-{}/", std::process::id(), nanos)))
    }

    #[test]
    fn test_s3_live_roundtrip_env_gated() {
        let Some((s3, prefix)) = live_s3() else { return };
        let key = format!("{prefix}obj.bin");
        let odd = format!("{prefix}odd/a b+c:d=é~ü.bin");
        let odd_copy = format!("{prefix}odd/copy of é.bin");
        let data: Vec<u8> = (0..=255u8).cycle().take(5000).collect();
        s3.put(&key, &data).unwrap();
        let got = s3.get(&key);
        let ranged = s3.get_range(&key, 1000, 300);
        let st = s3.stat(&key);
        let odd_put = s3.put(&odd, b"odd");
        let odd_get = s3.get(&odd);
        let odd_copied = s3.copy(&odd_copy, &odd);
        let listed = s3.list(&prefix);
        let odd_listed = s3.list(&format!("{prefix}odd/a b+"));
        for k in [&key, &odd, &odd_copy] {
            s3.delete(k).unwrap();
        }
        assert_eq!(got.unwrap(), data);
        assert_eq!(ranged.unwrap(), &data[1000..1300]);
        assert_eq!(st.unwrap().size, 5000);
        odd_put.unwrap();
        assert_eq!(odd_get.unwrap(), b"odd");
        odd_copied.unwrap();
        let listed: Vec<_> = listed.unwrap().into_iter().map(|o| (o.key, o.size)).collect();
        assert_eq!(listed, vec![(key.clone(), 5000), (odd.clone(), 3), (odd_copy, 3)]);
        assert_eq!(odd_listed.unwrap().iter().map(|o| o.key.as_str()).collect::<Vec<_>>(), [odd.as_str()]);
        assert!(matches!(s3.get(&key), Err(StoreError::NotFound(_))));
        assert!(s3.list(&prefix).unwrap().is_empty());
    }

    /// More than one ListObjectsV2 page (1000 keys) of empty objects, written and deleted in parallel.
    #[test]
    fn test_s3_live_list_pagination_env_gated() {
        let Some((s3, prefix)) = live_s3() else { return };
        let keys: Vec<String> = (0..1005).map(|i| format!("{prefix}k{i:05}")).collect();
        let par = |f: &(dyn Fn(&str) -> Result<(), StoreError> + Sync)| {
            let next = AtomicU64::new(0);
            thread::scope(|sc| {
                let ws: Vec<_> = (0..32)
                    .map(|_| {
                        sc.spawn(|| {
                            let mut res = Ok(());
                            loop {
                                let i = next.fetch_add(1, Ordering::SeqCst) as usize;
                                let Some(k) = keys.get(i) else { break res };
                                if let Err(e) = f(k) {
                                    res = Err(e);
                                }
                            }
                        })
                    })
                    .collect();
                ws.into_iter().map(|w| w.join().unwrap()).collect::<Result<Vec<_>, _>>()
            })
        };
        let t = std::time::Instant::now();
        let put = par(&|k| s3.put(k, b""));
        let listed = s3.list(&prefix);
        let deleted = par(&|k| s3.delete(k));
        eprintln!("1005 PUT + LIST + 1005 DELETE in {:?}", t.elapsed());
        put.unwrap();
        deleted.unwrap();
        let listed: Vec<String> = listed.unwrap().into_iter().map(|o| o.key).collect();
        assert_eq!(listed, keys);
        assert!(s3.list(&prefix).unwrap().is_empty());
    }

    #[test]
    fn concurrent_plans_share_manifest_loads_and_expired_peer_refreshes() {
        struct Counted {
            bucket: Arc<MemBucket>,
            gets: AtomicUsize,
            lists: AtomicUsize,
        }
        impl ObjectStore for Counted {
            fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
                self.gets.fetch_add(1, Ordering::Relaxed);
                thread::yield_now();
                self.bucket.get(key)
            }
            fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> { self.bucket.get_range(key, off, len) }
            fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> { self.bucket.put(key, data) }
            fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> {
                self.lists.fetch_add(1, Ordering::Relaxed);
                thread::yield_now();
                self.bucket.list(prefix)
            }
            fn delete(&self, key: &str) -> Result<(), StoreError> { self.bucket.delete(key) }
            fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> { self.bucket.stat(key) }
        }
        let bucket = Arc::new(Counted { bucket: MemBucket::new(), gets: AtomicUsize::new(0), lists: AtomicUsize::new(0) });
        let engine = Engine::new(bucket.clone(), Arc::new(DummyCodec), EngineConfig {
            manifest_interval: 0, peer_refresh: Duration::from_secs(60), ..Default::default()
        });
        let plans = || {
            let start = std::sync::Barrier::new(8);
            thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        start.wait();
                        assert!(engine.plan_objects("tenant", 0, 10, &[]).unwrap().is_empty());
                    });
                }
            });
        };
        plans();
        assert_eq!(bucket.gets.load(Ordering::Relaxed), 1);
        assert_eq!(bucket.lists.load(Ordering::Relaxed), 1);
        engine.state.lock().unwrap().peers.get_mut("tenant").unwrap().at = Instant::now() - Duration::from_secs(61);
        plans();
        assert_eq!(bucket.gets.load(Ordering::Relaxed), 1);
        assert_eq!(bucket.lists.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_reader_lists_a_small_tenant_beside_its_manifest_read() {
        struct Paged { bucket: Arc<MemBucket>, lists: AtomicUsize, strict: AtomicBool }
        impl ObjectStore for Paged {
            // A strict manifest read waits for the listing, so a load that lists only after it fails.
            fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
                let t = Instant::now();
                while self.strict.load(Ordering::Relaxed) && self.lists.load(Ordering::Relaxed) == 0 && t.elapsed() < Duration::from_secs(1) {
                    thread::yield_now();
                }
                assert!(!self.strict.load(Ordering::Relaxed) || self.lists.load(Ordering::Relaxed) > 0, "{key} read alone");
                self.bucket.get(key)
            }
            fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> { self.bucket.get_range(key, off, len) }
            fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> { self.bucket.put(key, data) }
            fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> {
                self.lists.fetch_add(1, Ordering::Relaxed);
                self.bucket.list(prefix)
            }
            fn list_small(&self, prefix: &str, after: &str, limit: usize) -> Result<Option<Vec<ObjectInfo>>, StoreError> {
                let infos: Vec<_> = self.list(prefix)?.into_iter().filter(|i| i.key.as_str() > after).collect();
                Ok((infos.len() <= limit).then_some(infos))
            }
            fn known_empty(&self, prefix: &str) -> Result<bool, StoreError> { Ok(self.list(prefix)?.is_empty()) }
            fn delete(&self, key: &str) -> Result<(), StoreError> { self.bucket.delete(key) }
            fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> { self.bucket.stat(key) }
        }
        let bucket = Arc::new(Paged { bucket: MemBucket::new(), lists: AtomicUsize::new(0), strict: AtomicBool::new(false) });
        let make = |owner: &str| Engine::new(bucket.clone(), Arc::new(DummyCodec), EngineConfig {
            owner: owner.into(), manifest_interval: 3_600_000, ..Default::default()
        });
        make("a").write_object("t", LEVEL_RAW, b"x", 1, 2).unwrap();
        make("b").write_object("t", LEVEL_RAW, b"y", 3, 4).unwrap();
        let a = make("a");
        a.write_object("t", LEVEL_RAW, b"z", 5, 6).unwrap();
        // Deferred: in the bucket, named by no manifest yet.
        a.write_object("t", LEVEL_RAW, b"w", 7, 8).unwrap();
        bucket.lists.store(0, Ordering::Relaxed);
        bucket.strict.store(true, Ordering::Relaxed);
        assert_eq!(make("a").plan_objects("t", 0, 10, &[]).unwrap().len(), 4);
        assert_eq!(bucket.lists.load(Ordering::Relaxed), 1, "tail and peers from one page");
        bucket.lists.store(0, Ordering::Relaxed);
        assert!(make("c").plan_objects("new", 0, 10, &[]).unwrap().is_empty());
        assert_eq!(bucket.lists.load(Ordering::Relaxed), 2, "a missing manifest still needs the whole prefix empty");
    }

    #[test]
    fn peer_union_retention_and_explicit_recompact() {
        let bucket = MemBucket::new();
        let make = |owner: &str| Engine::new(bucket.clone(), Arc::new(DummyCodec), EngineConfig {
            owner: owner.into(), manifest_interval: 0, retire_delay: 0, peer_refresh: Duration::ZERO,
            retention: [(LEVEL_1D.into(), 100_000)].into_iter().collect(),
            ..Default::default()
        });
        let a = make("a");
        let b = make("b");
        let now = a.wall_ticks();
        a.write_object("t", LEVEL_RAW, b"host=a", now - 2, now - 1).unwrap();
        b.write_object("t", LEVEL_RAW, b"host=b", now - 4, now - 3).unwrap();
        for engine in [&a, &b] {
            assert_eq!(engine.plan_objects("t", 0, now, &[]).unwrap().len(), 2);
            assert_eq!(engine.plan_objects("t", 0, now, &[("host", "b")]).unwrap().len(), 1);
            assert!(engine.plan_objects("other", 0, now, &[]).unwrap().is_empty());
        }
        let original = a.list_objects("t").unwrap()[0].key.clone();
        assert_eq!(a.recompact("t").unwrap(), 1);
        let rewritten = a.list_objects("t").unwrap();
        assert_ne!(rewritten[0].key, original);
        assert_eq!(rewritten[0].level, LEVEL_1D);
        assert_eq!(b.plan_objects("t", 0, now, &[]).unwrap().len(), 2);
        // An object past retention is dropped by a peer's readers before its owner expires it,
        // which a dead owner never does.
        a.write_object("t", LEVEL_RAW, b"host=a", 1, 2).unwrap();
        assert_eq!(a.list_objects("t").unwrap().len(), 2);
        assert_eq!(b.plan_objects("t", 0, now, &[]).unwrap().len(), 2);
        a.maintain("t", now + 200_000).unwrap();
        a.sweep_retired("t", i64::MAX).unwrap();
        assert!(a.list_objects("t").unwrap().is_empty());
        assert_eq!(b.plan_objects("t", 0, now, &[]).unwrap().len(), 1);
        assert!(bucket.get(&original).is_err());
    }

    #[test]
    fn unnamed_compaction_outputs_are_collected_by_the_owner_and_never_by_a_fenced_one() {
        let bucket = MemBucket::new();
        let make = || Engine::new(bucket.clone(), Arc::new(DummyCodec), EngineConfig {
            owner: "a".into(), manifest_interval: 0, retire_delay: 0, read_peers: false, ..Default::default()
        });
        let key = |e: &Engine<DummyCodec>, level: &str, id: u64| e.keys.object_key("t", level, "a", 1, 2, id);
        let old = make();
        old.write_object("t", LEVEL_RAW, b"x", 1, 2).unwrap();
        // A crash after a compaction output's PUT leaves it in no manifest.
        let orphan = key(&old, LEVEL_1D, 7);
        bucket.put(&orphan, b"y").unwrap();
        let other_owner = old.keys.object_key("t", LEVEL_1D, "b", 1, 2, 7);
        bucket.put(&other_owner, b"z").unwrap();

        // A restarted owner takes over and stages an output of its own.
        let new = make();
        new.ensure_loaded("t").unwrap();
        let staged = key(&new, LEVEL_1D, 8);
        bucket.put(&staged, b"y").unwrap();
        new.persist_manifest("t").unwrap();
        // The old process no longer holds the ID: it is fenced before it deletes anything.
        assert!(matches!(old.collect_orphans("t"), Err(StoreError::Conflict(_))));
        assert!(bucket.get(&orphan).is_ok() && bucket.get(&staged).is_ok());

        // The owner deletes what its manifest does not name, under its own prefixes only,
        // then stops listing until a discard fails.
        let live = new.list_objects("t").unwrap()[0].key.clone();
        new.collect_orphans("t").unwrap();
        assert!(bucket.get(&orphan).is_err() && bucket.get(&staged).is_err());
        assert!(bucket.get(&live).is_ok() && bucket.get(&other_owner).is_ok());
        bucket.put(&orphan, b"y").unwrap();
        new.collect_orphans("t").unwrap();
        assert!(bucket.get(&orphan).is_ok());
        new.state.lock().unwrap().collected.remove("t"); // what a failed discard does
        new.collect_orphans("t").unwrap();
        assert!(bucket.get(&orphan).is_err());
    }

    #[test]
    fn test_engine_fixed_windows_compaction_and_bloom_pruning() {
        let bucket = MemBucket::new();
        let codec = Arc::new(DummyCodec);
        let mut ret = HashMap::new();
        ret.insert(LEVEL_1D.to_string(), 7 * 86_400_000); // 7 days
        let eng = Engine::new(
            bucket.clone(),
            codec,
            EngineConfig {
                owner: "w1".to_string(),
                root: "metrics".to_string(),
                ext: ".tsm".to_string(),
                timestamp_unit_ns: 1_000_000,
                compact_grace: 1_000,
                retention: ret,
                adaptive: AdaptiveCompactionConfig {
                    fixed_windows: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        );

        // Two raw objects in hour 0: [1000, 2000] and [3000, 4000]
        eng.write_object("t1", LEVEL_RAW, b"host=h1,env=prod", 1_000, 2_000)
            .unwrap();
        eng.write_object("t1", LEVEL_RAW, b"host=h2,env=prod", 3_000, 4_000)
            .unwrap();

        // Bloom pruning before compaction: {host="h1"} plans only 1 object!
        let planned_h1 = eng
            .plan_objects("t1", 0, 10_000, &[("host", "h1")])
            .unwrap();
        assert_eq!(planned_h1.len(), 1);
        let read_plan = eng.plan_read_objects("t1", 0, 10_000, &[("host", "h1")]).unwrap();
        assert_eq!(read_plan.len(), 1);
        let mut expected = planned_h1[0].clone();
        expected.bloom.clear(); expected.routing.clear();
        assert_eq!(read_plan[0], expected);
        assert!(!eng.list_objects("t1").unwrap()[0].bloom.is_empty());

        // Run maintain past 1 day + grace -> raw compacts to 1h, then 1h promotes to 1d!
        let after_day = 86_400_000 + 10_000;
        eng.maintain("t1", after_day).unwrap();

        let all = eng.plan_objects("t1", 0, 100_000, &[]).unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].level, LEVEL_1D);
        assert_eq!(all[0].min_t, 1_000);
        assert_eq!(all[0].max_t, 4_000);
        assert!(all[0].summary_may_contain("host", "h1"));
        assert!(all[0].summary_may_contain("host", "h2"));
    }

    #[test]
    fn stale_compaction_commit_keeps_rows_single() {
        let bucket = MemBucket::new();
        let eng = Engine::new(bucket.clone(), Arc::new(DummyCodec), EngineConfig {
            owner: "w1".to_string(), manifest_interval: 0, ..Default::default()
        });
        eng.write_object("t", LEVEL_RAW, b"a=1", 1_000, 2_000).unwrap();
        eng.write_object("t", LEVEL_RAW, b"a=2", 3_000, 4_000).unwrap();
        let [a, b]: [ObjMeta; 2] = eng.list_objects("t").unwrap().try_into().unwrap();
        let out = |id: u64, min_t, max_t| {
            let key = eng.keys.object_key("t", LEVEL_1H, "w1", min_t, max_t, id);
            bucket.put(&key, &[0u8; 8]).unwrap();
            ObjMeta { key, level: LEVEL_1H.to_string(), min_t, max_t, ..a.clone() }
        };
        // A first pass replaced `a` on its own; a pass planned before that still names it.
        let x = out(1, 1_000, 2_000);
        eng.commit_replace("t", std::slice::from_ref(&a), std::slice::from_ref(&x), 0).unwrap();
        let y = out(2, 1_000, 4_000);
        eng.commit_replace("t", &[a.clone(), b.clone()], std::slice::from_ref(&y), 0).unwrap();
        let keys: Vec<String> = eng.list_objects("t").unwrap().into_iter().map(|o| o.key).collect();
        assert_eq!(keys, [x.key.clone(), b.key.clone()]);
        assert!(matches!(bucket.stat(&y.key), Err(StoreError::NotFound(_))), "the stale output is deleted");
    }

    /// Fails every mutation after the first `left`, like a process that died there.
    struct CrashAt { inner: Arc<MemBucket>, left: AtomicUsize }
    impl CrashAt {
        fn step(&self) -> Result<(), StoreError> {
            self.left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .map(|_| ()).map_err(|_| StoreError::Io("crashed".into()))
        }
    }
    impl ObjectStore for CrashAt {
        fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(k) }
        fn get_range(&self, k: &str, o: u64, l: u64) -> Result<Vec<u8>, StoreError> { self.inner.get_range(k, o, l) }
        fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.inner.list(p) }
        fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> { self.inner.stat(k) }
        fn put(&self, k: &str, d: &[u8]) -> Result<(), StoreError> { self.step()?; self.inner.put(k, d) }
        fn delete(&self, k: &str) -> Result<(), StoreError> { self.step()?; self.inner.delete(k) }
        fn copy(&self, d: &str, s: &str) -> Result<(), StoreError> { self.step()?; self.inner.copy(d, s) }
    }

    #[test]
    fn a_crash_at_any_point_of_maintenance_keeps_every_row_exactly_once() {
        for fixed_windows in [true, false] {
            for crash_after in 0.. {
                let bucket = MemBucket::new();
                let cfg = EngineConfig {
                    owner: "w1".into(), compact_grace: 0,
                    adaptive: AdaptiveCompactionConfig { fixed_windows, ..Default::default() },
                    ..Default::default()
                };
                let writer = Engine::new(bucket.clone(), Arc::new(DummyCodec), cfg.clone());
                for i in 0..4i64 {
                    writer.write_object("t", LEVEL_RAW, format!("shared=padding,row={i}").as_bytes(), i * 1_000, i * 1_000 + 500).unwrap();
                }
                drop(writer); // the last three are uncommitted flushes a restart finds by listing

                let dying = Arc::new(CrashAt { inner: bucket.clone(), left: AtomicUsize::new(crash_after) });
                let day = 2 * 86_400_000;
                let survived = Engine::new(dying.clone(), Arc::new(DummyCodec), cfg.clone()).maintain("t", day).is_ok();

                // Restart twice: recovery must be stable, and later maintenance must not resurrect rows.
                for now in [day, day + 60_000, day + 120_000] {
                    let eng = Engine::new(bucket.clone(), Arc::new(DummyCodec), cfg.clone());
                    let mut rows: Vec<String> = eng.list_objects("t").unwrap().iter()
                        .flat_map(|o| String::from_utf8(bucket.get(&o.key).unwrap()).unwrap().split(',').map(str::to_owned).collect::<Vec<_>>())
                        .filter(|item| item.starts_with("row=")).collect();
                    rows.sort();
                    assert_eq!(rows, ["row=0", "row=1", "row=2", "row=3"], "fixed={fixed_windows} crash_after={crash_after} now={now}");
                    eng.maintain("t", now).unwrap();
                }
                // Nothing is left behind: every stored object is named as live in the manifest.
                let eng = Engine::new(bucket.clone(), Arc::new(DummyCodec), cfg.clone());
                let mut live: Vec<String> = eng.list_objects("t").unwrap().into_iter().map(|o| o.key).collect();
                live.sort();
                let stored: Vec<String> = bucket.list("metrics/t/").unwrap().into_iter().map(|i| i.key)
                    .filter(|k| !k.contains("/_manifest/")).collect();
                assert_eq!(stored, live, "fixed={fixed_windows} crash_after={crash_after}");
                if survived { break; }
            }
        }
    }

    #[test]
    fn a_failed_delete_keeps_the_object_retired() {
        struct NoDelete(Arc<MemBucket>, AtomicBool);
        impl ObjectStore for NoDelete {
            fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.0.get(k) }
            fn get_range(&self, k: &str, o: u64, l: u64) -> Result<Vec<u8>, StoreError> { self.0.get_range(k, o, l) }
            fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.0.list(p) }
            fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> { self.0.stat(k) }
            fn put(&self, k: &str, d: &[u8]) -> Result<(), StoreError> { self.0.put(k, d) }
            fn delete(&self, k: &str) -> Result<(), StoreError> {
                if self.1.load(Ordering::Relaxed) { Err(StoreError::Io("denied".into())) } else { self.0.delete(k) }
            }
        }
        let bucket = MemBucket::new();
        let store = Arc::new(NoDelete(bucket.clone(), AtomicBool::new(true)));
        let cfg = EngineConfig { owner: "w1".into(), compact_grace: 0, retire_delay: 0, ..Default::default() };
        let eng = Engine::new(store.clone(), Arc::new(DummyCodec), cfg.clone());
        eng.write_object("t", LEVEL_RAW, b"shared=padding,row=0", 0, 500).unwrap();
        eng.write_object("t", LEVEL_RAW, b"shared=padding,row=1", 1_000, 1_500).unwrap();
        let day = 2 * 86_400_000;
        eng.maintain("t", day).unwrap();
        let restarted = Engine::new(store.clone(), Arc::new(DummyCodec), cfg);
        assert_eq!(restarted.list_objects("t").unwrap().len(), 1, "undeleted inputs stay retired");
        store.1.store(false, Ordering::Relaxed);
        restarted.maintain("t", day).unwrap();
        assert_eq!(bucket.list("metrics/t/raw/").unwrap().len(), 0, "the next sweep deletes them");
    }

    #[test]
    fn a_second_writer_under_one_owner_id_is_fenced_before_it_deletes() {
        let bucket = MemBucket::new();
        let cfg = EngineConfig { owner: "w1".into(), compact_grace: 0, retire_delay: 0, manifest_interval: 0, ..Default::default() };
        let rows = |eng: &Engine<DummyCodec>| {
            let mut rows: Vec<String> = eng.list_objects("t").unwrap().iter()
                .flat_map(|o| String::from_utf8(bucket.get(&o.key).unwrap()).unwrap().split(',').map(str::to_owned).collect::<Vec<_>>())
                .filter(|item| item.starts_with("row=")).collect();
            rows.sort();
            rows
        };
        let first = Engine::new(bucket.clone(), Arc::new(DummyCodec), cfg.clone());
        first.write_object("t", LEVEL_RAW, b"shared=padding,row=0", 0, 500).unwrap();
        first.write_object("t", LEVEL_RAW, b"shared=padding,row=1", 1_000, 1_500).unwrap();
        // A second process starts under the same ID and loads the manifest; the first moves on.
        let second = Engine::new(bucket.clone(), Arc::new(DummyCodec), cfg.clone());
        assert_eq!(rows(&second), ["row=0", "row=1"]);
        first.write_object("t", LEVEL_RAW, b"shared=padding,row=2", 2_000, 2_500).unwrap();

        // The second merges what it knows, but its manifest write finds the first's and stops.
        let day = 2 * 86_400_000;
        assert!(second.fenced().is_none());
        assert!(matches!(second.maintain("t", day), Err(StoreError::Conflict(_))));
        assert!(second.fenced().unwrap().contains("\"w1\""));
        // Its inputs are retired only in its own memory: later passes publish and delete nothing.
        let before = bucket.list("metrics/t/").unwrap().len();
        assert!(matches!(second.maintain("t", day), Err(StoreError::Conflict(_))));
        assert!(matches!(second.write_object("t", LEVEL_RAW, b"row=9", 9_000, 9_500), Err(StoreError::Conflict(_))));
        assert_eq!(bucket.list("metrics/t/").unwrap().len(), before + 1, "only the staged flush was added");

        // The first never notices, and a restart reads every row it published exactly once.
        first.maintain("t", day).unwrap();
        assert!(first.fenced().is_none());
        assert_eq!(rows(&Engine::new(bucket.clone(), Arc::new(DummyCodec), cfg)), ["row=0", "row=1", "row=2"]);
    }

    #[test]
    fn a_manifest_write_that_meets_its_own_lost_reply_is_not_a_conflict() {
        /// Applies the next conditional write, then fails it: as a retry that meets the first
        /// attempt (1), or with an error that does not say whether it landed (2).
        struct LostReply(Arc<MemBucket>, AtomicUsize);
        impl ObjectStore for LostReply {
            fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.0.get(k) }
            fn get_range(&self, k: &str, o: u64, l: u64) -> Result<Vec<u8>, StoreError> { self.0.get_range(k, o, l) }
            fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.0.list(p) }
            fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> { self.0.stat(k) }
            fn put(&self, k: &str, d: &[u8]) -> Result<(), StoreError> { self.0.put(k, d) }
            fn delete(&self, k: &str) -> Result<(), StoreError> { self.0.delete(k) }
            fn put_if(&self, k: &str, d: &[u8], tag: Option<&str>) -> Result<String, StoreError> {
                let tag = self.0.put_if(k, d, tag)?;
                match self.1.swap(0, Ordering::Relaxed) {
                    0 => Ok(tag),
                    1 => Err(StoreError::Conflict(k.into())),
                    _ => Err(StoreError::Io("connection reset".into())),
                }
            }
        }
        let store = Arc::new(LostReply(MemBucket::new(), AtomicUsize::new(0)));
        let cfg = EngineConfig { owner: "w1".into(), manifest_interval: 0, ..Default::default() };
        let eng = Engine::new(store.clone(), Arc::new(DummyCodec), cfg.clone());
        eng.write_object("t", LEVEL_RAW, b"row=0", 0, 500).unwrap();
        store.1.store(1, Ordering::Relaxed);
        eng.write_object("t", LEVEL_RAW, b"row=1", 1_000, 1_500).unwrap();
        // The tag moved on with the write, so the next one is accepted too.
        eng.write_object("t", LEVEL_RAW, b"row=2", 2_000, 2_500).unwrap();
        // A write that landed but reported an error is recognized by the one after it.
        store.1.store(2, Ordering::Relaxed);
        assert!(matches!(eng.write_object("t", LEVEL_RAW, b"row=3", 3_000, 3_500), Err(StoreError::Io(_))));
        eng.write_object("t", LEVEL_RAW, b"row=4", 4_000, 4_500).unwrap();
        assert!(eng.fenced().is_none());
        assert_eq!(Engine::new(store, Arc::new(DummyCodec), cfg).list_objects("t").unwrap().len(), 5);
    }

    #[test]
    fn s3_conditional_writes_use_etags_and_fall_back_when_the_store_rejects_them() {
        for enforce in [true, false] {
            let objects: Arc<Mutex<HashMap<String, (Vec<u8>, u64)>>> = Arc::default();
            let conditions = Arc::new(AtomicU64::new(0));
            let (state, seen) = (objects.clone(), conditions.clone());
            let handler = move |method: &str, target: &str, headers: &HashMap<String, String>, body: &[u8]| {
                let mut objects = state.lock().unwrap();
                let etag = |v: u64| format!("ETag: \"v{v}\"\r\n");
                let resp = match method {
                    "GET" => match objects.get(target) {
                        Some((data, v)) => http_resp("200 OK", &etag(*v), data),
                        None => http_resp("404 Not Found", "", b""),
                    },
                    "DELETE" => { objects.remove(target); http_resp("204 No Content", "", b"") }
                    "PUT" => {
                        let current = objects.get(target).map(|(_, v)| format!("\"v{v}\""));
                        let wanted = headers.get("if-match").cloned().map(Some).or(headers.get("if-none-match").map(|_| None));
                        seen.fetch_add(u64::from(wanted.is_some()), Ordering::SeqCst);
                        if !enforce && wanted.is_some() {
                            http_resp("501 Not Implemented", "", b"")
                        } else if enforce && wanted.is_some_and(|w| w != current) {
                            http_resp("412 Precondition Failed", "", b"")
                        } else {
                            let v = objects.len() as u64 + objects.get(target).map_or(1, |(_, v)| v + 1);
                            objects.insert(target.to_string(), (body.to_vec(), v));
                            http_resp("200 OK", &etag(v), b"")
                        }
                    }
                    _ => http_resp("400 Bad Request", "", b""),
                };
                (resp, false)
            };
            let (addr, _) = fake_http_server(Arc::new(handler));
            let s3 = S3Bucket::new(test_s3_config(addr)).unwrap();
            let created = s3.put_if("m", b"1", None).unwrap();
            assert!(matches!(s3.put_if("m", b"2", None), Err(StoreError::Conflict(_))), "enforce={enforce}");
            assert_eq!(s3.get_tagged("m").unwrap(), (b"1".to_vec(), created.clone()));
            let replaced = s3.put_if("m", b"2", Some(&created)).unwrap();
            assert_ne!(replaced, created);
            assert!(matches!(s3.put_if("m", b"3", Some(&created)), Err(StoreError::Conflict(_))), "enforce={enforce}");
            assert_eq!(s3.get("m").unwrap(), b"2");
            // No probe object is written; a 501-rejecting store is probed once and falls back.
            assert_eq!(objects.lock().unwrap().len(), 1);
            assert_eq!(conditions.load(Ordering::SeqCst), if enforce { 4 } else { 1 });
        }
    }

    #[test]
    fn adaptive_policy_rewrites_provisional_objects_and_consolidates_cold_spans() {
        struct RawIsProvisional;
        impl SignalCodec for RawIsProvisional {
            fn summary_tokens(&self, data: &[u8]) -> HashSet<u64> { DummyCodec.summary_tokens(data) }
            fn generic_merge(&self, raws: &[&[u8]]) -> Result<Option<Vec<u8>>, String> { DummyCodec.generic_merge(raws) }
            fn rewrite_singleton(&self, level: &str) -> bool { level == LEVEL_RAW }
        }
        const H: i64 = 3_600_000;
        let cfg = EngineConfig { owner: "w1".into(), compact_grace: 0, manifest_interval: 0, retire_delay: 0, ..Default::default() };
        let levels = |eng: &dyn Fn() -> Vec<ObjMeta>| eng().into_iter().map(|o| o.level).collect::<Vec<_>>();

        // Out-of-order raw flushes still form one contiguous, cold manifest run.
        let mut late_cfg = cfg.clone();
        late_cfg.adaptive.target_bytes = 55;
        late_cfg.adaptive.max_span = 4 * H;
        let late = Engine::new(MemBucket::new(), Arc::new(RawIsProvisional), late_cfg);
        let objects: Vec<_> = [2, 0, 3, 1, 12].map(|hour| {
            late.write_object("t", LEVEL_RAW, &[0; 20], hour * H, hour * H).unwrap()
        }).into_iter().collect();
        let groups = late.adaptive_candidates(&objects, 48 * H);
        assert_eq!(groups, [objects[..4].to_vec(), objects[4..].to_vec()]);

        // A cold run of many small flushes is one rewrite however many they are: split by
        // count, its parts would each be short of the target and be merged once more.
        let many = Engine::new(MemBucket::new(), Arc::new(RawIsProvisional), cfg.clone());
        let flushes: Vec<_> = (0..40).map(|i| many.write_object("t", LEVEL_RAW, &[0; 20], i * 1000, i * 1000).unwrap()).collect();
        assert_eq!(many.adaptive_candidates(&flushes, 48 * H), [flushes]);

        // A lone provisional object waits out the gap in which a neighbour could still join it.
        let eng = Engine::new(MemBucket::new(), Arc::new(RawIsProvisional), cfg.clone());
        eng.write_object("t", LEVEL_RAW, b"row=0", 0, 500).unwrap();
        eng.maintain("t", 2 * H).unwrap();
        assert_eq!(levels(&|| eng.list_objects("t").unwrap()), [LEVEL_RAW]);
        eng.maintain("t", 4 * H).unwrap();
        assert_eq!(levels(&|| eng.list_objects("t").unwrap()), [LEVEL_1D]);

        // Recent objects in different size classes, six hours apart, stay separate; once the
        // span is a day old they consolidate.
        let eng = Engine::new(MemBucket::new(), Arc::new(DummyCodec), cfg);
        eng.write_object("t", LEVEL_RAW, b"shared=padding,a=1", 0, 500).unwrap();
        eng.write_object("t", LEVEL_RAW, format!("shared=padding,big={}", "x".repeat(300 << 10)).as_bytes(), 6 * H, 6 * H + 500).unwrap();
        eng.maintain("t", 20 * H).unwrap();
        assert_eq!(eng.list_objects("t").unwrap().len(), 2);
        eng.maintain("t", 31 * H).unwrap();
        let merged = eng.list_objects("t").unwrap();
        assert_eq!((merged.len(), merged[0].min_t, merged[0].max_t), (1, 0, 6 * H + 500));
    }

    #[test]
    fn a_merge_that_will_be_merged_again_writes_a_draft() {
        struct Drafting;
        impl SignalCodec for Drafting {
            fn summary_tokens(&self, data: &[u8]) -> HashSet<u64> { DummyCodec.summary_tokens(data) }
            fn generic_merge(&self, raws: &[&[u8]]) -> Result<Option<Vec<u8>>, String> { DummyCodec.generic_merge(raws) }
            fn rewrite_singleton(&self, level: &str) -> bool { level != LEVEL_1D }
            fn drafts(&self) -> bool { true }
        }
        const H: i64 = 3_600_000;
        let mut cfg = EngineConfig { owner: "w1".into(), compact_grace: 0, manifest_interval: 0, retire_delay: 0, ..Default::default() };
        cfg.adaptive.target_bytes = 1000;
        let eng = Engine::new(MemBucket::new(), Arc::new(Drafting), cfg);
        let flush = |i: i64, bytes: usize| {
            eng.write_object("t", LEVEL_RAW, format!("r{i}={}", "x".repeat(bytes)).as_bytes(), i * 1000, i * 1000 + 500).unwrap();
        };
        let levels = || eng.list_objects("t").unwrap().into_iter().map(|o| o.level).collect::<Vec<_>>();

        // Four recent flushes far short of the target: more will join their output.
        (0..4).for_each(|i| flush(i, 20));
        eng.maintain("t", H).unwrap();
        assert_eq!(levels(), [LEVEL_DRAFT]);
        // Nothing did within the gap, so the draft is rewritten alone.
        eng.maintain("t", 4 * H).unwrap();
        assert_eq!(levels(), [LEVEL_1D]);

        // Provisional objects past one target wait for a target and a half, and are then
        // written once in their lasting form.
        (0..4).for_each(|i| flush(24 * 3600 + i, 300));
        eng.maintain("t", 25 * H).unwrap();
        assert_eq!(levels(), [LEVEL_1D, LEVEL_RAW, LEVEL_RAW, LEVEL_RAW, LEVEL_RAW]);
        flush(24 * 3600 + 4, 300);
        eng.maintain("t", 25 * H).unwrap();
        let objects = eng.list_objects("t").unwrap();
        assert_eq!(levels(), [LEVEL_1D, LEVEL_1D]);
        assert!(objects[1].size >= 1500, "{}", objects[1].size);
    }

    #[test]
    fn test_engine_adaptive_compaction_and_retire_gc() {
        let bucket = MemBucket::new();
        let codec = Arc::new(DummyCodec);
        let eng = Engine::new(
            bucket.clone(),
            codec,
            EngineConfig {
                owner: "w1".to_string(),
                root: "logs".to_string(),
                ext: ".tslog".to_string(),
                timestamp_unit_ns: 1_000_000,
                compact_grace: 1_000,
                retire_delay: 5_000, // keep retired objects for 5s
                adaptive: AdaptiveCompactionConfig {
                    fixed_windows: false,
                    target_bytes: 1 << 20,
                    max_span: 86_400_000,
                    max_jobs_per_pass: 4,
                },
                ..Default::default()
            },
        );

        let mut raw_keys = Vec::new();
        for i in 0..4 {
            let om = eng
                .write_object(
                    "t1",
                    LEVEL_RAW,
                    format!("service=api,shard={}", i).as_bytes(),
                    (i + 1) * 1_000,
                    (i + 1) * 1_000 + 500,
                )
                .unwrap();
            raw_keys.push(om.key);
        }

        // Maintain at t=10_000 -> adaptive compaction merges 4 raw objects into 1 1d object
        eng.maintain("t1", 10_000).unwrap();
        let st = eng.adaptive_stats();
        assert_eq!(st.attempts, 1);
        assert_eq!(st.accepted, 1);

        let live = eng.plan_objects("t1", 0, 20_000, &[]).unwrap();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].level, LEVEL_1D);

        // Because retire_delay = 5_000, raw objects are still in the bucket at t=10_000
        for rk in &raw_keys {
            assert!(bucket.get(rk).is_ok());
        }

        // Sweep at t=20_000 (past retire_delay) -> retired raw objects are deleted!
        eng.maintain("t1", 20_000).unwrap();
        for rk in &raw_keys {
            assert!(matches!(bucket.get(rk), Err(StoreError::NotFound(_))));
        }
    }

    #[test]
    fn test_deferred_manifest_tail_recovery_and_rebuild_manifest() {
        let bucket = MemBucket::new();
        let codec = Arc::new(DummyCodec);
        let cfg = EngineConfig {
            owner: "w1".to_string(),
            root: "metrics".to_string(),
            ext: ".tsm".to_string(),
            manifest_interval: 60_000, // defer manifest commits for 60s
            ..Default::default()
        };
        let eng1 = Engine::new(bucket.clone(), codec.clone(), cfg.clone());
        // First write commits eagerly; second write within 60s is deferred in memory
        eng1.write_object("t1", LEVEL_RAW, b"k=v1", 1_000, 2_000)
            .unwrap();
        eng1.write_object("t1", LEVEL_RAW, b"k=v2", 3_000, 4_000)
            .unwrap();

        // Simulate crash + restart with a fresh Engine before commit_manifests runs
        let eng2 = Engine::new(bucket.clone(), codec.clone(), cfg);
        let recovered = eng2.plan_objects("t1", 0, 10_000, &[]).unwrap();
        assert_eq!(
            recovered.len(),
            2,
            "tail_objects must recover uncommitted raw object"
        );

        // Delete the manifest completely and verify rebuild_manifest recovers from object keys
        bucket
            .delete(&eng2.keys().manifest_key("t1", "w1"))
            .unwrap();
        let rebuilt = eng2.rebuild_manifest("t1", "w1").unwrap();
        assert_eq!(rebuilt.len(), 2);
    }

    #[test]
    fn wal_sync_off_retains_framing_and_can_resume_durable_writes() {
        let dir = std::env::temp_dir().join(format!("wal-sync-mode-{}", std::process::id()));
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.set_sync_enabled(false);
        wal.append(2, "t", b"buffered").unwrap();
        let segment = wal.inner.lock().unwrap().cur_file.as_ref().unwrap().clone();
        assert_eq!(*segment.synced.lock().unwrap(), 0);
        wal.set_sync_enabled(true);
        wal.append(2, "t", b"durable").unwrap();
        assert_eq!(*segment.synced.lock().unwrap(), segment.written.load(Ordering::Acquire));
        let mut rows = Vec::new();
        wal.replay(|_, _, p| { rows.push(p.to_vec()); Ok(()) }).unwrap();
        assert_eq!(rows, [b"buffered".to_vec(), b"durable".to_vec()]);
        drop((segment, wal)); fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_sync_groups_waiters_and_fails_permanently() {
        let dir = std::env::temp_dir().join(format!("wal-group-sync-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = fs::OpenOptions::new().create(true).truncate(true).read(true).write(true).open(dir.join("segment")).unwrap();
        let segment = WalFile::new(file, Arc::new(WalDir { path: dir.clone(), changes: AtomicU64::new(0), synced: Mutex::new((0, 0)) }), 0);
        (&segment.file).write_all(b"first second third").unwrap();
        segment.written.store(18, Ordering::Release);
        let calls = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for end in [5, 12, 18] {
                let segment = &segment; let calls = &calls;
                scope.spawn(move || segment.sync_through_with(end, |f| {
                    calls.fetch_add(1, Ordering::Relaxed); f.sync_data()
                }).unwrap());
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        (&segment.file).write_all(b" later").unwrap();
        segment.written.store(24, Ordering::Release);
        assert!(segment.sync_through_with(24, |_| Err(io::Error::other("injected sync failure"))).is_err());
        // The pages may be gone: the next writer on this segment must not be acknowledged.
        assert!(segment.sync_through_with(24, |f| { calls.fetch_add(1, Ordering::Relaxed); f.sync_data() }).is_err());
        segment.sync_through(18).unwrap();
        assert_eq!((calls.load(Ordering::Relaxed), *segment.synced.lock().unwrap()), (1, 18));
        drop(segment);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_failed_directory_sync_fails_every_creation_it_covered() {
        // Both creations are pending when the fsync fails; a later successful fsync proves
        // nothing about an entry the failed one may have dropped.
        let dir = std::env::temp_dir().join(format!("wal-dir-sync-fail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (real, link) = (dir.join("real"), dir.join("link"));
        std::os::unix::fs::symlink(&real, &link).unwrap(); // dangling: the first fsync fails
        let d = Arc::new(WalDir { path: link, changes: AtomicU64::new(2), synced: Mutex::new((0, 0)) });
        let segment = |name: &str, created| {
            let f = fs::OpenOptions::new().create(true).append(true).read(true).open(dir.join(name)).unwrap();
            (&f).write_all(b"record").unwrap();
            let segment = WalFile::new(f, d.clone(), created);
            segment.written.store(6, Ordering::Release);
            segment
        };
        let (a, b) = (segment("a", 1), segment("b", 2));
        assert!(a.sync_through(6).is_err());
        fs::create_dir(&real).unwrap();
        let acked = b.sync_through(6).is_ok();
        fs::remove_dir_all(&dir).unwrap();
        assert!(!acked, "segment b's creation was pending during the failed directory fsync");
    }

    #[test]
    fn wal_rotation_defers_the_directory_fsync_to_the_next_sync() {
        let dir = std::env::temp_dir().join(format!("wal-dir-sync-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open_with_max_segment(&dir, 64).unwrap();
        wal.set_sync_enabled(false);
        for i in 0..4u8 { wal.append(2, "t", &[i; 40]).unwrap(); }
        let d = wal.inner.lock().unwrap().dir.clone();
        let state = || (d.changes.load(Ordering::Acquire), d.synced.lock().unwrap().0);
        assert_eq!(state(), (4, 0), "sync-off rotation fsynced the directory");
        wal.sync_written().unwrap();
        assert_eq!(state(), (4, 4));
        wal.set_sync_enabled(true);
        wal.append(2, "t", &[9; 40]).unwrap(); // rotates; the ack's sync covers the new entry
        assert_eq!(state(), (5, 5));
        wal.rotate().unwrap();
        wal.sync_segments().unwrap();
        assert_eq!(state(), (6, 6));
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_failed_sync_moves_appends_to_a_new_segment() {
        let dir = std::env::temp_dir().join(format!("wal-failed-sync-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.set_sync_enabled(false);
        let first = wal.append(2, "t", b"unsynced").unwrap();
        let failed = wal.inner.lock().unwrap().cur_file.clone().unwrap();
        let end = failed.written.load(Ordering::Acquire);
        assert!(failed.sync_through_with(end, |_| Err(io::Error::other("injected sync failure"))).is_err());
        assert!(failed.sync_through(end).is_err());
        wal.set_sync_enabled(true);
        assert_eq!(wal.append(2, "t", b"after").unwrap(), first + 1);
        let cur = wal.inner.lock().unwrap().cur_file.clone().unwrap();
        assert_eq!(*cur.synced.lock().unwrap(), cur.written.load(Ordering::Acquire));
        drop((failed, cur, wal));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_checkpoint_fsyncs_the_directory_after_unlinking() {
        let dir = std::env::temp_dir().join(format!("wal-unlink-sync-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.set_sync_enabled(false);
        wal.append(2, "t", b"flushed").unwrap();
        let d = wal.inner.lock().unwrap().dir.clone();
        let state = || (d.changes.load(Ordering::Acquire), d.synced.lock().unwrap().0);
        assert_eq!(state(), (1, 0));
        wal.checkpoint_all().unwrap(); // creation 2, then the unlink as change 3
        assert_eq!((state(), list_wal_segments(&dir).unwrap().len()), ((3, 3), 1));
        wal.sync_segments().unwrap();
        assert_eq!(state(), (3, 3), "exit sync fsynced the directory again");
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_exit_sync_skips_segments_deleted_by_a_checkpoint() {
        let dir = std::env::temp_dir().join(format!("wal-exit-sync-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(2, "t", b"kept").unwrap();
        let mut segs = list_wal_segments(&dir).unwrap();
        segs.insert(0, (0, segment_path(&dir, 0)));
        sync_segment_files(&segs).unwrap();
        wal.sync_segments().unwrap();
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_ordered_publish_follows_write_order() {
        let dir = std::env::temp_dir().join(format!("wal-ordered-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.set_sync_enabled(false);
        let head = Mutex::new(Vec::new()); // keeps the last duplicate, like the metrics head
        let mut first = None;
        wal.append_with(1, "t", &[b"1"], Some(&mut first)).unwrap();
        std::thread::scope(|scope| {
            let second = scope.spawn(|| wal.append_ordered(1, "t", &[b"2"], || head.lock().unwrap().push(2)).unwrap());
            while wal.inner.lock().unwrap().next_ticket < 2 { std::thread::yield_now(); }
            // No assertion while `first` is held: a panic here would wait on `second` forever.
            let early = head.lock().unwrap().clone();
            let first = first.take().unwrap();
            first.wait();
            head.lock().unwrap().push(1);
            drop(first);
            second.join().unwrap();
            assert!(early.is_empty(), "the later record published first");
        });
        let mut replayed = Vec::new();
        wal.replay(|_, _, p| { replayed.push(p[0] - b'0'); Ok(()) }).unwrap();
        assert_eq!((head.into_inner().unwrap(), replayed), (vec![1, 2], vec![1, 2]));
        drop(first);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_concurrent_rotation_replays_every_acknowledged_record() {
        let dir = std::env::temp_dir().join(format!("wal-concurrent-rotation-{}", std::process::id()));
        let wal = Arc::new(SegmentedWal::open_with_max_segment(&dir, 64).unwrap());
        std::thread::scope(|scope| {
            for n in 0..4u8 {
                let wal = wal.clone();
                scope.spawn(move || { for i in 0..4u8 { wal.append(2, "t", &[n, i]).unwrap(); } });
            }
        });
        drop(wal);
        let wal = SegmentedWal::open(&dir).unwrap();
        let mut rows = Vec::new();
        assert_eq!(wal.replay(|_, _, payload| { rows.push(payload.to_vec()); Ok(()) }).unwrap(), 16);
        rows.sort();
        assert_eq!(rows, (0..4u8).flat_map(|n| (0..4u8).map(move |i| vec![n, i])).collect::<Vec<_>>());
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_delete_before_cut_keeps_later_records() {
        let dir = std::env::temp_dir().join(format!("wal-cut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(2, "t", b"old").unwrap();
        let cut = wal.rotate().unwrap();
        assert_eq!(wal.rotate().unwrap(), cut, "an empty segment needs no rotation");
        wal.append(2, "t", b"new").unwrap();
        wal.delete_before(cut).unwrap();
        let mut rows = Vec::new();
        wal.replay(|_, _, p| { rows.push(p.to_vec()); Ok(()) }).unwrap();
        assert_eq!(rows, [b"new".to_vec()]);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_periodic_sync_acknowledges_without_waiting() {
        let dir = std::env::temp_dir().join(format!("wal-periodic-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = Arc::new(SegmentedWal::open_with_max_segment(&dir, 64).unwrap());
        let synced = |f: &Arc<WalFile>| (*f.synced.lock().unwrap(), f.written.load(Ordering::Acquire));
        let idle = wal.start_periodic_sync(Duration::from_secs(3600));
        for i in 0..4u8 { wal.append(2, "t", &[i; 40]).unwrap(); }
        let (rotated, cur) = { let g = wal.inner.lock().unwrap(); (g.rotated.clone().unwrap(), g.cur_file.clone().unwrap()) };
        assert_eq!(rotated.len(), 3);
        assert_eq!(synced(&cur).0, 0, "append waited for a sync");
        drop(idle); // stopping syncs everything written, rotated segments included
        assert!(rotated.iter().chain([&(cur.clone(), 0)]).all(|(f, _)| { let (s, l) = synced(f); s == l && l > 0 }));
        assert!(wal.inner.lock().unwrap().rotated.as_ref().unwrap().is_empty());
        let _timer = wal.start_periodic_sync(Duration::from_millis(1));
        wal.append(2, "t", b"later").unwrap();
        let cur = wal.inner.lock().unwrap().cur_file.clone().unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        while synced(&cur).0 < synced(&cur).1 { assert!(Instant::now() < deadline, "timer never synced"); std::thread::sleep(Duration::from_millis(1)); }
        drop((_timer, wal));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_write_failure_fails_only_that_append() {
        let dir = std::env::temp_dir().join(format!("wal-write-failure-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(1, "t", b"first").unwrap();
        {
            // A read-only handle makes the next write fail like ENOSPC would.
            let mut g = wal.inner.lock().unwrap();
            g.cur_file = Some(WalFile::new(File::open(segment_path(&dir, g.cur_seq)).unwrap(), g.dir.clone(), 0));
        }
        assert!(matches!(wal.append(1, "t", b"lost"), Err(StoreError::Io(_))));
        wal.append(1, "t", b"second").unwrap();
        let mut payloads = Vec::new();
        wal.replay(|_, _, p| { payloads.push(p.to_vec()); Ok(()) }).unwrap();
        assert_eq!(payloads, [b"first".to_vec(), b"second".to_vec()]);
        wal.checkpoint_all().unwrap();
        assert_eq!(wal.active_bytes(), 0);
        wal.append(1, "t", b"third").unwrap();
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_reopen_keeps_new_records_after_a_torn_tail() {
        let dir = std::env::temp_dir().join(format!("wal-torn-reopen-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(1, "t", b"first").unwrap();
        let end = wal.inner.lock().unwrap().cur_len;
        drop(wal);
        let path = list_wal_segments(&dir).unwrap().pop().unwrap().1;
        std::os::unix::fs::FileExt::write_all_at(&File::options().write(true).open(path).unwrap(), b"TWALbroken", end).unwrap();
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(1, "t", b"second").unwrap();
        let mut payloads = Vec::new();
        wal.replay(|_, _, p| { payloads.push(p.to_vec()); Ok(()) }).unwrap();
        assert_eq!(payloads, [b"first".to_vec(), b"second".to_vec()]);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    fn wal_payloads(wal: &SegmentedWal) -> Vec<Vec<u8>> {
        let mut rows = Vec::new();
        wal.replay(|_, _, p| { rows.push(p.to_vec()); Ok(()) }).unwrap();
        rows
    }

    #[test]
    fn wal_read_only_restarts_clean_empty_segments_and_keep_pending_records() {
        let dir = std::env::temp_dir().join(format!("wal-idle-restart-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        wal.append(1, "t", b"pending").unwrap();
        drop(wal);
        for _ in 0..3 {
            let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
            assert_eq!(wal_payloads(&wal), [b"pending".to_vec()]);
            assert_eq!(list_wal_segments(&dir).unwrap().len(), 1);
        }
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        wal.checkpoint_all().unwrap();
        drop(wal);
        for _ in 0..3 {
            let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
            assert!(wal_payloads(&wal).is_empty());
            assert_eq!(list_wal_segments(&dir).unwrap().len(), 1);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_replay_stops_at_the_zero_tail() {
        let dir = std::env::temp_dir().join(format!("wal-zero-tail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // 57-byte frames in 85-byte segments leave exactly the terminator as the zero tail.
        let wal = SegmentedWal::open_with_max_segment(&dir, 85).unwrap();
        for i in 0..3u8 { wal.append(1, "t", &[i; 41]).unwrap(); }
        assert!(list_wal_segments(&dir).unwrap().iter().all(|(_, p)| fs::metadata(p).unwrap().len() == 85));
        assert_eq!(wal_payloads(&wal), (0..3u8).map(|i| vec![i; 41]).collect::<Vec<_>>());
        drop(wal);
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open(&dir).unwrap();
        wal.append(1, "t", b"a").unwrap();
        wal.rotate().unwrap();
        wal.append(1, "t", b"b").unwrap();
        wal.append(1, "t", b"c").unwrap();
        assert_eq!(fs::metadata(segment_path(&dir, 2)).unwrap().len(), WAL_DEFAULT_MAX_SEGMENT_BYTES);
        assert_eq!(wal_payloads(&wal), [b"a".to_vec(), b"b".to_vec(), b"c".to_vec()]);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_rotation_adopts_the_prepared_segment() {
        let dir = std::env::temp_dir().join(format!("wal-adopt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        for i in 0..5u8 { wal.append(1, "t", &[i; 30]).unwrap(); }
        let segs = list_wal_segments(&dir).unwrap();
        assert_eq!(segs.iter().map(|(seq, _)| *seq).collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
        // The first segment is a plain file, 16 + 46 + 12 bytes long; later ones are prepared.
        assert_eq!(fs::metadata(&segs[0].1).unwrap().len(), 74);
        assert!(segs[1..].iter().all(|(_, p)| fs::metadata(p).unwrap().len() == 96));
        assert_eq!(wal_payloads(&wal), (0..5u8).map(|i| vec![i; 30]).collect::<Vec<_>>());
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_checkpoint_recycles_segments_and_replay_stops_before_their_stale_frames() {
        let dir = std::env::temp_dir().join(format!("wal-recycle-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // Two 46-byte frames per 160-byte segment: five records fill segments 1, 2 and half of 3.
        let wal = SegmentedWal::open_with_max_segment(&dir, 160).unwrap();
        for i in 0..5u8 { wal.append(1, "t", &[i; 30]).unwrap(); }
        let old = fs::read(segment_path(&dir, 2)).unwrap();
        wal.checkpoint_all().unwrap();
        // Segment 1 was a plain file, too short to keep.
        assert_eq!(wal.inner.lock().unwrap().spares.len(), 2);
        for i in 10..13u8 { wal.append(1, "t", &[i; 30]).unwrap(); }
        drop(wal);
        // Segment 5 reuses a spare. Simulate a crash that lost the terminator's page: the old
        // second frame reappears behind the new one and must fail the salted CRC.
        let path = segment_path(&dir, 5);
        let mut reused = fs::read(&path).unwrap();
        assert_eq!(reused.len(), 160);
        reused[62..].copy_from_slice(&old[62..]);
        assert_eq!(reused[62..66], WAL_MAGIC);
        fs::write(&path, &reused).unwrap();
        let wal = SegmentedWal::open_with_max_segment(&dir, 160).unwrap();
        assert_eq!(wal_payloads(&wal), [10, 11, 12].map(|i| vec![i; 30]));
        assert_eq!(wal.inner.lock().unwrap().spares.len(), 1, "the unused spare survives the restart");
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_under_periodic_sync_prepares_nothing_and_replays_after_checkpoint_restarts() {
        let dir = std::env::temp_dir().join(format!("wal-periodic-reuse-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let open = || { let w = SegmentedWal::open_with_max_segment(&dir, 160).unwrap(); w.set_sync_enabled(false); w };
        let prepared = || fs::read_dir(&dir).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("wal-next-"));
        let wal = open();
        for i in 0..5u8 { wal.append(1, "t", &[i; 30]).unwrap(); }
        assert!(!prepared() && list_wal_segments(&dir).unwrap().iter().all(|(_, p)| fs::metadata(p).unwrap().len() < 160));
        wal.checkpoint_all().unwrap();
        drop(wal);
        let wal = open();
        wal.append(1, "t", &[5; 30]).unwrap();
        assert_eq!(wal_payloads(&wal), [vec![5; 30]]);
        drop(wal);
        // A per-write-synced run leaves spares; a periodic one reuses them, and a stale frame
        // behind a reused spare's last record fails the salted CRC as before.
        let wal = SegmentedWal::open_with_max_segment(&dir, 160).unwrap();
        for i in 0..5u8 { wal.append(1, "t", &[i; 30]).unwrap(); }
        let old = fs::read(&list_wal_segments(&dir).unwrap()[2].1).unwrap();
        wal.checkpoint_all().unwrap();
        drop(wal);
        let wal = open();
        assert_eq!(wal.inner.lock().unwrap().spares.len(), 1);
        wal.append(1, "t", &[10; 30]).unwrap();
        assert!(!prepared());
        drop(wal);
        let path = list_wal_segments(&dir).unwrap().last().unwrap().1.clone();
        let mut reused = fs::read(&path).unwrap();
        assert_eq!((reused.len(), old.len()), (160, 160));
        reused[62..].copy_from_slice(&old[62..]);
        assert_eq!(reused[62..66], WAL_MAGIC);
        fs::write(&path, &reused).unwrap();
        let wal = open();
        assert_eq!(wal_payloads(&wal), [vec![10; 30]]);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_replays_segments_written_before_the_segment_header() {
        let dir = std::env::temp_dir().join(format!("wal-legacy-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (tag, tenant, payload) = (1u8, b"t", b"legacy");
        let mut body = vec![tag, tenant.len() as u8, 0];
        body.extend_from_slice(tenant);
        body.extend_from_slice(payload);
        let mut frame = WAL_MAGIC.to_vec();
        frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
        frame.extend_from_slice(&crc32_ieee_parts(&[&body]).to_le_bytes());
        frame.extend_from_slice(&body);
        fs::write(segment_path(&dir, 1), &frame).unwrap();
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        assert_eq!(wal_payloads(&wal), [payload.to_vec()]);
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_sync_covers_the_written_frames_not_the_padded_file() {
        let dir = std::env::temp_dir().join(format!("wal-sync-written-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open_with_max_segment(&dir, 4096).unwrap();
        wal.append(1, "t", b"").unwrap();
        wal.rotate().unwrap();
        wal.append(1, "t", b"abc").unwrap();
        let (cur, len) = { let g = wal.inner.lock().unwrap(); (g.cur_file.clone().unwrap(), g.cur_len) };
        assert_eq!((len, *cur.synced.lock().unwrap(), cur.file.metadata().unwrap().len()), (35, 35, 4096));
        assert_eq!(cur.sync_through(36).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        wal.rotate().unwrap();
        wal.sync_written().unwrap(); // An empty replacement segment still owns its written header.
        drop((cur, wal));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_restart_replays_everything_and_ignores_the_stale_temp_file() {
        let dir = std::env::temp_dir().join(format!("wal-restart-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        for i in 0..3u8 { wal.append(1, "t", &[i; 30]).unwrap(); }
        drop(wal); // no checkpoint: segments keep their zero tails
        // Temp files holding valid frames must not replay: a stale zero-fill is removed, a
        // spare is adopted and its frames fail the new segment's salt.
        let frame = fs::read(segment_path(&dir, 1)).unwrap();
        fs::write(dir.join("wal-next-9.tmp"), &frame).unwrap();
        fs::write(dir.join("wal-spare-9.tmp"), &frame).unwrap();
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        assert_eq!(wal_payloads(&wal), (0..3u8).map(|i| vec![i; 30]).collect::<Vec<_>>());
        assert!(!dir.join("wal-next-9.tmp").exists() && !dir.join("wal-spare-9.tmp").exists());
        wal.append(1, "t", &[9; 30]).unwrap();
        drop(wal);
        let wal = SegmentedWal::open_with_max_segment(&dir, 96).unwrap();
        assert_eq!(wal_payloads(&wal), [0, 1, 2, 9].map(|i| vec![i; 30]));
        drop(wal);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_segmented_wal_append_replay_torn_tail_and_checkpoint() {
        let dir = PathBuf::from(format!("/tmp/pikatel_wal_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let wal = SegmentedWal::open_with_max_segment(&dir, 64).unwrap();
        wal.append(1, "t1", b"metric-payload-1").unwrap();
        wal.append(2, "t1", b"log-payload-2-triggers-rotation").unwrap();
        wal.append(3, "t2", b"trace-payload-3").unwrap();
        assert!(wal.active_bytes() > 0);

        // Simulate a torn trailing record on the latest segment
        let segs = list_wal_segments(&dir).unwrap();
        assert!(segs.len() >= 2);
        let end = wal.inner.lock().unwrap().cur_len;
        std::os::unix::fs::FileExt::write_all_at(&File::options().write(true).open(&segs.last().unwrap().1).unwrap(),
            b"TWAL\x01\x02\x00", end).unwrap();

        let mut replayed = Vec::new();
        let count = wal
            .replay(|sig, tenant, payload| {
                replayed.push((sig, tenant.to_string(), payload.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 3);
        assert_eq!(replayed[0], (1, "t1".into(), b"metric-payload-1".to_vec()));
        assert_eq!(
            replayed[1],
            (2, "t1".into(), b"log-payload-2-triggers-rotation".to_vec())
        );
        assert_eq!(replayed[2], (3, "t2".into(), b"trace-payload-3".to_vec()));

        wal.checkpoint_all().unwrap();
        assert_eq!(wal.active_bytes(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
