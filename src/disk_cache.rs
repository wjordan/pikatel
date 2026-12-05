//! Node-local disk cache (`ObjectStore` decorator).
//!
//! Keeps immutable objects' bytes on local disk as fixed, aligned blocks (`1 MiB` by default),
//! sitting below the in-memory `ObjectCache` so RAM misses and process restarts read locally
//! instead of from the bucket. See `docs/spec-disk-cache.md`.

use crate::digest::{hex_decode, hex_encode, sha256};
use crate::storage::{ObjectInfo, ObjectStore, StoreError, StoreStats};
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::SystemTime;

pub const DEFAULT_BLOCK_SIZE: u64 = 1 << 20; // 1 MiB
pub const DEFAULT_DISK_CACHE_BYTES: u64 = 64 << 30; // 64 GiB
const DISK_PAGES: usize = 16; // per-page CRC-32C granularity (64 KiB pages for 1 MiB blocks)
const DISK_HEADER_LEN: usize = 12 + 4 * DISK_PAGES;
const DISK_MAGIC: &[u8; 4] = b"tdc1";
const MAX_RANGE_BLOCKS: u64 = 256;

thread_local! {
    static NO_FILL_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Returns true when the current thread may admit misses to the disk cache and promote hits.
pub fn fill_allowed() -> bool {
    NO_FILL_DEPTH.with(|d| d.get() == 0)
}

/// Runs `f` with disk-cache admission and SLRU promotion disabled (for compaction and training).
/// Cached blocks are still served from disk when present.
pub fn without_fill<R>(f: impl FnOnce() -> R) -> R {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            NO_FILL_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    NO_FILL_DEPTH.with(|d| d.set(d.get() + 1));
    let _guard = Guard;
    f()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bypassed: u64,
    pub evictions: u64,
    pub corrupt: u64,
    pub bytes: u64,
    pub capacity: u64,
    pub blocks: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BlockId {
    hash: [u8; 16],
    idx: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct ObjBlocks {
    count: u64,
    end: u64,
}

struct Node {
    id: BlockId,
    size: u64, // file size including header
    last: bool,
    protected: bool,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Default)]
struct List {
    head: Option<usize>,
    tail: Option<usize>,
}

struct State {
    cur: u64,
    protected_bytes: u64,
    nodes: Vec<Option<Node>>,
    free: Vec<usize>,
    probation: List,
    protected: List,
    index: HashMap<BlockId, usize>,
    objs: HashMap<[u8; 16], ObjBlocks>,
    flights: HashMap<BlockId, Arc<BlockFlight>>,
}

impl State {
    fn new() -> Self {
        Self {
            cur: 0,
            protected_bytes: 0,
            nodes: Vec::new(),
            free: Vec::new(),
            probation: List::default(),
            protected: List::default(),
            index: HashMap::new(),
            objs: HashMap::new(),
            flights: HashMap::new(),
        }
    }

    fn push_front(&mut self, protected: bool, slot: usize) {
        let list = if protected { &mut self.protected } else { &mut self.probation };
        let old_head = list.head;
        list.head = Some(slot);
        if list.tail.is_none() {
            list.tail = Some(slot);
        }
        {
            let node = self.nodes[slot].as_mut().unwrap();
            node.prev = None;
            node.next = old_head;
            node.protected = protected;
        }
        if let Some(h) = old_head {
            self.nodes[h].as_mut().unwrap().prev = Some(slot);
        }
    }

    fn unlink(&mut self, slot: usize) {
        let (prev, next, protected) = {
            let node = self.nodes[slot].as_ref().unwrap();
            (node.prev, node.next, node.protected)
        };
        let list = if protected { &mut self.protected } else { &mut self.probation };
        match prev {
            Some(p) => self.nodes[p].as_mut().unwrap().next = next,
            None => list.head = next,
        }
        match next {
            Some(n) => self.nodes[n].as_mut().unwrap().prev = prev,
            None => list.tail = prev,
        }
        let node = self.nodes[slot].as_mut().unwrap();
        node.prev = None;
        node.next = None;
    }

    fn insert(&mut self, id: BlockId, size: u64, last: bool) {
        let slot = if let Some(s) = self.free.pop() {
            self.nodes[s] = Some(Node { id, size, last, protected: false, prev: None, next: None });
            s
        } else {
            let s = self.nodes.len();
            self.nodes.push(Some(Node { id, size, last, protected: false, prev: None, next: None }));
            s
        };
        self.push_front(false, slot);
        self.index.insert(id, slot);
        self.cur += size;
        let o = self.objs.entry(id.hash).or_default();
        o.count += 1;
        o.end = o.end.max(id.idx + 1);
    }

    fn touch(&mut self, slot: usize, max_bytes: u64) {
        let (protected, size) = {
            let n = self.nodes[slot].as_ref().unwrap();
            (n.protected, n.size)
        };
        if protected {
            if self.protected.head != Some(slot) {
                self.unlink(slot);
                self.push_front(true, slot);
            }
            return;
        }
        self.unlink(slot);
        self.push_front(true, slot);
        self.protected_bytes += size;
        let cap = max_bytes / 10 * 8;
        while self.protected_bytes > cap {
            let Some(back) = self.protected.tail else { break };
            let back_size = self.nodes[back].as_ref().unwrap().size;
            self.unlink(back);
            self.protected_bytes -= back_size;
            self.push_front(false, back);
        }
    }

    fn remove(&mut self, slot: usize) -> (BlockId, bool) {
        self.unlink(slot);
        let node = self.nodes[slot].take().unwrap();
        self.free.push(slot);
        self.index.remove(&node.id);
        self.cur -= node.size;
        if node.protected {
            self.protected_bytes -= node.size;
        }
        if let Some(o) = self.objs.get_mut(&node.id.hash) {
            if o.count > 1 {
                o.count -= 1;
            } else {
                self.objs.remove(&node.id.hash);
            }
        }
        (node.id, node.last)
    }
}

type FlightOutcome = Result<(Arc<[u8]>, bool), StoreError>;

struct BlockFlight {
    outcome: Mutex<Option<FlightOutcome>>,
    ready: Condvar,
}

impl BlockFlight {
    fn new() -> Arc<Self> {
        Arc::new(Self { outcome: Mutex::new(None), ready: Condvar::new() })
    }

    fn publish(&self, result: FlightOutcome) {
        let mut g = self.outcome.lock().unwrap();
        if g.is_none() {
            *g = Some(result);
            self.ready.notify_all();
        }
    }

    fn wait(&self) -> FlightOutcome {
        let mut g = self.outcome.lock().unwrap();
        while g.is_none() {
            g = self.ready.wait(g).unwrap();
        }
        g.as_ref().unwrap().clone()
    }
}

struct RangeSlot {
    id: BlockId,
    disk_slot: Option<usize>,
    last: bool,
    flight: Option<Arc<BlockFlight>>,
    claimed: bool,
    data: Option<Arc<[u8]>>,
}

/// Ensures every claimed flight is published with an error and unregistered even on early exit or panic.
struct ClaimGuard<'a> {
    cache: &'a DiskCache,
    slots: &'a mut [RangeSlot],
    done: usize,
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if self.done >= self.slots.len() {
            return;
        }
        let err = StoreError::Io("disk cache fill aborted".into());
        let mut mu = self.cache.state.lock().unwrap();
        for s in &self.slots[self.done..] {
            if s.claimed {
                if let Some(fl) = &s.flight {
                    fl.publish(Err(err.clone()));
                }
                mu.flights.remove(&s.id);
            }
        }
    }
}

pub struct DiskCache {
    inner: Arc<dyn ObjectStore>,
    dir: PathBuf,
    max: u64,
    block_size: u64,
    _lock: File,
    state: Mutex<State>,
    tmp_seq: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    bypassed: AtomicU64,
    evictions: AtomicU64,
    corrupt: AtomicU64,
}

impl DiskCache {
    /// Opens a disk cache over `inner` storing at most `max_bytes` (0 means 64 GiB) under `dir`.
    /// Rebuilds its index from existing block files so restarts start warm. Holds an exclusive
    /// flock on `{dir}/LOCK` for the lifetime of the cache.
    pub fn open(inner: Arc<dyn ObjectStore>, dir: PathBuf, max_bytes: u64) -> Result<Arc<Self>, StoreError> {
        Self::open_with_block_size(inner, dir, max_bytes, DEFAULT_BLOCK_SIZE)
    }

    pub fn open_with_block_size(
        inner: Arc<dyn ObjectStore>,
        dir: PathBuf,
        max_bytes: u64,
        block_size: u64,
    ) -> Result<Arc<Self>, StoreError> {
        if block_size == 0 || block_size % (DISK_PAGES as u64) != 0 || block_size > u32::MAX as u64 {
            return Err(StoreError::Io(format!("invalid disk cache block size {block_size}")));
        }
        let max = if max_bytes == 0 { DEFAULT_DISK_CACHE_BYTES } else { max_bytes };
        if max < 4 * block_size {
            return Err(StoreError::Io(format!(
                "disk cache size {max} is below the minimum {}",
                4 * block_size
            )));
        }
        fs::create_dir_all(dir.join("tmp")).map_err(|e| StoreError::Io(e.to_string()))?;
        let lock = lock_cache_dir(&dir)?;
        let cache = Arc::new(Self {
            inner,
            dir,
            max,
            block_size,
            _lock: lock,
            state: Mutex::new(State::new()),
            tmp_seq: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bypassed: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            corrupt: AtomicU64::new(0),
        });
        cache.load()?;
        Ok(cache)
    }

    pub fn disk_stats(&self) -> DiskCacheStats {
        let s = self.state.lock().unwrap();
        DiskCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            bypassed: self.bypassed.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            corrupt: self.corrupt.load(Ordering::Relaxed),
            bytes: s.cur,
            capacity: self.max,
            blocks: s.index.len() as u64,
        }
    }

    fn load(&self) -> Result<(), StoreError> {
        let tmp = self.dir.join("tmp");
        for entry in fs::read_dir(&tmp).map_err(|e| StoreError::Io(e.to_string()))? {
            if let Ok(e) = entry {
                let _ = fs::remove_file(e.path());
            }
        }
        let mut found: Vec<(BlockId, u64, bool, SystemTime)> = Vec::new();
        // Shard directories are made by the first block stored in them; a new cache has none.
        let shards = match fs::read_dir(self.dir.join("blocks")) {
            Ok(dir) => dir,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(StoreError::Io(e.to_string())),
        };
        for shard in shards {
            let Ok(shard) = shard else { continue };
            let sub = shard.path();
            let name = shard.file_name();
            let Some(i) = name.to_str().and_then(|n| u8::from_str_radix(n, 16).ok().filter(|i| format!("{i:02x}") == n))
            else { continue };
            let entries = fs::read_dir(&sub).map_err(|e| StoreError::Io(e.to_string()))?;
            for entry in entries {
                let Ok(e) = entry else { continue };
                let path = e.path();
                let name = e.file_name();
                let parsed = name.to_str().and_then(parse_block_name);
                let meta = e.metadata().ok();
                match (parsed, meta) {
                    (Some((id, last)), Some(m)) if id.hash[0] == i && m.is_file() => {
                        let mtime = m.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                        found.push((id, m.len(), last, mtime));
                    }
                    _ => {
                        let _ = if path.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
                    }
                }
            }
        }
        found.sort_by_key(|&(_, _, _, mtime)| mtime);
        let mut s = self.state.lock().unwrap();
        for (id, size, last, _) in found {
            if let Some(&slot) = s.index.get(&id) {
                // Both .blk and .end present: prefer .end, drop the duplicate.
                let existing_last = s.nodes[slot].as_ref().unwrap().last;
                if last && !existing_last {
                    let _ = fs::remove_file(self.block_path(id, false));
                    let old_size = {
                        let node = s.nodes[slot].as_mut().unwrap();
                        let old = node.size;
                        node.size = size;
                        node.last = true;
                        old
                    };
                    s.cur = s.cur - old_size + size;
                } else {
                    let _ = fs::remove_file(self.block_path(id, last));
                }
                continue;
            }
            s.insert(id, size, last);
        }
        self.evict_locked(&mut s);
        Ok(())
    }

    fn block_path(&self, id: BlockId, last: bool) -> PathBuf {
        let hex = hex_encode(&id.hash);
        let ext = if last { "end" } else { "blk" };
        self.dir.join("blocks").join(&hex[..2]).join(format!("{hex}-{}.{ext}", id.idx))
    }

    fn evict_locked(&self, s: &mut State) {
        while s.cur > self.max {
            let victim = s.probation.tail.or(s.protected.tail);
            let Some(slot) = victim else { break };
            let (id, last) = s.remove(slot);
            let _ = fs::remove_file(self.block_path(id, last));
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn store_block(&self, id: BlockId, payload: &[u8], last: bool) -> io::Result<()> {
        {
            let mut s = self.state.lock().unwrap();
            if let Some(&slot) = s.index.get(&id) {
                let node = s.nodes[slot].as_mut().unwrap();
                if last && !node.last && fs::rename(self.block_path(id, false), self.block_path(id, true)).is_ok() {
                    node.last = true;
                }
                return Ok(());
            }
        }
        let tmp = self.write_temp(payload)?;
        let mut s = self.state.lock().unwrap();
        if s.index.contains_key(&id) {
            let _ = fs::remove_file(&tmp);
            return Ok(());
        }
        let dst = self.block_path(id, last);
        let renamed = fs::rename(&tmp, &dst).or_else(|e| match dst.parent() {
            Some(shard) if e.kind() == io::ErrorKind::NotFound => fs::create_dir_all(shard).and_then(|()| fs::rename(&tmp, &dst)),
            _ => Err(e),
        });
        if let Err(e) = renamed {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        s.insert(id, DISK_HEADER_LEN as u64 + payload.len() as u64, last);
        self.evict_locked(&mut s);
        Ok(())
    }

    fn admit(&self, hash: [u8; 16], data: &[u8]) {
        let chunks = data.chunks(self.block_size as usize);
        let total = chunks.len();
        for (idx, chunk) in chunks.enumerate() {
            let _ = self.store_block(BlockId { hash, idx: idx as u64 }, chunk, idx + 1 == total);
        }
    }

    /// A flushed object is read back by compaction and by queries of recent data, so a write
    /// admits it; compaction's own outputs run without fill and are left to queries.
    fn admits_write(&self, key: &str, len: u64) -> bool {
        len > 0 && len <= self.max && fill_allowed() && immutable_object_key(key)
    }

    fn write_temp(&self, payload: &[u8]) -> io::Result<PathBuf> {
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let path = self.dir.join("tmp").join(format!("blk-{}-{seq}", std::process::id()));
        let mut buf = Vec::with_capacity(DISK_HEADER_LEN + payload.len());
        buf.extend_from_slice(DISK_MAGIC);
        buf.extend_from_slice(&(self.block_size as u32).to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let page = (self.block_size as usize) / DISK_PAGES;
        for p in 0..DISK_PAGES {
            let start = p * page;
            let crc = if start < payload.len() {
                let end = (start + page).min(payload.len());
                crc32c(&payload[start..end])
            } else {
                0
            };
            buf.extend_from_slice(&crc.to_le_bytes());
        }
        buf.extend_from_slice(payload);
        let write_res = File::create(&path).and_then(|mut f| f.write_all(&buf));
        if let Err(e) = write_res {
            let _ = fs::remove_file(&path);
            return Err(e);
        }
        Ok(path)
    }

    fn read_block(&self, id: BlockId, last: bool, lo: usize, hi: usize) -> Result<Vec<u8>, ReadBlockErr> {
        let f = File::open(self.block_path(id, last)).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound { ReadBlockErr::NotFound } else { ReadBlockErr::Transient }
        })?;
        let file_len = f.metadata().map_err(|_| ReadBlockErr::Transient)?.len();
        let mut hdr = [0u8; DISK_HEADER_LEN];
        read_exact_at(&f, 0, &mut hdr)?;
        if &hdr[..4] != DISK_MAGIC {
            return Err(ReadBlockErr::Corrupt);
        }
        let bs = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as u64;
        let payload_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as u64;
        if bs != self.block_size
            || file_len < DISK_HEADER_LEN as u64
            || payload_len != file_len - DISK_HEADER_LEN as u64
            || payload_len == 0
            || payload_len > self.block_size
            || (!last && payload_len != self.block_size)
        {
            return Err(ReadBlockErr::Corrupt);
        }
        let n = payload_len as usize;
        let hi = hi.min(n);
        if lo >= hi {
            return Ok(Vec::new());
        }
        let page = (self.block_size as usize) / DISK_PAGES;
        let start = lo / page * page;
        let stop = (((hi - 1) / page + 1) * page).min(n);
        let mut span = vec![0u8; stop - start];
        read_exact_at(&f, (DISK_HEADER_LEN + start) as u64, &mut span)?;
        let mut p = start;
        while p < stop {
            let end = (p + page).min(stop);
            let page_idx = p / page;
            let expected = u32::from_le_bytes(hdr[12 + 4 * page_idx..16 + 4 * page_idx].try_into().unwrap());
            if crc32c(&span[p - start..end - start]) != expected {
                return Err(ReadBlockErr::Corrupt);
            }
            p += page;
        }
        Ok(span[lo - start..hi - start].to_vec())
    }

    fn drop_block(&self, id: BlockId, disk_slot: usize, last: bool, err: ReadBlockErr) {
        if !matches!(err, ReadBlockErr::Corrupt | ReadBlockErr::NotFound) {
            return;
        }
        let mut s = self.state.lock().unwrap();
        if let Some(&cur_slot) = s.index.get(&id) {
            if cur_slot == disk_slot && s.nodes[cur_slot].as_ref().is_some_and(|n| n.last == last) {
                let (removed_id, removed_last) = s.remove(cur_slot);
                let _ = fs::remove_file(self.block_path(removed_id, removed_last));
                if matches!(err, ReadBlockErr::Corrupt) {
                    self.corrupt.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    fn complete_run(&self, run: &mut [RangeSlot], result: Result<Vec<u8>, StoreError>) {
        let bs = self.block_size as usize;
        match result {
            Ok(buf) => {
                let n = buf.len();
                let full_run_bytes = run.len() * bs;
                for (k, s) in run.iter_mut().enumerate() {
                    let lo = k * bs;
                    let slice: Arc<[u8]> = if lo < n {
                        let hi = (lo + bs).min(n);
                        Arc::from(&buf[lo..hi])
                    } else {
                        Arc::from(&[][..])
                    };
                    let last = n > 0 && n < full_run_bytes && k == (n - 1) / bs;
                    s.data = Some(slice.clone());
                    s.last = last;
                    if let Some(fl) = &s.flight {
                        fl.publish(Ok((slice, last)));
                    }
                }
                for s in run.iter() {
                    if let Some(data) = &s.data {
                        if !data.is_empty() {
                            let _ = self.store_block(s.id, data, s.last);
                        }
                    }
                    self.state.lock().unwrap().flights.remove(&s.id);
                }
            }
            Err(e) => {
                for s in run.iter() {
                    if let Some(fl) = &s.flight {
                        fl.publish(Err(e.clone()));
                    }
                    self.state.lock().unwrap().flights.remove(&s.id);
                }
            }
        }
    }

    fn get_from_disk(&self, hash: [u8; 16], touch: bool) -> Option<Vec<u8>> {
        let mut chain: Vec<(BlockId, usize, bool)> = Vec::new();
        let mut total = 0usize;
        {
            let mut s = self.state.lock().unwrap();
            let mut i = 0u64;
            loop {
                let id = BlockId { hash, idx: i };
                let &slot = s.index.get(&id)?;
                let node = s.nodes[slot].as_ref().unwrap();
                let last = node.last;
                total = total.saturating_add(node.size.saturating_sub(DISK_HEADER_LEN as u64) as usize);
                chain.push((id, slot, last));
                if last {
                    break;
                }
                i += 1;
            }
            if touch {
                for &(_, slot, _) in &chain {
                    s.touch(slot, self.max);
                }
            }
        }
        let mut out = Vec::with_capacity(total);
        for &(id, slot, last) in &chain {
            match self.read_block(id, last, 0, self.block_size as usize) {
                Ok(part) => out.extend_from_slice(&part),
                Err(err) => {
                    self.drop_block(id, slot, last, err);
                    return None;
                }
            }
        }
        self.hits.fetch_add(chain.len() as u64, Ordering::Relaxed);
        Some(out)
    }

    fn evict_object(&self, key: &str) {
        if !immutable_object_key(key) {
            return;
        }
        let hash = key_hash(key);
        let mut s = self.state.lock().unwrap();
        let end = s.objs.get(&hash).map_or(0, |o| o.end);
        for i in 0..end {
            if let Some(&slot) = s.index.get(&BlockId { hash, idx: i }) {
                let (id, last) = s.remove(slot);
                let _ = fs::remove_file(self.block_path(id, last));
            }
        }
    }
}

impl ObjectStore for DiskCache {
    fn range_read_unit(&self, key: &str, max_len: u64) -> u64 {
        if max_len <= MAX_RANGE_BLOCKS * self.block_size && fill_allowed() && immutable_object_key(key) {
            self.block_size
        } else {
            self.inner.range_read_unit(key, max_len)
        }
    }

    fn stats(&self) -> StoreStats {
        self.inner.stats()
    }

    fn disk_cache_stats(&self) -> Option<DiskCacheStats> {
        Some(self.disk_stats())
    }

    fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        if !immutable_object_key(key) {
            self.bypassed.fetch_add(1, Ordering::Relaxed);
            return self.inner.get(key);
        }
        let hash = key_hash(key);
        let fill = fill_allowed();
        if let Some(data) = self.get_from_disk(hash, fill) {
            return Ok(data);
        }
        let data = self.inner.get(key)?;
        if !fill || data.is_empty() || data.len() as u64 > self.max {
            self.bypassed.fetch_add(1, Ordering::Relaxed);
            return Ok(data);
        }
        self.admit(hash, &data);
        self.misses.fetch_add(data.len().div_ceil(self.block_size as usize) as u64, Ordering::Relaxed);
        Ok(data)
    }

    fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        if len == 0 || len > MAX_RANGE_BLOCKS * self.block_size || !immutable_object_key(key) {
            self.bypassed.fetch_add(1, Ordering::Relaxed);
            return self.inner.get_range(key, off, len);
        }
        let hash = key_hash(key);
        let bs = self.block_size;
        let fill = fill_allowed();
        let first = off / bs;
        let end = (off.saturating_add(len - 1)) / bs;
        let mut slots = Vec::with_capacity((end - first + 1) as usize);
        let (mut hits, mut misses) = (0u64, 0u64);
        {
            let mut s = self.state.lock().unwrap();
            for i in first..=end {
                let id = BlockId { hash, idx: i };
                if let Some(&disk_slot) = s.index.get(&id) {
                    let last = s.nodes[disk_slot].as_ref().unwrap().last;
                    if fill {
                        s.touch(disk_slot, self.max);
                    }
                    slots.push(RangeSlot { id, disk_slot: Some(disk_slot), last, flight: None, claimed: false, data: None });
                    hits += 1;
                    if last {
                        break;
                    }
                    continue;
                }
                if !fill {
                    drop(s);
                    self.bypassed.fetch_add(1, Ordering::Relaxed);
                    return self.inner.get_range(key, off, len);
                }
                if let Some(fl) = s.flights.get(&id) {
                    slots.push(RangeSlot { id, disk_slot: None, last: false, flight: Some(fl.clone()), claimed: false, data: None });
                    hits += 1;
                } else {
                    let fl = BlockFlight::new();
                    s.flights.insert(id, fl.clone());
                    slots.push(RangeSlot { id, disk_slot: None, last: false, flight: Some(fl), claimed: true, data: None });
                    misses += 1;
                }
            }
        }
        self.hits.fetch_add(hits, Ordering::Relaxed);
        self.misses.fetch_add(misses, Ordering::Relaxed);

        // Fill our claimed runs before waiting on any other request's flights (deadlock-free).
        let mut first_err: Option<StoreError> = None;
        {
            let mut guard = ClaimGuard { cache: self, slots: &mut slots, done: 0 };
            let mut i = 0;
            while i < guard.slots.len() {
                if !guard.slots[i].claimed {
                    i += 1;
                    guard.done = i;
                    continue;
                }
                let mut j = i + 1;
                while j < guard.slots.len() && guard.slots[j].claimed {
                    j += 1;
                }
                let res = match &first_err {
                    None => self.inner.get_range(key, guard.slots[i].id.idx * bs, (j - i) as u64 * bs),
                    Some(e) => Err(e.clone()),
                };
                if let Err(e) = &res {
                    if first_err.is_none() {
                        first_err = Some(e.clone());
                    }
                }
                self.complete_run(&mut guard.slots[i..j], res);
                i = j;
                guard.done = i;
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        let mut out = Vec::with_capacity(len as usize);
        let req_end = off.saturating_add(len);
        for s in &mut slots {
            let base = s.id.idx * bs;
            let lo = (off.max(base) - base) as usize;
            let hi = (req_end.min(base + bs) - base) as usize;
            if let Some(disk_slot) = s.disk_slot {
                match self.read_block(s.id, s.last, lo, hi) {
                    Ok(part) => out.extend_from_slice(&part),
                    Err(err) => {
                        self.drop_block(s.id, disk_slot, s.last, err);
                        return self.inner.get_range(key, off, len);
                    }
                }
                continue;
            }
            let data: Arc<[u8]> = if s.claimed {
                s.data.as_ref().unwrap().clone()
            } else {
                match s.flight.as_ref().unwrap().wait() {
                    Ok((buf, _)) => buf,
                    Err(_) => return self.inner.get_range(key, off, len),
                }
            };
            if lo < data.len() {
                out.extend_from_slice(&data[lo..hi.min(data.len())]);
            }
            if (data.len() as u64) < bs {
                break;
            }
        }
        Ok(out)
    }

    fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> {
        self.inner.put(key, data)?;
        if self.admits_write(key, data.len() as u64) {
            self.admit(key_hash(key), data);
        }
        Ok(())
    }

    fn get_tagged(&self, key: &str) -> Result<(Vec<u8>, String), StoreError> {
        self.inner.get_tagged(key)
    }

    fn put_if(&self, key: &str, data: &[u8], tag: Option<&str>) -> Result<String, StoreError> {
        self.inner.put_if(key, data, tag)
    }

    fn put_file(&self, key: &str, path: &Path, memory: &Arc<crate::resources::Budget>) -> Result<(), StoreError> {
        self.inner.put_file(key, path, memory)?;
        let Ok(len) = fs::metadata(path).map(|m| m.len()) else { return Ok(()) };
        if !self.admits_write(key, len) {
            return Ok(());
        }
        let bs = self.block_size;
        let (Ok(_charge), Ok(mut file)) = (memory.reserve(bs), File::open(path)) else { return Ok(()) };
        let hash = key_hash(key);
        let mut buf = vec![0; bs as usize];
        let total = len.div_ceil(bs);
        for idx in 0..total {
            let n = (len - idx * bs).min(bs) as usize;
            if file.read_exact(&mut buf[..n]).is_err() || self.store_block(BlockId { hash, idx }, &buf[..n], idx + 1 == total).is_err() {
                break;
            }
        }
        Ok(())
    }

    fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> {
        self.inner.list(prefix)
    }

    fn list_small(&self, prefix: &str, after: &str, limit: usize) -> Result<Option<Vec<ObjectInfo>>, StoreError> {
        self.inner.list_small(prefix, after, limit)
    }

    fn known_empty(&self, prefix: &str) -> Result<bool, StoreError> {
        self.inner.known_empty(prefix)
    }

    fn delete(&self, key: &str) -> Result<(), StoreError> {
        self.evict_object(key);
        self.inner.delete(key)
    }

    fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> {
        self.inner.stat(key)
    }

    fn copy(&self, dst_key: &str, src_key: &str) -> Result<(), StoreError> {
        self.inner.copy(dst_key, src_key)
    }
}

/// True only for object keys that are never rewritten in place.
/// Whitelist:
/// - signal data objects `{root}/{tenant}/{level}/{owner}/{YYYYMMDD}/{minT}-{maxT}-{id}.{ext}`
/// - content-addressed codec profiles `{root}/{tenant}/_codec/v1/{64-hex-sha256}`
pub fn immutable_object_key(key: &str) -> bool {
    if let Some((_, hash)) = key.rsplit_once("/_codec/v1/") {
        return hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    }
    let Some((dir, file)) = key.rsplit_once('/') else { return false };
    let Some((parent, day)) = dir.rsplit_once('/') else { return false };
    if parent.is_empty() || day.len() != 8 || !day.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Some((stem, ext)) = file.rsplit_once('.') else { return false };
    if ext.is_empty() {
        return false;
    }
    let Some(rest) = cut_timestamp(stem) else { return false };
    let Some(id_str) = cut_timestamp(rest) else { return false };
    !id_str.is_empty() && id_str.parse::<u64>().is_ok()
}

fn cut_timestamp(s: &str) -> Option<&str> {
    let start = usize::from(s.starts_with('-'));
    let dash = s[start..].find('-')? + start;
    if dash == start {
        return None;
    }
    s[..dash].parse::<i64>().ok()?;
    Some(&s[dash + 1..])
}

fn key_hash(key: &str) -> [u8; 16] {
    let sum = sha256(key.as_bytes());
    let mut h = [0u8; 16];
    h.copy_from_slice(&sum[..16]);
    h
}

fn parse_block_name(name: &str) -> Option<(BlockId, bool)> {
    let (stem, last) = if let Some(s) = name.strip_suffix(".end") {
        (s, true)
    } else if let Some(s) = name.strip_suffix(".blk") {
        (s, false)
    } else {
        return None;
    };
    let (h, idx_str) = stem.split_once('-')?;
    if h.len() != 32 {
        return None;
    }
    let bytes = hex_decode(h)?;
    if bytes.len() != 16 {
        return None;
    }
    let idx: u64 = idx_str.parse().ok()?;
    if idx.to_string() != idx_str {
        return None;
    }
    let mut hash = [0u8; 16];
    hash.copy_from_slice(&bytes);
    Some((BlockId { hash, idx }, last))
}

#[derive(Clone, Copy, Debug)]
enum ReadBlockErr {
    NotFound,
    Corrupt,
    Transient,
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), ReadBlockErr> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => return Err(ReadBlockErr::Corrupt),
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(ReadBlockErr::Transient),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(mut file: &File, offset: u64, buf: &mut [u8]) -> Result<(), ReadBlockErr> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset)).map_err(|_| ReadBlockErr::Transient)?;
    file.read_exact(buf).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof { ReadBlockErr::Corrupt } else { ReadBlockErr::Transient }
    })
}

#[cfg(unix)]
fn lock_cache_dir(dir: &Path) -> Result<File, StoreError> {
    use std::os::unix::io::AsRawFd;
    let path = dir.join("LOCK");
    let f = OpenOptions::new().create(true).read(true).write(true).open(&path)
        .map_err(|e| StoreError::Io(e.to_string()))?;
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        return Err(StoreError::Io(format!(
            "disk cache directory {} is in use: {}",
            dir.display(),
            io::Error::last_os_error()
        )));
    }
    Ok(f)
}

#[cfg(not(unix))]
fn lock_cache_dir(dir: &Path) -> Result<File, StoreError> {
    OpenOptions::new().create(true).read(true).write(true).open(dir.join("LOCK"))
        .map_err(|e| StoreError::Io(e.to_string()))
}

/// Slice-by-8 Castagnoli CRC-32C (`0x82F63B78`).
fn crc32c_tables() -> &'static [[u32; 256]; 8] {
    static TABLES: OnceLock<[[u32; 256]; 8]> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0x82F6_3B78 ^ (c >> 1) } else { c >> 1 };
            }
            t[0][i] = c;
        }
        for k in 1..8 {
            for i in 0..256 {
                let c = t[k - 1][i];
                t[k][i] = (c >> 8) ^ t[0][(c & 0xff) as usize];
            }
        }
        t
    })
}

/// Every cached byte is checksummed on admission and on each read; the SSE4.2 instruction
/// takes about a tenth of the table version's instructions.
fn crc32c(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sse4.2") {
        // SAFETY: the CPU supports SSE4.2.
        return unsafe { crc32c_sse42(data) };
    }
    crc32c_tabled(data)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
fn crc32c_sse42(data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut words = data.chunks_exact(8);
    let mut crc = (&mut words).fold(u64::from(!0u32), |crc, w| _mm_crc32_u64(crc, u64::from_le_bytes(w.try_into().unwrap()))) as u32;
    for &b in words.remainder() {
        crc = _mm_crc32_u8(crc, b);
    }
    !crc
}

fn crc32c_tabled(mut data: &[u8]) -> u32 {
    let t = crc32c_tables();
    let mut crc = !0u32;
    while data.len() >= 8 {
        let lo = u32::from_le_bytes(data[0..4].try_into().unwrap()) ^ crc;
        let hi = u32::from_le_bytes(data[4..8].try_into().unwrap());
        crc = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xff) as usize]
            ^ t[2][((hi >> 8) & 0xff) as usize]
            ^ t[1][((hi >> 16) & 0xff) as usize]
            ^ t[0][(hi >> 24) as usize];
        data = &data[8..];
    }
    for &b in data {
        crc = (crc >> 8) ^ t[0][((crc ^ b as u32) & 0xff) as usize];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{MemBucket, MeteredStore};

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = std::time::SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("pikatel-diskcache-{tag}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn obj_key(id: u64) -> String {
        format!("metrics/default/1h/owner-1/20261120/1000-2000-{id}.tsm")
    }

    #[test]
    fn crc32c_matches_standard_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0);
        // Exercise the slice-by-8 loop across unaligned lengths.
        let payload: Vec<u8> = (0..1027).map(|i| (i * 31) as u8).collect();
        let mut expected = !0u32;
        let t = &crc32c_tables()[0];
        for &b in &payload {
            expected = (expected >> 8) ^ t[((expected ^ b as u32) & 0xff) as usize];
        }
        assert_eq!(crc32c(&payload), !expected);
        assert_eq!(crc32c_tabled(&payload), !expected);
    }

    #[test]
    fn immutable_key_whitelist_only_admits_immutable_shapes() {
        assert!(immutable_object_key("metrics/default/raw/w1/20261120/1000-2000-42.tsm"));
        assert!(immutable_object_key("logs/t1/1h/owner-1/20261120/-100-500-9.tslog"));
        assert!(immutable_object_key("traces/t1/1d/owner-1/20261120/0-100-1.tspan"));
        let hash = "a".repeat(64);
        assert!(immutable_object_key(&format!("logs/default/_codec/v1/{hash}")));

        assert!(!immutable_object_key("metrics/default/_manifest/owner-1.json"));
        assert!(!immutable_object_key("logs/default/_codec/v1/current"));
        assert!(!immutable_object_key("vectors/default/ns.byov"));
        assert!(!immutable_object_key("metrics/default/raw/w1/notaday/1000-2000-42.tsm"));
        assert!(!immutable_object_key("metrics/default/raw/w1/20261120/1000-2000-42"));
        assert!(!immutable_object_key("plain-key"));
    }

    #[test]
    fn fill_coarse_serve_fine_and_warm_restart() {
        let dir = temp_dir("warm");
        let mem = MemBucket::new();
        let key = obj_key(1);
        let data: Vec<u8> = (0..(256 * 1024 + 1234)).map(|i| ((i * 17) & 0xff) as u8).collect();
        mem.put(&key, &data).unwrap();

        let metered = MeteredStore::new(mem.clone());
        let cache = DiskCache::open_with_block_size(metered.clone(), dir.clone(), 1024 * 1024, 64 * 1024).unwrap();

        // First narrow read fills the aligned 64 KiB block 1.
        let r1 = cache.get_range(&key, 70_000, 500).unwrap();
        assert_eq!(r1, &data[70_000..70_500]);
        assert_eq!(metered.stats().range_get, 1);
        assert_eq!(metered.stats().get_bytes, 64 * 1024);

        // Nearby read inside block 1 is served from disk with zero inner requests.
        let r2 = cache.get_range(&key, 65_536, 4_000).unwrap();
        assert_eq!(r2, &data[65_536..69_536]);
        assert_eq!(metered.stats().range_get, 1);

        // Cross-block read spanning blocks 0..=4 fetches missing blocks 0 and 2..=4 (two contiguous runs).
        let full = cache.get_range(&key, 0, data.len() as u64).unwrap();
        assert_eq!(full, data);
        assert_eq!(metered.stats().range_get, 3);

        // Whole-object get now hits completely from disk (block 4 was marked .end from the short tail read).
        let whole = cache.get(&key).unwrap();
        assert_eq!(whole, data);
        assert_eq!(metered.stats().get, 0);
        assert_eq!(metered.stats().range_get, 3);

        // Reopen in a fresh DiskCache instance: starts warm with zero inner traffic.
        drop(cache);
        let metered2 = MeteredStore::new(mem.clone());
        let reopened = DiskCache::open_with_block_size(metered2.clone(), dir.clone(), 1024 * 1024, 64 * 1024).unwrap();
        assert_eq!(reopened.get(&key).unwrap(), data);
        assert_eq!(reopened.get_range(&key, 1000, 2000).unwrap(), &data[1000..3000]);
        assert_eq!(metered2.stats().get, 0);
        assert_eq!(metered2.stats().range_get, 0);

        drop(reopened);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slru_protects_hot_blocks_and_respects_capacity() {
        let dir = temp_dir("slru");
        let mem = MemBucket::new();
        let bs = 4096u64;
        let payload = vec![0xAB; bs as usize];
        for i in 1..=12u64 {
            mem.put(&obj_key(i), &payload).unwrap();
        }
        // Capacity fits 5 blocks (each file is 4096 + 76 = 4172 bytes).
        let metered = MeteredStore::new(mem.clone());
        let cache = DiskCache::open_with_block_size(metered.clone(), dir.clone(), 5 * 4200, bs).unwrap();

        // Admit block 1 and promote it to protected with a second read.
        cache.get_range(&obj_key(1), 0, 100).unwrap();
        cache.get_range(&obj_key(1), 100, 100).unwrap();
        let before_scan = metered.stats().range_get;

        // One-off scan over blocks 2..=12 churns probation without evicting protected block 1.
        for i in 2..=12u64 {
            cache.get_range(&obj_key(i), 0, 100).unwrap();
        }
        assert!(cache.disk_stats().bytes <= 5 * 4200);
        assert!(cache.disk_stats().evictions >= 7);

        let before_hot = metered.stats().range_get;
        assert_eq!(before_hot - before_scan, 11);
        cache.get_range(&obj_key(1), 200, 100).unwrap();
        assert_eq!(metered.stats().range_get, before_hot, "protected block must survive scan");

        drop(cache);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn maintenance_reads_do_not_fill_or_promote() {
        let dir = temp_dir("nofill");
        let mem = MemBucket::new();
        let k1 = obj_key(1);
        let k2 = obj_key(2);
        mem.put(&k1, &[1u8; 4096]).unwrap();
        mem.put(&k2, &[2u8; 4096]).unwrap();

        let metered = MeteredStore::new(mem.clone());
        let cache = DiskCache::open_with_block_size(metered.clone(), dir.clone(), 64 * 1024, 4096).unwrap();

        // Miss under without_fill bypasses disk fill.
        let b = without_fill(|| cache.get_range(&k1, 0, 500).unwrap());
        assert_eq!(b, &[1u8; 500]);
        assert_eq!(cache.disk_stats().blocks, 0);
        assert_eq!(cache.disk_stats().bypassed, 1);

        // Hit under without_fill serves from disk without inner read.
        cache.get_range(&k2, 0, 500).unwrap();
        let reqs = metered.stats().range_get;
        let b2 = without_fill(|| cache.get_range(&k2, 500, 500).unwrap());
        assert_eq!(b2, &[2u8; 500]);
        assert_eq!(metered.stats().range_get, reqs);

        drop(cache);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn written_objects_are_admitted_unless_written_without_fill() {
        let dir = temp_dir("write");
        let metered = MeteredStore::new(MemBucket::new());
        let cache = DiskCache::open_with_block_size(metered.clone(), dir.clone(), 64 * 1024, 4096).unwrap();
        let data: Vec<u8> = (0..10_000).map(|i| (i * 7) as u8).collect();
        cache.put(&obj_key(1), &data).unwrap();
        let spool = dir.join("spool");
        fs::write(&spool, &data).unwrap();
        cache.put_file(&obj_key(2), &spool, &crate::resources::Budget::new(1 << 20)).unwrap();
        without_fill(|| cache.put(&obj_key(3), &data)).unwrap();
        assert_eq!(cache.disk_stats().blocks, 6);

        // Compaction reads written objects from disk, ranged or whole.
        for k in [obj_key(1), obj_key(2)] {
            assert_eq!(without_fill(|| cache.get_range(&k, 0, data.len() as u64)).unwrap(), data);
            assert_eq!(cache.get(&k).unwrap(), data);
        }
        assert_eq!((metered.stats().get, metered.stats().range_get), (0, 0));
        assert_eq!(without_fill(|| cache.get_range(&obj_key(3), 0, 10)).unwrap(), &data[..10]);
        assert_eq!(metered.stats().range_get, 1);

        drop(cache);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_block_falls_back_and_drops_entry() {
        let dir = temp_dir("corrupt");
        let mem = MemBucket::new();
        let key = obj_key(99);
        let data: Vec<u8> = (0..8000).map(|i| (i & 0xff) as u8).collect();
        mem.put(&key, &data).unwrap();

        let metered = MeteredStore::new(mem.clone());
        let cache = DiskCache::open_with_block_size(metered.clone(), dir.clone(), 64 * 1024, 4096).unwrap();
        cache.get_range(&key, 0, 1000).unwrap();
        assert_eq!(metered.stats().range_get, 1);

        // Corrupt a byte inside the cached block file.
        let path = cache.block_path(BlockId { hash: key_hash(&key), idx: 0 }, false);
        let mut raw = fs::read(&path).unwrap();
        raw[DISK_HEADER_LEN + 10] ^= 0xff;
        fs::write(&path, &raw).unwrap();

        // Read detects CRC-32C mismatch, increments corrupt, drops entry, and returns clean data from inner.
        let got = cache.get_range(&key, 0, 1000).unwrap();
        assert_eq!(got, &data[..1000]);
        assert_eq!(cache.disk_stats().corrupt, 1);
        assert_eq!(cache.disk_stats().blocks, 0);
        assert_eq!(metered.stats().range_get, 2);

        drop(cache);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_evicts_cached_blocks_and_lock_rejects_second_open() {
        let dir = temp_dir("del");
        let mem = MemBucket::new();
        let key = obj_key(7);
        mem.put(&key, &[7u8; 10_000]).unwrap();
        let cache = DiskCache::open_with_block_size(mem.clone(), dir.clone(), 64 * 1024, 4096).unwrap();

        #[cfg(unix)]
        assert!(DiskCache::open_with_block_size(mem.clone(), dir.clone(), 64 * 1024, 4096).is_err());

        cache.get(&key).unwrap();
        assert_eq!(cache.disk_stats().blocks, 3);
        cache.delete(&key).unwrap();
        assert_eq!(cache.disk_stats().blocks, 0);
        assert_eq!(cache.disk_stats().bytes, 0);

        drop(cache);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_misses_single_flight() {
        let dir = temp_dir("flight");
        let mem = MemBucket::new();
        let key = obj_key(55);
        let data: Vec<u8> = (0..12_000).map(|i| (i % 251) as u8).collect();
        mem.put(&key, &data).unwrap();

        struct HeldRead {
            inner: Arc<MemBucket>,
            gate: Mutex<()>,
        }
        impl ObjectStore for HeldRead {
            fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(k) }
            fn get_range(&self, k: &str, o: u64, l: u64) -> Result<Vec<u8>, StoreError> {
                let _guard = self.gate.lock().unwrap();
                self.inner.get_range(k, o, l)
            }
            fn put(&self, k: &str, d: &[u8]) -> Result<(), StoreError> { self.inner.put(k, d) }
            fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.inner.list(p) }
            fn delete(&self, k: &str) -> Result<(), StoreError> { self.inner.delete(k) }
            fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> { self.inner.stat(k) }
        }
        let backing = Arc::new(HeldRead { inner: mem, gate: Mutex::new(()) });
        let metered = MeteredStore::new(backing.clone());
        let cache = DiskCache::open_with_block_size(metered.clone(), dir.clone(), 64 * 1024, 4096).unwrap();
        let read = |off: usize| {
            assert_eq!(cache.get_range(&key, off as u64, 500).unwrap(), data[off..off + 500]);
        };
        std::thread::scope(|s| {
            let guard = backing.gate.lock().unwrap();
            s.spawn(|| read(0));
            s.spawn(|| read(100));
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            loop {
                let stats = cache.disk_stats();
                if stats.hits + stats.misses == 2 { break; }
                assert!(std::time::Instant::now() < deadline, "reads did not reach the cache");
                std::thread::yield_now();
            }
            drop(guard);
        });
        assert_eq!(metered.stats().range_get, 1);

        drop(cache);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn metrics_store_serves_unseen_series_from_disk_cache_after_restart() {
        use crate::metrics::{MetricsStore, Sample, SeriesData};
        use crate::storage::EngineConfig;

        let dir = temp_dir("metrics-e2e");
        let mem = MemBucket::new();
        let cfg = EngineConfig {
            owner: "w1".into(),
            compact_grace: 0,
            manifest_interval: 0,
            retire_delay: 0,
            fetch_gap_bytes: 0,
            ..Default::default()
        };

        // Write and flush a metrics object with several distinct series.
        let writer = MetricsStore::new(mem.clone(), cfg.clone(), 4 << 20);
        let batch: Vec<SeriesData> = (0..50)
            .map(|i| SeriesData {
                labels: vec![
                    ("__name__".into(), "cpu_usage".into()),
                    ("host".into(), format!("h{i:02}")),
                ],
                samples: (0..20).map(|k| Sample { t: 1_700_000_000_000 + k * 15_000, v: (i * 100 + k) as f64 }).collect(),
            })
            .collect();
        writer.append("default", &batch);
        writer.flush("default").unwrap();
        writer.maintain("default", 1_700_000_000_000 + 7_200_000).unwrap();
        drop(writer);

        // First process reads everything (like verify), hydrating the disk cache.
        let metered1 = MeteredStore::new(mem.clone());
        let cache1 = DiskCache::open_with_block_size(metered1.clone(), dir.clone(), 16 << 20, 64 << 10).unwrap();
        let reader1 = MetricsStore::new(cache1.clone(), cfg.clone(), 4 << 20);
        let all = reader1.select("default", 0, i64::MAX, &[]).unwrap();
        assert_eq!(all.len(), 50);
        assert!(cache1.disk_stats().blocks > 0);
        drop(reader1);
        drop(cache1);

        // Fresh process with empty RAM cache reopens the disk cache directory.
        let metered2 = MeteredStore::new(mem.clone());
        let cache2 = DiskCache::open_with_block_size(metered2.clone(), dir.clone(), 16 << 20, 64 << 10).unwrap();
        let reader2 = MetricsStore::new(cache2.clone(), cfg, 4 << 20);
        // Load manifest once with one query; then query unseen series with zero inner bucket reads.
        let m1 = vec![crate::metrics::LabelMatcher::eq("host", "h01")];
        assert_eq!(reader2.select("default", 0, i64::MAX, &m1).unwrap().len(), 1);
        let after_first = metered2.stats();
        for host in ["h10", "h25", "h49"] {
            let m = vec![crate::metrics::LabelMatcher::eq("host", host)];
            let got = reader2.select("default", 0, i64::MAX, &m).unwrap();
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].samples.len(), 20);
        }
        let after_warm = metered2.stats();
        assert_eq!(after_warm.get, after_first.get);
        assert_eq!(after_warm.range_get, after_first.range_get);
        assert!(cache2.disk_stats().hits > 0);

        drop(reader2);
        drop(cache2);
        let _ = fs::remove_dir_all(&dir);
    }
}
