//! Shared byte reservations and spillable scratch storage.
//!
//! These budgets cover participating buffers, not process RSS or durable storage.
use std::collections::LinkedList;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, Weak, atomic::{AtomicU64, Ordering}};

mod buffer;
pub mod cache;
pub use buffer::{BufferPool, OwnedBuffer, Workspace};
use buffer::BufferWriter;

const MAX_RECLAIM_ROUNDS: usize = 1 << 16;

pub(crate) trait Reclaim: Send + Sync + std::fmt::Debug {
    fn reclaim_one(&self) -> bool;
}

#[derive(Debug)]
pub struct Budget {
    limit: u64,
    parent: Option<Arc<Budget>>,
    used: AtomicU64,
    peak: AtomicU64,
    reclaimers: Mutex<Vec<Weak<dyn Reclaim>>>,
}
impl Budget {
    pub fn new(limit: u64) -> Arc<Self> { Arc::new(Self { limit, parent: None, used: AtomicU64::new(0), peak: AtomicU64::new(0), reclaimers: Mutex::new(Vec::new()) }) }
    /// A category limit that also charges every ancestor's aggregate limit.
    pub fn child(parent: Arc<Self>, limit: u64) -> Arc<Self> {
        Arc::new(Self { limit, parent: Some(parent), used: AtomicU64::new(0), peak: AtomicU64::new(0), reclaimers: Mutex::new(Vec::new()) })
    }
    fn release(&self, bytes: u64) {
        self.used.fetch_sub(bytes, Ordering::AcqRel);
        if let Some(parent) = &self.parent { parent.release(bytes); }
    }
    pub(crate) fn register_reclaimer(&self, reclaimer: Weak<dyn Reclaim>) {
        if let Some(parent) = &self.parent { parent.register_reclaimer(reclaimer.clone()); }
        let mut reclaimers = self.reclaimers.lock().unwrap();
        reclaimers.retain(|r| r.strong_count() != 0);
        reclaimers.push(reclaimer);
    }
    pub fn reserve_reclaiming(self: &Arc<Self>, bytes: u64) -> io::Result<Reservation> {
        let mut ancestor = Some(self.as_ref());
        while let Some(budget) = ancestor {
            if bytes > budget.limit { return self.reserve(bytes); }
            ancestor = budget.parent.as_deref();
        }
        // Concurrent inserts could otherwise keep offering victims forever.
        for _ in 0..MAX_RECLAIM_ROUNDS {
            if let Ok(charge) = self.reserve(bytes) { return Ok(charge); }
            // Reclaim only within the first exhausted category. Evicting a sibling
            // cannot help a full child, even when the aggregate still has room.
            let mut blocked = self.as_ref();
            while blocked.used().checked_add(bytes).is_some_and(|n| n <= blocked.limit) {
                let Some(parent) = blocked.parent.as_deref() else { return self.reserve(bytes); };
                blocked = parent;
            }
            // Never hold the registry lock while calling into a cache.
            let reclaimers: Vec<_> = blocked.reclaimers.lock().unwrap().iter().filter_map(Weak::upgrade).collect();
            let mut progress = false;
            for reclaimer in &reclaimers {
                if let Ok(charge) = self.reserve(bytes) { return Ok(charge); }
                progress |= reclaimer.reclaim_one();
            }
            if !progress { return self.reserve(bytes); }
        }
        self.reserve(bytes)
    }

    pub fn used(&self) -> u64 { self.used.load(Ordering::Acquire) }
    pub fn peak_used(&self) -> u64 { self.peak.load(Ordering::Acquire) }
    pub fn limit(&self) -> u64 { self.limit }
    pub fn reserve(self: &Arc<Self>, bytes: u64) -> io::Result<Reservation> {
        // Charge this category first so a full child never inflates its ancestors.
        let before = self.used.fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(bytes).filter(|&next| next <= self.limit)
        }).map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "resource budget exhausted"))?;
        if let Some(parent) = &self.parent {
            match parent.reserve(bytes) {
                // The child's release cascades upward, so the parent handle must not release again.
                Ok(mut charge) => charge.bytes = 0,
                Err(e) => { self.used.fetch_sub(bytes, Ordering::AcqRel); return Err(e); }
            }
        }
        self.peak.fetch_max(before + bytes, Ordering::Relaxed);
        Ok(Reservation { budget: self.clone(), bytes })
    }
}
#[derive(Debug)]
pub struct Reservation { budget: Arc<Budget>, bytes: u64 }
impl Drop for Reservation {
    fn drop(&mut self) { self.budget.release(self.bytes); }
}
impl Reservation {
    pub fn bytes(&self) -> u64 { self.bytes }
    fn split(&mut self, bytes: u64) -> io::Result<Self> {
        if bytes > self.bytes { return Err(io::Error::new(io::ErrorKind::WouldBlock, "workspace capacity exceeded")); }
        self.bytes -= bytes;
        Ok(Self { budget: self.budget.clone(), bytes })
    }
    pub fn shrink_to(&mut self, bytes: u64) {
        assert!(bytes <= self.bytes);
        self.budget.release(self.bytes - bytes);
        self.bytes = bytes;
    }
    pub fn absorb(&mut self, mut other: Self) {
        assert!(Arc::ptr_eq(&self.budget, &other.budget));
        self.bytes += other.bytes;
        other.bytes = 0;
    }
}

/// A shared pool for ephemeral work. Keep durable WAL and bucket files separate.
#[derive(Clone, Debug)]
pub struct ScratchPool {
    pub memory: Arc<Budget>,
    pub disk: Arc<Budget>,
}
impl ScratchPool {
    pub fn new(memory_bytes: u64, disk_bytes: u64) -> Self {
        Self { memory: Budget::new(memory_bytes), disk: Budget::new(disk_bytes) }
    }
}

struct Chunk { bytes: OwnedBuffer, len: usize, _metadata: Reservation }
struct Disk { file: BufferWriter<File>, charge: Reservation }

/// Append-only scratch bytes with bounded memory and sequential disk spill.
/// Disk files are unlinked immediately on Unix, so crashes don't leave scratch files.
/// A failed disk write poisons the buffer; partial output must never be consumed.
pub struct SpillBuffer {
    pool: ScratchPool,
    chunks: LinkedList<Chunk>,
    disk: Option<Disk>,
    len: u64,
    memory_limit: u64,
    failed: bool,
}
impl SpillBuffer {
    pub fn new(pool: ScratchPool, memory_limit: u64) -> Self {
        Self { pool, chunks: LinkedList::new(), disk: None, len: 0, memory_limit, failed: false }
    }
    /// Stream serialization into the existing memory/disk tier without a whole-record buffer.
    pub fn writer<'a>(&'a mut self, dir: &'a Path) -> SpillWriter<'a> {
        SpillWriter { buffer: self, dir }
    }
    pub fn len(&self) -> u64 { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn is_spilled(&self) -> bool { self.disk.is_some() }
    pub fn append(&mut self, dir: &Path, bytes: &[u8]) -> io::Result<()> {
        self.check()?;
        if bytes.is_empty() { return Ok(()); }
        let next = self.len.checked_add(bytes.len() as u64)
            .ok_or_else(|| io::Error::other("scratch length overflow"))?;
        if self.disk.is_none() && next <= self.memory_limit {
            if let Some(tail) = self.chunks.back_mut() {
                if bytes.len() <= tail.bytes.len() - tail.len {
                    tail.bytes[tail.len..tail.len + bytes.len()].copy_from_slice(bytes);
                    tail.len += bytes.len();
                    self.len = next;
                    return Ok(());
                }
            }
            // Coalesce small appends to avoid a heap allocation per row.
            let capacity = bytes.len().max(self.memory_limit.min(64 << 10) as usize);
            let metadata_bytes = (std::mem::size_of::<Chunk>() + 2 * std::mem::size_of::<usize>()) as u64;
            if let Ok(metadata) = self.pool.memory.reserve(metadata_bytes) {
                if let Ok(mut data) = BufferPool::new(self.pool.memory.clone()).allocate(capacity) {
                    data.resize_zeroed(capacity)?;
                    data[..bytes.len()].copy_from_slice(bytes);
                    self.chunks.push_back(Chunk { bytes: data, len: bytes.len(), _metadata: metadata });
                    self.len = next;
                    return Ok(());
                }
            }
        }
        if let Some(disk) = &mut self.disk {
            disk.charge.absorb(self.pool.disk.reserve_reclaiming(bytes.len() as u64)?);
        } else {
            let charge = self.pool.disk.reserve_reclaiming(next)?;
            let mut file = scratch_file(dir)?;
            for chunk in &self.chunks { file.write_all(&chunk.bytes[..chunk.len])?; }
            self.chunks.clear();
            let pool = BufferPool::new(self.pool.memory.clone());
            self.disk = Some(Disk { file: BufferWriter::new(file, &pool, 64 << 10), charge });
        }
        if let Err(error) = self.disk.as_mut().unwrap().file.write_all(bytes) {
            self.failed = true;
            return Err(error);
        }
        self.len = next;
        Ok(())
    }
    /// Surface buffered disk errors before a caller commits response headers.
    pub fn finish(&mut self) -> io::Result<()> {
        self.check()?;
        if let Some(disk) = &mut self.disk {
            if let Err(error) = disk.file.flush() {
                self.failed = true;
                return Err(error);
            }
        }
        Ok(())
    }

    /// Reads a bounded slice without promoting disk data back into the memory tier.
    pub fn read_at(&mut self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        self.check()?;
        let end = offset.checked_add(out.len() as u64)
            .filter(|&end| end <= self.len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "scratch read outside buffer"))?;
        if let Some(disk) = &mut self.disk {
            use std::os::unix::fs::FileExt;
            disk.file.flush()?;
            return disk.file.get_ref().read_exact_at(out, offset);
        }
        let mut start = 0;
        let mut written = 0;
        for chunk in &self.chunks {
            let stop = start + chunk.len as u64;
            let lo = offset.max(start);
            let hi = end.min(stop);
            if lo < hi {
                let len = (hi - lo) as usize;
                out[written..written + len].copy_from_slice(&chunk.bytes[(lo - start) as usize..(hi - start) as usize]);
                written += len;
            }
            start = stop;
            if start >= end { break; }
        }
        Ok(())
    }
    /// Streams the result without bringing a spilled buffer back into memory.
    pub fn copy_to(&mut self, out: &mut impl Write) -> io::Result<u64> {
        self.check()?;
        if let Some(disk) = &mut self.disk {
            disk.file.seek(SeekFrom::Start(0))?;
            let result = io::copy(&mut disk.file.get_mut().take(self.len), out);
            // Restore append position even when the destination fails midway.
            let restore = disk.file.seek(SeekFrom::End(0));
            if restore.is_err() { self.failed = true; }
            let n = result?;
            restore?;
            Ok(n)
        } else {
            for chunk in &self.chunks { out.write_all(&chunk.bytes[..chunk.len])?; }
            Ok(self.len)
        }
    }
    fn check(&self) -> io::Result<()> {
        if self.failed { Err(io::Error::other("scratch buffer has a failed write")) } else { Ok(()) }
    }
}

pub struct SpillWriter<'a> { buffer: &'a mut SpillBuffer, dir: &'a Path }
impl Write for SpillWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.buffer.append(self.dir, bytes)?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> { self.buffer.finish() }
}

pub fn scratch_file(dir: &Path) -> io::Result<File> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(dir)?;
    loop {
        let path = dir.join(format!("pikatel-scratch-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
            Ok(file) => { fs::remove_file(&path)?; return Ok(file); }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn category_exhaustion_never_evicts_unrelated_cache() {
        #[derive(Debug)]
        struct Cached { held: Mutex<Option<Reservation>>, calls: AtomicU64 }
        impl Reclaim for Cached {
            fn reclaim_one(&self) -> bool {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.held.lock().unwrap().take().is_some()
            }
        }
        let root = Budget::new(100);
        let cache_budget = Budget::child(root.clone(), 100);
        let cache = Arc::new(Cached {
            held: Mutex::new(Some(cache_budget.reserve(50).unwrap())), calls: AtomicU64::new(0),
        });
        let reclaimer: Arc<dyn Reclaim> = cache.clone();
        cache_budget.register_reclaimer(Arc::downgrade(&reclaimer));
        let head = Budget::child(root.clone(), 10);
        let held = head.reserve(10).unwrap();
        assert!(head.reserve_reclaiming(1).is_err());
        assert_eq!(cache.calls.load(Ordering::Relaxed), 0);
        assert_eq!(root.used(), 60);
        let work = Budget::child(root.clone(), 200);
        assert!(work.reserve_reclaiming(101).is_err());
        assert_eq!(cache.calls.load(Ordering::Relaxed), 0);
        assert_eq!(root.used(), 60);
        let active = work.reserve_reclaiming(50).unwrap();
        assert_eq!(cache.calls.load(Ordering::Relaxed), 1);
        assert_eq!(root.used(), 60);
        drop((active, held));
        assert_eq!(root.used(), 0);
    }

    #[test]
    fn reservations_are_shared_and_released() {
        let budget = Budget::new(8);
        let held = budget.reserve(8).unwrap();
        assert!(budget.reserve(1).is_err());
        drop(held);
        assert_eq!(budget.used(), 0);
        assert!(budget.reserve(u64::MAX).is_err());
    }
    #[test]
    fn spill_releases_memory_and_streams_repeatedly() {
        let pool = ScratchPool::new(4096, 32);
        let mut b = SpillBuffer::new(pool.clone(), 4);
        let dir = std::env::temp_dir();
        b.append(&dir, b"abcd").unwrap();
        assert!(pool.memory.used() >= 4);
        b.append(&dir, b"efgh").unwrap();
        assert!(b.is_spilled());
        assert_eq!(pool.memory.used(), 0);
        for _ in 0..2 {
            let mut out = Vec::new();
            assert_eq!(b.copy_to(&mut out).unwrap(), 8);
            assert_eq!(out, b"abcdefgh");
        }
        b.append(&dir, b"ij").unwrap();
        assert_eq!(pool.disk.used(), 10);
        drop(b);
        assert_eq!(pool.disk.used(), 0);
    }
    #[test]
    fn disk_exhaustion_preserves_previous_content() {
        let pool = ScratchPool::new(4096, 4);
        let dir = std::env::temp_dir();
        let mut a = SpillBuffer::new(pool.clone(), 0);
        a.append(&dir, b"abcd").unwrap();
        let mut b = SpillBuffer::new(pool.clone(), 2);
        b.append(&dir, b"xy").unwrap();
        assert_eq!(b.append(&dir, b"z").unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let mut out = Vec::new();
        b.copy_to(&mut out).unwrap();
        assert_eq!(out, b"xy");
        drop(a);
        b.append(&dir, b"z").unwrap();
        assert_eq!(pool.disk.used(), 3);
    }
    #[test]
    fn random_reads_cross_chunks_and_do_not_move_append_position() {
        let dir = std::env::temp_dir();
        for memory in [0, 256 << 10] {
            let pool = ScratchPool::new(memory, 256 << 10);
            let mut buffer = SpillBuffer::new(pool.clone(), 256 << 10);
            buffer.append(&dir, &vec![1; 40 << 10]).unwrap();
            buffer.append(&dir, &vec![2; 40 << 10]).unwrap();
            let mut read = [0; 4];
            buffer.read_at((40 << 10) - 2, &mut read).unwrap();
            assert_eq!(read, [1, 1, 2, 2]);
            buffer.append(&dir, b"end").unwrap();
            buffer.read_at(80 << 10, &mut read[..3]).unwrap();
            assert_eq!(&read[..3], b"end");
            assert!(buffer.read_at(u64::MAX, &mut read).is_err());
            drop(buffer);
            assert_eq!(pool.memory.used(), 0);
            assert_eq!(pool.disk.used(), 0);
        }
    }

    #[test]
    fn concurrent_reservations_never_exceed_limit() {
        let budget = Budget::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let budget = &budget;
                scope.spawn(move || {
                    for _ in 0..100 {
                        if let Ok(_held) = budget.reserve(3) { assert!(budget.used() <= 8); }
                    }
                });
            }
        });
        assert_eq!(budget.used(), 0);
    }
}

/// Contiguous request bytes, charging both old and new buffers during growth.
/// Parsing allocations and caller-owned copies require their own reservations.
pub struct MemoryBuffer {
    bytes: OwnedBuffer,
    pool: BufferPool,
}
impl MemoryBuffer {
    pub fn new(budget: Arc<Budget>) -> Self {
        let pool = BufferPool::new(budget);
        let bytes = pool.allocate(0).expect("zero reservation");
        Self { bytes, pool }
    }
    fn grow(&mut self, needed: usize) -> io::Result<()> {
        if needed <= self.bytes.capacity() { return Ok(()); }
        let capacity = needed.max(self.bytes.capacity().saturating_mul(2));
        let mut replacement = self.pool.allocate_reclaiming(capacity)
            .or_else(|_| self.pool.allocate_reclaiming(needed))?;
        replacement.append(&self.bytes)?;
        self.bytes = replacement;
        Ok(())
    }
    pub fn resize_zeroed(&mut self, len: usize) -> io::Result<()> {
        self.grow(len)?;
        self.bytes.resize_zeroed(len)
    }
    pub fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        let len = self.bytes.len().checked_add(bytes.len()).ok_or_else(|| io::Error::other("buffer overflow"))?;
        self.grow(len)?;
        self.bytes.append(bytes)
    }
    pub fn into_untracked_vec(self) -> Vec<u8> { self.bytes.into_untracked_vec() }
}
impl std::ops::Deref for MemoryBuffer { type Target = [u8]; fn deref(&self) -> &[u8] { &self.bytes } }
impl std::ops::DerefMut for MemoryBuffer { fn deref_mut(&mut self) -> &mut [u8] { &mut self.bytes } }

#[cfg(test)]
mod memory_buffer_tests {
    use super::*;

    #[test]
    fn growth_accounts_for_both_allocations_and_preserves_failed_buffer() {
        let budget = Budget::new(25);
        let mut buffer = MemoryBuffer::new(budget.clone());
        buffer.append(b"1234567890").unwrap();
        // Geometric growth would exceed the quota; exact growth still fits.
        buffer.append(b"abcde").unwrap();
        assert_eq!(budget.peak_used(), 25);
        assert_eq!(budget.used(), 15);
        assert!(buffer.append(b"f").is_err());
        assert_eq!(&*buffer, b"1234567890abcde");
        drop(buffer);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn concurrent_buffers_share_admission_and_release_on_drop() {
        let budget = Budget::new(16);
        let mut first = MemoryBuffer::new(budget.clone());
        let mut second = MemoryBuffer::new(budget.clone());
        first.resize_zeroed(12).unwrap();
        assert!(second.resize_zeroed(8).is_err());
        assert_eq!(budget.used(), 12);
        drop(first);
        second.resize_zeroed(8).unwrap();
        drop(second);
        assert_eq!(budget.used(), 0);
    }
}

/// A named staging file retained until an object-store install finishes.
/// Disk admission precedes buffering, so pending writes also consume the quota.
pub struct StagingFile {
    file: Option<BufferWriter<File>>,
    path: std::path::PathBuf,
    disk: Arc<Budget>,
    charge: Option<Reservation>,
    failed: bool,
}
impl StagingFile {
    pub fn seal(&mut self) -> io::Result<()> {
        self.flush()?;
        drop(self.file.take());
        Ok(())
    }
    pub fn create(path: &Path, pool: &ScratchPool) -> io::Result<Self> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let buffers = BufferPool::new(pool.memory.clone());
        Ok(Self {
            file: Some(BufferWriter::new(file, &buffers, 64 << 10)), path: path.to_owned(),
            disk: pool.disk.clone(), charge: Some(pool.disk.reserve(0)?),
            failed: false,
        })
    }
}
impl Write for StagingFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.failed || self.file.is_none() { return Err(io::Error::other("staging file is not writable")); }
        let charge = self.disk.reserve_reclaiming(bytes.len() as u64)
            .map_err(|e| io::Error::new(e.kind(), format!("resource exhausted: staging file: {e}")))?;
        self.charge.as_mut().unwrap().absorb(charge);
        // A failed write can leave partial data, so keep its full reservation.
        if let Err(e) = self.file.as_mut().unwrap().write_all(bytes) {
            self.failed = true;
            return Err(e);
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.failed || self.file.is_none() { return Err(io::Error::other("staging file is not writable")); }
        self.file.as_mut().unwrap().flush().inspect_err(|_| self.failed = true)
    }
}
impl Drop for StagingFile {
    fn drop(&mut self) {
        drop(self.file.take());
        if let Err(e) = fs::remove_file(&self.path) {
            if e.kind() != io::ErrorKind::NotFound {
                // Do not advertise space that cleanup failed to recover.
                if let Some(charge) = self.charge.take() { std::mem::forget(charge); }
            }
        }
    }
}

#[cfg(test)]
mod staging_tests {
    use super::*;
    #[test]
    fn staged_output_creates_missing_parent_directories() {
        let dir = std::env::temp_dir().join(format!("staging-fresh-{}", std::process::id()));
        assert!(!dir.exists());
        let path = dir.join("spool/out");
        let pool = ScratchPool::new(0, 4);
        let mut output = StagingFile::create(&path, &pool).unwrap();
        output.write_all(b"rows").unwrap();
        output.seal().unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"rows");
        drop(output);
        assert!(!path.exists());
        assert_eq!(pool.disk.used(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn staged_output_shares_spool_quota_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("staging-budget-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out");
        let pool = ScratchPool::new(64 << 10, 8);
        let mut spool = SpillBuffer::new(pool.clone(), 0);
        spool.append(&dir, b"rows").unwrap();
        let mut output = StagingFile::create(&path, &pool).unwrap();
        assert!(StagingFile::create(&path, &pool).is_err());
        output.write_all(b"1234").unwrap();
        assert!(output.write_all(b"5").is_err());
        assert_eq!(pool.disk.used(), 8);
        output.flush().unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"1234");
        drop(output);
        assert!(!path.exists());
        assert_eq!(pool.disk.used(), 4);
        drop(spool);
        assert_eq!(pool.disk.used(), 0);
        assert_eq!(pool.memory.used(), 0);
        fs::remove_dir(dir).unwrap();
    }
}

#[cfg(test)]
mod hierarchy_tests {
    use super::*;
    #[test]
    fn hierarchy_rolls_back_and_tracks_shrink_merge_and_drop() {
        let root = Budget::new(20);
        let first = Budget::child(root.clone(), 12);
        let leaf = Budget::child(first.clone(), 10);
        let sibling = Budget::child(root.clone(), 20);
        let mut charge = leaf.reserve(8).unwrap();
        assert!(leaf.reserve(3).is_err());
        assert_eq!((root.used(), first.used(), leaf.used()), (8, 8, 8));
        charge.absorb(leaf.reserve(2).unwrap());
        let other = sibling.reserve(10).unwrap();
        assert!(first.reserve(1).is_err());
        assert_eq!(root.used(), 20);
        charge.shrink_to(4);
        assert_eq!((root.used(), first.used(), leaf.used()), (14, 4, 4));
        drop(charge);
        drop(other);
        assert_eq!((root.used(), first.used(), leaf.used(), sibling.used()), (0, 0, 0, 0));
    }

    #[test]
    fn concurrent_children_cannot_overrun_aggregate_limit() {
        let root = Budget::new(16);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let child = Budget::child(root.clone(), 8);
                scope.spawn(move || {
                    for _ in 0..100 {
                        if let Ok(_charge) = child.reserve(7) { assert!(child.used() <= 8); }
                    }
                });
            }
        });
        assert!(root.peak_used() <= 16);
        assert_eq!(root.used(), 0);
    }
}
