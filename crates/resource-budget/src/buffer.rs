//! Allocation ownership for runtime byte buffers. Operators cannot grow these
//! buffers without returning to the pool for admission.
//!
//! Contract:
//! - Pool admission precedes allocation; the owner carries its capacity charge.
//! - Borrowing exposes only initialized bytes. Mutation cannot grow capacity.
//! - Moving transfers ownership without copying payload bytes.
//! - Reclamation policy belongs to admission, never to allocation/drop callbacks.
use super::{Budget, Reservation};
use std::{io, sync::Arc};

#[derive(Clone)]
pub struct BufferPool { budget: Arc<Budget> }
impl BufferPool {
    pub fn new(budget: Arc<Budget>) -> Self { Self { budget } }
    /// Admit a phase's complete workspace before allocating any of its buffers.
    pub fn workspace(&self, bytes: usize) -> io::Result<Workspace> {
        Ok(Workspace { charge: self.budget.reserve(bytes as u64)? })
    }
    pub fn allocate(&self, capacity: usize) -> io::Result<OwnedBuffer> {
        self.workspace(capacity)?.allocate(capacity)
    }
    pub(crate) fn allocate_reclaiming(&self, capacity: usize) -> io::Result<OwnedBuffer> {
        Workspace { charge: self.budget.reserve_reclaiming(capacity as u64)? }.allocate(capacity)
    }
}

/// One-shot admission for a set of buffers. Allocations consume the grant without
/// reserving again. Each buffer owns its portion; dropping this grant releases
/// only unused capacity, even when buffers outlive the operation that built them.
/// Keep and reuse the buffers for the phase; dropping one releases its capacity
/// to the parent pool rather than replenishing this grant.
pub struct Workspace { charge: Reservation }
impl Workspace {
    pub fn remaining(&self) -> u64 { self.charge.bytes() }
    pub fn allocate(&mut self, capacity: usize) -> io::Result<OwnedBuffer> {
        if capacity as u64 > self.remaining() {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "workspace capacity exceeded"));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(capacity).map_err(|e| io::Error::other(e.to_string()))?;
        let charge = self.charge.split(bytes.capacity() as u64)?;
        Ok(OwnedBuffer { bytes, _charge: charge })
    }
}

/// Capacity and its reservation move together. Mutable access never exposes Vec.
pub struct OwnedBuffer { bytes: Vec<u8>, _charge: Reservation }
impl OwnedBuffer {
    pub fn capacity(&self) -> usize { self.bytes.capacity() }
    pub fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() > self.capacity() - self.bytes.len() {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "buffer capacity exceeded"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
    pub fn resize_zeroed(&mut self, len: usize) -> io::Result<()> {
        if len > self.capacity() { return Err(io::Error::new(io::ErrorKind::WouldBlock, "buffer capacity exceeded")); }
        self.bytes.resize(len, 0);
        Ok(())
    }
    /// Only compatibility APIs returning caller-owned Vecs may detach accounting.
    pub(crate) fn into_untracked_vec(self) -> Vec<u8> { self.bytes }
}
impl std::ops::Deref for OwnedBuffer { type Target = [u8]; fn deref(&self) -> &[u8] { &self.bytes } }
impl std::ops::DerefMut for OwnedBuffer { fn deref_mut(&mut self) -> &mut [u8] { &mut self.bytes } }

/// Buffered writes backed by admitted storage. Callers must explicitly flush;
/// dropping a cancelled task never retries partial output.
pub(crate) struct BufferWriter<W> {
    inner: W,
    buffer: OwnedBuffer,
    failed: bool,
}
impl<W: io::Write> BufferWriter<W> {
    pub(crate) fn new(inner: W, pool: &BufferPool, capacity: usize) -> Self {
        let buffer = pool.allocate(capacity).unwrap_or_else(|_| pool.allocate(0).expect("zero reservation"));
        Self { inner, buffer, failed: false }
    }
    fn check(&self) -> io::Result<()> {
        if self.failed { Err(io::Error::other("buffered writer previously failed")) } else { Ok(()) }
    }
    fn drain(&mut self) -> io::Result<()> {
        self.check()?;
        if let Err(error) = self.inner.write_all(&self.buffer) {
            self.failed = true;
            return Err(error);
        }
        self.buffer.resize_zeroed(0)
    }
    pub(crate) fn get_ref(&self) -> &W { &self.inner }
    pub(crate) fn get_mut(&mut self) -> &mut W { &mut self.inner }
}
impl<W: io::Write> io::Write for BufferWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.check()?;
        if bytes.len() > self.buffer.capacity() - self.buffer.len() { self.drain()?; }
        if bytes.len() >= self.buffer.capacity() {
            if let Err(error) = self.inner.write_all(bytes) {
                self.failed = true;
                return Err(error);
            }
        } else { self.buffer.append(bytes)?; }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.drain()?;
        self.inner.flush().inspect_err(|_| self.failed = true)
    }
}
impl<W: io::Write + io::Seek> io::Seek for BufferWriter<W> {
    fn seek(&mut self, position: io::SeekFrom) -> io::Result<u64> {
        io::Write::flush(self)?;
        self.inner.seek(position).inspect_err(|_| self.failed = true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admitted_workspace_survives_concurrent_pressure_and_failed_allocations() {
        let budget = Budget::new(128);
        let pool = BufferPool::new(budget.clone());
        let mut workspace = pool.workspace(96).unwrap();
        let ready = std::sync::Barrier::new(2);
        let done = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _competitor = pool.allocate(32).unwrap();
                ready.wait();
                done.wait();
            });
            ready.wait();
            assert!(pool.allocate(1).is_err());
            assert!(workspace.allocate(usize::MAX).is_err());
            assert_eq!(workspace.remaining(), 96);
            let a = workspace.allocate(64).unwrap();
            assert!(workspace.allocate(33).is_err());
            assert_eq!(workspace.remaining(), 32);
            let b = workspace.allocate(32).unwrap();
            assert_eq!(budget.used(), 128);
            drop((a, b));
            done.wait();
        });
        drop(workspace);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn writer_coalesces_and_falls_back_without_detached_reservations() {
        use std::io::Write;
        let budget = Budget::new(8);
        let pool = BufferPool::new(budget.clone());
        let mut writer = BufferWriter::new(Vec::new(), &pool, 8);
        writer.write_all(b"abc").unwrap();
        writer.write_all(b"def").unwrap();
        assert!(writer.get_ref().is_empty());
        assert_eq!(budget.used(), 8);
        writer.write_all(b"12345678").unwrap();
        assert_eq!(writer.get_ref(), b"abcdef12345678");
        drop(writer);
        assert_eq!(budget.used(), 0);
        let pool = BufferPool::new(Budget::new(0));
        let mut direct = BufferWriter::new(Vec::new(), &pool, 8);
        direct.write_all(b"direct").unwrap();
        assert_eq!(direct.get_ref(), b"direct");
    }

    #[test]
    fn writer_never_replays_partially_written_buffers() {
        use std::io::Write;
        struct Partial { bytes: Vec<u8> }
        impl Write for Partial {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if !self.bytes.is_empty() { return Err(io::Error::other("injected disk failure")); }
                let n = bytes.len().min(2);
                self.bytes.extend_from_slice(&bytes[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let budget = Budget::new(8);
        let mut writer = BufferWriter::new(Partial { bytes: Vec::new() }, &BufferPool::new(budget.clone()), 8);
        writer.write_all(b"abcdef").unwrap();
        assert!(writer.flush().is_err());
        assert_eq!(writer.get_ref().bytes, b"ab");
        assert!(writer.flush().is_err());
        assert!(writer.write_all(b"more").is_err());
        assert_eq!(writer.get_ref().bytes, b"ab");
        drop(writer);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn capacity_is_enforced_without_implicit_allocation() {
        let budget = Budget::new(4);
        let pool = BufferPool::new(budget.clone());
        let mut bytes = pool.allocate(4).unwrap();
        bytes.append(b"abcd").unwrap();
        assert!(bytes.append(b"e").is_err());
        assert!(bytes.resize_zeroed(5).is_err());
        assert!(pool.allocate(1).is_err());
        assert_eq!(&*bytes, b"abcd");
        assert_eq!(budget.used(), 4);
        drop(bytes);
        assert_eq!(budget.used(), 0);
    }
}
