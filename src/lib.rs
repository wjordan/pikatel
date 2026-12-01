//! `pikatel`: Standalone Pure-Rust Multi-Signal Telemetry (`Metrics`, `Logs`, `Traces`)
//! and Vector (`BYOV` + `Model2Vec`) Database on Object Storage.

pub mod api_loki;
pub mod api_tempo;
pub mod bloom;
pub mod digest;
#[cfg(all(feature = "jemalloc-stats", target_os = "linux"))]
pub mod jemalloc_stats;
pub mod cache;
pub mod disk_cache;
pub mod logs;
pub mod ingestion;
mod ingest_pb;
pub mod fleet;
pub mod log_fields;
pub mod mem_gauges;
mod log_wal;
pub mod metrics;
pub mod text;
pub mod remote_write;
pub mod resources;
pub mod promql;
mod promql_batch;
mod query_parallel;
pub mod server;
pub mod sql;
pub mod sql_addon;
#[cfg(feature = "sql-datafusion")]
mod datafusion_sql;
pub mod storage;
pub mod traces;
mod otlp;
pub mod vectors;

mod mcp;

/// Test builds count each thread's live heap bytes, so a test can compare a size estimate
/// with what the allocator actually holds.
#[cfg(test)]
pub(crate) mod test_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    thread_local! { static LIVE: Cell<isize> = const { Cell::new(0) }; }
    fn add(n: isize) { let _ = LIVE.try_with(|c| c.set(c.get() + n)); }
    /// Bytes allocated minus bytes freed by this thread so far.
    pub(crate) fn live() -> isize { LIVE.with(Cell::get) }
    struct Counting;
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 { add(l.size() as isize); unsafe { System.alloc(l) } }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) { add(-(l.size() as isize)); unsafe { System.dealloc(p, l) } }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            add(n as isize - l.size() as isize);
            unsafe { System.realloc(p, l, n) }
        }
    }
    #[global_allocator]
    static COUNTING: Counting = Counting;
}

/// Keeps query-sized buffers inside the heap. glibc serves allocations above 128 KiB with a
/// fresh mmap and unmaps them on free, so every scan page-faults its result in again (a
/// multi-object full scan measured 85 ms against 50 ms with the buffers retained). Call once
/// at process start, before other threads exist; a no-op elsewhere.
pub fn configure_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 64 << 20);
        libc::mallopt(libc::M_TRIM_THRESHOLD, 256 << 20);
    }
}

mod varint;
mod compression;
