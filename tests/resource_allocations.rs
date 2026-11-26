//! Independent allocation checks for the buffer ownership layer. This allocator
//! belongs only to this test binary; production and the host application are untouched.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use pikatel::resources::{Budget, BufferPool, MemoryBuffer, ScratchPool, SpillBuffer};

#[derive(Clone, Copy, Default, Debug)]
struct Stats { live: isize, peak: usize, largest: usize, allocations: usize }
thread_local! { static TRACE: Cell<Option<Stats>> = const { Cell::new(None) }; }
fn record(add: usize, remove: usize) {
    let _ = TRACE.try_with(|trace| {
        if let Some(mut stats) = trace.get() {
            stats.live += add as isize;
            stats.peak = stats.peak.max(stats.live.max(0) as usize);
            stats.live -= remove as isize;
            stats.largest = stats.largest.max(add);
            stats.allocations += usize::from(add != 0);
            trace.set(Some(stats));
        }
    });
}
struct CountingAllocator;
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() { record(layout.size(), 0); }
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() { record(layout.size(), 0); }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        record(0, layout.size());
    }
    unsafe fn realloc(&self, pointer: *mut u8, old: Layout, size: usize) -> *mut u8 {
        // Force overlapping old/new allocations so in-place system realloc cannot
        // conceal a missing growth reservation.
        let layout = Layout::from_size_align(size, old.align()).unwrap();
        let replacement = unsafe { System.alloc(layout) };
        if !replacement.is_null() {
            record(size, 0);
            unsafe { std::ptr::copy_nonoverlapping(pointer, replacement, old.size().min(size)); }
            unsafe { System.dealloc(pointer, old) };
            record(0, old.size());
        }
        replacement
    }
}
fn measure(run: impl FnOnce()) -> Stats {
    struct Stop;
    impl Drop for Stop { fn drop(&mut self) { TRACE.with(|t| t.set(None)); } }
    TRACE.with(|t| { assert!(t.get().is_none()); t.set(Some(Stats::default())); });
    let stop = Stop;
    run();
    let stats = TRACE.with(|t| t.get().unwrap());
    drop(stop);
    stats
}

#[test]
fn warm_metrics_reads_do_not_copy_manifest_blooms() {
    use pikatel::metrics::{LabelMatcher, MetricsStore, Sample, SeriesData};
    use pikatel::storage::{EngineConfig, MemBucket};
    let store = MetricsStore::new(MemBucket::new(), EngineConfig {
        bloom_floor_bits: 1 << 23, manifest_interval: 0, ..Default::default()
    }, 4 << 20);
    store.append("t", &[SeriesData {
        labels: vec![("job".into(), "api".into())], samples: vec![Sample { t: 1, v: 2.0 }],
    }]);
    store.flush("t").unwrap();
    assert!(store.engine().list_objects("t").unwrap()[0].bloom.len() >= 1 << 20);
    let matcher = [LabelMatcher::eq("job", "api")];
    drop(store.select("t", 0, 2, &matcher).unwrap());
    let stats = measure(|| {
        let result = store.select("t", 0, 2, &matcher).unwrap();
        assert_eq!(result[0].samples[0].v, 2.0);
    });
    assert!(stats.largest < 16 << 10, "{stats:?}");
    assert!(stats.peak < 64 << 10, "{stats:?}");
}

#[test]
fn metrics_index_rejects_prefix_expansion_before_allocating_it() {
    use pikatel::metrics::{MetricsEncoder, Sample, SeriesData, TsmIndex, decode_metrics_footer};
    let prefix = "x".repeat(8192);
    let source: Vec<_> = (0..64).map(|i| SeriesData {
        labels: vec![("id".into(), format!("{prefix}{i:04}"))], samples: vec![Sample { t: 0, v: 1.0 }],
    }).collect();
    let data = MetricsEncoder::new(Default::default()).unwrap().encode(&source).unwrap();
    let (off, len) = decode_metrics_footer(&data, data.len() as u64).unwrap();
    let index = &data[off as usize..(off + len) as usize];
    let budget = Budget::new(256 << 10);
    let stats = measure(|| {
        let mut held = Vec::new();
        let error = TsmIndex::from_bytes_reserved(index, &mut |bytes| {
            held.push(budget.reserve(bytes as u64).map_err(|e| e.to_string())?);
            Ok(())
        }).unwrap_err();
        assert!(error.contains("resource budget exhausted"));
    });
    assert!(stats.largest < budget.limit() as usize, "{stats:?}");
    assert!(stats.peak < budget.limit() as usize, "{stats:?}");
    assert_eq!(stats.live, 0);
    assert_eq!(budget.used(), 0);
}

#[test]
fn metrics_index_construction_charge_covers_decoded_structures() {
    use pikatel::metrics::{MetricsEncoder, Sample, SeriesData, TsmIndex, decode_metrics_footer};
    let source: Vec<_> = (0..512).map(|i| {
        let mut labels = vec![("id".into(), format!("{i:04}")), ("zone".into(), format!("{}", i % 8))];
        if i % 3 == 0 { labels.push(("optional".into(), "yes".into())); }
        SeriesData { labels, samples: (0..60).map(|j| Sample { t: j * 15_000, v: (i + j) as f64 }).collect() }
    }).collect();
    let data = MetricsEncoder::new(Default::default()).unwrap().encode(&source).unwrap();
    let (off, len) = decode_metrics_footer(&data, data.len() as u64).unwrap();
    let budget = Budget::new(1 << 20);
    let stats = measure(|| {
        let mut charge = Vec::new();
        let index = TsmIndex::from_bytes_reserved(&data[off as usize..(off + len) as usize], &mut |bytes| {
            charge.push(budget.reserve(bytes as u64).map_err(|e| e.to_string())?);
            Ok(())
        }).unwrap();
        assert_eq!(index.series_len(), source.len());
    });
    assert!(stats.peak as u64 <= budget.peak_used(), "{stats:?}, admitted {}", budget.peak_used());
    assert_eq!(stats.live, 0);
    assert_eq!(budget.used(), 0);
}

#[test]
fn request_growth_covers_real_overlapping_allocations() {
    let budget = Budget::new(16384);
    let stats = measure(|| {
        let mut buffer = MemoryBuffer::new(budget.clone());
        buffer.resize_zeroed(4096).unwrap();
        buffer.append(&[7; 4096]).unwrap();
        assert_eq!(buffer.len(), 8192);
        drop(buffer);
    });
    assert_eq!(stats.peak, 4096 + 8192);
    assert_eq!(stats.peak as u64, budget.peak_used());
    assert_eq!(stats.live, 0);
    assert_eq!(budget.used(), 0);
}

#[test]
fn instant_metrics_queries_do_not_copy_the_lookback_history() {
    use pikatel::metrics::{MetricsStore, Sample, SeriesData};
    use pikatel::storage::{EngineConfig, MemBucket};
    let store = MetricsStore::new(MemBucket::new(), EngineConfig { read_peers: false, ..Default::default() }, 1 << 20);
    let rows: Vec<_> = (0..32).map(|i| SeriesData {
        labels: vec![("__name__".into(), "up".into()), ("id".into(), i.to_string())],
        samples: (0..1024).map(|t| Sample { t, v: 1. }).collect(),
    }).collect();
    store.append("t", &rows);
    let query = pikatel::promql::parse("count(up)").unwrap();
    drop(pikatel::promql::eval_range(&store, "t", &query, 1024, 1024, 1).unwrap());
    let stats = measure(|| {
        let result = pikatel::promql::eval_range(&store, "t", &query, 1024, 1024, 1).unwrap();
        assert_eq!(result[0].1, vec![(1024, 32.)]);
    });
    assert!(stats.peak < 64 << 10, "instant selection copied history: {stats:?}");
    assert_eq!(stats.live, 0);
}

#[test]
fn rejected_admission_never_allocates_requested_payload() {
    let budget = Budget::new(4096);
    let pool = BufferPool::new(budget.clone());
    let held = pool.allocate(4096).unwrap();
    let stats = measure(|| { assert!(pool.allocate(8192).is_err()); });
    // Errors have small control allocations; the rejected payload must not exist.
    assert!(stats.largest < 8192);
    assert_eq!(stats.live, 0);
    assert_eq!(budget.used(), 4096);
    drop(held);
    assert_eq!(budget.used(), 0);
}

#[test]
fn workspace_allocates_after_competitors_fill_the_parent_pool() {
    let budget = Budget::new(12288);
    let pool = BufferPool::new(budget.clone());
    let mut workspace = pool.workspace(8192).unwrap();
    let competitor = pool.allocate(4096).unwrap();
    assert_eq!(budget.used(), budget.limit());
    let stats = measure(|| {
        let mut input = workspace.allocate(4096).unwrap();
        let mut output = workspace.allocate(4096).unwrap();
        input.append(b"record").unwrap();
        output.append(&input).unwrap();
        assert_eq!(&*output, b"record");
        assert_eq!(workspace.remaining(), 0);
        drop(workspace);
        assert_eq!(budget.used(), 12288);
        drop(input);
        assert_eq!(budget.used(), 8192);
        drop(output);
    });
    assert_eq!(stats.allocations, 2);
    assert_eq!(stats.peak, 8192);
    assert_eq!(stats.live, 0);
    assert_eq!(budget.used(), 4096);
    drop(competitor);
    assert_eq!(budget.used(), 0);
}

#[test]
fn dropping_workspace_releases_unused_capacity_without_detaching_buffers() {
    let budget = Budget::new(8192);
    let pool = BufferPool::new(budget.clone());
    let mut survivor = None;
    let stats = measure(|| {
        let mut workspace = pool.workspace(8192).unwrap();
        let a = workspace.allocate(2048).unwrap();
        survivor = Some(workspace.allocate(4096).unwrap());
        assert_eq!(workspace.remaining(), 2048);
        assert_eq!(budget.used(), 8192);
        drop(workspace);
        assert_eq!(budget.used(), 6144);
        drop(a);
    });
    assert_eq!(stats.allocations, 2);
    assert_eq!(stats.peak, 6144);
    assert_eq!(stats.live, 4096);
    assert_eq!(budget.used(), 4096);
    drop(survivor);
    assert_eq!(budget.used(), 0);
}

#[test]
fn spill_chunks_cover_payload_and_container_allocations() {
    let pool = ScratchPool::new(128 << 10, 0);
    let dir = std::env::temp_dir();
    let mut spill = SpillBuffer::new(pool.clone(), 64 << 10);
    let stats = measure(|| {
        spill.append(&dir, b"first").unwrap();
        let allocations = TRACE.with(|t| t.get().unwrap().allocations);
        for _ in 0..100 { spill.append(&dir, b"more").unwrap(); }
        assert_eq!(TRACE.with(|t| t.get().unwrap().allocations), allocations);
        assert_eq!(TRACE.with(|t| t.get().unwrap().live), pool.memory.used() as isize);
        drop(spill);
    });
    assert_eq!(stats.live, 0);
    assert_eq!(stats.peak as u64, pool.memory.peak_used());
    assert_eq!(pool.memory.used(), 0);
}

#[test]
fn disk_spill_retains_only_its_owned_write_buffer() {
    let pool = ScratchPool::new(64 << 10, 256 << 10);
    let dir = std::env::temp_dir();
    let input = vec![3; 128 << 10];
    let mut spill = SpillBuffer::new(pool.clone(), 0);
    let stats = measure(|| {
        spill.append(&dir, &input).unwrap();
        assert!(spill.is_spilled());
        assert_eq!(pool.disk.used(), input.len() as u64);
        assert_eq!(TRACE.with(|t| t.get().unwrap().live), pool.memory.used() as isize);
        assert_eq!(pool.memory.used(), 64 << 10);
        assert_eq!(spill.copy_to(&mut std::io::sink()).unwrap(), input.len() as u64);
        drop(spill);
    });
    assert_eq!(stats.live, 0);
    assert!(stats.largest <= 64 << 10, "disk spill must not copy the whole input");
    assert_eq!(pool.disk.used(), 0);
}
