//! A bounded encoder pool retains scratch/hints without serializing independent flushes.
use super::{MetricsEncodeStats, MetricsEncoder, MetricsWriteOptions, SeriesData};
use std::sync::{Condvar, Mutex};

struct State {
    options: MetricsWriteOptions,
    generation: u64,
    active: usize,
    idle: Vec<MetricsEncoder>,
    totals: MetricsEncodeStats,
}

pub(super) struct EncoderPool {
    state: Mutex<State>,
    ready: Condvar,
    limit: usize,
}

impl EncoderPool {
    pub(super) fn new() -> Self {
        Self::with_limit(std::thread::available_parallelism().map_or(1, usize::from).min(4))
    }

    fn with_limit(limit: usize) -> Self {
        Self {
            state: Mutex::new(State { options: MetricsWriteOptions::default(), generation: 0,
                active: 0, idle: Vec::new(), totals: MetricsEncodeStats::default() }),
            ready: Condvar::new(),
            limit: limit.max(1),
        }
    }

    /// Leased writes finish with their original options. Later leases use the new generation.
    pub(super) fn configure(&self, options: MetricsWriteOptions) -> Result<(), String> {
        if options.cached_series > 1 << 20 { return Err("metrics hint cache exceeds limit".into()); }
        let mut state = self.state.lock().map_err(|_| "metrics encoder pool poisoned")?;
        let generation = state.generation.checked_add(1).ok_or("metrics encoder generation exhausted")?;
        let old = std::mem::take(&mut state.idle);
        state.options = options;
        state.generation = generation;
        state.totals.cached_series = 0;
        drop(state);
        self.ready.notify_all();
        drop(old);
        Ok(())
    }

    pub(super) fn encode(&self, namespace: &str, series: &[SeriesData]) -> Result<Vec<u8>, String> {
        self.lease()?.run(|encoder| encoder.encode_for_namespace(namespace, series))
    }

    /// Runs `work` with a leased encoder; a failed run retires the encoder.
    pub(super) fn with_encoder<T>(&self, work: impl FnOnce(&mut MetricsEncoder) -> Result<T, String>) -> Result<T, String> {
        self.lease()?.run(work)
    }

    /// Work counters are cumulative across configurations. Cache count covers idle encoders;
    /// active encoders publish their updated counters/cache count when their lease returns.
    pub(super) fn stats(&self) -> MetricsEncodeStats {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).totals.clone()
    }

    fn lease(&self) -> Result<Lease<'_>, String> {
        let mut state = self.state.lock().map_err(|_| "metrics encoder pool poisoned")?;
        loop {
            if let Some(encoder) = state.idle.pop() {
                state.active += 1;
                state.totals.cached_series = state.idle.iter().map(|e| e.stats().cached_series).sum();
                let before = encoder.stats();
                return Ok(Lease { pool: self, generation: state.generation, encoder: Some(encoder), before, healthy: true });
            }
            if state.active < self.limit {
                state.active += 1;
                let generation = state.generation;
                let options = state.options.clone();
                drop(state);
                // The permit exists before allocation, so constructor errors/panics release it.
                let mut lease = Lease { pool: self, generation, encoder: None,
                    before: MetricsEncodeStats::default(), healthy: true };
                lease.encoder = Some(MetricsEncoder::new(options)?);
                return Ok(lease);
            }
            state = self.ready.wait(state).map_err(|_| "metrics encoder pool poisoned")?;
        }
    }
}

struct Lease<'a> {
    pool: &'a EncoderPool,
    generation: u64,
    encoder: Option<MetricsEncoder>,
    before: MetricsEncodeStats,
    healthy: bool,
}

impl Lease<'_> {
    fn run<T>(&mut self, encode: impl FnOnce(&mut MetricsEncoder) -> Result<T, String>) -> Result<T, String> {
        self.healthy = false;
        let result = encode(self.encoder.as_mut().ok_or("metrics encoder lease is empty")?);
        self.healthy = result.is_ok();
        result
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut encoder = self.encoder.take();
        let after = encoder.as_ref().map(MetricsEncoder::stats).unwrap_or_default();
        // Cleanup must release permits even while unwinding or after unrelated state poisoning.
        let mut state = self.pool.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active = state.active.saturating_sub(1);
        add_delta(&mut state.totals, &self.before, &after);
        if self.healthy && !std::thread::panicking() && self.generation == state.generation {
            if let Some(encoder) = encoder.take() { state.idle.push(encoder); }
        }
        state.totals.cached_series = state.idle.iter().map(|e| e.stats().cached_series).sum();
        drop(state);
        self.pool.ready.notify_one();
        drop(encoder);
    }
}

fn add_delta(total: &mut MetricsEncodeStats, before: &MetricsEncodeStats, after: &MetricsEncodeStats) {
    macro_rules! add {
        ($($field:ident),* $(,)?) => { $(
            total.$field = total.$field.saturating_add(after.$field.saturating_sub(before.$field));
        )* };
    }
    add!(objects, hint_hits, groups, grouped_series, saved_group_bytes,
        chunk_share_candidates, shared_chunks, saved_shared_bytes, indexed_grid_chunks, saved_grid_bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{decode_metrics, Sample};
    use std::sync::{Arc, Barrier};

    fn fixture() -> Vec<SeriesData> {
        vec![SeriesData { labels: vec![("__name__".into(), "temperature".into())],
            samples: (0..120).map(|i| Sample { t: i * 15000, v: (20001 + i % 7) as f64 / 1000. }).collect() }]
    }

    #[test]
    fn structural_work_counters_survive_reconfiguration() {
        let pool = EncoderPool::with_limit(1);
        let rows: Vec<_> = (0..2).map(|i| SeriesData {
            labels: vec![("instance".into(), i.to_string())],
            samples: (0..64).map(|t| Sample { t, v: 1. }).collect(),
        }).collect();
        pool.encode("tenant", &rows).unwrap();
        let first = pool.stats();
        assert_eq!(first.shared_chunks, 1);
        assert!(first.saved_shared_bytes > 0);
        pool.configure(MetricsWriteOptions::default()).unwrap();
        pool.encode("tenant", &rows).unwrap();
        let after = pool.stats();
        assert_eq!(after.shared_chunks, first.shared_chunks * 2);
        assert_eq!(after.saved_shared_bytes, first.saved_shared_bytes * 2);
    }

    #[test]
    fn concurrent_leases_reuse_contexts_and_sum_deltas_once() {
        let pool = Arc::new(EncoderPool::with_limit(2));
        let acquired = Arc::new(Barrier::new(3));
        let release = Arc::new(Barrier::new(3));
        let workers: Vec<_> = (0..2).map(|_| {
            let (pool, acquired, release) = (pool.clone(), acquired.clone(), release.clone());
            std::thread::spawn(move || {
                let mut lease = pool.lease().unwrap();
                acquired.wait();
                release.wait();
                let bytes = lease.run(|e| e.encode_for_namespace("tenant", &fixture())).unwrap();
                assert_eq!(decode_metrics(&bytes).unwrap(), fixture());
            })
        }).collect();
        acquired.wait();
        assert_eq!(pool.state.lock().unwrap().active, 2);
        release.wait();
        for worker in workers { worker.join().unwrap(); }
        assert_eq!(pool.stats().objects, 2);
        assert_eq!(pool.stats().cached_series, 2);
        pool.encode("tenant", &fixture()).unwrap();
        assert_eq!(pool.stats().objects, 3);
        assert_eq!(pool.stats().hint_hits, 1);
        assert_eq!(pool.state.lock().unwrap().idle.len(), 2);
    }

    #[test]
    fn configuration_drops_old_generation_without_resetting_totals() {
        let pool = EncoderPool::with_limit(1);
        let mut old = pool.lease().unwrap();
        pool.configure(MetricsWriteOptions { cached_series: 0, histogram_groups: false }).unwrap();
        assert_eq!(old.encoder.as_ref().unwrap().options.cached_series, 4096);
        assert!(old.encoder.as_ref().unwrap().options.histogram_groups);
        let bytes = old.run(|e| e.encode(&fixture())).unwrap();
        assert_eq!(decode_metrics(&bytes).unwrap(), fixture());
        drop(old);
        assert!(pool.state.lock().unwrap().idle.is_empty());
        let bytes = pool.encode("tenant", &fixture()).unwrap();
        assert_eq!(decode_metrics(&bytes).unwrap(), fixture());
        assert_eq!(pool.stats().cached_series, 0);
        assert_eq!(pool.stats().objects, 2);
        assert!(pool.configure(MetricsWriteOptions { cached_series: (1 << 20) + 1, ..Default::default() }).is_err());
        let mut current = pool.lease().unwrap();
        assert_eq!(current.encoder.as_ref().unwrap().options.cached_series, 0);
        assert!(!current.encoder.as_ref().unwrap().options.histogram_groups);
        current.run(|e| e.encode(&fixture())).unwrap();
        drop(current);
        assert_eq!(pool.stats().objects, 3);
    }

    #[test]
    fn errors_and_panics_return_capacity_without_reusing_partial_state() {
        let pool = EncoderPool::with_limit(1);
        let failure = pool.lease().unwrap().run(|_| Err::<Vec<u8>, String>("injected encode error".into()));
        assert!(failure.is_err());
        assert_eq!(pool.state.lock().unwrap().active, 0);
        assert!(pool.state.lock().unwrap().idle.is_empty());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.lease().unwrap().run(|_| -> Result<Vec<u8>, String> { panic!("injected encode panic") }).unwrap();
        })).is_err());
        assert_eq!(pool.state.lock().unwrap().active, 0);
        assert!(pool.state.lock().unwrap().idle.is_empty());
        pool.encode("tenant", &fixture()).unwrap();
        assert_eq!(pool.stats().objects, 1);
    }

    #[test]
    fn a_waiting_writer_observes_configuration_before_its_lease() {
        let pool = Arc::new(EncoderPool::with_limit(1));
        let held = pool.lease().unwrap();
        let waiting = pool.clone();
        let worker = std::thread::spawn(move || {
            let mut lease = waiting.lease().unwrap();
            assert_eq!(lease.encoder.as_ref().unwrap().options.cached_series, 0);
            assert!(!lease.encoder.as_ref().unwrap().options.histogram_groups);
            lease.run(|e| e.encode_for_namespace("tenant", &fixture())).unwrap()
        });
        pool.configure(MetricsWriteOptions { cached_series: 0, histogram_groups: false }).unwrap();
        drop(held);
        let bytes = worker.join().unwrap();
        assert_eq!(decode_metrics(&bytes).unwrap(), fixture());
        assert_eq!(pool.stats().cached_series, 0);
        assert_eq!(pool.stats().objects, 1);
        assert_eq!(pool.state.lock().unwrap().active, 0);
    }
}
