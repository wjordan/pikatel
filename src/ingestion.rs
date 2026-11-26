//! Admission accounts retained batches until their flush completes, including failed uploads.
use crate::resources::{Budget, Reservation};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct IngestLimits {
    pub memory_bytes: u64,
    pub tenant_bytes: u64,
    pub wal_bytes: u64,
    pub max_tenants: usize,
}
impl Default for IngestLimits {
    fn default() -> Self {
        Self {
            memory_bytes: 512 << 20,
            tenant_bytes: 512 << 20,
            wal_bytes: 4 << 30,
            max_tenants: 1024,
        }
    }
}

pub(crate) struct Admission {
    total: Arc<Budget>,
    limits: IngestLimits,
    tenants: Mutex<HashMap<String, Arc<Budget>>>,
    retained: Mutex<HashMap<(String, u8), Reservation>>,
}
impl Admission {
    pub fn new(limits: IngestLimits) -> Self {
        Self {
            total: Budget::new(limits.memory_bytes),
            limits,
            tenants: Mutex::new(HashMap::new()),
            retained: Mutex::new(HashMap::new()),
        }
    }
    pub fn reserve(&self, tenant: &str, bytes: u64) -> Result<Reservation, String> {
        let budget = {
            let mut tenants = self.tenants.lock().unwrap();
            if !tenants.contains_key(tenant) {
                // Idle tenants have no retained allocations; don't grow the admission table forever.
                tenants.retain(|_, b| b.used() != 0 || Arc::strong_count(b) != 1);
                if tenants.len() >= self.limits.max_tenants {
                    return Err("resource exhausted: active tenant limit".into());
                }
                tenants.insert(
                    tenant.to_owned(),
                    Budget::child(self.total.clone(), self.limits.tenant_bytes),
                );
            }
            tenants[tenant].clone()
        };
        budget
            .reserve(bytes)
            .map_err(|e| format!("resource exhausted: ingestion: {e}"))
    }
    pub fn retain(&self, tenant: &str, signal: u8, charge: Reservation) {
        let mut retained = self.retained.lock().unwrap();
        match retained.entry((tenant.to_owned(), signal)) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                entry.get_mut().absorb(charge)
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(charge);
            }
        }
    }
    pub fn detach(&self, tenant: &str, signal: u8) -> Vec<Reservation> {
        self.retained
            .lock()
            .unwrap()
            .remove(&(tenant.to_owned(), signal))
            .into_iter()
            .collect()
    }
    pub fn restore(&self, tenant: &str, signal: u8, charges: Vec<Reservation>) {
        for charge in charges {
            self.retain(tenant, signal, charge);
        }
    }
    pub fn head_bytes(&self, tenant: &str, signal: u8) -> u64 {
        self.retained
            .lock()
            .unwrap()
            .get(&(tenant.to_owned(), signal))
            .map_or(0, Reservation::bytes)
    }
    pub fn used(&self) -> u64 {
        self.total.used()
    }
}

/// Allocator size classes and page slack over a head's own byte count: on the structured-ingest
/// fixture jemalloc's active bytes were 1.1x and resident 1.2x of it.
pub(crate) fn retained(heap: u64) -> u64 {
    heap + heap / 4
}

/// What the head retains for `e`: the entry, its slot's worst case of vector doubling, the line
/// and the packed fields.
pub(crate) fn entry_bytes(e: &crate::logs::LogEntry) -> u64 {
    retained((2 * std::mem::size_of_val(e) + e.line.capacity() + e.fields.heap_bytes()) as u64)
}

/// A new head stream: its key, labels and map slot.
pub(crate) fn stream_bytes(labels: &crate::metrics::Labels) -> u64 {
    labels.iter().map(|(k, v)| 2 * (k.len() + v.len()) as u64 + 50).sum::<u64>() + 128
}

/// Reserved before the head changes, then shrunk to what `LogsStore::publish` retained. Every
/// stream counts as new, with the four-slot minimum of its entry vector; a doubling of a long
/// stream's vector can exceed it, which later batches filling those slots make up.
pub(crate) fn log_bytes(streams: &[crate::logs::StreamData]) -> u64 {
    let slots = 4 * std::mem::size_of::<crate::logs::LogEntry>() as u64;
    streams.iter().map(|s| retained(stream_bytes(&s.labels) + slots) + s.entries.iter().map(entry_bytes).sum::<u64>()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_charge_tracks_heap_the_head_retains() {
        // Structured-ingest-shaped rows: 35 fields, about 950 bytes of NDJSON each, mostly one or two per stream.
        let batch = |seed: usize| (0..500).map(|i| {
            let fields: String = (0..30).map(|f| format!(r#","field_{f}":"value-{}-{f}""#, (i * 7 + seed) % 13)).collect();
            format!(r#"{{"timestamp":"2026-11-07T20:00:{:02}Z","host":"h-{}","app":"a-{}","level":"info","message":"The XSS transmitter is down, override the haptic card {i}"{fields}}}"#,
                i % 60, i % 300, i % 4) + "\n"
        }).collect::<String>();
        let store = crate::logs::LogsStore::new(crate::storage::MemBucket::new(),
            crate::storage::EngineConfig { head_flush_bytes: 0, ..Default::default() }, 1 << 20);
        // The first batch also creates the streams; the second appends to them.
        for seed in 0..2 {
            let ndjson = batch(seed);
            let before = crate::test_alloc::live();
            let (streams, rows) = crate::logs::LogsStore::parse_ndjson_to_streams(ndjson.as_bytes()).unwrap();
            let bound = log_bytes(&streams);
            let (_, heap) = store.publish("t", streams);
            let held = (crate::test_alloc::live() - before) as u64;
            let charge = retained(heap);
            assert!(held > 400 * rows as u64, "{held}");
            assert!(charge >= held && charge <= held * 135 / 100, "charge {charge} for {held} held");
            assert!(bound >= charge && bound <= charge * 3 / 2, "bound {bound}, charge {charge}");
        }
    }
    #[test]
    fn aggregate_and_tenant_limits_follow_detached_batches() {
        let a = Admission::new(IngestLimits {
            memory_bytes: 100,
            tenant_bytes: 60,
            max_tenants: 2,
            ..Default::default()
        });
        a.retain("one", 1, a.reserve("one", 60).unwrap());
        assert!(a.reserve("one", 1).is_err());
        assert!(a.reserve("two", 41).is_err());
        a.retain("two", 1, a.reserve("two", 40).unwrap());
        let pending = a.detach("one", 1);
        assert_eq!(a.used(), 100);
        assert!(a.reserve("one", 1).is_err());
        a.restore("one", 1, pending);
        assert_eq!(a.used(), 100);
        drop(a.detach("one", 1));
        assert_eq!(a.used(), 40);
        assert!(a.reserve("three", 60).is_ok());
    }
}
