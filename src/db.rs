//! Multi-signal database, WAL recovery and background maintenance.

use crate::logs::{LogsStore, StreamData};
use crate::metrics::{MetricsStore, SeriesData, decode_metrics_budgeted};
use crate::storage::{EngineConfig, ObjMeta, ObjectStore, SegmentedWal, StoreError};
use crate::traces::{Span, TracesStore, entry_to_span};
use crate::vectors::VectorStore;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

pub const WAL_TAG_METRICS: u8 = 1;
pub const WAL_TAG_LOGS: u8 = 2;
pub const WAL_TAG_TRACES: u8 = 3;

/// Independently scheduled flush and maintenance workers, interrupted immediately on stop.
pub struct BackgroundWorker {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl BackgroundWorker {
    pub fn stop(&self) {
        *self.stop.0.lock().unwrap() = true;
        self.stop.1.notify_all();
        for handle in self.handles.lock().unwrap().drain(..) { let _ = handle.join(); }
    }
}

impl Drop for BackgroundWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Unified multi-signal database combining `MetricsStore`, `LogsStore`, `TracesStore`, and `VectorStore`,
/// with optional segmented WAL durability and background maintenance.
pub struct UnifiedDb {
    pub metrics: Arc<MetricsStore>,
    pub logs: Arc<LogsStore>,
    pub traces: Arc<TracesStore>,
    pub vectors: Arc<VectorStore>,
    #[cfg(feature = "sql-datafusion")]
    pub(crate) datafusion_runtime: Arc<std::sync::OnceLock<Result<Arc<crate::datafusion_sql::SqlRuntime>, String>>>,
    wal: Option<Arc<SegmentedWal>>,
    resources: Arc<crate::resources::RuntimeResources>,
    /// Writers share the gate across WAL append and head publication; `flush_all` takes it
    /// exclusively only to cut the WAL and detach heads, so each record is either in a
    /// detached head or in a segment at or above the cut.
    checkpoint_gate: Arc<RwLock<()>>,
    /// Serializes `flush_all` cycles: a later cut must not delete an earlier cycle's records.
    flush_cycle: Mutex<()>,
    detached: Arc<DetachedFlushes>,
    admission: Arc<crate::ingestion::Admission>,
    _view_charges: Vec<crate::resources::Reservation>,
}

/// Flushes that detach a head outside `flush_all` (size-triggered or explicit) and persist
/// it without the gate. A cut waits for the ones it predates before deleting segments.
#[derive(Default)]
struct DetachedFlushes { state: Mutex<DetachedState>, changed: Condvar }

#[derive(Default)]
struct DetachedState { slots: usize, epoch: u64, before_cut: usize, after_cut: usize, finished: u64, failed: HashSet<String> }

/// Bounds detached heads held in memory; further size-triggered writers wait.
const MAX_DETACHED_FLUSHES: usize = 2;

/// How long a writer to a full head waits for the flush ahead of it before admission alone
/// bounds the head.
const HEAD_STALL_MAX: std::time::Duration = std::time::Duration::from_secs(10);

impl DetachedFlushes {
    fn reserve(&self) {
        let mut s = self.state.lock().unwrap();
        while s.slots >= MAX_DETACHED_FLUSHES { s = self.changed.wait(s).unwrap(); }
        s.slots += 1;
    }
    fn try_reserve(&self) -> bool {
        let mut s = self.state.lock().unwrap();
        if s.slots >= MAX_DETACHED_FLUSHES { return false; }
        s.slots += 1;
        true
    }
    fn unreserve(&self) {
        self.state.lock().unwrap().slots -= 1;
        self.changed.notify_all();
    }
    /// Called under the shared gate, so it orders strictly before or after any cut.
    fn start(&self) -> u64 {
        let mut s = self.state.lock().unwrap();
        s.after_cut += 1;
        s.epoch
    }
    fn finish(&self, tenant: &str, epoch: u64, ok: bool) {
        let mut s = self.state.lock().unwrap();
        s.slots -= 1;
        if epoch < s.epoch { s.before_cut -= 1 } else { s.after_cut -= 1 }
        // A failure merged its rows back into a live head, possibly after the cut looked idle.
        if !ok { s.failed.insert(tenant.to_owned()); }
        s.finished += 1;
        drop(s);
        self.changed.notify_all();
    }
    fn finished(&self) -> u64 {
        self.state.lock().unwrap().finished
    }
    /// Waits until a flush finishes after `seen` was read; false on reaching `until`.
    fn wait_finish(&self, seen: u64, until: std::time::Instant) -> bool {
        let s = self.state.lock().unwrap();
        let left = until.saturating_duration_since(std::time::Instant::now());
        !self.changed.wait_timeout_while(s, left, |s| s.finished == seen).unwrap().1.timed_out()
    }
    /// Called under the exclusive gate.
    fn cut(&self) {
        let mut s = self.state.lock().unwrap();
        s.epoch += 1;
        s.before_cut += std::mem::take(&mut s.after_cut);
        s.failed.clear();
    }
    /// Waits for flushes that predate the cut; returns the tenants whose flushes failed since it.
    fn drain(&self) -> HashSet<String> {
        let mut s = self.state.lock().unwrap();
        while s.before_cut > 0 { s = self.changed.wait(s).unwrap(); }
        s.failed.clone()
    }
}

/// Reports a tracked flush's outcome even if persisting panics.
struct TrackedFlush { flushes: Arc<DetachedFlushes>, tenant: String, epoch: u64, ok: bool }
impl Drop for TrackedFlush {
    fn drop(&mut self) { self.flushes.finish(&self.tenant, self.epoch, self.ok); }
}

/// Bounds retries for heads deferred behind uploads or restored by failed uploads.
const FLUSH_ATTEMPTS: usize = 3;

impl UnifiedDb {
    pub fn new(
        bucket: Arc<dyn ObjectStore>,
        vector_dir: impl AsRef<Path>,
        owner: &str,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        let base_cfg = EngineConfig {
            owner: owner.to_string(),
            ..Default::default()
        };
        Self::new_with_base_config(bucket, vector_dir, base_cfg, cache_bytes)
    }

    pub fn new_with_base_config(
        bucket: Arc<dyn ObjectStore>,
        vector_dir: impl AsRef<Path>,
        base_cfg: EngineConfig,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        let admission = Arc::new(crate::ingestion::Admission::new(base_cfg.ingest_limits.clone()));
        let mut m_cfg = base_cfg.clone();
        m_cfg.root = "metrics".into();
        m_cfg.ext = ".tsm".into();

        let mut l_cfg = base_cfg.clone();
        l_cfg.root = "logs".into();
        l_cfg.ext = ".tslog".into();

        let resources = base_cfg.resources.clone();
        let mut t_cfg = base_cfg;
        t_cfg.root = "traces".into();
        t_cfg.ext = ".tspan".into();

        for cfg in [&mut m_cfg, &mut l_cfg, &mut t_cfg] {
            if let Some(&duration) = cfg.signal_retention.get(&cfg.root) {
                for level in ["raw", "1h", "1d"] { cfg.retention.insert(level.into(), duration); }
            }
        }
        // One bound for the three signals: bytes go to whichever is being queried.
        let cache = crate::cache::ObjectCache::with_budget(cache_bytes, resources.cache().clone());
        Ok(Self {
            metrics: Arc::new(MetricsStore::with_cache(bucket.clone(), m_cfg, cache.share())),
            logs: Arc::new(LogsStore::new(bucket.clone(), l_cfg, 0).with_cache(cache.share())),
            traces: Arc::new(TracesStore::new(bucket.clone(), t_cfg, 0).with_cache(cache)),
            vectors: Arc::new(VectorStore::open_with_bucket(vector_dir, bucket, None)?),
            wal: None,
            #[cfg(feature = "sql-datafusion")]
            datafusion_runtime: Default::default(),
            resources,
            checkpoint_gate: Arc::default(),
            flush_cycle: Mutex::new(()),
            detached: Arc::default(),
            admission,
            _view_charges: Vec::new(),
        })
    }

    /// Configures a shared static embedding model for both log `VEC1` indexing/search and vector namespaces.
    pub fn set_embedder(&self, model: Option<Arc<crate::text::Model2VecWeights>>) {
        self.logs.set_embedder(model.clone());
        self.vectors.set_embedder(model);
    }

    /// Opens a `UnifiedDb` with a durable `SegmentedWal` at `wal_dir` and immediately replays
    /// any uncommitted records from previous runs into the in-memory heads.
    pub fn new_with_wal(
        bucket: Arc<dyn ObjectStore>,
        vector_dir: impl AsRef<Path>,
        wal_dir: impl AsRef<Path>,
        owner: &str,
        cache_bytes: usize,
    ) -> Result<(Self, usize), String> {
        let base_cfg = EngineConfig {
            owner: owner.to_string(),
            ..Default::default()
        };
        Self::new_with_wal_and_config(bucket, vector_dir, wal_dir, base_cfg, cache_bytes)
    }

    pub fn new_with_wal_and_config(
        bucket: Arc<dyn ObjectStore>,
        vector_dir: impl AsRef<Path>,
        wal_dir: impl AsRef<Path>,
        base_cfg: EngineConfig,
        cache_bytes: usize,
    ) -> Result<(Self, usize), String> {
        let mut db = Self::new_with_base_config(bucket, vector_dir, base_cfg, cache_bytes)?;
        let wal = Arc::new(SegmentedWal::open_with_max_segment(wal_dir, 16 << 20).map_err(|e| e.to_string())?);
        wal.set_max_bytes(db.metrics.engine().config().ingest_limits.wal_bytes);
        let replayed = wal
            .replay_with_memory(&db.memory_budget(), |tag, tenant, payload| {
                let replay_one = || -> Result<(), StoreError> {
                    match tag {
                        WAL_TAG_METRICS => {
                            let failed = |e: String| if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) };
                            if crate::remote_write::is_wal_record(payload) {
                                crate::remote_write::replay(&db, tenant, payload).map_err(failed)?;
                            } else {
                                let (series, _decoded_charge) = decode_metrics_budgeted(payload, &db.memory_budget()).map_err(failed)?;
                                db.append_metrics(tenant, &series).map_err(StoreError::Io)?;
                            }
                        }
                        WAL_TAG_LOGS => {
                            let decoded = if crate::ingest_pb::is_loki_wal_record(payload) {
                                crate::ingest_pb::replay_loki(payload, &db.memory_budget())
                            } else {
                                crate::log_wal::decode(payload, &db.memory_budget())
                            };
                            let (streams, _charge) = decoded.map_err(|e|
                                if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) })?;
                            db.append_logs_owned(tenant, streams).map_err(StoreError::Io)?;
                        }
                        WAL_TAG_TRACES if crate::ingest_pb::is_otlp_wal_record(payload) => {
                            let spans = crate::ingest_pb::replay_otlp(payload, &db.memory_budget()).map_err(|e|
                                if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) })?;
                            db.append_traces(tenant, &spans).map_err(StoreError::Io)?;
                        }
                        WAL_TAG_TRACES => {
                            let (streams, _charge) = crate::log_wal::decode(payload, &db.memory_budget()).map_err(|e|
                                if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) })?;
                            let spans: Vec<_> = streams.iter().flat_map(|sd|
                                sd.entries.iter().map(|e| entry_to_span(&sd.labels, e))).collect();
                            db.append_traces(tenant, &spans).map_err(StoreError::Io)?;
                        }
                        _ => {}
                    }
                    Ok(())
                };
                match replay_one() {
                    Err(e) if e.to_string().contains("resource exhausted:") => {
                        let failures = db.flush_tenants(&db.owned_tenants())?;
                        if let Some((_, error)) = failures.into_iter().next() { return Err(error); }
                        replay_one()
                    }
                    result => result,
                }
            })
            .map_err(|e| e.to_string())?;
        db.wal = Some(wal);
        Ok((db, replayed))
    }

    pub fn wal(&self) -> Option<&Arc<SegmentedWal>> {
        self.wal.as_ref()
    }

    /// Blocks every later append and syncs all written WAL bytes; for process exit.
    pub fn close_wal(&self) -> Result<(), StoreError> {
        let Some(wal) = &self.wal else { return Ok(()) };
        // No checkpoint may delete segments while they are being synced.
        let _cycle = self.flush_cycle.lock().unwrap();
        std::mem::forget(self.checkpoint_gate.write().unwrap());
        wal.sync_segments()
    }

    pub(crate) fn owned_snapshot(&self, tenant: &str, known: [u64; 3], mask: u8, filter: &crate::fleet::HeadFilter, max: u64) -> Result<crate::fleet::Snapshot, String> {
        let mut budget = crate::fleet::SnapshotBudget::new(self.memory_budget(), max);
        let mut snapshot = crate::fleet::Snapshot { owner: self.metrics.engine().config().owner.clone(), ..Default::default() };
        if mask & 1 != 0 {
            let (rows, revision, objects) = self.metrics.owned_snapshot(tenant, known[0], filter, &mut budget)?;
            snapshot.metrics = rows; snapshot.revisions[0] = revision; snapshot.objects[0] = objects;
        }
        if mask & 2 != 0 {
            let (rows, revision, objects) = self.logs.owned_snapshot(tenant, known[1], filter.logs.as_ref(), filter.source_refs.as_ref(), &[], &mut budget)?;
            snapshot.logs = rows; snapshot.revisions[1] = revision; snapshot.objects[1] = objects;
        }
        if mask & 4 != 0 {
            let (rows, revision, objects) = self.traces.logs_store().owned_snapshot(tenant, known[2], None, None, &filter.traces, &mut budget)?;
            snapshot.traces = rows; snapshot.revisions[2] = revision; snapshot.objects[2] = objects;
        }
        snapshot.charges.push(budget.charge);
        Ok(snapshot)
    }

    pub(crate) fn query_view(&self, tenant: &str, mut snapshot: crate::fleet::Snapshot) -> Self {
        let charges = snapshot.take_charges();
        let [metrics, logs, traces] = snapshot.objects;
        Self {
            metrics: Arc::new(self.metrics.query_view(tenant, metrics.unwrap_or_default(), snapshot.metrics)),
            logs: Arc::new(self.logs.query_view(tenant, logs.unwrap_or_default(), snapshot.logs)),
            traces: Arc::new(TracesStore::from_inner(self.traces.logs_store().query_view(tenant, traces.unwrap_or_default(), snapshot.traces))),
            #[cfg(feature = "sql-datafusion")]
            datafusion_runtime: self.datafusion_runtime.clone(),
            vectors: self.vectors.clone(), wal: None, resources: self.resources.clone(),
            checkpoint_gate: Arc::default(), flush_cycle: Mutex::new(()), detached: Arc::default(),
            admission: Arc::new(crate::ingestion::Admission::new(Default::default())), _view_charges: charges,
        }
    }

    pub fn ingest_retained_bytes(&self) -> u64 { self.admission.used() }

    pub fn resources(&self) -> &Arc<crate::resources::RuntimeResources> { &self.resources }
    pub fn memory_budget(&self) -> Arc<crate::resources::Budget> { self.resources.memory().clone() }
    /// Appends metrics with durable WAL framing when WAL is enabled, holding `checkpoint_gate`
    /// across both the WAL write and head append so background checkpoints cannot race.
    pub fn append_metrics(&self, tenant: &str, batch: &[SeriesData]) -> Result<(), String> {
        if batch.is_empty() {
            return Ok(());
        }
        let body = crate::remote_write::encode_v1(batch);
        let (batch, _charge) = crate::remote_write::decode_body(&body, 0, &self.memory_budget())?;
        self.append_metrics_batch(tenant, &batch, 0, &body)
    }

    /// Logs the request body as received, then appends the decoded batch. The head keeps the
    /// last duplicate sample; WAL order makes it the one replay keeps.
    pub(crate) fn append_metrics_batch(&self, tenant: &str, batch: &crate::remote_write::Batch, flags: u8, body: &[u8]) -> Result<(), String> {
        let _guard = self.checkpoint_gate.read().unwrap();
        let charge = self.admission.reserve(tenant, self.metrics.retained_estimate(tenant, batch))?;
        let publish = || {
            self.metrics.append_batch(tenant, batch);
            self.admission.retain(tenant, WAL_TAG_METRICS, charge);
        };
        let result = match &self.wal {
            Some(wal) => wal.append_ordered(WAL_TAG_METRICS, tenant, &[crate::remote_write::WAL_MAGIC, &[flags], body], publish).map_err(|e| e.to_string()),
            None => { publish(); Ok(()) }
        };
        drop(_guard);
        result?;
        let threshold = self.metrics.engine().config().head_flush_bytes as u64;
        if threshold > 0 && self.admission.head_bytes(tenant, WAL_TAG_METRICS) >= threshold {
            let metrics = self.metrics.clone();
            let (admission, detaching, owner) = (self.admission.clone(), self.metrics.clone(), tenant.to_owned());
            self.tracked_flush(tenant, WAL_TAG_METRICS, true, move || {
                (admission.head_bytes(&owner, WAL_TAG_METRICS) >= threshold).then(|| detaching.detach(&owner)).flatten()
            }, move |t, h| metrics.persist(t, h)).ok();
        }
        Ok(())
    }

    /// Parses Prometheus text exposition lines and appends them through the durable WAL + metrics head.
    pub fn ingest_prometheus_text(&self, tenant: &str, text: &str) -> Result<usize, String> {
        let (batch, count, _charge) = MetricsStore::parse_prometheus_text_budgeted(text, self.resources.memory())?;
        if !batch.is_empty() {
            self.append_metrics(tenant, &batch)?;
        }
        Ok(count)
    }

    /// Appends logs with durable WAL framing when WAL is enabled, holding `checkpoint_gate`
    /// across both the WAL write and head append so background checkpoints cannot race.
    pub fn append_logs(&self, tenant: &str, streams: &[StreamData]) -> Result<(), String> {
        self.append_logs_owned(tenant, streams.to_vec())
    }

    /// `append_logs` without copying the rows.
    pub fn append_logs_owned(&self, tenant: &str, streams: Vec<StreamData>) -> Result<(), String> {
        self.append_logs_from(tenant, streams, None)
    }

    /// `append_logs_owned` for rows decoded from a Loki protobuf push `body`, which the WAL
    /// keeps as it came: it is already compressed, and replay decodes it to the same rows.
    pub(crate) fn append_loki_push(&self, tenant: &str, streams: Vec<StreamData>, body: &[u8]) -> Result<(), String> {
        self.append_logs_from(tenant, streams, Some(body))
    }

    fn append_logs_from(&self, tenant: &str, mut streams: Vec<StreamData>, body: Option<&[u8]>) -> Result<(), String> {
        if streams.is_empty() {
            return Ok(());
        }
        let check_fields = LogsStore::prepare_fields(&mut streams);
        // A head that filled while the one before it writes cannot detach. Growing it would
        // make the next flush longer still, until a fast writer meets the admission limit.
        let until = std::time::Instant::now() + HEAD_STALL_MAX;
        loop {
            let seen = self.detached.finished();
            if !self.logs.head_stalled(tenant) || !self.detached.wait_finish(seen, until) { break; }
        }
        let mut charge = self.admission.reserve(tenant, crate::ingestion::log_bytes(&streams))?;
        let wal_bytes = match (&self.wal, body) {
            (Some(_), None) => Some(crate::log_wal::encode_fields(&streams, &self.memory_budget(), check_fields)?),
            _ => None,
        };
        let full = {
            let _guard = self.checkpoint_gate.read().unwrap();
            if let Some(wal) = &self.wal {
                let parts: &[&[u8]] = match (&wal_bytes, body) {
                    (Some((bytes, _charge)), _) => &[bytes],
                    (None, body) => &[crate::ingest_pb::LOKI_WAL_MAGIC, body.unwrap_or_default()],
                };
                wal.append_parts(WAL_TAG_LOGS, tenant, parts).map_err(|e| e.to_string())?;
            }
            let (full, heap) = self.logs.publish_prepared(tenant, streams, check_fields);
            charge.shrink_to(crate::ingestion::retained(heap).min(charge.bytes()));
            self.admission.retain(tenant, WAL_TAG_LOGS, charge);
            full
        };
        if full {
            let logs = self.logs.clone();
            let (detaching, owner) = (self.logs.clone(), tenant.to_owned());
            self.tracked_flush(tenant, WAL_TAG_LOGS, true, move || detaching.detach(&owner, true), move |t, h| logs.persist(t, h)).ok();
        }
        Ok(())
    }

    /// Detaches a head under the shared gate and persists it as a tracked flush, in the
    /// background or inline. Background failures leave the rows in the live head.
    fn tracked_flush<H: Send + 'static>(&self, tenant: &str, signal: u8, background: bool,
        detach: impl Fn() -> Option<H> + Send + 'static,
        persist: impl Fn(&str, H) -> Result<Option<ObjMeta>, StoreError> + Send + 'static,
    ) -> Result<Option<ObjMeta>, StoreError> {
        if background { if !self.detached.try_reserve() { return Ok(None); } } else { self.detached.reserve(); }
        let (gate, flushes, admission, owner) = (self.checkpoint_gate.clone(), self.detached.clone(), self.admission.clone(), tenant.to_owned());
        // Called holding a slot; releases it when there is nothing to detach.
        let start = move || {
            let _guard = gate.write().unwrap();
            let Some(head) = detach() else { flushes.unreserve(); return None };
            let tracked = TrackedFlush { flushes: flushes.clone(), tenant: owner.clone(), epoch: flushes.start(), ok: false };
            Some((head, tracked, admission.detach(&owner, signal)))
        };
        let admission = self.admission.clone();
        let run = move |(head, mut tracked, charges): (H, TrackedFlush, _)| {
            let result = persist(&tracked.tenant, head);
            tracked.ok = result.is_ok();
            // Release before `tracked` drops: its finish wakes flushes that read admission.
            if result.is_err() { admission.restore(&tracked.tenant, signal, charges); } else { drop(charges); }
            if let Err(e) = &result { eprintln!("flush for tenant {} failed; rows kept in head: {e}", tracked.tenant); }
            result
        };
        let Some(first) = start() else { return Ok(None) };
        if !background { return run(first); }
        let flushes = self.detached.clone();
        std::thread::spawn(move || {
            // A head that filled while this one encoded goes next: writers refused meanwhile were
            // told to retry in a second, and may not write again to trigger it.
            let mut next = Some(first);
            while let Some(job) = next.take() {
                if run(job).is_err() || !flushes.try_reserve() { break; }
                next = start();
            }
        });
        Ok(None)
    }

    /// Flushes one signal's head for the tenant without racing a checkpoint.
    pub fn flush_logs(&self, tenant: &str) -> Result<Option<ObjMeta>, StoreError> {
        let logs = self.logs.clone();
        let (detaching, owner) = (self.logs.clone(), tenant.to_owned());
        self.tracked_flush(tenant, WAL_TAG_LOGS, false, move || detaching.detach(&owner, false), move |t, h| logs.persist(t, h))
    }
    pub fn flush_metrics(&self, tenant: &str) -> Result<Option<ObjMeta>, StoreError> {
        let metrics = self.metrics.clone();
        let (detaching, owner) = (self.metrics.clone(), tenant.to_owned());
        self.tracked_flush(tenant, WAL_TAG_METRICS, false, move || detaching.detach(&owner), move |t, h| metrics.persist(t, h))
    }
    pub fn flush_traces(&self, tenant: &str) -> Result<Option<ObjMeta>, StoreError> {
        let traces = self.traces.clone();
        let (detaching, owner) = (self.traces.clone(), tenant.to_owned());
        self.tracked_flush(tenant, WAL_TAG_TRACES, false, move || detaching.logs_store().detach(&owner, false), move |t, h| traces.logs_store().persist(t, h))
    }

    /// Parses NDJSON log lines and appends them through the durable WAL + logs head.
    pub fn ingest_ndjson(&self, tenant: &str, ndjson: &[u8]) -> Result<usize, String> {
        let (streams, count) = LogsStore::parse_ndjson_to_streams(ndjson)?;
        self.append_logs_owned(tenant, streams)?;
        Ok(count)
    }

    /// Appends traces with durable WAL framing when WAL is enabled, holding `checkpoint_gate`
    /// across both the WAL write and head append so background checkpoints cannot race.
    pub fn append_traces(&self, tenant: &str, spans: &[Span]) -> Result<(), String> {
        self.append_traces_from(tenant, spans, None)
    }

    /// `append_traces` for spans decoded from an OTLP protobuf export `body`, which the WAL
    /// keeps as it came: replay decodes it to the same spans, and encoding rows costs more.
    pub(crate) fn append_otlp_push(&self, tenant: &str, spans: &[Span], body: &[u8]) -> Result<(), String> {
        self.append_traces_from(tenant, spans, Some(body))
    }

    fn append_traces_from(&self, tenant: &str, spans: &[Span], body: Option<&[u8]>) -> Result<(), String> {
        if spans.is_empty() {
            return Ok(());
        }
        let streams = crate::traces::span_streams(spans);
        let mut charge = self.admission.reserve(tenant, crate::ingestion::log_bytes(&streams))?;
        let wal_bytes = match (&self.wal, body) {
            (Some(_), None) => Some(crate::log_wal::encode(&streams, &self.memory_budget())?),
            _ => None,
        };
        let full = {
            let _guard = self.checkpoint_gate.read().unwrap();
            if let Some(wal) = &self.wal {
                let parts: &[&[u8]] = match (&wal_bytes, body) {
                    (Some((bytes, _charge)), _) => &[bytes],
                    (None, body) => &[crate::ingest_pb::OTLP_WAL_MAGIC, body.unwrap_or_default()],
                };
                wal.append_parts(WAL_TAG_TRACES, tenant, parts).map_err(|e| e.to_string())?;
            }
            let (full, heap) = self.traces.publish_streams(tenant, streams);
            charge.shrink_to(crate::ingestion::retained(heap).min(charge.bytes()));
            self.admission.retain(tenant, WAL_TAG_TRACES, charge);
            full
        };
        if full {
            let traces = self.traces.clone();
            let (detaching, owner) = (self.traces.clone(), tenant.to_owned());
            self.tracked_flush(tenant, WAL_TAG_TRACES, true, move || detaching.logs_store().detach(&owner, true),
                move |t, h| traces.logs_store().persist(t, h)).ok();
        }
        Ok(())
    }

    /// Persists the tenant's heads, then deletes WAL segments below the cut when no head
    /// anywhere still holds rows from them.
    pub fn flush_all(&self, tenant: &str) -> Result<(), StoreError> {
        self.flush_tenants(&[tenant.to_owned()])?.into_iter().next().map_or(Ok(()), |(_, e)| Err(e))
    }

    /// `flush_all` for several tenants under one cut, so steady multi-tenant ingest still
    /// retires segments. Returns the tenants whose rows stayed in a head, with the error.
    fn flush_tenants(&self, tenants: &[String]) -> Result<Vec<(String, StoreError)>, StoreError> {
        self.flush_tenants_inner(tenants, true).map(|(_, failed)| failed)
    }

    /// Flushes `tenants`' heads and optionally defers manifest commit + WAL truncation so an
    /// immediate compaction pass can coalesce its manifest write with the flush.
    fn flush_tenants_inner(&self, tenants: &[String], commit_wal: bool) -> Result<(Option<u64>, Vec<(String, StoreError)>), StoreError> {
        let _cycle = self.flush_cycle.lock().unwrap();
        let mut attempt = 1;
        loop {
            let (cut, heads, charges, idle, deferred) = {
                let _guard = self.checkpoint_gate.write().unwrap();
                let cut = self.wal.as_ref().map(|w| w.rotate()).transpose()?;
                self.detached.cut();
                let heads: Vec<_> = tenants.iter().map(|t| (self.metrics.detach(t), self.logs.detach(t, false),
                    self.traces.logs_store().detach(t, false))).collect();
                // Other tenants' heads hold rows from segments below the cut.
                let remaining = [self.metrics.active_head_tenants(), self.logs.active_head_tenants(), self.traces.logs_store().active_head_tenants()]
                    .map(|tenants| tenants.into_iter().collect::<HashSet<_>>());
                let idle = remaining.iter().all(HashSet::is_empty);
                let deferred: HashSet<_> = tenants.iter().filter(|t| remaining.iter().any(|s| s.contains(*t))).cloned().collect();
                // Heads deferred behind an upload retain their own admission charges.
                let charges: Vec<_> = tenants.iter().map(|t| {
                    std::array::from_fn::<_, 3, _>(|i| if !remaining[i].contains(t) {
                        self.admission.detach(t, i as u8 + 1)
                    } else { Vec::new() })
                }).collect();
                (cut, heads, charges, idle, deferred)
            };
            // A failed persist merges its rows back into the live head and keeps every segment.
            let mut failed = Vec::new();
            for ((t, (m, l, tr)), charges) in tenants.iter().zip(heads).zip(charges) {
                let results = [m.map_or(Ok(None), |h| self.metrics.persist(t, h)),
                    l.map_or(Ok(None), |h| self.logs.persist(t, h)), tr.map_or(Ok(None), |h| self.traces.logs_store().persist(t, h))];
                for (i, (result, charge)) in results.into_iter().zip(charges).enumerate() {
                    if let Err(e) = result { self.admission.restore(t, i as u8 + 1, charge); failed.push((t.clone(), e)); }
                }
            }
            let concurrent = self.detached.drain();
            let retire_cut = if failed.is_empty() && concurrent.is_empty() && idle { cut } else { None };
            if commit_wal {
                if let (Some(wal), Some(cut)) = (&self.wal, retire_cut) {
                    self.metrics.engine().commit_manifests()?;
                    self.logs.engine().commit_manifests()?;
                    self.traces.logs_store().engine().commit_manifests()?;
                    wal.delete_before(cut)?;
                }
            }
            // An active upload can defer a head or restore failed rows after the cut.
            // A final flush must cover those rows before reporting success.
            let returned: Vec<&String> = tenants.iter()
                .filter(|t| (concurrent.contains(*t) || deferred.contains(*t)) && !failed.iter().any(|(f, _)| f == *t)).collect();
            if returned.is_empty() || attempt == FLUSH_ATTEMPTS {
                failed.extend(returned.into_iter().map(|t|
                    (t.clone(), StoreError::Io("a concurrent flush deferred or returned rows; retry the checkpoint".into()))));
                return Ok((if failed.is_empty() { retire_cut } else { None }, failed));
            }
            attempt += 1;
        }
    }

    /// Flushes `tenant`'s buffered heads and compacts to settled form, coalescing the manifest
    /// write before retiring WAL segments so a flush-then-maintain cycle saves one manifest PUT.
    pub fn flush_and_maintain_settled_ns(&self, tenant: &str, now_ns: i64) -> Result<(), StoreError> {
        let (cut, failed) = self.flush_tenants_inner(&[tenant.to_owned()], false)?;
        if let Some((_, err)) = failed.into_iter().next() {
            return Err(err);
        }
        self.maintain_settled_ns(tenant, now_ns)?;
        if let (Some(wal), Some(cut)) = (&self.wal, cut) {
            self.metrics.engine().commit_manifests()?;
            self.logs.engine().commit_manifests()?;
            self.traces.logs_store().engine().commit_manifests()?;
            wal.delete_before(cut)?;
        }
        Ok(())
    }

    /// Signals touched by this process for `tenant`. When none has local state (e.g. a cold
    /// dedicated compactor), returns all four so every signal is still discovered and maintained.
    fn active_signals(&self, tenant: &str) -> (bool, bool, bool, bool) {
        let m = self.metrics.active_head_tenants().iter().any(|t| t == tenant)
            || self.metrics.engine().loaded_tenants().iter().any(|t| t == tenant);
        let l = self.logs.active_head_tenants().iter().any(|t| t == tenant)
            || self.logs.engine().loaded_tenants().iter().any(|t| t == tenant);
        let t = self.traces.logs_store().active_head_tenants().iter().any(|x| x == tenant)
            || self.traces.logs_store().engine().loaded_tenants().iter().any(|x| x == tenant);
        let v = self.vectors.has_loaded_tenant(tenant);
        if m || l || t || v { (m, l, t, v) } else { (true, true, true, true) }
    }

    pub fn maintain_all(&self, tenant: &str, now_ms: i64) -> Result<(), StoreError> {
        self.maintain_all_ns(tenant, now_ms.saturating_mul(1_000_000))
    }

    pub fn maintain_all_ns(&self, tenant: &str, now_ns: i64) -> Result<(), StoreError> {
        let _gauge = crate::mem_gauges::Active::new(&crate::mem_gauges::MAINTAINING);
        let signals = self.active_signals(tenant);
        let namespaces = self.preload_maintain_tenant(tenant, signals)?;
        self.maintain_signals_ns(tenant, now_ns, signals)?;
        self.vectors.maintain_namespaces(tenant, namespaces).map_err(StoreError::Io)?;
        Ok(())
    }

    /// Loads any unloaded active signal manifests and vector namespace listings for `tenant` side
    /// by side so signals share one store round instead of probing one after another.
    fn preload_maintain_tenant(&self, tenant: &str, (do_m, do_l, do_t, do_v): (bool, bool, bool, bool)) -> Result<Vec<String>, StoreError> {
        std::thread::scope(|s| {
            let m = do_m.then(|| s.spawn(|| self.metrics.engine().ensure_loaded_for_maintain(tenant)));
            let l = do_l.then(|| s.spawn(|| self.logs.engine().ensure_loaded_for_maintain(tenant)));
            let t = do_t.then(|| s.spawn(|| self.traces.logs_store().engine().ensure_loaded_for_maintain(tenant)));
            let names = if do_v { self.vectors.try_list_namespaces(tenant).map_err(StoreError::Io)? } else { Vec::new() };
            if let Some(h) = m { h.join().unwrap()?; }
            if let Some(h) = l { h.join().unwrap()?; }
            if let Some(h) = t { h.join().unwrap()?; }
            Ok(names)
        })
    }

    fn maintain_signals_ns(&self, tenant: &str, now_ns: i64, (do_m, do_l, do_t, _): (bool, bool, bool, bool)) -> Result<(), StoreError> {
        if do_m { self.metrics.maintain(tenant, now_ns.div_euclid(1_000_000))?; }
        if do_l { self.logs.maintain(tenant, now_ns)?; }
        if do_t { self.traces.maintain(tenant, now_ns)?; }
        Ok(())
    }

    /// Repeats maintenance until a pass changes no object set. A one-shot command wants the end
    /// state; the periodic worker spreads the same merges over its passes.
    pub fn maintain_settled_ns(&self, tenant: &str, now_ns: i64) -> Result<(), StoreError> {
        let revisions = || [self.metrics.engine().revision(tenant), self.logs.engine().revision(tenant),
            self.traces.logs_store().engine().revision(tenant)];
        let _gauge = crate::mem_gauges::Active::new(&crate::mem_gauges::MAINTAINING);
        let signals = self.active_signals(tenant);
        let namespaces = self.preload_maintain_tenant(tenant, signals)?;
        // Vector namespaces are not in the revisions, so they compact once, not every pass.
        for _ in 0..1024 {
            let before = revisions();
            self.maintain_signals_ns(tenant, now_ns, signals)?;
            if revisions() == before { break; }
        }
        self.vectors.maintain_namespaces(tenant, namespaces).map_err(StoreError::Io)?;
        Ok(())
    }

    /// Returns all known tenants across metrics, logs, traces, and vector namespaces.
    pub fn known_tenants(&self) -> Vec<String> {
        let mut tenants = HashSet::new();
        for t in self.metrics.active_head_tenants() {
            tenants.insert(t);
        }
        for t in self.logs.active_head_tenants() {
            tenants.insert(t);
        }
        for t in self.traces.logs_store().active_head_tenants() {
            tenants.insert(t);
        }
        for t in self.metrics.engine().known_tenants() {
            tenants.insert(t);
        }
        for t in self.logs.engine().known_tenants() {
            tenants.insert(t);
        }
        for t in self.traces.logs_store().engine().known_tenants() {
            tenants.insert(t);
        }
        for t in self.vectors.list_tenants() {
            tenants.insert(t);
        }
        let mut out: Vec<String> = tenants.into_iter().collect();
        out.sort();
        out
    }

    /// Discovers all tenants with buffered head data or stored objects and runs `flush_all` + `maintain_all`.
    /// One tenant's failure is logged and does not skip the others.
    pub fn flush_and_maintain_all_tenants(&self, now_ms: i64) -> Result<usize, StoreError> {
        let tenants = self.known_tenants();
        let mut errors = self.flush_tenants(&tenants)?;
        for t in &tenants {
            if let Err(e) = self.maintain_all(t, now_ms) { errors.push((t.clone(), e)); }
        }
        for (t, e) in &errors { eprintln!("flush/maintain for tenant {t} failed: {e}"); }
        errors.into_iter().next().map_or(Ok(tenants.len()), |(_, e)| Err(e))
    }

    pub fn start_background_worker(self: &Arc<Self>, interval_ms: u64) -> BackgroundWorker {
        self.start_background_workers(interval_ms, interval_ms.max(60_000))
    }

    pub fn register_tenant(&self, tenant: &str) -> Result<(), StoreError> {
        self.metrics.engine().list_objects(tenant)?;
        self.logs.engine().list_objects(tenant)?;
        self.traces.logs_store().engine().list_objects(tenant)?;
        Ok(())
    }

    pub(crate) fn register_discovered_tenants(&self, include: impl Fn(&str) -> bool) -> Result<(), StoreError> {
        self.metrics.engine().register_discovered_tenants(&include)?;
        self.logs.engine().register_discovered_tenants(&include)?;
        self.traces.logs_store().engine().register_discovered_tenants(&include)
    }

    fn owned_tenants(&self) -> Vec<String> {
        let mut tenants = self.metrics.active_head_tenants();
        tenants.extend(self.logs.active_head_tenants());
        tenants.extend(self.traces.logs_store().active_head_tenants());
        tenants.extend(self.metrics.engine().loaded_tenants());
        tenants.extend(self.logs.engine().loaded_tenants());
        tenants.extend(self.traces.logs_store().engine().loaded_tenants());
        tenants.sort(); tenants.dedup(); tenants
    }

    /// The tenants a background pass covers: this process's and, to `discover`, the bucket's
    /// others, which costs a listing per signal. A maintained tenant stays loaded, so only
    /// what another writer adds is left to find.
    fn background_tenants(&self, discover: bool) -> Vec<String> {
        if discover && self.metrics.engine().config().read_peers { self.known_tenants() } else { self.owned_tenants() }
    }

    /// Set once a manifest write found another process writing under this owner ID.
    pub fn fenced(&self) -> Option<String> {
        self.metrics.engine().fenced().or_else(|| self.logs.engine().fenced()).or_else(|| self.traces.logs_store().engine().fenced())
    }

    /// How often maintenance lists the bucket for tenants other writers stored.
    const DISCOVER_EVERY: std::time::Duration = std::time::Duration::from_secs(600);

    pub fn start_background_workers(self: &Arc<Self>, flush_ms: u64, maintain_ms: u64) -> BackgroundWorker {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let mut handles = Vec::new();
        for (flush, interval) in [(true, flush_ms), (false, maintain_ms)] {
            if interval == 0 { continue; }
            let (db, stop) = (self.clone(), stop.clone());
            handles.push(std::thread::spawn(move || {
                let mut stopped = stop.0.lock().unwrap();
                let mut discovered = Instant::now();
                loop {
                    stopped = stop.1.wait_timeout_while(stopped, std::time::Duration::from_millis(interval.max(1)), |s| !*s).unwrap().0;
                    if *stopped { break; }
                    drop(stopped);
                    let discover = !flush && discovered.elapsed() >= Self::DISCOVER_EVERY;
                    if discover { discovered = Instant::now(); }
                    let tenants = db.background_tenants(discover);
                    if flush {
                        match db.flush_tenants(&tenants) {
                            Ok(errors) => for (tenant, error) in errors { eprintln!("flush {tenant}: {error}"); },
                            Err(error) => eprintln!("flush: {error}"),
                        }
                    } else {
                        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as i64;
                        for tenant in tenants { if let Err(e) = db.maintain_all(&tenant, now) { eprintln!("maintain {tenant}: {e}"); } }
                    }
                    if let Some(why) = db.fenced() {
                        // Nothing more can be published. Unflushed rows stay in the WAL for a
                        // restart once the owner IDs are sorted out.
                        eprintln!("fatal: {why}");
                        if let Err(e) = db.close_wal() { eprintln!("wal: sync at exit failed: {e}"); }
                        std::process::exit(3);
                    }
                    stopped = stop.0.lock().unwrap();
                }
            }));
        }
        BackgroundWorker { stop, handles: Mutex::new(handles) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logs::{LogEntry, LogQuery};
    use crate::metrics::Sample;
    use crate::storage::MemBucket;
    use std::fs;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn text_parse_pressure_rejects_without_partial_ingestion() {
        let dir = std::env::temp_dir().join(format!("text-budget-{}", std::process::id()));
        let cfg = EngineConfig::default().with_memory_limit(8 << 10);
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), &dir, cfg, 0).unwrap();
        let text: String = (0..20).map(|i| format!("requests{{job=\"{i}\"}} 1\n")).collect();
        assert!(db.ingest_prometheus_text("t", &text).err().unwrap().starts_with("resource exhausted:"));
        assert!(db.metrics.active_head_tenants().is_empty());
        assert_eq!(db.memory_budget().used(), 0);
        assert_eq!(db.ingest_prometheus_text("t", "requests 1\n").unwrap(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn configuration_clones_share_one_tree_and_builders_replace_it_as_a_unit() {
        let limits = crate::resources::ResourceLimits {
            memory_bytes: 100, temporary_disk_bytes: 200,
            request_memory_bytes: 17, ..Default::default()
        };
        let cfg = EngineConfig::default().with_resource_limits(limits);
        let original = cfg.clone();
        assert!(Arc::ptr_eq(&original.resources, &cfg.resources));
        let old_charge = original.resources.requests().reserve(17).unwrap();
        assert_eq!(cfg.resources.memory().used(), 17);
        let cfg = cfg.with_memory_limit(150).with_temporary_disk_limit(250);
        assert_eq!(cfg.resources.limits(), crate::resources::ResourceLimits {
            memory_bytes: 150, temporary_disk_bytes: 250, ..limits
        });
        assert_eq!(cfg.resources.memory().used(), 0);
        assert_eq!(original.resources.memory().used(), 17);
        let new_charge = cfg.resources.requests().reserve(17).unwrap();
        assert!(cfg.resources.requests().reserve(1).is_err());
        assert_eq!(cfg.resources.memory().used(), 17);
        drop((old_charge, new_charge));
        assert_eq!(original.resources.memory().used(), 0);
        assert_eq!(cfg.resources.memory().used(), 0);
    }

    #[test]
    fn non_ascii_json_fields_survive_head_raw_and_planned_objects() {
        const H: i64 = 3_600 * 1_000_000_000;
        let base = 1_700_000_000 * 1_000_000_000 / H * H;
        let msg = "héllo wörld 日本 😀 é 😀";
        // Raw UTF-8 and the same text as \u escapes (with a surrogate pair) must read back alike.
        let lines = [
            format!(r#"{{"id":"0","msg":"{msg}","actor":{{"login":"Zoë"}}}}"#),
            r#"{"id":"1","msg":"h\u00e9llo w\u00f6rld \u65e5\u672c \ud83d\ude00 \u00e9 \uD83D\uDE00","actor":{"login":"Zo\u00eb"}}"#.to_string(),
            r#"{"id":"2","msg":"plain","actor":{"login":"ascii"}}"#.to_string(),
        ];
        // Ballast so compaction trains a profile and writes a planned object.
        let pad = (3..1500).map(|i| format!(r#"{{"id":"{i}","msg":"m{}","actor":{{"login":"a{}"}}}}"#, i % 7, i % 17));
        let entries: Vec<LogEntry> = lines.iter().cloned().chain(pad).enumerate()
            .map(|(i, line)| LogEntry { t: base + i as i64 * 1_000_000, line, fields: Default::default() })
            .collect();
        let dir = std::env::temp_dir().join(format!("logs_utf8_{}", std::process::id()));
        let bucket = MemBucket::new();
        let db = UnifiedDb::new(bucket.clone(), &dir, "w", 8 << 20).unwrap();
        db.logs.set_train_policy(Some(crate::text::profile_store::TrainPolicy {
            min_live_bytes: 32 << 10,
            ..Default::default()
        }));
        let check = |stage: &str| {
            let mut rows = Vec::new();
            db.logs.scan_fields_line_eq("t", &LogQuery::default(), None, &["id", "actor.login", "msg"], Some(("id", &["0", "1", "2"])), &mut |_, _, values| {
                rows.push(values.iter().map(|v| String::from_utf8(v.to_vec()).unwrap()).collect::<Vec<_>>());
                true
            }).unwrap();
            rows.sort();
            assert_eq!(rows, [["0", "Zoë", msg], ["1", "Zoë", msg], ["2", "ascii", "plain"]], "{stage}");
        };
        for es in entries.chunks(750) {
            db.logs.append("t", &[StreamData { labels: vec![("app".into(), "gh".into())], entries: es.to_vec() }]);
        }
        check("head");
        db.logs.flush("t").unwrap();
        check("raw object");
        db.logs.maintain("t", base + 3 * H).unwrap();
        assert_eq!(db.logs.engine().list_objects("t").unwrap().len(), 1);
        let ps = crate::text::profile_store::ProfileStore::new(bucket.as_ref(), &db.logs.engine().keys().root);
        assert!(ps.load_current("t").unwrap().is_some(), "compaction trained no profile");
        check("planned object");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn log_wal_recovery_preserves_batch_order() {
        let dir = std::env::temp_dir().join(format!("log-row-wal-{}", std::process::id()));
        let bucket = MemBucket::new();
        let row = |t, line: &str| StreamData { labels: vec![("host".into(), "h".into())],
            entries: vec![LogEntry { t, line: line.into(), fields: crate::logs::Fields::from([("key", "value")]) }] };
        {
            let (db, _) = UnifiedDb::new_with_wal(bucket.clone(), dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
            db.append_logs_owned("t", vec![row(1, "first")]).unwrap();
            db.append_logs_owned("t", vec![row(2, "new")]).unwrap();
        }
        let (db, replayed) = UnifiedDb::new_with_wal(bucket, dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
        assert_eq!(replayed, 2);
        let streams = db.logs.head_streams("t", &LogQuery::default());
        let rows: Vec<_> = streams.iter().flat_map(|s| &s.entries)
            .map(|e| (e.t, e.line.as_str(), e.fields.get("key"))).collect();
        assert_eq!(rows, [(1, "first", Some("value")), (2, "new", Some("value"))]);
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn trace_wal_row_batches_recover_stored_span_fields() {
        use crate::traces::{SpanKind, StatusCode};
        let dir = std::env::temp_dir().join(format!("trace-row-wal-{}", std::process::id()));
        let bucket = MemBucket::new();
        let ts = 1_700_000_000_000_000_007;
        let span = Span {
            trace_id: "a".repeat(32), span_id: "b".repeat(16), parent_span_id: String::new(),
            name: "GET /café\norders".into(), kind: SpanKind::Server, start_ns: ts, end_ns: ts + 17,
            status: StatusCode::Error, status_message: "retry \"failed\"".into(), scope: "http".into(),
            resource: vec![("service.name".into(), "api".into())],
            attributes: vec![("attempt".into(), "001".into())],
            events: Vec::new(), links: Vec::new(),
        };
        {
            let (db, _) = UnifiedDb::new_with_wal(bucket.clone(), dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
            db.append_traces("t", std::slice::from_ref(&span)).unwrap();
            assert_eq!(db.wal().unwrap().replay(|tag, tenant, payload| {
                assert_eq!((tag, tenant), (WAL_TAG_TRACES, "t"));
                assert!(crate::log_wal::is_row_batch(payload));
                Ok(())
            }).unwrap(), 1);
        }
        let (db, replayed) = UnifiedDb::new_with_wal(bucket, dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
        assert_eq!(replayed, 1);
        assert_eq!(db.traces.find_trace("t", &span.trace_id).unwrap().unwrap().spans, vec![span]);
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// `.tslog` puts fail while `fail` is set, once after `fail_once` is set, and always under
    /// `fail_prefix`; `hold` parks the next one until released.
    struct TestBucket {
        inner: Arc<MemBucket>, fail: AtomicBool, fail_once: AtomicBool, fail_prefix: Mutex<Option<&'static str>>,
        held: Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
    }
    impl TestBucket {
        fn new() -> Arc<Self> {
            Arc::new(Self { inner: MemBucket::new(), fail: AtomicBool::new(false), fail_once: AtomicBool::new(false),
                fail_prefix: Mutex::new(None), held: Mutex::new(None) })
        }
        /// Returns (entered, release) for the next `.tslog` put.
        fn hold(&self) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
            let ((entered_tx, entered_rx), (release_tx, release_rx)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
            *self.held.lock().unwrap() = Some((entered_tx, release_rx));
            (entered_rx, release_tx)
        }
    }
    impl ObjectStore for TestBucket {
        fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(k) }
        fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> { self.inner.get_range(k, o, n) }
        fn put(&self, k: &str, v: &[u8]) -> Result<(), StoreError> {
            if k.ends_with(".tslog") {
                let held = self.held.lock().unwrap().take();
                if let Some((entered, release)) = held {
                    entered.send(()).unwrap();
                    release.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
                }
                if self.fail.load(Ordering::SeqCst) || self.fail_once.swap(false, Ordering::SeqCst)
                    || self.fail_prefix.lock().unwrap().is_some_and(|p| k.starts_with(p)) {
                    return Err(StoreError::Io("injected put failure".into()));
                }
            }
            self.inner.put(k, v)
        }
        fn list(&self, p: &str) -> Result<Vec<crate::storage::ObjectInfo>, StoreError> { self.inner.list(p) }
        fn delete(&self, k: &str) -> Result<(), StoreError> { self.inner.delete(k) }
        fn stat(&self, k: &str) -> Result<crate::storage::ObjectInfo, StoreError> { self.inner.stat(k) }
    }

    fn log_row(line: &str) -> Vec<StreamData> {
        vec![StreamData { labels: vec![("host".into(), "h".into())],
            entries: vec![LogEntry { t: 1, line: line.into(), fields: Default::default() }] }]
    }

    fn checkpoint_writer(bucket: Arc<dyn ObjectStore>, dir: &Path, cfg: EngineConfig) -> Arc<UnifiedDb> {
        // Keep per-write sync and rotation, with page-sized segments for the handful of records.
        let wal = SegmentedWal::open_with_max_segment(dir.join("wal"), 4096).unwrap();
        wal.set_max_bytes(cfg.ingest_limits.wal_bytes);
        let mut db = UnifiedDb::new_with_base_config(bucket, dir.join("vec"), cfg, 1 << 20).unwrap();
        db.wal = Some(Arc::new(wal));
        Arc::new(db)
    }

    fn wait_for_checkpoint_cut(db: &UnifiedDb) {
        let deadline = Instant::now() + std::time::Duration::from_millis(500);
        while db.detached.state.lock().unwrap().epoch == 0 {
            assert!(Instant::now() < deadline, "checkpoint did not reach its cut");
            std::thread::yield_now();
        }
    }

    fn sorted_msgs(db: &UnifiedDb, tenant: &str) -> Vec<String> {
        let mut messages = Vec::new();
        db.logs.scan_field(tenant, &LogQuery::default(), "_msg", &mut |_, _, line| {
            messages.push(String::from_utf8(line.to_vec()).unwrap());
            true
        }).unwrap();
        messages.sort();
        messages
    }

    #[test]
    fn checkpoint_keeps_segments_of_failed_or_retained_heads() {
        let dir = std::env::temp_dir().join(format!("checkpoint-retained-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let open = |b: Arc<TestBucket>| UnifiedDb::new_with_wal_and_config(b, dir.join("vec"), dir.join("wal"), cfg.clone(), 1 << 20).unwrap();
        let db = checkpoint_writer(bucket.clone(), &dir, cfg.clone());
        db.append_logs_owned("t1", log_row("a")).unwrap();
        bucket.fail.store(true, Ordering::SeqCst);
        assert!(db.flush_all("t1").is_err());
        assert!(db.wal().unwrap().active_bytes() > 0, "a failed put deleted its WAL records");
        bucket.fail.store(false, Ordering::SeqCst);
        db.append_logs_owned("t2", log_row("b")).unwrap();
        db.flush_all("t1").unwrap();
        assert!(db.wal().unwrap().active_bytes() > 0, "tenant t2's head still needs its records");
        db.flush_all("t2").unwrap();
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        drop(db);
        let (db, replayed) = open(bucket);
        assert_eq!(replayed, 0);
        assert_eq!(sorted_msgs(&db, "t1"), ["a"]);
        assert_eq!(sorted_msgs(&db, "t2"), ["b"]);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_crash_after_cut_before_put_keeps_acknowledged_rows() {
        let dir = std::env::temp_dir().join(format!("checkpoint-crash-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let db = checkpoint_writer(bucket.clone(), &dir, cfg.clone());
        db.append_logs_owned("t", log_row("before")).unwrap();
        let (entered, release) = bucket.hold();
        let flusher = { let db = db.clone(); std::thread::spawn(move || db.flush_all("t")) };
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        // The flush is between its cut and its put; ingest must not wait for it.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let writer = { let db = db.clone(); std::thread::spawn(move || { db.append_logs_owned("t", log_row("during")).unwrap(); done_tx.send(()).unwrap(); }) };
        done_rx.recv_timeout(std::time::Duration::from_millis(500)).expect("ingest waited for an in-progress flush");
        writer.join().unwrap();
        fs::create_dir_all(dir.join("crash/wal")).unwrap();
        for e in fs::read_dir(dir.join("wal")).unwrap() {
            let e = e.unwrap();
            if e.path().extension().is_some_and(|ext| ext == "log") {
                fs::copy(e.path(), dir.join("crash/wal").join(e.file_name())).unwrap();
            }
        }
        release.send(()).unwrap();
        flusher.join().unwrap().unwrap();
        assert!(db.wal().unwrap().active_bytes() > 0, "the post-cut record was deleted");
        assert_eq!(sorted_msgs(&db, "t"), ["before", "during"]);
        // Reopen the WAL as it was mid-put against a bucket the put never reached.
        let (crashed, replayed) = UnifiedDb::new_with_wal_and_config(MemBucket::new(), dir.join("crash/vec"), dir.join("crash/wal"), cfg, 1 << 20).unwrap();
        assert_eq!(replayed, 2);
        assert_eq!(sorted_msgs(&crashed, "t"), ["before", "during"]);
        drop((db, crashed));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_keeps_segments_when_a_detached_flush_fails() {
        let dir = std::env::temp_dir().join(format!("checkpoint-detached-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let db = checkpoint_writer(bucket.clone(), &dir, cfg);
        let (entered, release) = bucket.hold();
        bucket.fail.store(true, Ordering::SeqCst);
        db.append_logs_owned("t", log_row("a")).unwrap();
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        let checkpoint = { let db = db.clone(); std::thread::spawn(move || db.flush_all("t")) };
        wait_for_checkpoint_cut(&db);
        assert!(!checkpoint.is_finished());
        release.send(()).unwrap();
        assert!(checkpoint.join().unwrap().is_err());
        assert!(db.wal().unwrap().active_bytes() > 0, "segments deleted after a failed detached flush");
        bucket.fail.store(false, Ordering::SeqCst);
        db.flush_all("t").unwrap();
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        assert_eq!(sorted_msgs(&db, "t"), ["a"]);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn background_discovery_survives_restart_and_respects_explicit_ownership() {
        let dir = std::env::temp_dir().join(format!("background-discovery-{}", std::process::id()));
        let bucket = MemBucket::new();
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let db = UnifiedDb::new_with_base_config(bucket.clone(), dir.join("first"), cfg.clone(), 1 << 20).unwrap();
        db.append_logs_owned("archived", log_row("stored")).unwrap();
        db.flush_all("archived").unwrap();
        drop(db);
        let standalone = UnifiedDb::new_with_base_config(bucket.clone(), dir.join("standalone"), cfg.clone(), 1 << 20).unwrap();
        assert!(standalone.owned_tenants().is_empty());
        assert!(standalone.background_tenants(false).is_empty());
        assert_eq!(standalone.background_tenants(true), vec!["archived"]);
        // Once maintained it is this process's, with no listing.
        standalone.maintain_all("archived", 0).unwrap();
        assert_eq!(standalone.background_tenants(false), vec!["archived"]);
        let fleet = UnifiedDb::new_with_base_config(bucket, dir.join("fleet"), EngineConfig { read_peers: false, ..cfg }, 1 << 20).unwrap();
        assert!(fleet.background_tenants(true).is_empty());
        fleet.register_tenant("assigned").unwrap();
        assert_eq!(fleet.background_tenants(true), vec!["assigned"]);
        drop((standalone, fleet));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn restart_recovers_only_assigned_tenants_with_this_owners_data() {
        use crate::storage::{ManifestDoc, MeteredStore, encode_manifest_doc};
        let dir = std::env::temp_dir().join(format!("owner-discovery-{}", std::process::id()));
        let bucket = MeteredStore::new(MemBucket::new());
        let cfg = EngineConfig { owner: "w".into(), read_peers: false, manifest_interval: 100, ..Default::default() };
        let open = || UnifiedDb::new_with_base_config(bucket.clone(), &dir, cfg.clone(), 1 << 20).unwrap();
        let first = open();
        first.append_logs_owned("tail", log_row("pending manifest")).unwrap();
        first.flush_logs("tail").unwrap();
        drop(first);
        bucket.delete("logs/tail/_manifest/w.json").unwrap();
        let manifest = encode_manifest_doc(&ManifestDoc::default());
        for key in ["metrics/idle/_manifest/w.json", "traces/peer/_manifest/w2.json", "metrics/moved/_manifest/w.json"] {
            bucket.put(key, &manifest).unwrap();
        }
        bucket.put("metrics/unrelated/raw/w2/19700101/1-1-1.tsm", b"").unwrap();
        let restarted = open();
        restarted.register_discovered_tenants(|tenant| tenant != "moved").unwrap();
        let after_startup = bucket.stats().list;
        assert_eq!(restarted.background_tenants(true), vec!["idle", "tail"]);
        assert_eq!(bucket.stats().list, after_startup);
        assert_eq!(sorted_msgs(&restarted, "tail"), ["pending manifest"]);
        drop(restarted);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_retries_a_head_deferred_behind_an_upload() {
        let dir = std::env::temp_dir().join(format!("checkpoint-deferred-{}", std::process::id()));
        let bucket = TestBucket::new();
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let db = checkpoint_writer(bucket.clone(), &dir, cfg);
        let (entered, release) = bucket.hold();
        db.append_logs_owned("t", log_row("first")).unwrap();
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        db.append_logs_owned("t", log_row("second")).unwrap();
        let snapshot = db.owned_snapshot("t", [0; 3], 2, &crate::fleet::HeadFilter::default(), 1 << 20).unwrap();
        assert_eq!(sorted_msgs(&db.query_view("t", snapshot), "t"), ["first", "second"]);
        let charge = db.admission.head_bytes("t", WAL_TAG_LOGS);
        assert!(charge > 0);
        let checkpoint = { let db = db.clone(); std::thread::spawn(move || db.flush_all("t")) };
        wait_for_checkpoint_cut(&db);
        {
            let _gate = db.checkpoint_gate.read().unwrap();
            assert_eq!(db.admission.head_bytes("t", WAL_TAG_LOGS), charge);
        }
        release.send(()).unwrap();
        checkpoint.join().unwrap().unwrap();
        assert!(db.logs.active_head_tenants().is_empty());
        assert_eq!(db.ingest_retained_bytes(), 0);
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        assert_eq!(sorted_msgs(&db, "t"), ["first", "second"]);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn final_flush_retries_rows_a_failed_background_flush_returned() {
        let dir = std::env::temp_dir().join(format!("flush-retry-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let db = Arc::new(UnifiedDb::new_with_base_config(bucket.clone(), dir.join("vec"), cfg, 1 << 20).unwrap());
        let (entered, release) = bucket.hold();
        bucket.fail_once.store(true, Ordering::SeqCst);
        db.append_logs_owned("t", log_row("a")).unwrap();
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        let flusher = { let db = db.clone(); std::thread::spawn(move || db.flush_all("t")) };
        wait_for_checkpoint_cut(&db);
        assert!(!flusher.is_finished());
        release.send(()).unwrap();
        flusher.join().unwrap().unwrap();
        assert!(db.logs.active_head_tenants().is_empty());
        assert_eq!(sorted_msgs(&db, "t"), ["a"]);
        drop(db);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_full_head_waits_for_the_flush_ahead_of_it() {
        let bucket = TestBucket::new();
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let dir = std::env::temp_dir().join(format!("head-stall-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new_with_base_config(bucket.clone(), dir, cfg, 1 << 20).unwrap());
        let (entered, release) = bucket.hold();
        db.append_logs_owned("t", log_row("a")).unwrap();
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        // The head was empty, so this goes in and fills it behind the held flush.
        db.append_logs_owned("t", log_row("b")).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let writer = { let db = db.clone(); std::thread::spawn(move || { db.append_logs_owned("t", log_row("c")).unwrap(); done_tx.send(()).unwrap(); }) };
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(), "a full head grew past the flush ahead of it");
        release.send(()).unwrap();
        done_rx.recv_timeout(std::time::Duration::from_millis(500)).expect("the writer stayed stalled after the flush");
        writer.join().unwrap();
        db.flush_all("t").unwrap();
        assert_eq!(sorted_msgs(&db, "t"), ["a", "b", "c"]);
    }

    #[test]
    fn ingest_admission_refuses_until_a_flush_releases_it() {
        let limits = crate::ingestion::IngestLimits { memory_bytes: 64 << 10, tenant_bytes: 64 << 10, ..Default::default() };
        let cfg = EngineConfig { head_flush_bytes: 0, manifest_interval: 0, ingest_limits: limits, ..Default::default() };
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), std::env::temp_dir().join(format!("admit-flush-{}", std::process::id())), cfg, 1 << 20).unwrap();
        let mut accepted = 0;
        let refusal = loop {
            match db.append_logs_owned("t", log_row(&"x".repeat(900))) { Ok(_) => accepted += 1, Err(e) => break e }
        };
        assert!(refusal.starts_with("resource exhausted:") && accepted > 20, "{accepted}: {refusal}");
        assert!(db.ingest_retained_bytes() > 32 << 10);
        db.flush_all("t").unwrap();
        assert_eq!(db.ingest_retained_bytes(), 0);
        db.append_logs_owned("t", log_row("after")).unwrap();
    }

    #[test]
    fn wal_limit_rejects_before_publishing_ownership() {
        let dir = std::env::temp_dir().join(format!("wal-admission-{}", std::process::id()));
        let cfg = EngineConfig { ingest_limits: crate::ingestion::IngestLimits { wal_bytes: 1, ..Default::default() }, ..Default::default() };
        let (db, _) = UnifiedDb::new_with_wal_and_config(MemBucket::new(), dir.join("vec"), dir.join("wal"), cfg, 4096).unwrap();
        assert!(db.append_logs_owned("t",log_row("x")).unwrap_err().contains("resource exhausted"));
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        assert_eq!(db.ingest_retained_bytes(), 0);
        assert!(sorted_msgs(&db, "t").is_empty());
        drop(db); std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn one_tenants_failed_flush_spares_the_others() {
        let dir = std::env::temp_dir().join(format!("flush-tenant-failure-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        *bucket.fail_prefix.lock().unwrap() = Some("logs/bad/");
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let db = Arc::new(UnifiedDb::new_with_base_config(bucket.clone(), dir.join("vec"), cfg, 1 << 20).unwrap());
        db.append_logs_owned("bad", log_row("x")).unwrap();
        db.append_logs_owned("good", log_row("y")).unwrap();
        // "bad"'s detached flush fails after "good"'s cut.
        let (entered, release) = bucket.hold();
        let logs = db.logs.clone();
        let detaching = db.logs.clone();
        db.tracked_flush("bad", WAL_TAG_LOGS, true, move || detaching.detach("bad", false), move |t, h| logs.persist(t, h)).unwrap();
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        let flusher = { let db = db.clone(); std::thread::spawn(move || db.flush_all("good")) };
        wait_for_checkpoint_cut(&db);
        assert!(!flusher.is_finished());
        release.send(()).unwrap();
        flusher.join().unwrap().unwrap();
        db.append_logs_owned("good", log_row("z")).unwrap();
        let day_ms = 86_400_000;
        assert!(db.flush_and_maintain_all_tenants(10 * day_ms).is_err());
        assert_eq!(db.logs.active_head_tenants(), vec!["bad".to_string()]);
        let levels: Vec<String> = db.logs.engine().list_objects("good").unwrap().into_iter().map(|o| o.level).collect();
        assert!(!levels.is_empty() && levels.iter().all(|l| l != "raw"), "maintain skipped tenant good: {levels:?}");
        assert_eq!(sorted_msgs(&db, "good"), ["y", "z"]);
        drop(db);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn one_cut_retires_segments_under_multi_tenant_ingest() {
        let dir = std::env::temp_dir().join(format!("flush-multi-tenant-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let db = checkpoint_writer(MemBucket::new(), &dir, cfg);
        db.append_logs_owned("t1", log_row("a")).unwrap();
        db.append_logs_owned("t2", log_row("b")).unwrap();
        db.flush_all("t1").unwrap();
        db.append_logs_owned("t1", log_row("c")).unwrap();
        db.flush_all("t2").unwrap();
        assert!(db.wal().unwrap().active_bytes() > 0, "per-tenant cuts never see every head empty");
        assert!(db.flush_tenants(&["t1".into(), "t2".into()]).unwrap().is_empty());
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        drop(db);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn metrics_wal_replays_mixed_formats_in_record_order() {
        let dir = std::env::temp_dir().join(format!("pikatel-mixed-metrics-wal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let batch = |samples| vec![SeriesData { labels: vec![("__name__".into(), "metric".into())], samples }];
        {
            let (db, _) = UnifiedDb::new_with_wal(bucket.clone(), dir.join("vec"), dir.join("wal"), "writer", 1 << 20).unwrap();
            let legacy = crate::metrics::encode_metrics(&batch(vec![Sample { t: 1, v: 1.0 }])).unwrap();
            db.wal().unwrap().append(WAL_TAG_METRICS, "tenant", &legacy).unwrap();
            db.append_metrics("tenant", &batch(vec![
                Sample { t: 1, v: 2.0 }, Sample { t: 2, v: -0.0 },
                Sample { t: 3, v: f64::from_bits(0x7ff8_0000_0000_0123) }, Sample { t: 4, v: f64::from_bits(1) },
            ])).unwrap();
        }
        let (db, replayed) = UnifiedDb::new_with_wal(bucket, dir.join("vec"), dir.join("wal"), "reader", 1 << 20).unwrap();
        assert_eq!(replayed, 2);
        let rows = db.metrics.select("tenant", 0, 4, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].samples.iter().map(|s| (s.t, s.v.to_bits())).collect::<Vec<_>>(),
                   vec![(1, 2.0f64.to_bits()), (2, (-0.0f64).to_bits()), (3, 0x7ff8_0000_0000_0123), (4, 1)]);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_metrics_wal_payload_fails_recovery_instead_of_dropping_samples() {
        let dir = std::env::temp_dir().join(format!("pikatel-invalid-metrics-wal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        {
            let (db, _) = UnifiedDb::new_with_wal(bucket.clone(), dir.join("vec"), dir.join("wal"), "writer", 1 << 20).unwrap();
            db.wal().unwrap().append(WAL_TAG_METRICS, "tenant", b"unsupported metrics payload").unwrap();
        }
        assert!(UnifiedDb::new_with_wal(bucket, dir.join("vec"), dir.join("wal"), "reader", 1 << 20).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_worker_persists_replayed_rows_and_checkpoints_the_wal() {
        let dir = std::env::temp_dir().join(format!("wal-worker-{}", std::process::id()));
        let bucket = TestBucket::new();
        let open = || UnifiedDb::new_with_wal(bucket.clone(), dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
        let (writer, _) = open();
        writer.append_logs_owned("t", log_row("before restart")).unwrap();
        drop(writer);

        let (db, replayed) = open();
        assert_eq!(replayed, 1);
        let db = Arc::new(db);
        let (entered, release) = bucket.hold();
        let worker = db.start_background_worker(1);
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        release.send(()).unwrap();
        worker.stop();
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        assert_eq!(sorted_msgs(&db, "t"), ["before restart"]);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn log_ingest_paths_store_nanoseconds() {
        let dir = std::env::temp_dir().join(format!("pikatel_log_ns_{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w1", 8 << 20).unwrap();
        let post = |path: &str, q: &str, body: &str| {
            let r = crate::server::dispatch(&db, "POST", path, q, "t1", "", body.as_bytes());
            assert_eq!(r.status, 200, "{path}: {}", String::from_utf8_lossy(&r.body));
        };
        // One entry per ingest path, each sending a different unit.
        post(
            "/v1/logs/ingest",
            "",
            r#"{"labels":{"service":"json"},"entries":[{"t":1700000001000,"line":"ms"}],"flush":true}"#,
        );
        post("/insert/jsonline", "", r#"{"_time":"2023-11-14T22:13:22.5Z","service":"nd","_msg":"rfc"}"#);
        post(
            "/loki/api/v1/push",
            "flush=true",
            r#"{"streams":[{"stream":{"service":"loki"},"values":[["1700000003000000000","ns"]]}]}"#,
        );
        post(
            "/v1/logs",
            "",
            r#"{"resourceLogs":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"otlp"}}]},"scopeLogs":[{"logRecords":[{"timeUnixNano":"0","observedTimeUnixNano":"1700000004000000000","body":{"stringValue":"observed"}}]}]}]}"#,
        );

        let streams = db.logs.query("t1", &LogQuery::default()).unwrap();
        let mut rows = Vec::new();
        for stream in &streams {
            let (_, service) = stream.labels.iter().find(|(k, _)| k == "service").unwrap();
            rows.extend(stream.entries.iter().map(|e| (service.as_str(), e.t)));
        }
        rows.sort_unstable();
        assert_eq!(rows, [
            ("json", 1_700_000_001_000_000_000),
            ("loki", 1_700_000_003_000_000_000),
            ("nd", 1_700_000_002_500_000_000),
            ("otlp", 1_700_000_004_000_000_000),
        ]);
        let _ = fs::remove_dir_all(&dir);
    }
}

