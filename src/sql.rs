//! Unified Multi-Signal SQL & Turbopuffer Query Engine (`SELECT ... FROM logs | metrics | traces | <namespace>`).

pub use crate::text::{
    CmpOp, OrderBySpec, SelectItem, SqlExpr, SqlQueryPlan, SqlQueryResult, parse_sql_query,
    parse_where_expr, run_sql_query, run_tpuf_query,
};

use crate::logs::{LogEntry, LogQuery, LogsStore, NumCmpOp, StreamData};
use crate::metrics::{LabelMatcher, MatchOp, MetricsStore, SeriesData, decode_metrics_budgeted};
use crate::storage::{EngineConfig, ObjMeta, ObjectStore, SegmentedWal, StoreError};
use crate::traces::{SearchRequest, Span, TracesStore, entry_to_span};
use crate::vectors::VectorStore;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SqlAggKind {
    Sum,
    Avg,
    Min,
    Max,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SqlSelectItem {
    Column(String),
    CountStar,
    Agg { kind: SqlAggKind, col: String },
}

#[derive(Clone, Debug, PartialEq)]
pub enum SqlOrderBy {
    None,
    CountDesc,
    FieldAsc(String),
    FieldDesc(String),
    Bm25(String),
    Hybrid(String),
    Ann(Vec<f32>),
}

#[derive(Clone, Debug)]
pub struct SqlQuery {
    pub select: Vec<SqlSelectItem>,
    pub from_table: String,
    pub filter: Option<SqlExpr>,
    pub group_by: Option<String>,
    pub order_by: SqlOrderBy,
    pub limit: usize,
}

pub fn parse_unified_sql(sql: &str) -> Result<SqlQuery, String> {
    let s = sql.trim().trim_end_matches(';').trim();
    let upper = s.to_ascii_uppercase();
    if !upper.starts_with("SELECT ") {
        return Err("SQL must start with SELECT".into());
    }
    let from_pos = find_kw(&upper, " FROM ").ok_or("SQL missing FROM clause")?;
    let select_str = s[7..from_pos].trim();
    let mut select = Vec::new();
    for part in select_str.split(',') {
        let p = part.trim();
        let pu = p.to_ascii_uppercase();
        if pu == "COUNT(*)" || pu.starts_with("COUNT(*)") {
            select.push(SqlSelectItem::CountStar);
        } else if let Some(inner) = strip_func(&pu, p, "SUM(") {
            select.push(SqlSelectItem::Agg {
                kind: SqlAggKind::Sum,
                col: inner,
            });
        } else if let Some(inner) = strip_func(&pu, p, "AVG(") {
            select.push(SqlSelectItem::Agg {
                kind: SqlAggKind::Avg,
                col: inner,
            });
        } else if let Some(inner) = strip_func(&pu, p, "MIN(") {
            select.push(SqlSelectItem::Agg {
                kind: SqlAggKind::Min,
                col: inner,
            });
        } else if let Some(inner) = strip_func(&pu, p, "MAX(") {
            select.push(SqlSelectItem::Agg {
                kind: SqlAggKind::Max,
                col: inner,
            });
        } else {
            let col = p
                .split_whitespace()
                .next()
                .unwrap_or(p)
                .trim_matches('"')
                .trim_matches('`')
                .to_string();
            select.push(SqlSelectItem::Column(col));
        }
    }

    let rest = &s[from_pos + 6..];
    let rest_upper = rest.to_ascii_uppercase();

    let where_pos = find_kw(&rest_upper, " WHERE ");
    let group_pos = find_kw(&rest_upper, " GROUP BY ");
    let order_pos = find_kw(&rest_upper, " ORDER BY ");
    let limit_pos = find_kw(&rest_upper, " LIMIT ");

    let table_end = [where_pos, group_pos, order_pos, limit_pos]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(rest.len());
    let from_table = rest[..table_end]
        .trim()
        .trim_matches('"')
        .trim_matches('`')
        .to_string();

    let filter = if let Some(wp) = where_pos {
        let w_end = [group_pos, order_pos, limit_pos]
            .into_iter()
            .flatten()
            .filter(|&x| x > wp)
            .min()
            .unwrap_or(rest.len());
        let w_str = rest[wp + 7..w_end].trim();
        Some(parse_where_expr(w_str)?)
    } else {
        None
    };

    let group_by = if let Some(gp) = group_pos {
        let g_end = [order_pos, limit_pos]
            .into_iter()
            .flatten()
            .filter(|&x| x > gp)
            .min()
            .unwrap_or(rest.len());
        Some(
            rest[gp + 10..g_end]
                .trim()
                .trim_matches('"')
                .trim_matches('`')
                .to_string(),
        )
    } else {
        None
    };

    let order_by = if let Some(op) = order_pos {
        let o_end = limit_pos
            .filter(|&x| x > op)
            .unwrap_or(rest.len());
        let o_str = rest[op + 10..o_end].trim();
        parse_order_by_clause(o_str)?
    } else {
        SqlOrderBy::None
    };

    let limit = if let Some(lp) = limit_pos {
        rest[lp + 7..]
            .trim()
            .split_whitespace()
            .next()
            .unwrap_or("10")
            .parse::<usize>()
            .unwrap_or(10)
    } else {
        100
    };

    Ok(SqlQuery {
        select,
        from_table,
        filter,
        group_by,
        order_by,
        limit,
    })
}

fn find_kw(upper: &str, kw: &str) -> Option<usize> {
    let bytes = upper.as_bytes();
    let kw_b = kw.as_bytes();
    let mut in_quote = false;
    let mut i = 0usize;
    while i + kw_b.len() <= bytes.len() {
        if bytes[i] == b'\'' {
            in_quote = !in_quote;
        } else if !in_quote && &bytes[i..i + kw_b.len()] == kw_b {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn strip_func(pu: &str, orig: &str, prefix: &str) -> Option<String> {
    if pu.starts_with(prefix) {
        let close = orig.find(')')?;
        Some(
            orig[prefix.len()..close]
                .trim()
                .trim_matches('"')
                .trim_matches('`')
                .to_string(),
        )
    } else {
        None
    }
}

fn parse_order_by_clause(s: &str) -> Result<SqlOrderBy, String> {
    let su = s.to_ascii_uppercase();
    if let Some(q) = strip_func(&su, s, "BM25(") {
        return Ok(SqlOrderBy::Bm25(q.trim_matches('\'').trim_matches('"').to_string()));
    }
    if let Some(q) = strip_func(&su, s, "HYBRID(") {
        return Ok(SqlOrderBy::Hybrid(
            q.trim_matches('\'').trim_matches('"').to_string(),
        ));
    }
    if let Some(vec_str) = strip_func(&su, s, "ANN(").or_else(|| strip_func(&su, s, "VECTOR_SIM(")) {
        let inner = vec_str.trim().trim_start_matches('[').trim_end_matches(']');
        let mut vec = Vec::new();
        for p in inner.split(',') {
            let pt = p.trim();
            if !pt.is_empty() {
                vec.push(pt.parse::<f32>().map_err(|e| e.to_string())?);
            }
        }
        return Ok(SqlOrderBy::Ann(vec));
    }
    if su.starts_with("COUNT") {
        return Ok(SqlOrderBy::CountDesc);
    }
    let parts: Vec<&str> = s.split_whitespace().collect();
    let col = parts.first().copied().unwrap_or("").to_string();
    let desc = parts
        .get(1)
        .map(|d| d.eq_ignore_ascii_case("DESC"))
        .unwrap_or(false);
    if desc {
        Ok(SqlOrderBy::FieldDesc(col))
    } else {
        Ok(SqlOrderBy::FieldAsc(col))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SqlQueryTelemetry {
    pub objects_total: usize,
    pub objects_pruned_by_bloom: usize,
    pub objects_scanned: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SqlResultTable {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub matched_rows: usize,
    pub wall_ms: f64,
    pub telemetry: SqlQueryTelemetry,
}

/// Owns scratch reservations until the caller finishes or abandons transmission.
pub struct PreparedSqlResponse {
    prefix: String,
    rows: crate::resources::SpillBuffer,
    suffix: String,
}
impl PreparedSqlResponse {
    pub fn content_length(&self) -> u64 { self.prefix.len() as u64 + self.rows.len() + self.suffix.len() as u64 }
    pub fn is_spilled(&self) -> bool { self.rows.is_spilled() }
    pub fn write_to(&mut self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        out.write_all(self.prefix.as_bytes())?;
        self.rows.copy_to(out)?;
        out.write_all(self.suffix.as_bytes())
    }
}

impl SqlResultTable {
    pub fn to_json(&self) -> String {
        // Debug formatting would emit Rust's `\u{..}` escapes, which are not JSON.
        let quote = |s: &String| {
            let mut o = String::new();
            crate::api_loki::json_str(&mut o, s);
            o
        };
        let cols_json: Vec<String> = self.columns.iter().map(quote).collect();
        let rows_json: Vec<String> =
            self.rows.iter().map(|r| format!("[{}]", r.iter().map(quote).collect::<Vec<_>>().join(","))).collect();
        format!(
            "{{\"columns\":[{}],\"rows\":[{}],\"matched_rows\":{},\"wall_ms\":{:.4},\"telemetry\":{{\"objects_total\":{},\"objects_pruned_by_bloom\":{},\"objects_scanned\":{},\"cache_hits\":{},\"cache_misses\":{}}}}}",
            cols_json.join(","),
            rows_json.join(","),
            self.matched_rows,
            self.wall_ms,
            self.telemetry.objects_total,
            self.telemetry.objects_pruned_by_bloom,
            self.telemetry.objects_scanned,
            self.telemetry.cache_hits,
            self.telemetry.cache_misses,
        )
    }

    pub fn format_ascii_table(&self) -> String {
        let mut widths: Vec<usize> = self.columns.iter().map(|c| c.len().max(4)).collect();
        for r in &self.rows {
            for (i, cell) in r.iter().enumerate() {
                if i < widths.len() {
                    widths[i] = widths[i].max(cell.len().min(60));
                }
            }
        }
        let mut out = String::new();
        let sep: String = widths
            .iter()
            .map(|w| "-".repeat(*w + 2))
            .collect::<Vec<_>>()
            .join("+");
        let border = format!("+{}+\n", sep);
        out.push_str(&border);
        out.push('|');
        for (i, col) in self.columns.iter().enumerate() {
            out.push_str(&format!(" {:width$} |", col, width = widths[i]));
        }
        out.push('\n');
        out.push_str(&border);
        for r in &self.rows {
            out.push('|');
            for (i, cell) in r.iter().enumerate() {
                if i < widths.len() {
                    let disp = if cell.len() > 60 {
                        format!("{}...", &cell[..57])
                    } else {
                        cell.clone()
                    };
                    out.push_str(&format!(" {:width$} |", disp, width = widths[i]));
                }
            }
            out.push('\n');
        }
        out.push_str(&border);
        out.push_str(&format!(
            "{} rows matched in {:.2} ms (objects: {} total, {} pruned by Bloom, {} scanned | cache: +{} hits / +{} misses)\n",
            self.matched_rows,
            self.wall_ms,
            self.telemetry.objects_total,
            self.telemetry.objects_pruned_by_bloom,
            self.telemetry.objects_scanned,
            self.telemetry.cache_hits,
            self.telemetry.cache_misses,
        ));
        out
    }
}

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
    scratch: crate::resources::ScratchPool,
    scratch_dir: std::path::PathBuf,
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
struct DetachedState { slots: usize, epoch: u64, before_cut: usize, after_cut: usize, failed: HashSet<String> }

/// Bounds detached heads held in memory; further size-triggered writers wait.
const MAX_DETACHED_FLUSHES: usize = 2;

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
        drop(s);
        self.changed.notify_all();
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
        let scratch = resources.scratch().clone();
        let scratch_dir = base_cfg.spool_dir.clone();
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
            scratch, scratch_dir, resources,
            checkpoint_gate: Arc::default(),
            flush_cycle: Mutex::new(()),
            detached: Arc::default(),
            admission,
            _view_charges: Vec::new(),
        })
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
                            let (streams, _charge) = crate::log_wal::decode(payload, &db.memory_budget()).map_err(|e|
                                if e.starts_with("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) })?;
                            db.append_logs_owned(tenant, streams).map_err(StoreError::Io)?;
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
            let (rows, revision, objects) = self.logs.owned_snapshot(tenant, known[1], filter.logs.as_ref(), &[], &mut budget)?;
            snapshot.logs = rows; snapshot.revisions[1] = revision; snapshot.objects[1] = objects;
        }
        if mask & 4 != 0 {
            let (rows, revision, objects) = self.traces.logs_store().owned_snapshot(tenant, known[2], None, &filter.traces, &mut budget)?;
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
            vectors: self.vectors.clone(), wal: None, scratch: self.scratch.clone(), scratch_dir: self.scratch_dir.clone(), resources: self.resources.clone(),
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
    pub fn append_logs_owned(&self, tenant: &str, mut streams: Vec<StreamData>) -> Result<(), String> {
        if streams.is_empty() {
            return Ok(());
        }
        let check_fields = LogsStore::prepare_fields(&mut streams);
        let mut charge = self.admission.reserve(tenant, crate::ingestion::log_bytes(&streams))?;
        let wal_bytes = if self.wal.is_some() {
            Some(crate::log_wal::encode_fields(&streams, &self.memory_budget(), check_fields)?)
        } else {
            None
        };
        let full = {
            let _guard = self.checkpoint_gate.read().unwrap();
            if let (Some(wal), Some((bytes, _charge))) = (&self.wal, &wal_bytes) {
                wal.append(WAL_TAG_LOGS, tenant, bytes)
                    .map_err(|e| e.to_string())?;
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
        if spans.is_empty() {
            return Ok(());
        }
        let bytes = spans.iter().map(|sp| {
            let entry = crate::traces::span_to_entry(sp);
            crate::ingestion::log_bytes(&[StreamData { labels: sp.resource.clone(), entries: vec![entry] }])
        }).sum();
        let mut charge = self.admission.reserve(tenant, bytes)?;
        let wal_bytes = if self.wal.is_some() {
            let mut by_res: BTreeMap<String, StreamData> = BTreeMap::new();
            for sp in spans {
                let mut res = sp.resource.clone();
                crate::metrics::canonical_labels(&mut res);
                let rkey = crate::metrics::labels_key(&res);
                by_res
                    .entry(rkey)
                    .or_insert_with(|| StreamData {
                        labels: res,
                        entries: Vec::new(),
                    })
                    .entries
                    .push(crate::traces::span_to_entry(sp));
            }
            let streams: Vec<StreamData> = by_res.into_values().collect();
            Some(crate::log_wal::encode(&streams, &self.memory_budget())?)
        } else {
            None
        };
        let full = {
            let _guard = self.checkpoint_gate.read().unwrap();
            if let (Some(wal), Some((bytes, _charge))) = (&self.wal, &wal_bytes) {
                wal.append(WAL_TAG_TRACES, tenant, bytes)
                    .map_err(|e| e.to_string())?;
            }
            let (full, heap) = self.traces.publish_spans(tenant, spans);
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
        self.preload_maintain_tenant(tenant, signals)?;
        self.maintain_signals_ns(tenant, now_ns, signals)?;
        if signals.3 {
            let _ = self.vectors.maintain_tenant(tenant);
        }
        Ok(())
    }

    /// Loads any unloaded active signal manifests and vector namespace listings for `tenant` side
    /// by side so signals share one store round instead of probing one after another.
    fn preload_maintain_tenant(&self, tenant: &str, (do_m, do_l, do_t, do_v): (bool, bool, bool, bool)) -> Result<(), StoreError> {
        let (r_m, r_l, r_t) = std::thread::scope(|s| {
            let m = do_m.then(|| s.spawn(|| self.metrics.engine().ensure_loaded_for_maintain(tenant)));
            let l = do_l.then(|| s.spawn(|| self.logs.engine().ensure_loaded_for_maintain(tenant)));
            let t = do_t.then(|| s.spawn(|| self.traces.logs_store().engine().ensure_loaded_for_maintain(tenant)));
            if do_v {
                let _ = self.vectors.list_namespaces(tenant);
            }
            (
                m.map_or(Ok(()), |h| h.join().unwrap()),
                l.map_or(Ok(()), |h| h.join().unwrap()),
                t.map_or(Ok(()), |h| h.join().unwrap()),
            )
        });
        r_m?;
        r_l?;
        r_t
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
        self.preload_maintain_tenant(tenant, signals)?;
        // Vector namespaces are not in the revisions, so they compact once, not every pass.
        for _ in 0..1024 {
            let before = revisions();
            self.maintain_signals_ns(tenant, now_ns, signals)?;
            if revisions() == before { break; }
        }
        if signals.3 {
            let _ = self.vectors.maintain_tenant(tenant);
        }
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

    /// Executes a SQL query across `logs`, `metrics`, `traces`, or any `<namespace>` (or `<tenant>.<namespace>`) vector table!
    pub fn execute_sql(&self, tenant: &str, sql_str: &str) -> Result<SqlResultTable, String> {
        let t0 = Instant::now();
        let q = parse_unified_sql(sql_str)?;
        let table = q.from_table.to_ascii_lowercase();
        let mut res = match table.as_str() {
            "logs" => self.exec_sql_logs(tenant, &q)?,
            "metrics" => self.exec_sql_metrics(tenant, &q)?,
            "traces" => self.exec_sql_traces(tenant, &q)?,
            ns => self.exec_sql_vectors(tenant, ns, &q)?,
        };
        res.wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(res)
    }

    /// Prepares a spill-backed JSON response for unordered log projections and global
    /// aggregates. Ordering and grouping hold unbudgeted intermediate state, so they return
    /// None for the caller to run through `execute_sql`.
    pub fn prepare_sql_stream(&self, tenant: &str, q: &SqlQuery) -> Result<Option<PreparedSqlResponse>, String> {
        if !q.from_table.eq_ignore_ascii_case("logs") || q.group_by.is_some() || q.order_by != SqlOrderBy::None {
            return Ok(None);
        }
        let t0 = Instant::now();
        let mut rows = crate::resources::SpillBuffer::new(self.scratch.clone(), 1 << 20);
        let scratch_error = |e: std::io::Error| {
            if e.kind() == std::io::ErrorKind::WouldBlock { format!("resource exhausted: query scratch: {e}") }
            else { format!("query scratch: {e}") }
        };
        let mut first = true;
        let mut write_row = |values: &[String]| -> Result<(), String> {
            use std::io::Write;
            let mut out = rows.writer(&self.scratch_dir);
            (|| {
                if !first { out.write_all(b",")?; }
                out.write_all(b"[")?;
                for (i, value) in values.iter().enumerate() {
                    if i > 0 { out.write_all(b",")?; }
                    crate::api_loki::write_json_str(&mut out, value)?;
                }
                out.write_all(b"]")
            })().map_err(scratch_error)?;
            first = false;
            Ok(())
        };
        // Projections stream through the sink; a global aggregate returns its single row.
        let mut table = self.exec_sql_logs_with_sink(tenant, q, Some(&mut |row| write_row(&row)))?;
        for row in std::mem::take(&mut table.rows) { write_row(&row)?; }
        rows.finish().map_err(scratch_error)?;
        table.wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let envelope = table.to_json();
        let (prefix, suffix) = envelope.split_once("\"rows\":[]").ok_or("missing SQL response rows")?;
        Ok(Some(PreparedSqlResponse { prefix: format!("{prefix}\"rows\":["),
            rows, suffix: format!("]{suffix}") }))
    }

    fn exec_sql_logs(&self, tenant: &str, q: &SqlQuery) -> Result<SqlResultTable, String> {
        self.exec_sql_logs_with_sink(tenant, q, None)
    }

    fn exec_sql_logs_with_sink(&self, tenant: &str, q: &SqlQuery,
        mut sink: Option<&mut dyn FnMut(Vec<String>) -> Result<(), String>>,
    ) -> Result<SqlResultTable, String> {
        let mut lq = LogQuery {
            min_t: i64::MIN,
            max_t: i64::MAX,
            limit: 0,
            ..Default::default()
        };
        if let Some(ref expr) = q.filter {
            extract_log_predicates(expr, &mut lq);
        }

        let eq_pairs: Vec<(&str, &str)> = lq
            .matchers
            .iter()
            .filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str()))
            .collect();
        let (planned, total_objs, pruned_objs) = self
            .logs
            .engine()
            .plan_objects_with_stats(tenant, lq.min_t, lq.max_t, &eq_pairs)
            .unwrap_or_default();
        let st_before = self.logs.cache().stats();

        let finalize_telemetry = |mut tbl: SqlResultTable| -> SqlResultTable {
            let st_after = self.logs.cache().stats();
            tbl.telemetry = SqlQueryTelemetry {
                objects_total: total_objs,
                objects_pruned_by_bloom: pruned_objs,
                objects_scanned: planned.len(),
                cache_hits: st_after.hits.saturating_sub(st_before.hits),
                cache_misses: st_after.misses.saturating_sub(st_before.misses),
            };
            tbl
        };

        // Check for ORDER BY BM25('...') or ORDER BY HYBRID('...')
        match &q.order_by {
            SqlOrderBy::Bm25(text) => {
                let hits = self
                    .logs
                    .bm25_search(
                        tenant,
                        text,
                        lq.min_t,
                        lq.max_t,
                        &lq.matchers,
                        q.limit.max(10),
                    )
                    .map_err(|e| e.to_string())?;
                return Ok(finalize_telemetry(format_scored_log_hits(q, &hits)));
            }
            SqlOrderBy::Hybrid(text) => {
                let hits = self
                    .logs
                    .hybrid_search(
                        tenant,
                        text,
                        lq.min_t,
                        lq.max_t,
                        &lq.matchers,
                        q.limit.max(10),
                    )
                    .map_err(|e| e.to_string())?;
                return Ok(finalize_telemetry(format_scored_log_hits(q, &hits)));
            }
            _ => {}
        }

        let has_agg = q.group_by.is_some() || q.select.iter().any(|s| !matches!(s, SqlSelectItem::Column(_)));
        let mut groups: BTreeMap<String, (usize, Vec<RunningAgg>)> = BTreeMap::new();
        if has_agg && q.group_by.is_none() {
            groups.insert(String::new(), (0, vec![RunningAgg::default(); q.select.len()]));
        }
        let ordered = matches!(q.order_by, SqlOrderBy::FieldAsc(_) | SqlOrderBy::FieldDesc(_));
        let descending = matches!(q.order_by, SqlOrderBy::FieldDesc(_));
        let mut selected: Vec<RankedLogRow> = Vec::new();
        let mut top_rows: BinaryHeap<RankedLogRow> = BinaryHeap::new();
        let mut matched_rows = 0;
        let mut emitted = 0;
        let mut visit = |labels: &[(String, String)], e: &LogEntry| -> Result<(), String> {
            if q.filter.as_ref().is_some_and(|expr| !eval_sql_expr_on_log(expr, labels, e)) { return Ok(()); }
            matched_rows += 1;
            if has_agg {
                let key = q.group_by.as_ref().map_or_else(String::new, |col| resolve_log_col(col, labels, e));
                let state = groups.entry(key).or_insert_with(|| (0, vec![RunningAgg::default(); q.select.len()]));
                state.0 += 1;
                for (item, agg) in q.select.iter().zip(&mut state.1) {
                    if let SqlSelectItem::Agg { col, .. } = item {
                        if let Ok(v) = resolve_log_col(col, labels, e).parse::<f64>() { agg.add(v); }
                    }
                }
            } else {
                let row = q.select.iter().filter_map(|item| match item {
                    SqlSelectItem::Column(col) => Some(resolve_log_col(col, labels, e)), _ => None,
                }).collect();
                let key = match &q.order_by {
                    SqlOrderBy::FieldAsc(col) | SqlOrderBy::FieldDesc(col) => resolve_log_col(col, labels, e),
                    _ => String::new(),
                };
                let candidate = RankedLogRow { key, row, sequence: matched_rows, descending };
                if ordered && q.limit > 0 {
                    if top_rows.len() < q.limit {
                        top_rows.push(candidate);
                    } else if top_rows.peek().is_some_and(|worst| candidate < *worst) {
                        *top_rows.peek_mut().unwrap() = candidate;
                    }
                } else if q.limit == 0 || emitted < q.limit {
                    if let Some(sink) = &mut sink { sink(candidate.row)?; }
                    else { selected.push(candidate); }
                    emitted += 1;
                }
            }
            Ok(())
        };
        let fields = sql_log_fields(q);
        let fields: Option<Vec<&str>> = fields.as_ref().map(|f| f.iter().map(String::as_str).collect());
        let mut plan = self.logs.plan_blocks(tenant, &lq).map_err(|e| e.to_string())?;
        for i in 0..plan.blocks.len() {
            let labels = plan.blocks[i].labels.clone();
            for e in self.logs.read_block_fields(&mut plan, i, fields.as_deref())? { visit(&labels, &e)?; }
        }
        let mut error = None;
        self.logs.visit_head(tenant, &lq, |labels, entry| {
            if error.is_none() { error = visit(labels, entry).err(); }
        });
        if let Some(error) = error { return Err(error); }
        let columns: Vec<String> = q.select.iter().map(select_item_header).collect();
        let mut out_rows: Vec<Vec<String>> = if has_agg {
            groups.into_iter().map(|(key, (count, aggs))| {
                q.select.iter().zip(aggs).map(|(item, agg)| match item {
                    SqlSelectItem::Column(_) => key.clone(),
                    SqlSelectItem::CountStar => count.to_string(),
                    SqlSelectItem::Agg { kind, .. } => format_num(agg.value(*kind)),
                }).collect()
            }).collect()
        } else {
            if ordered && q.limit > 0 {
                selected = top_rows.into_sorted_vec();
            } else if ordered {
                selected.sort();
            }
            selected.into_iter().map(|candidate| candidate.row).collect()
        };
        if has_agg {
            let order = match &q.order_by {
                SqlOrderBy::CountDesc => columns.iter().position(|c| c == "count").map(|i| (i, true)),
                SqlOrderBy::FieldAsc(col) => columns.iter().position(|c| c.eq_ignore_ascii_case(col)).map(|i| (i, false)),
                SqlOrderBy::FieldDesc(col) => columns.iter().position(|c| c.eq_ignore_ascii_case(col)).map(|i| (i, true)),
                _ => None,
            };
            if let Some((i, desc)) = order {
                out_rows.sort_by(|a, b| { let ord = compare_sql_value(&a[i], &b[i]); if desc { ord.reverse() } else { ord } });
            }
            if q.limit > 0 { out_rows.truncate(q.limit); }
        }
        Ok(finalize_telemetry(SqlResultTable {
            columns, rows: out_rows, matched_rows, wall_ms: 0.0,
            telemetry: SqlQueryTelemetry::default(),
        }))
    }

    fn exec_sql_metrics(&self, tenant: &str, q: &SqlQuery) -> Result<SqlResultTable, String> {
        let mut matchers = Vec::new();
        if let Some(ref expr) = q.filter {
            extract_label_matchers(expr, &mut matchers);
        }
        let eq_pairs: Vec<(&str, &str)> = matchers
            .iter()
            .filter(|m| m.op == MatchOp::Eq && !m.value.is_empty())
            .map(|m| (m.name.as_str(), m.value.as_str()))
            .collect();
        let (planned, total_objs, pruned_objs) = self
            .metrics
            .engine()
            .plan_objects_with_stats(tenant, i64::MIN, i64::MAX, &eq_pairs)
            .unwrap_or_default();
        let st_before = self.metrics.cache().stats();

        let series = self
            .metrics
            .select(tenant, i64::MIN, i64::MAX, &matchers)
            .map_err(|e| e.to_string())?;
        let st_after = self.metrics.cache().stats();
        let telemetry = SqlQueryTelemetry {
            objects_total: total_objs,
            objects_pruned_by_bloom: pruned_objs,
            objects_scanned: planned.len(),
            cache_hits: st_after.hits.saturating_sub(st_before.hits),
            cache_misses: st_after.misses.saturating_sub(st_before.misses),
        };

        let mut samples = Vec::new();
        for sd in &series {
            for smp in &sd.samples {
                if let Some(ref expr) = q.filter {
                    if !eval_sql_expr_on_metric(expr, &sd.labels, smp.t, smp.v) {
                        continue;
                    }
                }
                samples.push((sd.labels.clone(), smp.t, smp.v));
            }
        }
        let matched_rows = samples.len();
        let has_agg = q.select.iter().any(|s| !matches!(s, SqlSelectItem::Column(_)));
        let columns: Vec<String> = q.select.iter().map(select_item_header).collect();

        if has_agg || q.group_by.is_some() {
            let mut groups: BTreeMap<String, Vec<&(Vec<(String, String)>, i64, f64)>> =
                BTreeMap::new();
            for row in &samples {
                let gkey = if let Some(ref gb_col) = q.group_by {
                    resolve_metric_col(gb_col, &row.0, row.1, row.2)
                } else {
                    String::new()
                };
                groups.entry(gkey).or_default().push(row);
            }
            let mut out_rows = Vec::new();
            for (gval, members) in groups {
                let mut r = Vec::new();
                for item in &q.select {
                    match item {
                        SqlSelectItem::Column(_) => r.push(gval.clone()),
                        SqlSelectItem::CountStar => r.push(members.len().to_string()),
                        SqlSelectItem::Agg { kind, col } => {
                            let vals: Vec<f64> = members
                                .iter()
                                .filter_map(|m| {
                                    resolve_metric_col(col, &m.0, m.1, m.2).parse::<f64>().ok()
                                })
                                .collect();
                            r.push(format_num(eval_agg_slice(*kind, &vals)));
                        }
                    }
                }
                out_rows.push(r);
            }
            sort_and_limit_rows(&mut out_rows, &q.order_by, q.limit);
            return Ok(SqlResultTable {
                columns,
                rows: out_rows,
                matched_rows,
                wall_ms: 0.0,
                telemetry,
            });
        }

        let mut out_rows = Vec::new();
        for (lbls, t, v) in &samples {
            let mut r = Vec::new();
            for item in &q.select {
                if let SqlSelectItem::Column(col) = item {
                    r.push(resolve_metric_col(col, lbls, *t, *v));
                }
            }
            out_rows.push(r);
            if q.limit > 0 && out_rows.len() >= q.limit {
                break;
            }
        }
        Ok(SqlResultTable {
            columns,
            rows: out_rows,
            matched_rows,
            wall_ms: 0.0,
            telemetry,
        })
    }

    fn exec_sql_traces(&self, tenant: &str, q: &SqlQuery) -> Result<SqlResultTable, String> {
        let mut req = SearchRequest {
            limit: q.limit.max(50),
            ..Default::default()
        };
        if let Some(ref expr) = q.filter {
            extract_trace_search_req(expr, &mut req);
        }
        let st_before = self.traces.logs_store().cache().stats();
        let total_objs = self
            .traces
            .logs_store()
            .engine()
            .list_objects(tenant)
            .map(|v| v.len())
            .unwrap_or(0);
        let summaries = self.traces.search(tenant, &req).map_err(|e| e.to_string())?;
        let st_after = self.traces.logs_store().cache().stats();
        let matched_rows = summaries.len();
        let columns: Vec<String> = q.select.iter().map(select_item_header).collect();
        let mut rows = Vec::new();
        for s in summaries.iter().take(q.limit.max(20)) {
            let mut r = Vec::new();
            for item in &q.select {
                match item {
                    SqlSelectItem::CountStar => r.push(matched_rows.to_string()),
                    SqlSelectItem::Column(c) => {
                        let val = match c.as_str() {
                            "trace_id" => s.trace_id.clone(),
                            "service" | "root_service" | "service.name" => s.root_service.clone(),
                            "name" | "root_name" => s.root_name.clone(),
                            "duration" | "duration_ns" => s.duration_ns.to_string(),
                            "span_count" => s.span_count.to_string(),
                            "start" | "start_ns" => s.start_ns.to_string(),
                            _ => String::new(),
                        };
                        r.push(val);
                    }
                    SqlSelectItem::Agg { .. } => r.push("0".into()),
                }
            }
            rows.push(r);
        }
        Ok(SqlResultTable {
            columns,
            rows,
            matched_rows,
            wall_ms: 0.0,
            telemetry: SqlQueryTelemetry {
                objects_total: total_objs,
                objects_pruned_by_bloom: 0,
                objects_scanned: total_objs,
                cache_hits: st_after.hits.saturating_sub(st_before.hits),
                cache_misses: st_after.misses.saturating_sub(st_before.misses),
            },
        })
    }

    fn exec_sql_vectors(
        &self,
        tenant: &str,
        namespace: &str,
        q: &SqlQuery,
    ) -> Result<SqlResultTable, String> {
        let columns: Vec<String> = q.select.iter().map(select_item_header).collect();
        let (resolved_tenant, resolved_ns) =
            VectorStore::resolve_tenant_and_namespace(tenant, namespace);
        let eff_tenant = if self
            .vectors
            .list_namespaces(&resolved_tenant)
            .contains(&resolved_ns)
            || !self
                .vectors
                .list_namespaces(crate::vectors::DEFAULT_TENANT)
                .contains(&resolved_ns)
        {
            resolved_tenant
        } else {
            crate::vectors::DEFAULT_TENANT.to_string()
        };

        let hits = match &q.order_by {
            SqlOrderBy::Ann(qvec) => self.vectors.query_ann_for_tenant(
                &eff_tenant,
                &resolved_ns,
                qvec,
                q.limit.max(10),
                8,
                q.filter.as_ref(),
            )?,
            SqlOrderBy::Bm25(text) | SqlOrderBy::Hybrid(text) => self
                .vectors
                .query_bm25_for_tenant(&eff_tenant, &resolved_ns, text, q.limit.max(10), q.filter.as_ref())?,
            _ => {
                return Err(format!(
                    "vector namespace '{}' query requires ORDER BY ANN([...]) or ORDER BY BM25('...')",
                    namespace
                ));
            }
        };

        let matched_rows = hits.len();
        let mut rows = Vec::with_capacity(hits.len());
        for h in hits {
            let mut r = Vec::with_capacity(q.select.len());
            for item in &q.select {
                if let SqlSelectItem::Column(c) = item {
                    let val = match c.as_str() {
                        "id" => h.id.clone(),
                        "_score" | "score" => format!("{:.4}", h.score),
                        "text" | "_msg" => h.text.clone(),
                        other => h.attributes.get(other).cloned().unwrap_or_default(),
                    };
                    r.push(val);
                }
            }
            rows.push(r);
        }
        Ok(SqlResultTable {
            columns,
            rows,
            matched_rows,
            wall_ms: 0.0,
            telemetry: SqlQueryTelemetry::default(),
        })
    }
}

fn format_scored_log_hits(q: &SqlQuery, hits: &[crate::logs::ScoredLogHit]) -> SqlResultTable {
    let columns: Vec<String> = q.select.iter().map(select_item_header).collect();
    let mut rows = Vec::with_capacity(hits.len());
    for h in hits.iter().take(q.limit.max(10)) {
        let mut r = Vec::with_capacity(q.select.len());
        for item in &q.select {
            if let SqlSelectItem::Column(c) = item {
                if c == "_score" || c == "score" {
                    r.push(format!("{:.4}", h.score));
                } else {
                    r.push(resolve_log_col(c, &h.labels, &h.entry));
                }
            }
        }
        rows.push(r);
    }
    SqlResultTable {
        columns,
        rows,
        matched_rows: hits.len(),
        wall_ms: 0.0,
        telemetry: SqlQueryTelemetry::default(),
    }
}

fn select_item_header(item: &SqlSelectItem) -> String {
    match item {
        SqlSelectItem::Column(c) => c.clone(),
        SqlSelectItem::CountStar => "count".to_string(),
        SqlSelectItem::Agg { kind, col } => format!("{:?}({})", kind, col).to_lowercase(),
    }
}

/// The fields a logs query reads beyond time and labels; None when it reads the line.
fn sql_log_fields(q: &SqlQuery) -> Option<Vec<String>> {
    fn expr_cols<'a>(e: &'a SqlExpr, out: &mut Vec<&'a str>) -> Option<()> {
        match e {
            SqlExpr::And(xs) | SqlExpr::Or(xs) => xs.iter().try_for_each(|x| expr_cols(x, out)),
            SqlExpr::Not(x) => expr_cols(x, out),
            SqlExpr::CmpStr { col, .. } | SqlExpr::CmpNum { col, .. } | SqlExpr::InList { col, .. }
            | SqlExpr::Like { col, .. } | SqlExpr::Regex { col, .. } => Some(out.push(col)),
            SqlExpr::Word(_) | SqlExpr::Contains(_) => None,
        }
    }
    let mut cols: Vec<&str> = q.group_by.iter().map(String::as_str).collect();
    for item in &q.select {
        match item {
            SqlSelectItem::Column(c) | SqlSelectItem::Agg { col: c, .. } => cols.push(c),
            SqlSelectItem::CountStar => {}
        }
    }
    if let SqlOrderBy::FieldAsc(c) | SqlOrderBy::FieldDesc(c) = &q.order_by {
        cols.push(c);
    }
    if let Some(e) = &q.filter {
        expr_cols(e, &mut cols)?;
    }
    if cols.iter().any(|c| matches!(*c, "_msg" | "line" | "message")) {
        return None;
    }
    cols.retain(|c| !is_log_time_col(c));
    cols.sort_unstable();
    cols.dedup();
    Some(cols.into_iter().map(String::from).collect())
}

fn resolve_log_col(
    col: &str,
    labels: &[(String, String)],
    e: &crate::logs::LogEntry,
) -> String {
    if col == "_msg" || col == "line" || col == "message" {
        return e.line.clone();
    }
    if col == "_time" {
        return crate::logs::format_rfc3339_ns(e.t);
    }
    if is_log_time_col(col) {
        return e.t.to_string();
    }
    if let Some((_, v)) = labels.iter().find(|(k, _)| k == col) {
        return v.clone();
    }
    if let Some(v) = e.fields.get(col) {
        return v.to_string();
    }
    String::new()
}

fn resolve_metric_col(
    col: &str,
    labels: &[(String, String)],
    t: i64,
    v: f64,
) -> String {
    match col {
        "value" | "v" => format_num(v),
        "timestamp" | "t" | "time" => t.to_string(),
        "name" | "__name__" => labels
            .iter()
            .find(|(k, _)| k == "__name__")
            .map(|(_, val)| val.clone())
            .unwrap_or_default(),
        other => labels
            .iter()
            .find(|(k, _)| k == other)
            .map(|(_, val)| val.clone())
            .unwrap_or_default(),
    }
}

// The heap root is the worst retained row; arrival order breaks ties so LIMIT
// returns the same rows as a stable full sort.
struct RankedLogRow {
    key: String,
    row: Vec<String>,
    sequence: usize,
    descending: bool,
}

impl Ord for RankedLogRow {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.descending.cmp(&other.descending).then_with(|| {
            let order = compare_sql_value(&self.key, &other.key);
            if self.descending { order.reverse() } else { order }
        }).then_with(|| self.sequence.cmp(&other.sequence))
    }
}
impl PartialOrd for RankedLogRow {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}
impl PartialEq for RankedLogRow {
    fn eq(&self, other: &Self) -> bool { self.cmp(other).is_eq() }
}
impl Eq for RankedLogRow {}

// A numeric/non-numeric pair needs a fixed type order: lexical fallback would
// make values such as 2, 10 and 15a form a comparison cycle.
fn compare_sql_value(a: &str, b: &str) -> std::cmp::Ordering {
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(a), Ok(b)) => a.total_cmp(&b),
        (Ok(_), Err(_)) => std::cmp::Ordering::Less,
        (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
        (Err(_), Err(_)) => a.cmp(b),
    }
}

#[derive(Clone)]
struct RunningAgg { count: usize, sum: f64, min: f64, max: f64 }
impl Default for RunningAgg {
    fn default() -> Self { Self { count: 0, sum: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY } }
}
impl RunningAgg {
    fn add(&mut self, v: f64) {
        self.count += 1; self.sum += v; self.min = self.min.min(v); self.max = self.max.max(v);
    }
    fn value(&self, kind: SqlAggKind) -> f64 {
        if self.count == 0 { return 0.0; }
        match kind { SqlAggKind::Sum => self.sum, SqlAggKind::Avg => self.sum / self.count as f64,
            SqlAggKind::Min => self.min, SqlAggKind::Max => self.max }
    }
}

fn eval_agg_slice(kind: SqlAggKind, vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    match kind {
        SqlAggKind::Sum => vals.iter().sum(),
        SqlAggKind::Avg => vals.iter().sum::<f64>() / (vals.len() as f64),
        SqlAggKind::Min => vals.iter().copied().fold(f64::INFINITY, f64::min),
        SqlAggKind::Max => vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    }
}

fn format_num(v: f64) -> String {
    if (v.round() - v).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        format!("{:.4}", v)
    }
}

fn sort_and_limit_rows(rows: &mut Vec<Vec<String>>, order_by: &SqlOrderBy, limit: usize) {
    if matches!(order_by, SqlOrderBy::CountDesc | SqlOrderBy::FieldDesc(_)) {
        rows.sort_by(|a, b| {
            let ca = a.last().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let cb = b.last().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            cb.partial_cmp(&ca)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.first().cmp(&b.first()))
        });
    }
    if limit > 0 && rows.len() > limit {
        rows.truncate(limit);
    }
}

/// Log time columns: `t`/`timestamp`/`time` render as integer nanoseconds, `_time` as RFC3339.
fn is_log_time_col(col: &str) -> bool {
    matches!(col, "_time" | "t" | "timestamp" | "time")
}

/// Right-hand side of a time predicate in nanoseconds; literals of any unit are normalized.
fn log_time_rhs(expr: &SqlExpr) -> Option<(CmpOp, i64)> {
    match expr {
        SqlExpr::CmpNum { col, op, val } if is_log_time_col(col) => {
            Some((*op, crate::logs::normalize_ts_ns_f64(*val)))
        }
        SqlExpr::CmpStr { col, op, val } if is_log_time_col(col) => {
            crate::logs::parse_ts_ns(val).map(|v| (*op, v))
        }
        _ => None,
    }
}

fn cmp_i64(lhs: i64, op: CmpOp, rhs: i64) -> bool {
    match op {
        CmpOp::Eq => lhs == rhs,
        CmpOp::Ne => lhs != rhs,
        CmpOp::Gt => lhs > rhs,
        CmpOp::Ge => lhs >= rhs,
        CmpOp::Lt => lhs < rhs,
        CmpOp::Le => lhs <= rhs,
    }
}

fn extract_log_predicates(expr: &SqlExpr, lq: &mut LogQuery) {
    if let Some((op, v)) = log_time_rhs(expr) {
        match op {
            CmpOp::Gt => lq.min_t = lq.min_t.max(v.saturating_add(1)),
            CmpOp::Ge => lq.min_t = lq.min_t.max(v),
            CmpOp::Lt => lq.max_t = lq.max_t.min(v.saturating_sub(1)),
            CmpOp::Le => lq.max_t = lq.max_t.min(v),
            CmpOp::Eq => {
                lq.min_t = lq.min_t.max(v);
                lq.max_t = lq.max_t.min(v);
            }
            CmpOp::Ne => {}
        }
        return;
    }
    match expr {
        SqlExpr::And(items) => {
            for item in items {
                extract_log_predicates(item, lq);
            }
        }
        SqlExpr::CmpStr {
            col,
            op: CmpOp::Eq,
            val,
        } => {
            if col == "_msg" || col == "line" {
                lq.line_contains.push(val.clone());
            }
        }
        SqlExpr::Word(w) => {
            if !w.is_empty() && w.bytes().all(crate::text::is_word_byte) {
                lq.line_words.push(w.clone());
            } else {
                lq.line_contains.push(w.clone());
            }
        }
        SqlExpr::Contains(w) => {
            lq.line_contains.push(w.clone());
        }
        _ => {}
    }
}

fn eval_sql_expr_on_log(
    expr: &SqlExpr,
    labels: &[(String, String)],
    e: &crate::logs::LogEntry,
) -> bool {
    if let Some((op, v)) = log_time_rhs(expr) {
        return cmp_i64(e.t, op, v);
    }
    match expr {
        SqlExpr::And(items) => items.iter().all(|x| eval_sql_expr_on_log(x, labels, e)),
        SqlExpr::Or(items) => items.iter().any(|x| eval_sql_expr_on_log(x, labels, e)),
        SqlExpr::Not(x) => !eval_sql_expr_on_log(x, labels, e),
        SqlExpr::CmpStr { col, op, val } => {
            let actual = resolve_log_col(col, labels, e);
            match op {
                CmpOp::Eq => &actual == val,
                CmpOp::Ne => &actual != val,
                CmpOp::Gt => actual > *val,
                CmpOp::Ge => actual >= *val,
                CmpOp::Lt => actual < *val,
                CmpOp::Le => actual <= *val,
            }
        }
        SqlExpr::CmpNum { col, op, val } => {
            let actual_str = resolve_log_col(col, labels, e);
            let Ok(lhs) = actual_str.parse::<f64>() else {
                return false;
            };
            NumCmpOp::from_cmp(*op).eval(lhs, *val)
        }
        SqlExpr::InList { col, vals } => {
            let actual = resolve_log_col(col, labels, e);
            vals.iter().any(|v| v == &actual)
        }
        SqlExpr::Like { col, pattern } => {
            let actual = resolve_log_col(col, labels, e);
            sql_like_match(&actual, pattern)
        }
        SqlExpr::Regex { col, pattern } => {
            let actual = resolve_log_col(col, labels, e);
            actual.contains(pattern)
        }
        SqlExpr::Word(w) | SqlExpr::Contains(w) => {
            e.line.to_ascii_lowercase().contains(&w.to_ascii_lowercase())
        }
    }
}

fn extract_label_matchers(expr: &SqlExpr, out: &mut Vec<LabelMatcher>) {
    match expr {
        SqlExpr::And(items) => {
            for item in items {
                extract_label_matchers(item, out);
            }
        }
        SqlExpr::CmpStr {
            col,
            op: CmpOp::Eq,
            val,
        } if col != "value" && col != "v" && col != "t" && col != "timestamp" => {
            let name = if col == "name" {
                "__name__".to_string()
            } else {
                col.clone()
            };
            out.push(LabelMatcher {
                name,
                op: MatchOp::Eq,
                value: val.clone(),
            });
        }
        _ => {}
    }
}

fn eval_sql_expr_on_metric(
    expr: &SqlExpr,
    labels: &[(String, String)],
    t: i64,
    v: f64,
) -> bool {
    match expr {
        SqlExpr::And(items) => items.iter().all(|x| eval_sql_expr_on_metric(x, labels, t, v)),
        SqlExpr::Or(items) => items.iter().any(|x| eval_sql_expr_on_metric(x, labels, t, v)),
        SqlExpr::Not(x) => !eval_sql_expr_on_metric(x, labels, t, v),
        SqlExpr::CmpStr { col, op, val } => {
            let actual = resolve_metric_col(col, labels, t, v);
            match op {
                CmpOp::Eq => &actual == val,
                CmpOp::Ne => &actual != val,
                _ => false,
            }
        }
        SqlExpr::Like { col, pattern } => {
            let actual = resolve_metric_col(col, labels, t, v);
            sql_like_match(&actual, pattern)
        }
        SqlExpr::CmpNum { col, op, val } => {
            let lhs = match col.as_str() {
                "value" | "v" => v,
                "t" | "timestamp" | "time" => t as f64,
                _ => return false,
            };
            NumCmpOp::from_cmp(*op).eval(lhs, *val)
        }
        _ => true,
    }
}

impl NumCmpOp {
    fn from_cmp(op: CmpOp) -> Self {
        match op {
            CmpOp::Eq => NumCmpOp::Eq,
            CmpOp::Ne => NumCmpOp::NotEq,
            CmpOp::Gt => NumCmpOp::Gt,
            CmpOp::Ge => NumCmpOp::Gte,
            CmpOp::Lt => NumCmpOp::Lt,
            CmpOp::Le => NumCmpOp::Lte,
        }
    }
}

fn extract_trace_search_req(expr: &SqlExpr, req: &mut SearchRequest) {
    match expr {
        SqlExpr::And(items) => {
            for item in items {
                extract_trace_search_req(item, req);
            }
        }
        SqlExpr::CmpStr {
            col,
            op: CmpOp::Eq,
            val,
        } => match col.as_str() {
            "service" | "service.name" | "root_service" => req.service = val.clone(),
            "name" | "root_name" => req.name = val.clone(),
            "status" => req.status = val.clone(),
            other => req
                .attributes
                .push((other.trim_start_matches('.').to_string(), val.clone())),
        },
        SqlExpr::CmpNum { col, op, val } => {
            if col == "duration" || col == "duration_ns" {
                match op {
                    CmpOp::Gt | CmpOp::Ge => req.min_duration_ns = *val as i64,
                    CmpOp::Lt | CmpOp::Le => req.max_duration_ns = *val as i64,
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn sql_like_match(text: &str, pat: &str) -> bool {
    let trimmed = pat.trim_matches('%');
    if pat.starts_with('%') && pat.ends_with('%') {
        text.contains(trimmed)
    } else if pat.starts_with('%') {
        text.ends_with(trimmed)
    } else if pat.ends_with('%') {
        text.starts_with(trimmed)
    } else {
        text == pat
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logs::{LogEntry, StreamData};
    use crate::metrics::{Sample, SeriesData};
    use crate::storage::MemBucket;
    use crate::traces::{Span, SpanKind, StatusCode};
    use crate::vectors::ByovRecordInput;
    use std::collections::HashMap;
    use std::fs;
    use std::path::PathBuf;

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
    fn configured_memory_limit_combines_category_allowances() {
        let cfg = EngineConfig::default().with_memory_limit(100);
        let cache = cfg.resources.cache().reserve(60).unwrap();
        let scratch = cfg.resources.scratch().memory.reserve(30).unwrap();
        assert!(cfg.resources.compaction().reserve(11).is_err());
        assert_eq!(cfg.resources.memory().used(), 90);
        drop(cache);
        let work = cfg.resources.compaction().reserve(70).unwrap();
        assert_eq!(cfg.resources.memory().used(), 100);
        drop(work);
        drop(scratch);
        assert_eq!(cfg.resources.memory().used(), 0);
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

    fn stream(db: &UnifiedDb, sql: &str) -> Result<Option<PreparedSqlResponse>, String> {
        db.prepare_sql_stream("t", &parse_unified_sql(sql)?)
    }

    #[test]
    fn spill_response_matches_materialized_scan_and_releases_budget() {
        let dir = std::env::temp_dir().join(format!("sql-spill-{}", std::process::id()));
        let cfg = EngineConfig { spool_dir: dir.clone(), ..Default::default() }
            .with_resource_limits(crate::resources::ResourceLimits {
                scratch_memory_bytes: 0, scratch_disk_bytes: 1 << 20, ..Default::default()
            });
        let pool = cfg.resources.scratch().clone();
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), dir.join("vectors"), cfg, 1 << 20).unwrap();
        for batch in 0..2 {
            db.logs.append("t", &[StreamData { labels: vec![("service".into(), "a".into())],
                entries: (0..10).map(|i| LogEntry { t: batch * 10 + i,
                    line: format!("line {i} \" café\n"), fields: Default::default() }).collect() }]);
            if batch == 0 { db.logs.flush("t").unwrap(); }
        }
        for sql in ["SELECT service, _msg FROM logs", "SELECT _msg FROM logs LIMIT 3", "SELECT _msg FROM logs WHERE service = 'missing'"] {
            let mut response = stream(&db, sql).unwrap().unwrap();
            let table = db.execute_sql("t", sql).unwrap();
            if !table.rows.is_empty() { assert!(response.is_spilled()); }
            let mut out = Vec::new();
            response.write_to(&mut out).unwrap();
            assert_eq!(out.len() as u64, response.content_length());
            let actual = String::from_utf8(out).unwrap();
            let expected = table.to_json();
            // Timing and cache counters differ between executions; rows and match count must agree.
            assert_eq!(actual.split(",\"wall_ms\":").next(), expected.split(",\"wall_ms\":").next());
            drop(response);
            assert_eq!(pool.disk.used(), 0);
            assert_eq!(pool.memory.used(), 0);
        }
        let response = stream(&db, "SELECT _msg FROM logs").unwrap().unwrap();
        assert!(pool.disk.used() > 0);
        drop(response);
        assert_eq!(pool.disk.used(), 0);
        for sql in ["SELECT _msg FROM logs ORDER BY BM25('abc')", "SELECT _msg FROM logs ORDER BY _msg",
            "SELECT service, COUNT(*) FROM logs GROUP BY service"] {
            assert!(stream(&db, sql).unwrap().is_none(), "{sql}");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn streamed_global_aggregates_match_table_including_empty_input() {
        let dir = std::env::temp_dir().join(format!("sql-groups-{}", std::process::id()));
        let cfg = EngineConfig { spool_dir: dir.clone(), ..Default::default() }
            .with_resource_limits(crate::resources::ResourceLimits {
                scratch_memory_bytes: 32 << 10, scratch_disk_bytes: 4 << 20, ..Default::default()
            });
        let pool = cfg.resources.scratch().clone();
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), dir.join("vectors"), cfg, 0).unwrap();
        for batch in 0..2 {
            db.logs.append("t", &[StreamData { labels: vec![], entries: (0..100).map(|i| LogEntry {
                t: batch * 100 + i, line: "line".into(), fields: crate::logs::Fields::from([
                    ("group", if i < 5 { ["1", "1.0", "10", "2", "é"][i as usize].into() } else { format!("g{i}") }),
                    ("v", if i % 11 == 0 { "bad".into() } else { (i as f64 / 3.0).to_string() }),
                ]),
            }).collect() }]);
            if batch == 0 { db.logs.flush("t").unwrap(); }
        }
        for sql in ["SELECT COUNT(*), SUM(v), AVG(v), MIN(v), MAX(v) FROM logs", "SELECT COUNT(*), SUM(v) FROM logs WHERE group = 'missing'"] {
            let expected = db.execute_sql("t", sql).unwrap().to_json();
            let mut response = stream(&db, sql).unwrap().unwrap();
            let mut bytes = Vec::new();
            response.write_to(&mut bytes).unwrap();
            let actual = String::from_utf8(bytes).unwrap();
            assert_eq!(actual.split(",\"wall_ms\":").next(), expected.split(",\"wall_ms\":").next(), "{sql}");
            drop(response);
            assert_eq!(pool.memory.used(), 0);
            assert_eq!(pool.disk.used(), 0);
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn spill_response_exhaustion_releases_partial_results() {
        let dir = std::env::temp_dir().join(format!("sql-spill-full-{}", std::process::id()));
        let cfg = EngineConfig { spool_dir: dir.clone(), ..Default::default() }
            .with_resource_limits(crate::resources::ResourceLimits {
                scratch_memory_bytes: 0, scratch_disk_bytes: 12, ..Default::default()
            });
        let pool = cfg.resources.scratch().clone();
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), dir.join("vectors"), cfg, 1 << 20).unwrap();
        db.logs.append("t", &[StreamData { labels: vec![], entries: (0..10).map(|i| LogEntry {
            t: i, line: "abc".into(), fields: Default::default() }).collect() }]);
        let error = stream(&db, "SELECT _msg FROM logs").err().unwrap();
        assert!(error.starts_with("resource exhausted:"), "{error}");
        assert_eq!(pool.disk.used(), 0);
        assert_eq!(db.logs.active_head_tenants(), vec!["t"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn grouped_aggregate_order_is_case_insensitive() {
        let dir = std::env::temp_dir().join(format!("sql_aggregate_order_{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        for (service, values) in [("a", [1, 3]), ("b", [9, 11]), ("c", [1, 8])] {
            db.logs.append("t", &[StreamData {
                labels: vec![("service".into(), service.into())],
                entries: values.into_iter().enumerate().map(|(i, v)| LogEntry {
                    t: i as i64, line: service.into(),
                    fields: crate::logs::Fields::from([("v", v.to_string())]),
                }).collect(),
            }]);
        }
        db.logs.flush("t").unwrap();
        for expression in ["SUM(v)", "sum(v)", "SuM(v)", "AVG(v)", "MAX(v)"] {
            let sql = format!("SELECT service, SUM(v), AVG(v), MAX(v) FROM logs GROUP BY service ORDER BY {expression} DESC LIMIT 2");
            let result = db.execute_sql("t", &sql).unwrap();
            assert_eq!(result.rows.iter().map(|r| r[0].as_str()).collect::<Vec<_>>(), ["b", "c"], "{sql}");
            assert_eq!(result.matched_rows, 6);
        }
        let result = db.execute_sql("t", "SELECT service, SUM(v) FROM logs GROUP BY service ORDER BY SUM(v) ASC").unwrap();
        assert_eq!(result.rows, vec![vec!["a", "4"], vec!["c", "9"], vec!["b", "20"]]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn ordered_limit_matches_stable_full_sort_across_disk_and_head() {
        let dir = std::env::temp_dir().join(format!("sql_topk_{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        for batch in 0..3 {
            db.logs.append("t", &[StreamData {
                labels: vec![],
                entries: (0..83).map(|j| {
                    let i = batch * 83 + j;
                    LogEntry {
                        t: i as i64, line: format!("row-{i}"),
                        fields: crate::logs::Fields::from([("v", ((i * 97) % 37 - 18).to_string())]),
                    }
                }).collect(),
            }]);
            if batch < 2 { db.logs.flush("t").unwrap(); }
        }
        let original = db.execute_sql("t", "SELECT line, v FROM logs LIMIT 0").unwrap().rows;
        for descending in [false, true] {
            let mut expected = original.clone();
            expected.sort_by_key(|r| {
                let v = r[1].parse::<i64>().unwrap();
                if descending { -v } else { v }
            });
            for limit in [0, 1, 7, 128, 512] {
                let direction = if descending { "DESC" } else { "ASC" };
                // Sort keys need not appear in the projection.
                let result = db.execute_sql("t", &format!("SELECT line FROM logs ORDER BY v {direction} LIMIT {limit}")).unwrap();
                let take = if limit == 0 { expected.len() } else { limit.min(expected.len()) };
                assert_eq!(result.rows, expected[..take].iter().map(|r| vec![r[0].clone()]).collect::<Vec<_>>());
                assert_eq!(result.matched_rows, original.len());
            }
        }
        let _ = fs::remove_dir_all(dir);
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
        let dir = std::env::temp_dir().join(format!("sql_utf8_{}", std::process::id()));
        let bucket = MemBucket::new();
        let db = UnifiedDb::new(bucket.clone(), &dir, "w", 8 << 20).unwrap();
        db.logs.set_train_policy(Some(crate::text::profile_store::TrainPolicy {
            min_live_bytes: 32 << 10,
            ..Default::default()
        }));
        let want = vec![vec!["Zoë", msg], vec!["Zoë", msg], vec!["ascii", "plain"]];
        let check = |stage: &str| {
            let r = db.execute_sql("t", "SELECT actor.login, msg FROM logs WHERE id IN ('0', '1', '2') ORDER BY id").unwrap();
            assert_eq!(r.rows, want, "{stage}");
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
        // ZWJ and soft hyphen are chars Rust's Debug escapes; the JSON output must keep them.
        let tbl = SqlResultTable { columns: vec!["c".into()], rows: vec![vec!["Zoë\u{200d}\u{ad}\u{1b}\"".into()]], matched_rows: 1, wall_ms: 0.0, telemetry: Default::default() };
        let v = crate::text::parse_json_val(tbl.to_json().as_bytes(), &mut 0).unwrap();
        let got = v.as_obj().unwrap()["rows"].as_arr().unwrap()[0].as_arr().unwrap()[0].as_str().map(str::to_string);
        assert_eq!(got.as_deref(), Some(tbl.rows[0][0].as_str()));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn numeric_and_text_order_forms_a_total_order() {
        let values = ["", "-1", "2", "02", "10", "15a", "NaN", "z"];
        for a in values {
            for b in values {
                for c in values {
                    if compare_sql_value(a, b).is_le() && compare_sql_value(b, c).is_le() {
                        assert!(compare_sql_value(a, c).is_le(), "{a}, {b}, {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn streaming_sql_combines_disk_and_head() {
        let dir = std::env::temp_dir().join(format!("sql_stream_{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        for batch in 0..3 {
            db.logs.append("t", &[StreamData {
                labels: vec![("service".into(), "api".into())],
                entries: (0..4).map(|i| LogEntry {
                    t: (batch * 4 + i) as i64,
                    line: "line".into(),
                    fields: crate::logs::Fields::from([("value", (batch * 4 + i).to_string())]),
                }).collect(),
            }]);
            if batch < 2 { db.logs.flush("t").unwrap(); }
        }
        let r = db.execute_sql("t", "SELECT service, COUNT(*), SUM(value), AVG(value), MIN(value), MAX(value) FROM logs GROUP BY service").unwrap();
        assert_eq!(r.rows, vec![vec!["api", "12", "66", "5.5000", "0", "11"]]);
        assert_eq!(r.matched_rows, 12);
        let r = db.execute_sql("t", "SELECT value FROM logs ORDER BY value DESC LIMIT 3").unwrap();
        assert_eq!(r.rows, vec![vec!["11"], vec!["10"], vec!["9"]]);
        assert_eq!(r.matched_rows, 12);
        let r = db.execute_sql("empty", "SELECT COUNT(*) FROM logs").unwrap();
        assert_eq!(r.rows, vec![vec!["0"]]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn test_unified_sql_across_logs_metrics_traces_and_vectors() {
        let dir = PathBuf::from(format!("/tmp/pikatel_sql_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let db = UnifiedDb::new(bucket, &dir, "w1", 8 << 20).unwrap();

        // 1. Ingest Logs
        db.logs.append(
            "t1",
            &[StreamData {
                labels: vec![("service".into(), "api".into())],
                entries: vec![
                    LogEntry {
                        t: 1000,
                        line: "clickhouse query completed".into(),
                        fields: crate::logs::Fields::from([
                            ("type", "QueryEvent"),
                            ("repo", "ClickHouse/ClickHouse"),
                        ]),
                    },
                    LogEntry {
                        t: 2000,
                        line: "clickhouse merge started".into(),
                        fields: crate::logs::Fields::from([
                            ("type", "QueryEvent"),
                            ("repo", "ClickHouse/ClickHouse"),
                        ]),
                    },
                ],
            }],
        );

        // 2. Ingest Metrics
        db.metrics.append(
            "t1",
            &[SeriesData {
                labels: vec![
                    ("__name__".into(), "cpu_usage".into()),
                    ("host".into(), "node-1".into()),
                ],
                samples: vec![Sample { t: 1000, v: 75.0 }, Sample { t: 2000, v: 85.0 }],
            }],
        );

        // 3. Ingest Traces
        db.traces.append_spans(
            "t1",
            &[Span {
                trace_id: "tr-100".into(),
                span_id: "sp-1".into(),
                parent_span_id: String::new(),
                name: "GET /orders".into(),
                kind: SpanKind::Server,
                start_ns: 1_000_000,
                end_ns: 25_000_000,
                status: StatusCode::Error,
                status_message: String::new(),
                scope: "http".into(),
                resource: vec![("service.name".into(), "orders-api".into())],
                attributes: Vec::new(),
                events: Vec::new(),
                links: Vec::new(),
            }],
        );

        // 4. Upsert Vectors
        db.vectors
            .upsert(
                "docs",
                vec![ByovRecordInput {
                    id: "vec-1".into(),
                    vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    text: "columnar storage engine".into(),
                    attributes: HashMap::from([("topic".into(), "storage".into())]),
                }],
            )
            .unwrap();

        db.flush_all("t1").unwrap();

        // SQL on logs
        let log_res = db
            .execute_sql(
                "t1",
                "SELECT repo, COUNT(*) FROM logs WHERE type = 'QueryEvent' GROUP BY repo ORDER BY count DESC LIMIT 5",
            )
            .unwrap();
        assert_eq!(log_res.rows, vec![vec!["ClickHouse/ClickHouse", "2"]]);

        // SQL on metrics
        let met_res = db
            .execute_sql(
                "t1",
                "SELECT host, AVG(value) FROM metrics WHERE name = 'cpu_usage' GROUP BY host",
            )
            .unwrap();
        assert_eq!(met_res.rows, vec![vec!["node-1", "80"]]);

        // SQL on traces
        let tr_res = db
            .execute_sql(
                "t1",
                "SELECT trace_id, root_service, span_count FROM traces WHERE status = 'error' LIMIT 5",
            )
            .unwrap();
        assert_eq!(tr_res.rows, vec![vec!["tr-100", "orders-api", "1"]]);

        // SQL on vector namespace
        let vec_res = db
            .execute_sql(
                "t1",
                "SELECT id, text FROM docs WHERE topic = 'storage' ORDER BY ANN([1.0, 0.0, 0.0, 0.0]) DESC LIMIT 5",
            )
            .unwrap();
        assert_eq!(vec_res.rows, vec![vec!["vec-1", "columnar storage engine"]]);

        // Verify query telemetry & ASCII formatting
        assert_eq!(log_res.telemetry.objects_total, 1);
        assert_eq!(log_res.telemetry.objects_scanned, 1);
        let ascii = log_res.format_ascii_table();
        assert!(ascii.contains("ClickHouse/ClickHouse"));
        assert!(ascii.contains("pruned by Bloom"));

        let _ = fs::remove_dir_all(&dir);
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
        let result = db.execute_sql("t", "SELECT _msg, key FROM logs ORDER BY _time").unwrap();
        assert_eq!(result.rows, vec![vec!["first", "value"], vec!["new", "value"]]);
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

    #[test]
    fn slow_log_flush_allows_other_writers_but_excludes_checkpoint() {
        use crate::storage::ObjectInfo;
        use std::sync::mpsc;
        use std::time::Duration;
        struct BlockFirstPut {
            inner: Arc<MemBucket>, first: AtomicBool,
            entered: mpsc::Sender<()>, release: Mutex<mpsc::Receiver<()>>,
        }
        impl ObjectStore for BlockFirstPut {
            fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(k) }
            fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> { self.inner.get_range(k, o, n) }
            fn put(&self, k: &str, v: &[u8]) -> Result<(), StoreError> {
                if k.ends_with(".tslog") && self.first.swap(false, Ordering::SeqCst) {
                    self.entered.send(()).unwrap();
                    self.release.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                }
                self.inner.put(k, v)
            }
            fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.inner.list(p) }
            fn delete(&self, k: &str) -> Result<(), StoreError> { self.inner.delete(k) }
            fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> { self.inner.stat(k) }
        }
        let dir = std::env::temp_dir().join(format!("concurrent-log-wal-{}", std::process::id()));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let bucket = Arc::new(BlockFirstPut { inner: MemBucket::new(), first: AtomicBool::new(true),
            entered: entered_tx, release: Mutex::new(release_rx) });
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let (db, _) = UnifiedDb::new_with_wal_and_config(bucket.clone(), dir.join("vec"), dir.join("wal"), cfg.clone(), 1 << 20).unwrap();
        let db = Arc::new(db);
        let write = |db: Arc<UnifiedDb>, line: &'static str| std::thread::spawn(move || {
            db.append_logs_owned("t", vec![StreamData { labels: vec![("host".into(), "h".into())],
                entries: vec![LogEntry { t: 1, line: line.into(), fields: Default::default() }] }]).unwrap();
        });
        let first = write(db.clone(), "first");
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let other = db.clone();
        let second = std::thread::spawn(move || { write(other, "second").join().unwrap(); done_tx.send(()).unwrap(); });
        let progressed = done_rx.recv_timeout(Duration::from_secs(5));
        let snapshot = db.owned_snapshot("t", [0;3], 2, &crate::fleet::HeadFilter::default(), 1 << 20).unwrap();
        let view = db.query_view("t", snapshot);
        let mut visible = view.execute_sql("t", "SELECT _msg FROM logs").unwrap().rows;
        visible.sort();
        assert_eq!(visible, vec![vec!["first"], vec!["second"]], "pending upload must remain visible exactly once");
        // The flush runs detached; a checkpoint must wait for it instead of retiring its record.
        let (checkpointed_tx, checkpointed_rx) = mpsc::channel();
        let checkpoint = { let db = db.clone(); std::thread::spawn(move || { db.flush_all("t").unwrap(); checkpointed_tx.send(()).unwrap(); }) };
        let checkpoint_excluded = checkpointed_rx.recv_timeout(Duration::from_millis(20)).is_err();
        release_tx.send(()).unwrap();
        first.join().unwrap(); second.join().unwrap(); checkpoint.join().unwrap();
        assert!(progressed.is_ok(), "another writer was serialized behind the slow flush");
        assert!(checkpoint_excluded);
        db.flush_all("t").unwrap();
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        drop(db);
        let (db, replayed) = UnifiedDb::new_with_wal_and_config(bucket, dir.join("vec"), dir.join("wal"), cfg, 1 << 20).unwrap();
        assert_eq!(replayed, 0);
        let mut rows = db.execute_sql("t", "SELECT _msg FROM logs").unwrap().rows;
        rows.sort();
        assert_eq!(rows, vec![vec!["first"], vec!["second"]]);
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
                    release.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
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

    fn sorted_msgs(db: &UnifiedDb, tenant: &str) -> Vec<Vec<String>> {
        let mut rows = db.execute_sql(tenant, "SELECT _msg FROM logs").unwrap().rows;
        rows.sort();
        rows
    }

    #[test]
    fn checkpoint_keeps_segments_of_failed_or_retained_heads() {
        let dir = std::env::temp_dir().join(format!("checkpoint-retained-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let open = |b: Arc<TestBucket>| UnifiedDb::new_with_wal_and_config(b, dir.join("vec"), dir.join("wal"), cfg.clone(), 1 << 20).unwrap();
        let (db, _) = open(bucket.clone());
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
        assert_eq!((sorted_msgs(&db, "t1"), sorted_msgs(&db, "t2")), (vec![vec!["a".to_string()]], vec![vec!["b".to_string()]]));
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_crash_after_cut_before_put_keeps_acknowledged_rows() {
        let dir = std::env::temp_dir().join(format!("checkpoint-crash-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let (db, _) = UnifiedDb::new_with_wal_and_config(bucket.clone(), dir.join("vec"), dir.join("wal"), cfg.clone(), 1 << 20).unwrap();
        let db = Arc::new(db);
        db.append_logs_owned("t", log_row("before")).unwrap();
        let (entered, release) = bucket.hold();
        let flusher = { let db = db.clone(); std::thread::spawn(move || db.flush_all("t")) };
        entered.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        // The flush is between its cut and its put; ingest must not wait for it.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let writer = { let db = db.clone(); std::thread::spawn(move || { db.append_logs_owned("t", log_row("during")).unwrap(); done_tx.send(()).unwrap(); }) };
        let progressed = done_rx.recv_timeout(std::time::Duration::from_secs(5));
        writer.join().unwrap();
        fs::create_dir_all(dir.join("crash/wal")).unwrap();
        for e in fs::read_dir(dir.join("wal")).unwrap() {
            let e = e.unwrap();
            fs::copy(e.path(), dir.join("crash/wal").join(e.file_name())).unwrap();
        }
        release.send(()).unwrap();
        flusher.join().unwrap().unwrap();
        assert!(progressed.is_ok(), "ingest waited for an in-progress flush");
        assert!(db.wal().unwrap().active_bytes() > 0, "the post-cut record was deleted");
        assert_eq!(sorted_msgs(&db, "t"), vec![vec!["before".to_string()], vec!["during".to_string()]]);
        // Reopen the WAL as it was mid-put against a bucket the put never reached.
        let (crashed, replayed) = UnifiedDb::new_with_wal_and_config(MemBucket::new(), dir.join("crash/vec"), dir.join("crash/wal"), cfg, 1 << 20).unwrap();
        assert_eq!(replayed, 2);
        assert_eq!(sorted_msgs(&crashed, "t"), vec![vec!["before".to_string()], vec!["during".to_string()]]);
        drop((db, crashed));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_keeps_segments_when_a_detached_flush_fails() {
        let dir = std::env::temp_dir().join(format!("checkpoint-detached-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = TestBucket::new();
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let (db, _) = UnifiedDb::new_with_wal_and_config(bucket.clone(), dir.join("vec"), dir.join("wal"), cfg, 1 << 20).unwrap();
        let db = Arc::new(db);
        let (entered, release) = bucket.hold();
        bucket.fail.store(true, Ordering::SeqCst);
        db.append_logs_owned("t", log_row("a")).unwrap();
        entered.recv_timeout(std::time::Duration::from_millis(500)).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let checkpoint = { let db = db.clone(); std::thread::spawn(move || { let r = db.flush_all("t"); done_tx.send(()).unwrap(); r }) };
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err(), "checkpoint ignored an in-flight flush");
        release.send(()).unwrap();
        assert!(checkpoint.join().unwrap().is_err());
        assert!(db.wal().unwrap().active_bytes() > 0, "segments deleted after a failed detached flush");
        bucket.fail.store(false, Ordering::SeqCst);
        db.flush_all("t").unwrap();
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        assert_eq!(sorted_msgs(&db, "t"), vec![vec!["a".to_string()]]);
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
        assert_eq!(sorted_msgs(&restarted, "tail"), vec![vec!["pending manifest"]]);
        drop(restarted);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_retries_a_head_deferred_behind_an_upload() {
        let dir = std::env::temp_dir().join(format!("checkpoint-deferred-{}", std::process::id()));
        let bucket = TestBucket::new();
        let cfg = EngineConfig { head_flush_bytes: 1, manifest_interval: 0, ..Default::default() };
        let (db, _) = UnifiedDb::new_with_wal_and_config(bucket.clone(), dir.join("vec"), dir.join("wal"), cfg, 1 << 20).unwrap();
        let db = Arc::new(db);
        let (entered, release) = bucket.hold();
        db.append_logs_owned("t", log_row("first")).unwrap();
        // Hang guards only: a loaded full suite exceeded 250 ms reaching the cut.
        entered.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        db.append_logs_owned("t", log_row("second")).unwrap();
        let charge = db.admission.head_bytes("t", WAL_TAG_LOGS);
        assert!(charge > 0);
        let checkpoint = { let db = db.clone(); std::thread::spawn(move || db.flush_all("t")) };
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while db.detached.state.lock().unwrap().epoch == 0 {
            assert!(Instant::now() < deadline, "checkpoint did not reach its cut");
            std::thread::yield_now();
        }
        {
            let _gate = db.checkpoint_gate.read().unwrap();
            assert_eq!(db.admission.head_bytes("t", WAL_TAG_LOGS), charge);
        }
        release.send(()).unwrap();
        checkpoint.join().unwrap().unwrap();
        assert!(db.logs.active_head_tenants().is_empty());
        assert_eq!(db.ingest_retained_bytes(), 0);
        assert_eq!(db.wal().unwrap().active_bytes(), 0);
        assert_eq!(sorted_msgs(&db, "t"), vec![vec!["first".to_owned()], vec!["second".to_owned()]]);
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
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let flusher = { let db = db.clone(); std::thread::spawn(move || { let r = db.flush_all("t"); done_tx.send(()).unwrap(); r }) };
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err(), "flush ignored an in-flight flush");
        release.send(()).unwrap();
        flusher.join().unwrap().unwrap();
        assert!(db.logs.active_head_tenants().is_empty());
        assert_eq!(sorted_msgs(&db, "t"), vec![vec!["a".to_string()]]);
        drop(db);
        let _ = fs::remove_dir_all(dir);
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
        assert!(db.execute_sql("t","SELECT _msg FROM logs").unwrap().rows.is_empty());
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
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let flusher = { let db = db.clone(); std::thread::spawn(move || { let r = db.flush_all("good"); done_tx.send(()).unwrap(); r }) };
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err());
        release.send(()).unwrap();
        flusher.join().unwrap().unwrap();
        db.append_logs_owned("good", log_row("z")).unwrap();
        let day_ms = 86_400_000;
        assert!(db.flush_and_maintain_all_tenants(10 * day_ms).is_err());
        assert_eq!(db.logs.active_head_tenants(), vec!["bad".to_string()]);
        let levels: Vec<String> = db.logs.engine().list_objects("good").unwrap().into_iter().map(|o| o.level).collect();
        assert!(!levels.is_empty() && levels.iter().all(|l| l != "raw"), "maintain skipped tenant good: {levels:?}");
        assert_eq!(sorted_msgs(&db, "good"), vec![vec!["y".to_string()], vec!["z".to_string()]]);
        drop(db);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn one_cut_retires_segments_under_multi_tenant_ingest() {
        let dir = std::env::temp_dir().join(format!("flush-multi-tenant-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cfg = EngineConfig { manifest_interval: 0, ..Default::default() };
        let (db, _) = UnifiedDb::new_with_wal_and_config(MemBucket::new(), dir.join("vec"), dir.join("wal"), cfg, 1 << 20).unwrap();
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
        let dir = std::env::temp_dir().join(format!("tsdb-mixed-metrics-wal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let batch = |samples| vec![SeriesData { labels: vec![("__name__".into(), "metric".into())], samples }];
        {
            let (db, _) = UnifiedDb::new_with_wal(bucket.clone(), dir.join("vec"), dir.join("wal"), "writer", 1 << 20).unwrap();
            let legacy = crate::metrics::encode_metrics(&batch(vec![Sample { t: 1, v: 1.0 }])).unwrap();
            db.wal().unwrap().append(WAL_TAG_METRICS, "tenant", &legacy).unwrap();
            db.append_metrics("tenant", &batch(vec![Sample { t: 1, v: 2.0 }, Sample { t: 2, v: -0.0 }])).unwrap();
        }
        let (db, replayed) = UnifiedDb::new_with_wal(bucket, dir.join("vec"), dir.join("wal"), "reader", 1 << 20).unwrap();
        assert_eq!(replayed, 2);
        let rows = db.metrics.select("tenant", 0, 3, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].samples.iter().map(|s| (s.t, s.v.to_bits())).collect::<Vec<_>>(),
                   vec![(1, 2.0f64.to_bits()), (2, (-0.0f64).to_bits())]);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_metrics_wal_payload_fails_recovery_instead_of_dropping_samples() {
        let dir = std::env::temp_dir().join(format!("tsdb-invalid-metrics-wal-{}", std::process::id()));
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
    fn test_unified_db_wal_crash_recovery_and_background_worker() {
        let dir = PathBuf::from(format!("/tmp/pikatel_wal_sql_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let wal_dir = dir.join("wal");
        let vec_dir = dir.join("vec");

        {
            let (db1, replayed) =
                UnifiedDb::new_with_wal(bucket.clone(), &vec_dir, &wal_dir, "w1", 8 << 20).unwrap();
            assert_eq!(replayed, 0);
            db1.append_logs(
                "t1",
                &[StreamData {
                    labels: vec![("service".into(), "auth".into())],
                    entries: vec![LogEntry {
                        t: 5000,
                        line: "login succeeded".into(),
                        fields: Default::default(),
                    }],
                }],
            )
            .unwrap();
            db1.append_metrics(
                "t1",
                &[SeriesData {
                    labels: vec![("__name__".into(), "logins_total".into())],
                    samples: vec![Sample { t: 5000, v: 1.0 }],
                }],
            )
            .unwrap();
            // Drop db1 without flushing to simulate ungraceful crash
        }

        // Reopen with WAL -> records are replayed into head buffers
        let (db2, replayed2) =
            UnifiedDb::new_with_wal(bucket.clone(), &vec_dir, &wal_dir, "w1", 8 << 20).unwrap();
        assert_eq!(replayed2, 2);
        let db2 = Arc::new(db2);

        // Start background worker to flush head buffers and checkpoint WAL
        let worker = db2.start_background_worker(20);
        std::thread::sleep(std::time::Duration::from_millis(80));
        worker.stop();

        let res = db2
            .execute_sql("t1", "SELECT line FROM logs WHERE service = 'auth'")
            .unwrap();
        assert_eq!(res.rows, vec![vec!["login succeeded"]]);
        assert_eq!(db2.wal().unwrap().active_bytes(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_ingest_paths_store_ns_and_sql_time_columns() {
        let dir = std::env::temp_dir().join(format!("pikatel_sql_ns_{}", std::process::id()));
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

        let mut rows = db.execute_sql("t1", "SELECT service, t, _time FROM logs").unwrap().rows;
        rows.sort();
        let want = [
            ("json", "1700000001000000000", "2023-11-14T22:13:21.000000000Z"),
            ("loki", "1700000003000000000", "2023-11-14T22:13:23.000000000Z"),
            ("nd", "1700000002500000000", "2023-11-14T22:13:22.500000000Z"),
            ("otlp", "1700000004000000000", "2023-11-14T22:13:24.000000000Z"),
        ];
        assert_eq!(rows, want.map(|(a, b, c)| vec![a.to_string(), b.to_string(), c.to_string()]));

        // Time predicates take literals in any unit or RFC3339 and compare exactly in ns.
        for (pred, n) in [
            ("_time >= '2023-11-14T22:13:22Z' AND t < 1700000004", "2"),
            ("t > 1700000003000000000", "1"),
            ("timestamp <= 1700000001000", "1"),
            ("t = 1700000002.5", "1"),
        ] {
            let res = db.execute_sql("t1", &format!("SELECT COUNT(*) FROM logs WHERE {pred}")).unwrap();
            assert_eq!(res.rows, vec![vec![n.to_string()]], "{pred}");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

