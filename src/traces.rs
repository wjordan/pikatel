//! Distributed Traces Engine (`.tspan` wide-event columnar format built on `LogsStore`,
//! manifest Bloom `trace_id` pruning, parent-child `SpanNode` forest assembly,
//! and two-phase Tempo-style `SearchRequest` -> `TraceSummary`).

use crate::logs::{LogEntry, LogQuery, LogsCodec, LogsStore, NumCmpOp, StreamData};
use crate::metrics::{LabelMatcher, Labels, canonical_labels, labels_key};
use crate::storage::{EngineConfig, ObjMeta, ObjectStore, StoreError};
use std::collections::{BTreeMap, HashMap};

use crate::cache::CacheRef;
use crate::text::ByteMap;
use crate::text::object_write::{FieldHints, RowOrder};
use std::sync::Arc;

pub const F_TRACE_ID: &str = "trace_id";
pub const F_SPAN_ID: &str = "span_id";
pub const F_PARENT_ID: &str = "parent_id";
pub const F_KIND: &str = "kind";
pub const F_STATUS: &str = "status";
pub const F_STATUS_MSG: &str = "status_message";
pub const F_DURATION: &str = "duration";
pub const F_SCOPE: &str = "scope";
pub const F_EVENTS: &str = "events";
pub const F_LINKS: &str = "links";
pub const ATTR_PREFIX: &str = ".";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanKind {
    Unspecified = 0,
    Internal = 1,
    Server = 2,
    Client = 3,
    Producer = 4,
    Consumer = 5,
}

impl SpanKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SpanKind::Unspecified => "unspecified",
            SpanKind::Internal => "internal",
            SpanKind::Server => "server",
            SpanKind::Client => "client",
            SpanKind::Producer => "producer",
            SpanKind::Consumer => "consumer",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "internal" => SpanKind::Internal,
            "server" => SpanKind::Server,
            "client" => SpanKind::Client,
            "producer" => SpanKind::Producer,
            "consumer" => SpanKind::Consumer,
            _ => SpanKind::Unspecified,
        }
    }

    pub fn from_otlp(n: i64) -> Self {
        match n {
            1 => SpanKind::Internal,
            2 => SpanKind::Server,
            3 => SpanKind::Client,
            4 => SpanKind::Producer,
            5 => SpanKind::Consumer,
            _ => SpanKind::Unspecified,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusCode {
    Unset = 0,
    Ok = 1,
    Error = 2,
}

impl StatusCode {
    pub fn as_str(&self) -> &'static str {
        match self {
            StatusCode::Unset => "unset",
            StatusCode::Ok => "ok",
            StatusCode::Error => "error",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "ok" => StatusCode::Ok,
            "error" => StatusCode::Error,
            _ => StatusCode::Unset,
        }
    }

    pub fn from_otlp(n: i64) -> Self {
        match n {
            1 => StatusCode::Ok,
            2 => StatusCode::Error,
            _ => StatusCode::Unset,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanEvent {
    pub time_ns: i64,
    pub name: String,
    pub attributes: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanLink {
    pub trace_id: String,
    pub span_id: String,
    pub attributes: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: String,
    pub name: String,
    pub kind: SpanKind,
    pub start_ns: i64,
    pub end_ns: i64,
    pub status: StatusCode,
    pub status_message: String,
    pub scope: String,
    pub resource: Labels,
    pub attributes: Vec<(String, String)>,
    pub events: Vec<SpanEvent>,
    pub links: Vec<SpanLink>,
}

impl Span {
    pub fn duration_ns(&self) -> i64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
}

/// A span of the trace, as an index into `Trace::spans`, with its children in start order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanNode {
    pub span: usize,
    pub children: Vec<SpanNode>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    pub trace_id: String,
    pub spans: Vec<Span>,
    pub roots: Vec<SpanNode>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceSummary {
    pub trace_id: String,
    pub root_service: String,
    pub root_name: String,
    pub start_ns: i64,
    pub duration_ns: i64,
    pub span_count: usize,
}

/// The spans of one trace a search selected: how many, and the earliest few by (start, span id).
#[derive(Clone, Debug, Default)]
pub struct MatchedSpans {
    pub count: usize,
    pub spans: Vec<MatchedSpan>,
}

#[derive(Clone, Debug)]
pub struct MatchedSpan {
    pub span_id: String,
    pub name: String,
    pub start_ns: i64,
    pub duration_ns: i64,
    pub service: String,
}

/// Adds a span to `spans`, kept sorted by (start, span id) and at most `keep` long, when it
/// ranks among them.
pub(crate) fn list_span(spans: &mut Vec<MatchedSpan>, keep: usize, span: impl FnOnce() -> MatchedSpan, start_ns: i64, span_id: &[u8]) {
    fn key(s: &MatchedSpan) -> (i64, &[u8]) {
        (s.start_ns, s.span_id.as_bytes())
    }
    if keep == 0 || (spans.len() >= keep && key(&spans[keep - 1]) <= (start_ns, span_id)) {
        return;
    }
    let pos = spans.partition_point(|s| key(s) < (start_ns, span_id));
    spans.insert(pos, span());
    spans.truncate(keep);
}

#[derive(Clone, Debug, Default)]
pub struct SearchRequest {
    pub service: String,
    pub name: String,
    pub status: String,
    pub min_duration_ns: i64,
    pub max_duration_ns: i64,
    pub attributes: Vec<(String, String)>,
    pub start_ns: i64,
    pub end_ns: i64,
    pub limit: usize,
}

/// Converts a `Span` into a wide-event `.tslog` `LogEntry`.
pub fn span_to_entry(s: &Span) -> LogEntry {
    let mut fields = crate::logs::FieldsBuilder::default();
    fields.push(F_TRACE_ID, &s.trace_id);
    fields.push(F_SPAN_ID, &s.span_id);
    if !s.parent_span_id.is_empty() {
        fields.push(F_PARENT_ID, &s.parent_span_id);
    }
    fields.push(F_KIND, s.kind.as_str());
    fields.push(F_STATUS, s.status.as_str());
    if !s.status_message.is_empty() {
        fields.push(F_STATUS_MSG, &s.status_message);
    }
    if !s.scope.is_empty() {
        fields.push(F_SCOPE, &s.scope);
    }
    fields.push(F_DURATION, &s.duration_ns().to_string());
    if !s.events.is_empty() {
        fields.push(F_EVENTS, &crate::otlp::events_json(&s.events));
    }
    if !s.links.is_empty() {
        fields.push(F_LINKS, &crate::otlp::links_json(&s.links));
    }
    for (k, v) in &s.attributes {
        fields.push(&format!("{ATTR_PREFIX}{k}"), v);
    }
    LogEntry {
        t: s.start_ns,
        line: s.name.clone(),
        fields: fields.finish().0,
    }
}

/// Reconstructs a `Span` from its stream resource `Labels` and `LogEntry`, in one pass over the
/// entry's (sorted, unique) fields.
pub fn entry_to_span(resource: &Labels, e: &LogEntry) -> Span {
    let mut sp = Span {
        trace_id: String::new(),
        span_id: String::new(),
        parent_span_id: String::new(),
        name: e.line.clone(),
        kind: SpanKind::Unspecified,
        start_ns: e.t,
        end_ns: e.t,
        status: StatusCode::Unset,
        status_message: String::new(),
        scope: String::new(),
        resource: resource.clone(),
        attributes: Vec::new(),
        events: Vec::new(),
        links: Vec::new(),
    };
    for (k, v) in &e.fields {
        match k {
            F_TRACE_ID => sp.trace_id = v.to_string(),
            F_SPAN_ID => sp.span_id = v.to_string(),
            F_PARENT_ID => sp.parent_span_id = v.to_string(),
            F_KIND => sp.kind = SpanKind::parse(v),
            F_STATUS => sp.status = StatusCode::parse(v),
            F_STATUS_MSG => sp.status_message = v.to_string(),
            F_SCOPE => sp.scope = v.to_string(),
            F_EVENTS => sp.events = crate::otlp::events(crate::text::parse_json_val(v.as_bytes(), &mut 0).ok().as_ref()),
            F_LINKS => sp.links = crate::otlp::links(crate::text::parse_json_val(v.as_bytes(), &mut 0).ok().as_ref()),
            F_DURATION => sp.end_ns = e.t.saturating_add(v.parse().unwrap_or(0)),
            _ => {
                if let Some(attr_key) = k.strip_prefix(ATTR_PREFIX) {
                    sp.attributes.push((attr_key.to_string(), v.to_string()));
                }
            }
        }
    }
    sp.attributes.sort_by(|a, b| a.0.cmp(&b.0));
    sp
}

/// Deduplicates spans by `span_id` (a later copy wins), sorts them by `(start_ns, span_id)`, and
/// builds the parent-child `SpanNode` forest. Spans move rather than copy: a trace can hold 100k.
pub fn assemble_trace(trace_id: &str, mut spans: Vec<Span>) -> Trace {
    // Span id -> index of its last copy; one map serves dedup and parent lookup.
    let mut last: ByteMap<&[u8], usize> = ByteMap::default();
    last.reserve(spans.len());
    for (i, sp) in spans.iter().enumerate() { last.insert(sp.span_id.as_bytes(), i); }
    let mut order: Vec<(i64, &[u8], usize)> = spans.iter().enumerate()
        .filter(|(i, sp)| last[sp.span_id.as_bytes()] == *i)
        .map(|(i, sp)| (sp.start_ns, sp.span_id.as_bytes(), i)).collect();
    order.sort_unstable();
    let mut rank = vec![0; spans.len()];
    for (r, &(_, _, i)) in order.iter().enumerate() { rank[i] = r; }
    let mut children = vec![Vec::new(); order.len()];
    let mut root_indices = Vec::new();
    for (r, &(_, _, i)) in order.iter().enumerate() {
        let parent = &spans[i].parent_span_id;
        match last.get(parent.as_bytes()).filter(|_| !parent.is_empty()) {
            Some(&p) => children[rank[p]].push(r),
            None => root_indices.push(r),
        }
    }
    // Permute in place, superseded copies last: another span array would be tens of MB of fresh pages.
    let kept = order.len();
    let mut dest = vec![usize::MAX; spans.len()];
    for (r, &(_, _, i)) in order.iter().enumerate() { dest[i] = r; }
    drop((order, last));
    for (next, d) in (kept..).zip(dest.iter_mut().filter(|d| **d == usize::MAX)) { *d = next; }
    for i in 0..spans.len() {
        while dest[i] != i {
            let j = dest[i];
            spans.swap(i, j);
            dest.swap(i, j);
        }
    }
    spans.truncate(kept);
    let uniq = spans;
    fn build_node(idx: usize, children: &[Vec<usize>]) -> SpanNode {
        SpanNode { span: idx, children: children[idx].iter().map(|&c| build_node(c, children)).collect() }
    }
    let roots = root_indices.into_iter().map(|i| build_node(i, &children)).collect();
    Trace { trace_id: trace_id.to_string(), spans: uniq, roots }
}

/// Root service/name, bounds, and span count of an assembled trace.
pub fn summarize_trace(trace: &Trace) -> TraceSummary {
    let start_ns = trace.spans.iter().map(|s| s.start_ns).min().unwrap_or(0);
    let end_ns = trace.spans.iter().map(|s| s.end_ns).max().unwrap_or(0);
    let (root_service, root_name) = match trace.roots.first().map(|root| &trace.spans[root.span]) {
        Some(root) => (
            root
                .resource
                .iter()
                .find(|(k, _)| k == "service.name")
                .map(|(_, v)| v.clone())
                .unwrap_or_default(),
            root.name.clone(),
        ),
        None => (String::new(), String::new()),
    };
    TraceSummary {
        trace_id: trace.trace_id.clone(),
        root_service,
        root_name,
        start_ns,
        duration_ns: end_ns.saturating_sub(start_ns),
        span_count: trace.spans.len(),
    }
}

pub struct TracesStore {
    inner: LogsStore,
}

impl TracesStore {
    pub(crate) fn from_inner(inner: LogsStore) -> Self { Self { inner } }

    pub fn new(bucket: Arc<dyn ObjectStore>, mut cfg: EngineConfig, cache_bytes: usize) -> Self {
        if cfg.root.is_empty() || cfg.root == "metrics" {
            cfg.root = "traces".to_string();
        }
        if cfg.ext.is_empty() || cfg.ext == ".tsm" {
            cfg.ext = ".tspan".to_string();
        }
        // Compacted spans keep each trace's rows together, so a parent is usually a nearby row of
        // the block; span and parent ids get no per-block Bloom (lookups go by trace id) and a
        // duration is pruned by its numeric range.
        let codec = LogsCodec {
            summary_fields: vec![F_TRACE_ID.to_string()],
            row_order: RowOrder::Grouped(F_TRACE_ID.into()),
            hints: FieldHints {
                message_column: true,
                integer_fields: vec![F_DURATION.into()],
                unbloomed: [F_SPAN_ID, F_PARENT_ID, F_DURATION].map(String::from).to_vec(),
                id_refs: vec![(F_PARENT_ID.into(), F_SPAN_ID.into())],
            },
            ..LogsCodec::default()
        };
        let inner = LogsStore::with_codec(bucket, codec, cfg, cache_bytes);
        inner.set_train_policy(Some(crate::text::profile_store::TrainPolicy::default()));
        Self { inner }
    }

    /// This store with `cache` in place of its own.
    pub fn with_cache(self, cache: Arc<crate::cache::ObjectCache>) -> Self {
        Self { inner: self.inner.with_cache(cache) }
    }

    pub fn logs_store(&self) -> &LogsStore {
        &self.inner
    }

    pub fn append_spans(&self, tenant: &str, spans: &[Span]) {
        if self.publish_spans(tenant, spans).0 {
            if let Err(e) = self.flush(tenant) {
                eprintln!("traces: size-triggered flush for tenant {} failed: {}", tenant, e);
            }
        }
    }

    /// `LogsStore::publish` for spans.
    pub(crate) fn publish_spans(&self, tenant: &str, spans: &[Span]) -> (bool, u64) {
        let mut by_resource: BTreeMap<String, StreamData> = BTreeMap::new();
        for sp in spans {
            let mut res = sp.resource.clone();
            canonical_labels(&mut res);
            let rkey = labels_key(&res);
            let sd = by_resource.entry(rkey).or_insert_with(|| StreamData {
                labels: res,
                entries: Vec::new(),
            });
            sd.entries.push(span_to_entry(sp));
        }
        self.inner.publish(tenant, by_resource.into_values().collect())
    }

    pub fn flush(&self, tenant: &str) -> Result<Option<ObjMeta>, StoreError> {
        self.inner.flush(tenant)
    }

    pub fn maintain(&self, tenant: &str, now_ns: i64) -> Result<(), StoreError> {
        self.inner.maintain(tenant, now_ns)
    }

    /// Finds a trace by `trace_id`, pruning objects via the `trace_id` manifest Bloom filter
    /// and assembling the deduplicated parent-child `SpanNode` forest.
    pub fn find_trace(&self, tenant: &str, trace_id: &str) -> Result<Option<Trace>, StoreError> {
        let q = LogQuery {
            min_t: i64::MIN,
            max_t: i64::MAX,
            field_eq: vec![(F_TRACE_ID.to_string(), trace_id.to_string())],
            limit: 0,
            ..Default::default()
        };
        let streams = self
            .inner
            .query_with_prune(tenant, &q, &[(F_TRACE_ID, trace_id)])?;
        let mut spans = Vec::new();
        for sd in streams {
            for mut e in sd.entries {
                let name = std::mem::take(&mut e.line);
                spans.push(Span { name, ..entry_to_span(&sd.labels, &e) });
            }
        }
        if spans.is_empty() {
            return Ok(None);
        }
        Ok(Some(assemble_trace(trace_id, spans)))
    }
}

/// A span id as dedup key, held inline up to 32 bytes.
#[derive(Clone, PartialEq, Eq, Hash)]
enum SpanIdKey {
    Inline(u8, [u8; 32]),
    Heap(Box<[u8]>),
}

impl SpanIdKey {
    fn from_bytes(b: &[u8]) -> Self {
        if b.len() <= 32 {
            let mut buf = [0u8; 32];
            buf[..b.len()].copy_from_slice(b);
            Self::Inline(b.len() as u8, buf)
        } else {
            Self::Heap(b.into())
        }
    }
}

/// The columns a summary reads, in the order `TraceSpans::visit` indexes them.
const SUMMARY_COLS: [&str; 5] = [F_TRACE_ID, F_SPAN_ID, F_PARENT_ID, F_DURATION, "_msg"];
/// Trace ids one summary scan gathers spans for, and the most rows an object may hold to be
/// summarized whole: both bound the `SpanRow`s held at once.
const SCAN_TRACES: usize = 2048;
const SUMMARIZED_ROWS: usize = 1 << 20;

/// The number 16 lowercase hex digits spell.
fn hex16(id: &[u8]) -> Option<u64> {
    const DIGIT: [u8; 256] = {
        let (mut t, mut i) = ([0xff; 256], 0);
        while i < 16 {
            t[b"0123456789abcdef"[i] as usize] = i as u8;
            i += 1;
        }
        t
    };
    let id: &[u8; 16] = id.try_into().ok()?;
    let (n, seen) = id.iter().fold((0u64, 0u8), |(n, seen), &b| (n << 4 | (DIGIT[b as usize] & 15) as u64, seen | DIGIT[b as usize]));
    (seen < 16).then_some(n)
}

/// A trace id written as 32 lowercase hex digits, the only form object summaries are keyed by.
fn trace_key(id: &[u8]) -> Option<u128> {
    let (high, low) = id.split_at_checked(16)?;
    Some((hex16(high)? as u128) << 64 | hex16(low)? as u128)
}

/// A span id as a number: 0 when empty, its value when written as 16 lowercase hex digits (so
/// keys order as the ids do), else a hash.
fn span_key(id: &[u8]) -> u64 {
    match hex16(id) {
        _ if id.is_empty() => 0,
        Some(n) => n,
        None => crate::text::xxh64(id).max(1),
    }
}

/// One scanned span: its trace's slot, interned name and service, time bounds, and ids as `span_key`s.
#[derive(Clone, Copy)]
struct SpanRow {
    slot: u32,
    name: u32,
    service: u32,
    start: i64,
    end: i64,
    id: u64,
    parent: u64,
}

/// What a set of spans holds of one trace: their time bounds and count, and the root among them
/// as (start, name, service), the names indexing the `texts` it came with. `open` when a span's
/// parent is not among them, so that the trace's spans elsewhere could change the root.
#[derive(Clone, Copy)]
struct TracePart {
    start: i64,
    end: i64,
    spans: u32,
    root: Option<(i64, u32, u32)>,
    open: bool,
}

impl TracePart {
    fn summary(&self, trace_id: &str, texts: &[String]) -> TraceSummary {
        let (root_name, root_service) = self.root.map(|(_, n, s)| (texts[n as usize].clone(), texts[s as usize].clone())).unwrap_or_default();
        TraceSummary {
            trace_id: trace_id.to_string(),
            root_service,
            root_name,
            start_ns: self.start,
            duration_ns: self.end.saturating_sub(self.start),
            span_count: self.spans as usize,
        }
    }
}

/// The spans of wanted traces, gathered from `SUMMARY_COLS` batches.
#[derive(Default)]
struct TraceSpans {
    slots: ByteMap<Vec<u8>, u32>,
    /// Whether an unseen trace id takes the next slot, when it is a `trace_key`.
    grow: bool,
    rows: Vec<SpanRow>,
    interned: ByteMap<Vec<u8>, u32>,
    texts: Vec<String>,
}

impl TraceSpans {
    fn of(trace_ids: &[&str]) -> Self {
        Self { slots: trace_ids.iter().enumerate().map(|(i, t)| (t.as_bytes().to_vec(), i as u32)).collect(), ..Default::default() }
    }

    fn slot(&mut self, trace_id: &[u8]) -> Option<u32> {
        match self.slots.get(trace_id) {
            Some(&slot) => Some(slot),
            None if self.grow && trace_key(trace_id).is_some() => {
                let slot = self.slots.len() as u32;
                self.slots.insert(trace_id.to_vec(), slot);
                Some(slot)
            }
            None => None,
        }
    }

    fn intern(&mut self, text: &[u8]) -> u32 {
        match self.interned.get(text) {
            Some(&i) => i,
            None => {
                self.texts.push(String::from_utf8_lossy(text).into_owned());
                self.interned.insert(text.to_vec(), self.texts.len() as u32 - 1);
                self.texts.len() as u32 - 1
            }
        }
    }

    fn visit(&mut self, labels: &Labels, batch: crate::logs::ColumnBatch<'_>) {
        use log_object::store_view::{BlockCol, Col};
        let service = labels.iter().find(|(k, _)| k == "service.name").map_or("", |(_, v)| v.as_str());
        let service = self.intern(service.as_bytes());
        let (ts, sel, cols) = match batch {
            crate::logs::ColumnBatch::Cols(ts, sel, cols) => (ts, sel, cols),
            crate::logs::ColumnBatch::Row(start, v) => {
                let Some(slot) = self.slot(v[0]) else { return };
                let dur: i64 = std::str::from_utf8(v[3]).ok().and_then(|s| s.parse().ok()).unwrap_or(0);
                let name = self.intern(v[4]);
                self.rows.push(SpanRow { slot, name, service, start, end: start.saturating_add(dur), id: span_key(v[1]), parent: span_key(v[2]) });
                return;
            }
        };
        // Trace ids and names resolve once per dictionary entry, not per row.
        const NONE: u32 = u32::MAX;
        let (mut slot_of, mut name_of) = (Vec::new(), Vec::new());
        let slot_const = match &cols[0] {
            BlockCol::Col(Col::Const { val, .. }) => match self.slot(val) {
                Some(slot) => Some(slot),
                None => return,
            },
            BlockCol::Col(Col::Dict { dict, .. }) => {
                slot_of.extend((0..dict.len()).map(|o| dict.get(o).and_then(|id| self.slot(id)).unwrap_or(NONE)));
                None
            }
            _ => None,
        };
        let name_const = match &cols[4] {
            BlockCol::Col(Col::Const { val, .. }) => Some(self.intern(val)),
            BlockCol::Col(Col::Dict { dict, .. }) => {
                name_of.extend((0..dict.len()).map(|o| self.intern(dict.get(o).unwrap_or(&[]))));
                None
            }
            BlockCol::Missing => Some(self.intern(&[])),
            _ => None,
        };
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for &r in sel {
            let slot = match (slot_const, &cols[0]) {
                (Some(slot), _) => slot,
                (None, BlockCol::Col(Col::Dict { ords, .. })) => slot_of[ords[r] as usize],
                _ => cols[0].bytes(r, &mut a).ok().and_then(|id| self.slot(id)).unwrap_or(NONE),
            };
            if slot == NONE {
                continue;
            }
            let name = match (name_const, &cols[4]) {
                (Some(name), _) => name,
                (None, BlockCol::Col(Col::Dict { ords, .. })) => name_of[ords[r] as usize],
                _ => self.intern(cols[4].bytes(r, &mut a).unwrap_or(&[])),
            };
            let (start, dur) = (ts[r], cols[3].int(r, &mut a).unwrap_or(0));
            let (id, parent) = (span_key(cols[1].bytes(r, &mut a).unwrap_or(&[])), span_key(cols[2].bytes(r, &mut b).unwrap_or(&[])));
            self.rows.push(SpanRow { slot, name, service, start, end: start.saturating_add(dur), id, parent });
        }
    }

    /// Each slot's part. A later copy of a span id replaces an earlier one, as assembly does,
    /// though scan order (objects by start, then the head) can differ from assembly's. The root
    /// is the earliest span, by start then span id, whose parent is not in the trace.
    fn parts(&self) -> Vec<Option<TracePart>> {
        // Rows per slot in scan order, by a counting sort.
        let mut at = vec![0usize; self.slots.len() + 1];
        self.rows.iter().for_each(|r| at[r.slot as usize + 1] += 1);
        (0..self.slots.len()).for_each(|s| at[s + 1] += at[s]);
        let (mut order, mut next) = (vec![0u32; self.rows.len()], at.clone());
        for (i, r) in self.rows.iter().enumerate() {
            order[next[r.slot as usize]] = i as u32;
            next[r.slot as usize] += 1;
        }
        let mut spans: Vec<SpanRow> = Vec::new();
        at.windows(2)
            .map(|w| {
                spans.clear();
                spans.extend(order[w[0]..w[1]].iter().map(|&i| self.rows[i as usize]));
                spans.sort_by_key(|r| r.id);
                let mut kept = 0;
                for i in 0..spans.len() {
                    if i + 1 == spans.len() || spans[i + 1].id != spans[i].id {
                        spans[kept] = spans[i];
                        kept += 1;
                    }
                }
                spans.truncate(kept);
                let orphan = |r: &SpanRow| r.parent != 0 && spans.binary_search_by_key(&r.parent, |s| s.id).is_err();
                let root = spans.iter().filter(|r| r.parent == 0 || orphan(r)).min_by_key(|r| (r.start, r.id));
                Some(TracePart {
                    start: spans.iter().map(|r| r.start).min()?,
                    end: spans.iter().map(|r| r.end).max()?,
                    spans: kept as u32,
                    root: root.map(|r| (r.start, r.name, r.service)),
                    open: spans.iter().any(orphan),
                })
            })
            .collect()
    }
}

/// Every trace's part in one stored object, by `trace_key`. Derived from the object and held in
/// the object cache; a trace id of another form is absent.
struct ObjectSummaries {
    ids: Vec<u128>,
    parts: Vec<TracePart>,
    texts: Vec<String>,
}

impl ObjectSummaries {
    fn get(&self, id: u128) -> Option<(TracePart, &[String])> {
        self.ids.binary_search(&id).ok().map(|i| (self.parts[i], &self.texts[..]))
    }
}

/// One part for a trace held in several, None when they do not decide its root: a part is
/// `open`, or two roots start together.
fn merge_parts<'a>(parts: &[(TracePart, &'a [String])]) -> Option<(TracePart, &'a [String])> {
    if let [one] = parts {
        return Some(*one);
    }
    let (first, texts) = *parts.iter().filter(|(p, _)| p.root.is_some()).min_by_key(|(p, _)| p.root.map(|r| r.0))?;
    let ties = parts.iter().filter(|(p, _)| p.root.map(|r| r.0) == first.root.map(|r| r.0)).count();
    if ties > 1 || parts.iter().any(|(p, _)| p.open) {
        return None;
    }
    let part = TracePart {
        start: parts.iter().map(|(p, _)| p.start).min()?,
        end: parts.iter().map(|(p, _)| p.end).max()?,
        spans: parts.iter().map(|(p, _)| p.spans).sum(),
        ..first
    };
    Some((part, texts))
}

impl TracesStore {
    pub fn summarize(&self, tenant: &str, trace_id: &str) -> Result<Option<TraceSummary>, StoreError> {
        Ok(self.summarize_many(tenant, &[trace_id])?.remove(0))
    }

    /// `summarize` for each of `trace_ids`. A trace whose spans all lie in objects with
    /// `object_summaries` is answered from those; the rest share scans of the blocks they are in.
    pub fn summarize_many(&self, tenant: &str, trace_ids: &[&str]) -> Result<Vec<Option<TraceSummary>>, StoreError> {
        let mut objects = self.inner.engine().plan_objects(tenant, i64::MIN, i64::MAX, &[])?;
        objects.retain(|o| trace_ids.iter().any(|t| !o.pruned_by(&[(F_TRACE_ID, t)])));
        let tables = self.object_summaries(tenant, &objects, trace_ids)?;
        let mut out = vec![None; trace_ids.len()];
        let mut scan: Vec<usize> = (0..trace_ids.len()).collect();
        if tables.iter().any(Option::is_some) {
            // A trace with spans still in the head, or possibly in an object without a table, is scanned.
            let slot: ByteMap<&[u8], usize> = trace_ids.iter().enumerate().map(|(i, t)| (t.as_bytes(), i)).collect();
            let mut elsewhere = vec![false; trace_ids.len()];
            let whole = LogQuery { min_t: i64::MIN, max_t: i64::MAX, ..Default::default() };
            self.inner.visit_head(tenant, &whole, |_, e| {
                if let Some(&i) = e.fields.get(F_TRACE_ID).and_then(|id| slot.get(id.as_bytes())) {
                    elsewhere[i] = true;
                }
            });
            let mut parts = Vec::new();
            scan.retain(|&i| {
                let Some(key) = trace_key(trace_ids[i].as_bytes()).filter(|_| !elsewhere[i]) else { return true };
                parts.clear();
                for (o, table) in objects.iter().zip(&tables) {
                    match table {
                        Some(table) => parts.extend(table.get(key)),
                        None if !o.pruned_by(&[(F_TRACE_ID, trace_ids[i])]) => return true,
                        None => {}
                    }
                }
                match merge_parts(&parts) {
                    Some((part, texts)) => out[i] = Some(part.summary(trace_ids[i], texts)),
                    None if !parts.is_empty() => return true,
                    None => {}
                }
                false
            });
        }
        for chunk in scan.chunks(SCAN_TRACES) {
            let ids: Vec<&str> = chunk.iter().map(|&i| trace_ids[i]).collect();
            let mut spans = TraceSpans::of(&ids);
            let planned = objects.iter().filter(|o| ids.iter().any(|t| !o.pruned_by(&[(F_TRACE_ID, t)]))).cloned().collect();
            self.inner.scan_columns_in(tenant, &SUMMARY_COLS, planned, Some((F_TRACE_ID, &ids)), true, &mut |labels, batch| {
                spans.visit(labels, batch);
                true
            })?;
            for ((&i, id), part) in chunk.iter().zip(&ids).zip(spans.parts()) {
                out[i] = part.map(|p| p.summary(id, &spans.texts));
            }
        }
        Ok(out)
    }

    /// Per object, its summaries when held. An object without them is summarized whole here when
    /// reading `trace_ids` from it would decode at least half its blocks anyway: that search
    /// then reads every row's ids where a scan reads the wanted traces', and later ones read none.
    fn object_summaries(&self, tenant: &str, objects: &[ObjMeta], trace_ids: &[&str]) -> Result<Vec<Option<CacheRef<ObjectSummaries>>>, StoreError> {
        let cache = self.inner.cache();
        let key = |o: &ObjMeta| format!("trace-summaries:{}:{}", o.key, o.size);
        let mut tables: Vec<Option<CacheRef<ObjectSummaries>>> = objects.iter().map(|o| cache.get_typed(&key(o))).collect();
        let missing: Vec<usize> = (0..objects.len()).filter(|&i| tables[i].is_none()).collect();
        let unheld: Vec<&ObjMeta> = missing.iter().map(|&i| &objects[i]).collect();
        for (&i, (holding, blocks, rows)) in missing.iter().zip(self.inner.blocks_holding(&unheld, F_TRACE_ID, trace_ids)?) {
            if blocks == 0 || holding * 2 < blocks || rows > SUMMARIZED_ROWS {
                continue;
            }
            // A table the cache cannot build or hold leaves the object to the scan.
            tables[i] = cache.load_typed(&key(&objects[i]), || {
                let mut spans = TraceSpans { grow: true, ..Default::default() };
                self.inner.scan_columns_in(tenant, &SUMMARY_COLS, vec![objects[i].clone()], None, false, &mut |labels, batch| {
                    spans.visit(labels, batch);
                    true
                }).map_err(|e| e.to_string())?;
                let parts = spans.parts();
                let mut found: Vec<(u128, TracePart)> =
                    spans.slots.iter().filter_map(|(id, &slot)| Some((trace_key(id)?, parts[slot as usize]?))).collect();
                found.sort_unstable_by_key(|f| f.0);
                let (ids, parts): (Vec<u128>, Vec<TracePart>) = found.into_iter().unzip();
                let bytes = ids.len() * (size_of::<u128>() + size_of::<TracePart>()) + spans.texts.iter().map(|t| t.len() + size_of::<String>()).sum::<usize>();
                Ok((ObjectSummaries { ids, parts, texts: spans.texts }, bytes))
            }).ok().map(|(table, _)| table);
        }
        Ok(tables)
    }

    /// Per trace of `trace_ids`, its distinct spans that `q` and an exact name `name_eq` select:
    /// how many, and the `keep` earliest by (start, span id). A span id stored twice counts once.
    /// `others` says the selection reaches traces beyond these. The scan is then narrowed to
    /// these, as it is for a few: a large set that is the whole selection would prune nothing.
    pub(crate) fn matched_spans(&self, tenant: &str, q: &LogQuery, name_eq: Option<&str>, trace_ids: &[&str], others: bool, keep: usize) -> Result<Vec<MatchedSpans>, StoreError> {
        let narrow = (others || trace_ids.len() < 64).then_some((F_TRACE_ID, trace_ids));
        let slot: ByteMap<&[u8], usize> = trace_ids.iter().enumerate().map(|(i, t)| (t.as_bytes(), i)).collect();
        let mut matched = vec![MatchedSpans::default(); trace_ids.len()];
        let mut seen = std::collections::HashSet::new();
        let fields = [F_TRACE_ID, F_SPAN_ID, F_DURATION, "_msg"];
        self.inner.scan_fields_line_eq(tenant, q, name_eq, &fields, narrow, &mut |labels, start_ns, v| {
            let Some(&i) = slot.get(v[0]) else { return true };
            if seen.insert((i, SpanIdKey::from_bytes(v[1]))) {
                let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
                matched[i].count += 1;
                list_span(&mut matched[i].spans, keep, || MatchedSpan {
                    span_id: text(v[1]),
                    name: text(v[3]),
                    start_ns,
                    duration_ns: std::str::from_utf8(v[2]).ok().and_then(|s| s.parse().ok()).unwrap_or(0),
                    service: labels.iter().find(|(k, _)| k == "service.name").map_or(String::new(), |(_, v)| v.clone()),
                }, start_ns, v[1]);
            }
            true
        })?;
        Ok(matched)
    }

    /// Two-phase Tempo-style trace search:
    /// 1. Finds spans matching `req` predicates to identify candidate `trace_id`s.
    /// 2. Summarises the top `limit` traces (pruned by `trace_id` Bloom): root service/name,
    ///    duration and span count.
    pub fn search(
        &self,
        tenant: &str,
        req: &SearchRequest,
    ) -> Result<Vec<TraceSummary>, StoreError> {
        let min_t = if req.start_ns == 0 {
            i64::MIN
        } else {
            req.start_ns
        };
        let max_t = if req.end_ns == 0 {
            i64::MAX
        } else {
            req.end_ns
        };
        let limit = if req.limit == 0 { 20 } else { req.limit };

        let mut q = LogQuery {
            min_t,
            max_t,
            limit: 0,
            ..Default::default()
        };
        if !req.service.is_empty() {
            q.matchers
                .push(LabelMatcher::eq("service.name", req.service.clone()));
        }
        if !req.status.is_empty() {
            q.field_eq
                .push((F_STATUS.to_string(), req.status.clone()));
        }
        if req.min_duration_ns > 0 {
            q.field_num_cmp.push((
                F_DURATION.to_string(),
                NumCmpOp::Gte,
                req.min_duration_ns as f64,
            ));
        }
        if req.max_duration_ns > 0 {
            q.field_num_cmp.push((
                F_DURATION.to_string(),
                NumCmpOp::Lte,
                req.max_duration_ns as f64,
            ));
        }
        for (ak, av) in &req.attributes {
            q.field_eq
                .push((format!("{}{}", ATTR_PREFIX, ak), av.clone()));
        }

        let mut latest_by_tid: HashMap<Vec<u8>, i64> = HashMap::new();
        let mut latest = |tid: &[u8], t: i64| match latest_by_tid.get_mut(tid) {
            Some(prev) => *prev = (*prev).max(t),
            None => drop(latest_by_tid.insert(tid.to_vec(), t)),
        };
        let name_eq = (!req.name.is_empty()).then_some(req.name.as_str());
        self.inner.scan_fields_line_eq(tenant, &q, name_eq, &[F_TRACE_ID], None, &mut |_, t, v| {
            if !v[0].is_empty() {
                latest(v[0], t);
            }
            true
        })?;

        let mut cand_ids: Vec<(String, i64)> =
            latest_by_tid.into_iter().map(|(tid, t)| (String::from_utf8_lossy(&tid).into_owned(), t)).collect();
        cand_ids.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cand_ids.truncate(limit);

        let ids: Vec<&str> = cand_ids.iter().map(|(tid, _)| tid.as_str()).collect();
        Ok(self.summarize_many(tenant, &ids)?.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemBucket;

    fn train_spans(count: usize) {
        let bucket = MemBucket::new();
        let store = TracesStore::new(bucket.clone(), EngineConfig::default(), 1 << 20);
        store.logs_store().set_train_policy(Some(crate::text::profile_store::TrainPolicy {
            min_live_bytes: 1, sample_bytes: 1 << 20,
            ..Default::default()
        }));
        let started = std::time::Instant::now();
        for batch in (0..count).step_by(1000) {
            let spans: Vec<_> = (batch..(batch + 1000).min(count)).map(|i| Span {
                trace_id: format!("{:032x}", i / 10), span_id: format!("{i:016x}"),
                parent_span_id: String::new(), name: format!("GET /orders/{}", i % 32),
                kind: SpanKind::Server, start_ns: 1_700_000_000_000_000_000 + i as i64,
                end_ns: 1_700_000_000_000_100_000 + i as i64,
                status: StatusCode::Ok, status_message: String::new(), scope: "http".into(),
                resource: vec![("service.name".into(), "api".into())],
                attributes: vec![("http.method".into(), "GET".into()), ("http.status_code".into(), "200".into())],
                events: Vec::new(), links: Vec::new(),
            }).collect();
            store.append_spans("t", &spans);
            store.flush("t").unwrap();
        }
        let ingested = started.elapsed();
        let raw: u64 = store.logs_store().engine().list_objects("t").unwrap().iter().map(|o| o.size).sum();
        store.maintain("t", 1_700_010_000_000_000_000).unwrap();
        let maintained = started.elapsed();
        let profile = crate::text::profile_store::ProfileStore::new(bucket.as_ref(), "traces")
            .load_current("t").unwrap().expect("span maintenance trains a profile").0;
        let stored: u64 = store.logs_store().engine().list_objects("t").unwrap().iter().map(|o| o.size).sum();
        let trace = store.find_trace("t", "00000000000000000000000000000000").unwrap();
        assert_eq!(trace.unwrap().spans.len(), count.min(10));
        eprintln!("spans={count} raw_bytes={raw} stored_bytes={stored} trained_rows={} elapsed_ms={} ingest_ms={} maintain_ms={} lookup_ms={}", profile.rows, started.elapsed().as_millis(), ingested.as_millis(), (maintained - ingested).as_millis(), (started.elapsed() - maintained).as_millis());
    }

    #[test]
    fn maintenance_trains_spans() { train_spans(100); }

    #[test]
    fn assembly_keeps_the_last_copy_and_orders_by_start_then_id() {
        let span = |sid: &str, parent: &str, start: i64, name: &str| Span {
            trace_id: "t".into(), span_id: sid.into(), parent_span_id: parent.into(), name: name.into(),
            kind: SpanKind::Server, start_ns: start, end_ns: start, status: StatusCode::Unset, status_message: String::new(),
            scope: String::new(), resource: vec![], attributes: vec![], events: vec![], links: vec![],
        };
        let t = assemble_trace("t", vec![
            span("c", "a", 5, "old"), span("b", "a", 5, ""), span("a", "", 9, ""), span("c", "a", 5, "new"), span("d", "gone", 1, ""),
        ]);
        let got: Vec<_> = t.spans.iter().map(|s| (s.span_id.as_str(), s.name.as_str())).collect();
        assert_eq!(got, [("d", ""), ("b", ""), ("c", "new"), ("a", "")]);
        let node = |span, children| SpanNode { span, children };
        assert_eq!(t.roots, [node(0, vec![]), node(3, vec![node(1, vec![]), node(2, vec![])])]);
    }

    #[test]
    #[ignore = "manual 100k-span training benchmark"]
    fn benchmark_training_100k_spans() { train_spans(100_000); }

    #[test]
    fn summarize_matches_the_assembled_trace() {
        let store = TracesStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let span = |tid: &str, sid: &str, parent: &str, name: &str, svc: &str, start: i64, dur: i64| Span {
            trace_id: tid.into(), span_id: sid.into(), parent_span_id: parent.into(), name: name.into(),
            kind: SpanKind::Server, start_ns: start, end_ns: start + dur, status: StatusCode::Ok,
            status_message: String::new(), scope: String::new(),
            resource: vec![("service.name".into(), svc.into())], attributes: Vec::new(), events: Vec::new(), links: Vec::new(),
        };
        let t0 = 1_700_000_000_000_000_000;
        // Trace a: root in one service, children in another, a child whose parent is missing (a
        // second root, later), one span repeated across flushes; trace b: a single span.
        store.append_spans("t", &[span("aa", "1", "", "GET /", "front", t0 + 10, 100), span("aa", "2", "1", "db", "store", t0 + 20, 30)]);
        store.flush("t").unwrap();
        store.append_spans("t", &[span("aa", "3", "9", "orphan", "store", t0 + 5, 200), span("aa", "2", "1", "db", "store", t0 + 20, 30), span("bb", "7", "", "job", "cron", t0, 1)]);
        store.flush("t").unwrap();
        store.append_spans("t", &[span("aa", "4", "1", "late", "front", t0 + 300, 50)]);
        for compacted in [false, true] {
            if compacted { store.maintain("t", t0 + 48 * 3_600 * 1_000_000_000).unwrap(); }
            for tid in ["aa", "bb"] {
                let want = summarize_trace(&store.find_trace("t", tid).unwrap().unwrap());
                assert_eq!(store.summarize("t", tid).unwrap().unwrap(), want, "{tid} compacted={compacted}");
            }
            assert_eq!(store.summarize("t", "cc").unwrap(), None);
            let got = store.summarize_many("t", &["bb", "cc", "aa"]).unwrap();
            let each: Vec<Option<TraceSummary>> = ["bb", "cc", "aa"].iter().map(|t| store.summarize("t", t).unwrap()).collect();
            assert_eq!(got, each, "compacted={compacted}");
            // Span "2" is stored twice: counted once, listed once, the list in (start, id) order.
            let all = LogQuery { min_t: i64::MIN, max_t: i64::MAX, ..Default::default() };
            let s = store.summarize("t", "aa").unwrap().unwrap();
            let m = store.matched_spans("t", &all, None, &["aa"], true, 10).unwrap().remove(0);
            assert_eq!((m.count, m.spans.len()), (s.span_count, s.span_count), "compacted={compacted}");
            assert!(m.spans.windows(2).all(|w| (w[0].start_ns, &w[0].span_id) < (w[1].start_ns, &w[1].span_id)));
            let m2 = store.matched_spans("t", &all, None, &["aa"], false, 2).unwrap().remove(0);
            assert_eq!((m2.count, m2.spans.len(), m2.spans[0].span_id.as_str()), (s.span_count, 2, m.spans[0].span_id.as_str()));
            let db = store.matched_spans("t", &all, Some("db"), &["aa", "bb"], false, 10).unwrap();
            assert_eq!((db[0].count, db[0].spans[0].service.as_str(), db[1].count), (1, "store", 0));
        }
        let s = store.summarize("t", "aa").unwrap().unwrap();
        assert_eq!((s.root_name.as_str(), s.root_service.as_str(), s.span_count, s.start_ns, s.duration_ns), ("orphan", "store", 4, t0 + 5, 345));
    }

    #[test]
    fn object_summaries_answer_as_a_scan_does() {
        let store = TracesStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let (tid, sid) = (|n: u64| format!("{n:032x}"), |n: u64| if n == 0 { String::new() } else { format!("{n:016x}") });
        let t0 = 1_700_000_000_000_000_000;
        let span = |trace: &str, id: u64, parent: u64, svc: &str, start: i64| Span {
            trace_id: trace.into(), span_id: sid(id), parent_span_id: sid(parent), name: format!("op{id}"),
            kind: SpanKind::Server, start_ns: t0 + start, end_ns: t0 + start + 10 * id as i64, status: StatusCode::Ok,
            status_message: String::new(), scope: String::new(),
            resource: vec![("service.name".into(), svc.into())], attributes: Vec::new(), events: Vec::new(), links: Vec::new(),
        };
        // Per trace: 1 whole in the first object; 2 a root in each object; 3 a child in the second
        // object of a root in the first; 4 a child still in the head; 5 only a span whose parent
        // was never stored; "zz" an id summaries are not keyed by.
        let (a, b, c, d, e) = (tid(1), tid(2), tid(3), tid(4), tid(5));
        store.append_spans("t", &[
            span(&a, 1, 0, "front", 5), span(&a, 2, 1, "db", 6), span(&a, 2, 1, "db", 6),
            span(&b, 3, 0, "front", 9), span(&c, 5, 0, "front", 1), span(&d, 7, 0, "front", 2),
            span(&e, 9, 99, "db", 3), span("zz", 10, 0, "front", 4),
        ]);
        store.flush("t").unwrap();
        store.append_spans("t", &[span(&b, 4, 0, "db", 8), span(&c, 6, 5, "db", 2)]);
        store.flush("t").unwrap();
        store.append_spans("t", &[span(&d, 8, 7, "db", 3)]);
        let ids = [a.as_str(), &b, &c, &d, &e, "zz", "absent"];
        let want: Vec<Option<TraceSummary>> =
            ids.iter().map(|id| store.find_trace("t", id).unwrap().map(|t| summarize_trace(&t))).collect();
        assert_eq!(want.iter().flatten().map(|s| (s.root_name.as_str(), s.span_count)).collect::<Vec<_>>(),
            [("op1", 2), ("op4", 2), ("op5", 2), ("op7", 2), ("op9", 1), ("op10", 1)]);
        // The first pass summarizes both objects whole; the second answers from what it kept.
        for pass in 0..2 {
            assert_eq!(store.summarize_many("t", &ids).unwrap(), want, "pass {pass}");
            let objects = store.inner.engine().plan_objects("t", i64::MIN, i64::MAX, &[]).unwrap();
            let held = store.object_summaries("t", &objects, &[]).unwrap();
            assert_eq!(held.iter().map(|t| t.as_ref().map(|t| t.ids.len())).collect::<Vec<_>>(), [Some(5), Some(2)]);
        }
        assert_eq!(store.summarize_many("t", &[&b]).unwrap(), want[1..2]);

        let part = |start, root: Option<i64>, open| TracePart { start, end: start + 5, spans: 1, root: root.map(|r| (r, 0, 0)), open };
        let texts: &[String] = &[];
        let merged = |parts: &[TracePart]| merge_parts(&parts.iter().map(|p| (*p, texts)).collect::<Vec<_>>()).map(|(p, _)| (p.start, p.end, p.spans, p.root.map(|r| r.0)));
        assert_eq!(merged(&[part(4, Some(4), true)]), Some((4, 9, 1, Some(4))));
        assert_eq!(merged(&[part(4, Some(6), false), part(2, Some(3), false)]), Some((2, 9, 2, Some(3))));
        assert_eq!(merged(&[part(4, Some(6), false), part(2, Some(3), true)]), None);
        assert_eq!(merged(&[part(4, Some(3), false), part(2, Some(3), false)]), None);
        assert_eq!(merged(&[]), None);
    }

    #[test]
    fn compacted_spans_read_back_exactly() {
        let bucket = MemBucket::new();
        let store = TracesStore::new(bucket.clone(), EngineConfig::default(), 1 << 20);
        let t0 = 1_700_000_000_000_000_000i64;
        let id = |n: u64, w: usize| format!("{:0w$x}", n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - 4 * w.min(16)), w = w);
        let mut all = Vec::new();
        for t in 0..40u64 {
            let tid = format!("{:016x}{}", t, id(t + 1, 16));
            for s in 0..25u64 {
                let sid = id(t * 100 + s + 1, 16);
                // A root, parents in the same or another service, and a parent never stored.
                let parent = match s { 0 => String::new(), 7 => id(999_999 + t, 16), _ => id(t * 100 + s / 3 + 1, 16) };
                let dur = if s % 4 == 0 { 3_600_000_000_000 } else { ((t * 31 + s * 17) % 900 + 1) as i64 * 1000 };
                all.push(Span {
                    trace_id: tid.clone(), span_id: sid, parent_span_id: parent, name: format!("op{}", s % 6),
                    kind: SpanKind::Server, start_ns: t0 + (t * 5_000_000 + s * 1000) as i64, end_ns: t0 + (t * 5_000_000 + s * 1000) as i64 + dur,
                    status: StatusCode::Ok, status_message: String::new(), scope: String::new(),
                    resource: vec![("service.name".into(), format!("svc{}", s % 3))],
                    attributes: vec![("attempt".into(), (s % 2).to_string())], events: Vec::new(), links: Vec::new(),
                });
            }
        }
        for half in all.chunks(all.len() / 2) {
            store.append_spans("t", half);
            store.flush("t").unwrap();
        }
        store.maintain("t", t0 + 48 * 3_600 * 1_000_000_000).unwrap();
        let objs = store.logs_store().engine().list_objects("t").unwrap();
        assert_eq!(objs.len(), 1);
        let ins = crate::text::store_view::inspect(&bucket.get(&objs[0].key).unwrap()).unwrap();
        for (col, mode) in [(F_SPAN_ID, "hex"), (F_PARENT_ID, "peer")] {
            assert!(ins.columns.iter().any(|(n, _, _, modes)| n == col && modes.contains(&mode)), "{col}: {:?}", ins.columns);
        }
        for tid in all.iter().map(|s| s.trace_id.clone()).collect::<std::collections::BTreeSet<_>>() {
            let want = assemble_trace(&tid, all.iter().filter(|s| s.trace_id == tid).cloned().collect());
            assert_eq!(store.find_trace("t", &tid).unwrap().unwrap(), want);
            assert_eq!(store.summarize("t", &tid).unwrap().unwrap(), summarize_trace(&want));
        }
        let slow = |svc: &str| {
            let mut ids: Vec<String> = all.iter().filter(|s| s.duration_ns() >= 600_000 && s.resource[0].1 == svc).map(|s| s.trace_id.clone()).collect();
            ids.sort();
            ids.dedup();
            ids
        };
        let req = SearchRequest { service: "svc1".into(), min_duration_ns: 600_000, limit: 100, ..Default::default() };
        let mut got: Vec<String> = store.search("t", &req).unwrap().into_iter().map(|s| s.trace_id).collect();
        got.sort();
        assert_eq!(got, slow("svc1"));
    }

    #[test]
    fn test_traces_store_find_trace_bloom_pruning_and_search() {
        let bucket = MemBucket::new();
        let store = TracesStore::new(
            bucket,
            EngineConfig {
                owner: "w1".into(),
                compact_grace: 1_000,
                ..Default::default()
            },
            4 << 20,
        );

        // Object 1: Trace "t-alpha" across gateway (root) and auth-svc (child)
        store.append_spans(
            "t1",
            &[
                Span {
                    trace_id: "t-alpha".into(),
                    span_id: "s-root".into(),
                    parent_span_id: String::new(),
                    name: "POST /checkout".into(),
                    kind: SpanKind::Server,
                    start_ns: 1_000_000_000,
                    end_ns: 1_050_000_000, // 50ms
                    status: StatusCode::Error,
                    status_message: "payment declined".into(),
                    scope: "http".into(),
                    resource: vec![("service.name".into(), "gateway".into())],
                    attributes: vec![
                        ("http.method".into(), "POST".into()),
                        ("http.status_code".into(), "500".into()),
                    ],
                    events: Vec::new(),
                    links: Vec::new(),
                },
                Span {
                    trace_id: "t-alpha".into(),
                    span_id: "s-child".into(),
                    parent_span_id: "s-root".into(),
                    name: "VerifyToken".into(),
                    kind: SpanKind::Client,
                    start_ns: 1_005_000_000,
                    end_ns: 1_020_000_000, // 15ms
                    status: StatusCode::Ok,
                    status_message: String::new(),
                    scope: "grpc".into(),
                    resource: vec![("service.name".into(), "auth-svc".into())],
                    attributes: vec![("rpc.system".into(), "grpc".into())],
                    events: Vec::new(),
                    links: Vec::new(),
                },
            ],
        );
        let om1 = store.flush("t1").unwrap().unwrap();
        assert!(
            om1.summary_may_contain(F_TRACE_ID, "t-alpha"),
            "TracesCodec must index trace_id into manifest Bloom"
        );

        // Object 2: Trace "t-beta" (fast OK request)
        store.append_spans(
            "t1",
            &[Span {
                trace_id: "t-beta".into(),
                span_id: "s-b1".into(),
                parent_span_id: String::new(),
                name: "GET /health".into(),
                kind: SpanKind::Server,
                start_ns: 2_000_000_000,
                end_ns: 2_001_000_000, // 1ms
                status: StatusCode::Ok,
                status_message: String::new(),
                scope: "http".into(),
                resource: vec![("service.name".into(), "gateway".into())],
                attributes: vec![("http.method".into(), "GET".into())],
                events: Vec::new(),
                links: Vec::new(),
            }],
        );
        let om2 = store.flush("t1").unwrap().unwrap();
        assert!(!om2.summary_may_contain(F_TRACE_ID, "t-alpha"));

        // Verify find_trace prunes om2 and reconstructs the parent-child tree for t-alpha
        let trace = store.find_trace("t1", "t-alpha").unwrap().unwrap();
        assert_eq!(trace.spans.len(), 2);
        assert_eq!(trace.roots.len(), 1);
        assert_eq!(trace.spans[trace.roots[0].span].span_id, "s-root");
        assert_eq!(trace.roots[0].children.len(), 1);
        assert_eq!(trace.spans[trace.roots[0].children[0].span].span_id, "s-child");

        // Verify two-phase search by min_duration_ns (10ms) and attribute (rpc.system=grpc)
        let hits = store
            .search(
                "t1",
                &SearchRequest {
                    service: "auth-svc".into(),
                    min_duration_ns: 10_000_000,
                    attributes: vec![("rpc.system".into(), "grpc".into())],
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].trace_id, "t-alpha");
        assert_eq!(hits[0].root_service, "gateway");
        assert_eq!(hits[0].root_name, "POST /checkout");
        assert_eq!(hits[0].duration_ns, 50_000_000);
        assert_eq!(hits[0].span_count, 2);
    }
}
