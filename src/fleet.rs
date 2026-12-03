//! Explicit fleet membership, tenant admission, and one-hop HTTP routing.
//!
//! Writers own accepted requests. Gateways have no ingest queue and acknowledge only
//! the writer's response. Live queries pin each owner's heads and object plan together.
use crate::text::{JsonVal, parse_json_val};
use crate::resources::{Budget, Reservation};
use crate::storage::{self, Conn, Endpoint, ManifestDoc, ObjMeta};
use crate::{logs::StreamData, metrics::SeriesData, db::UnifiedDb};
use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Write};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

pub const SNAPSHOT_PATH: &str = "/_fleet/v1/snapshot";

pub fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}
fn object(v: &JsonVal) -> Result<&HashMap<String, JsonVal>, String> {
    v.as_obj().ok_or("expected configuration object".into())
}
fn string<'a>(v: &'a HashMap<String, JsonVal>, key: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(JsonVal::as_str)
        .ok_or_else(|| format!("missing string {key}"))
}
fn number(v: &HashMap<String, JsonVal>, key: &str, default: u64, max: u64) -> Result<u64, String> {
    let Some(n) = v.get(key) else {
        return Ok(default);
    };
    let n = n
        .as_i64()
        .filter(|n| *n > 0 && *n as u64 <= max)
        .ok_or_else(|| format!("{key} must be in 1..={max}"))?;
    Ok(n as u64)
}
fn names(v: &HashMap<String, JsonVal>, key: &str) -> Result<Vec<String>, String> {
    v.get(key)
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| format!("missing array {key}"))?
        .iter()
        .map(|n| {
            n.as_str()
                .filter(|s| valid_name(s))
                .map(str::to_owned)
                .ok_or_else(|| format!("invalid member in {key}"))
        })
        .collect()
}
fn fields(v: &HashMap<String, JsonVal>, allowed: &[&str]) -> Result<(), String> {
    if let Some(key) = v.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(format!("unknown fleet field {key}"));
    }
    Ok(())
}
fn secret(s: &str) -> bool {
    !s.is_empty() && s.len() <= 4096 && s.bytes().all(|b| b.is_ascii_graphic())
}

pub(crate) struct Client {
    endpoint: Endpoint,
    pool: Mutex<Vec<Conn>>,
    timeout: Duration,
    #[cfg(test)]
    snapshot_requests: AtomicU64,
}
impl Client {
    pub fn new(url: &str, timeout: Duration) -> Result<Self, String> {
        if !(url.starts_with("http://") || url.starts_with("https://"))
            || url.contains(['?', '#', '@', '\r', '\n'])
        {
            return Err("fleet endpoints must be http(s) origins without credentials, path, query or fragment".into());
        }
        Ok(Self {
            endpoint: Endpoint::parse(url)?,
            pool: Mutex::new(Vec::new()),
            timeout,
            #[cfg(test)]
            snapshot_requests: AtomicU64::new(0),
        })
    }
    pub fn request(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        max: u64,
        read_only: bool,
    ) -> Result<storage::HttpResponse, String> {
        if path.bytes().any(|b| b <= b' ' || b == 127) {
            return Err("invalid request target".into());
        }
        let mut request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n",
            self.endpoint.host_header(),
            body.len()
        );
        for (key, value) in headers {
            if key.contains(['\r', '\n']) || value.contains(['\r', '\n']) {
                return Err("invalid request header".into());
            }
            request.push_str(&format!("{key}: {value}\r\n"));
        }
        request.push_str("\r\n");
        let pooled = self.pool.lock().unwrap().pop();
        let retry = read_only && pooled.is_some();
        let exchange = |mut conn: Conn| -> Result<storage::HttpResponse, String> {
            conn.set_timeout(self.timeout).map_err(|e| e.to_string())?;
            #[cfg(test)]
            if path == SNAPSHOT_PATH {
                self.snapshot_requests.fetch_add(1, Ordering::Relaxed);
            }
            conn.write_all(request.as_bytes())
                .and_then(|_| conn.write_all(body))
                .and_then(|_| conn.flush())
                .map_err(|e| e.to_string())?;
            let mut reader = BufReader::new(conn);
            let response =
                storage::read_http_response(&mut reader, false, max).map_err(|e| e.to_string())?;
            // A peer never pipelines responses, so unread bytes indicate a malformed response.
            if response.keep_alive && reader.buffer().is_empty() {
                let mut pool = self.pool.lock().unwrap();
                if pool.len() < 8 {
                    pool.push(reader.into_inner());
                }
            }
            Ok(response)
        };
        let result = match pooled {
            Some(conn) => exchange(conn),
            None => self
                .endpoint
                .connect_timeout(self.timeout)
                .map_err(|e| e.to_string())
                .and_then(exchange),
        };
        if result.is_err() && retry {
            return self
                .endpoint
                .connect_timeout(self.timeout)
                .map_err(|e| e.to_string())
                .and_then(exchange);
        }
        result
    }
}

pub(crate) struct Member {
    pub id: String,
    client: Client,
    failed_until: Mutex<Option<Instant>>,
}
#[derive(Clone)]
pub(crate) struct Tenant {
    pub id: String,
    pub policy: Arc<TenantPolicy>,
}
pub(crate) struct TenantPolicy {
    token: String,
    pub writers: Vec<usize>,
    pub readers: Vec<usize>,
    pub archive_owners: Vec<String>,
    queries: Arc<Budget>,
    writes: Arc<Budget>,
}

pub struct Fleet {
    pub node: String,
    pub gateway: bool,
    pub(crate) peer_token: String,
    pub(crate) members: Vec<Member>,
    pub(crate) tenants: Vec<Tenant>,
    default_tenant: Option<Arc<TenantPolicy>>,
    pub max_snapshot_bytes: u64,
    parallelism: usize,
    queries: Arc<Budget>,
    next: AtomicU64,
    catalog_ttl: Duration,
    catalog_memory: Arc<Budget>,
    manifests: Mutex<HashMap<(String, String, usize), CachedManifest>>,
}
#[derive(Clone)]
struct CachedManifest {
    revision: u64,
    objects: Arc<Vec<ObjMeta>>,
    at: Instant,
    _charge: Arc<Reservation>,
}

impl Fleet {
    pub fn from_json(data: &[u8]) -> Result<Arc<Self>, String> {
        let mut pos = 0;
        let value = parse_json_val(data, &mut pos)?;
        if data[pos..].iter().any(|b| !b.is_ascii_whitespace()) {
            return Err("trailing fleet configuration".into());
        }
        let cfg = object(&value)?;
        fields(
            cfg,
            &[
                "node",
                "role",
                "peer_token",
                "members",
                "tenants",
                "default_tenant",
                "peer_timeout_ms",
                "peer_parallelism",
                "query_concurrency",
                "max_snapshot_bytes",
                "catalog_ttl_ms",
                "catalog_memory_bytes",
            ],
        )?;
        let node = string(cfg, "node")?.to_owned();
        if !valid_name(&node) {
            return Err("invalid fleet node".into());
        }
        let gateway = match string(cfg, "role")? {
            "gateway" => true,
            "writer" => false,
            _ => return Err("role must be gateway or writer".into()),
        };
        let peer_token = string(cfg, "peer_token")?.to_owned();
        if !secret(&peer_token) {
            return Err("invalid peer token".into());
        }
        let timeout = Duration::from_millis(number(cfg, "peer_timeout_ms", 1000, 60_000)?);
        let mut members = Vec::new();
        let mut ids = HashMap::new();
        for row in cfg
            .get("members")
            .and_then(JsonVal::as_arr)
            .ok_or("missing members")?
        {
            let row = object(row)?;
            fields(row, &["id", "url"])?;
            let id = string(row, "id")?.to_owned();
            if !valid_name(&id) || ids.insert(id.clone(), members.len()).is_some() {
                return Err("invalid or repeated member id".into());
            }
            members.push(Member {
                id,
                client: Client::new(string(row, "url")?, timeout)?,
                failed_until: Mutex::new(None),
            });
        }
        if members.is_empty() || members.len() > 4096 {
            return Err("members must contain 1..=4096 writers".into());
        }
        if gateway && ids.contains_key(&node) {
            return Err("a gateway cannot also be a writer member".into());
        }
        if !gateway && !ids.contains_key(&node) {
            return Err("writer must appear in members".into());
        }
        let mut seen = HashSet::new();
        let mut keys = HashSet::from([peer_token.clone()]);
        let mut parse_policy = |value: &JsonVal, named: bool| -> Result<Arc<TenantPolicy>, String> {
            let row = object(value)?;
            fields(row, &["id", "token", "writers", "readers", "archive_owners", "query_concurrency", "ingest_concurrency"])?;
            if !named && row.contains_key("id") {
                return Err("default_tenant takes its id from the request".into());
            }
            let token = string(row, "token")?.to_owned();
            if !secret(&token) || !keys.insert(token.clone()) {
                return Err("tenant credentials must be valid and distinct from each other and the peer token".into());
            }
            let resolve = |key| -> Result<Vec<usize>, String> {
                let names = names(row, key)?;
                if names.is_empty() {
                    return Err(format!("{key} must not be empty"));
                }
                let mut unique = HashSet::new();
                names
                    .iter()
                    .map(|id| {
                        if !unique.insert(id) {
                            return Err(format!("repeated member in {key}"));
                        }
                        ids.get(id)
                            .copied()
                            .ok_or_else(|| format!("unknown member {id}"))
                    })
                    .collect()
            };
            let writers = resolve("writers")?;
            let readers = if row.contains_key("readers") {
                resolve("readers")?
            } else {
                writers.clone()
            };
            if writers.iter().any(|id| !readers.contains(id)) {
                return Err("readers must include every writer".into());
            }
            let archive_owners = if row.contains_key("archive_owners") {
                names(row, "archive_owners")?
            } else {
                Vec::new()
            };
            let live_ids: HashSet<_> = readers.iter().map(|i| members[*i].id.as_str()).collect();
            if archive_owners.iter().collect::<HashSet<_>>().len() != archive_owners.len() {
                return Err("repeated archive owner".into());
            }
            if archive_owners.iter().any(|o| live_ids.contains(o.as_str())) {
                return Err("archive owner is also a live member".into());
            }
            Ok(Arc::new(TenantPolicy {
                token,
                writers,
                readers,
                archive_owners,
                queries: Budget::new(number(row, "query_concurrency", 4, 1024)?),
                writes: Budget::new(number(row, "ingest_concurrency", 8, 1024)?),
            }))
        };
        let mut tenants = Vec::new();
        if let Some(rows) = cfg.get("tenants") {
            for row in rows.as_arr().ok_or("tenants must be an array")? {
                let id = string(object(row)?, "id")?.to_owned();
                if !valid_name(&id) || !seen.insert(id.clone()) {
                    return Err("invalid or repeated tenant id".into());
                }
                tenants.push(Tenant { id, policy: parse_policy(row, true)? });
            }
        }
        let default_tenant = cfg.get("default_tenant").map(|v| parse_policy(v, false)).transpose()?;
        if tenants.len() > 4096 || (tenants.is_empty() && default_tenant.is_none()) {
            return Err("configure up to 4096 named tenants, a default_tenant, or both".into());
        }
        Ok(Arc::new(Self {
            node,
            gateway,
            peer_token,
            members,
            tenants,
            default_tenant,
            max_snapshot_bytes: number(cfg, "max_snapshot_bytes", 64 << 20, 256 << 20)?,
            parallelism: number(cfg, "peer_parallelism", 8, 64)? as usize,
            queries: Budget::new(number(cfg, "query_concurrency", 8, 1024)?),
            next: AtomicU64::new(0),
            catalog_ttl: Duration::from_millis(number(cfg, "catalog_ttl_ms", 2000, 60_000)?),
            catalog_memory: Budget::new(number(cfg, "catalog_memory_bytes", 64 << 20, 1 << 30)?),
            manifests: Mutex::new(HashMap::new()),
        }))
    }

    pub fn local_tenants(&self) -> impl Iterator<Item = &str> {
        self.tenants
            .iter()
            .filter(|t| self.is_local_reader(&t.policy))
            .map(|t| t.id.as_str())
    }

    pub(crate) fn is_local_reader(&self, policy: &TenantPolicy) -> bool {
        policy.readers.iter().any(|i| self.members[*i].id == self.node)
    }

    pub fn register_local_tenants(&self, db: &UnifiedDb) -> Result<(), storage::StoreError> {
        for id in self.local_tenants() {
            db.register_tenant(id)?;
        }
        if self.default_tenant.as_ref().is_some_and(|p| self.is_local_reader(p)) {
            let named: HashSet<_> = self.tenants.iter().map(|t| t.id.as_str()).collect();
            db.register_discovered_tenants(|id| valid_name(id) && !named.contains(id))?;
        }
        Ok(())
    }

    pub(crate) fn authorize(
        &self,
        header: &str,
        requested: Option<&str>,
        internal: bool,
    ) -> Result<Tenant, u16> {
        if internal {
            if !crate::server::authorized(Some(&self.peer_token), header) {
                return Err(401);
            }
        } else if let Some(tenant) = self.tenants.iter()
            .find(|t| crate::server::authorized(Some(&t.policy.token), header))
        {
            if requested.is_some_and(|id| id != tenant.id) {
                return Err(403);
            }
            return Ok(tenant.clone());
        } else if !self.default_tenant.as_ref().is_some_and(|policy| crate::server::authorized(Some(&policy.token), header)) {
            return Err(401);
        }

        let id = requested.filter(|id| valid_name(id)).ok_or(403u16)?;
        if let Some(tenant) = self.tenants.iter().find(|t| t.id == id) {
            // The service credential only covers tenants using the default placement.
            return if internal { Ok(tenant.clone()) } else { Err(403) };
        }
        let policy = self.default_tenant.as_ref().ok_or(403u16)?;
        Ok(Tenant { id: id.to_owned(), policy: Arc::clone(policy) })
    }

    pub(crate) fn admit(&self, tenant: &Tenant, ingest: bool) -> Result<Vec<Reservation>, String> {
        let quota = if ingest {
            &tenant.policy.writes
        } else {
            &tenant.policy.queries
        };
        let mut permits = vec![
            quota
                .reserve(1)
                .map_err(|_| "resource exhausted: tenant concurrency")?,
        ];
        if !ingest {
            permits.push(
                self.queries
                    .reserve(1)
                    .map_err(|_| "resource exhausted: query concurrency")?,
            );
        }
        Ok(permits)
    }

    pub(crate) fn forward(
        &self,
        tenant: &Tenant,
        path: &str,
        source: &str,
        content_type: &str,
        encoding: &str,
        body: &[u8],
    ) -> Result<storage::HttpResponse, String> {
        let slot = if source.is_empty() {
            self.next.fetch_add(1, Ordering::Relaxed)
        } else {
            hash(source.as_bytes())
        } as usize
            % tenant.policy.writers.len();
        let member = (0..tenant.policy.writers.len())
            .map(|n| &self.members[tenant.policy.writers[(slot + n) % tenant.policy.writers.len()]])
            .find(|m| {
                m.failed_until
                    .lock()
                    .unwrap()
                    .is_none_or(|until| until <= Instant::now())
            })
            .unwrap_or(&self.members[tenant.policy.writers[slot]]);
        let auth = format!("Bearer {}", self.peer_token);
        let result = member.client.request(
            "POST",
            path,
            &[
                ("Authorization", &auth),
                ("X-Scope-OrgID", &tenant.id),
                ("X-Pika-Forwarded", "1"),
                ("X-Pika-Target", &member.id),
                ("Content-Type", content_type),
                ("Content-Encoding", encoding),
            ],
            body,
            1 << 20,
            false,
        );
        // Don't automatically resend an ambiguous write. A client's next retry can select
        // another writer; metrics merge duplicate timestamps, logs retain at-least-once delivery.
        if result
            .as_ref()
            .map_or(true, |r| r.status == 429 || r.status >= 500)
        {
            *member.failed_until.lock().unwrap() = Some(Instant::now() + Duration::from_secs(1));
        }
        result
    }
}

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    })
}

/// Conservative pruning only: query evaluation remains centralized after merging owners.
#[derive(Default)]
pub(crate) struct HeadFilter {
    pub metrics: Option<Vec<HeadSelection>>,
    pub logs: Option<crate::logs::LogQuery>,
    pub source_refs: Option<crate::logs::SourceRefs>,
    pub traces: Vec<String>,
}
pub(crate) struct HeadSelection {
    pub min_t: i64,
    pub max_t: i64,
    pub latest: bool,
    pub matchers: Vec<crate::metrics::LabelMatcher>,
}
impl HeadFilter {
    fn for_request(target: &str, body: &[u8]) -> Self {
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        if path == crate::promql_batch::PATH
            && let Some(now) = query.strip_prefix("now_ms=").and_then(|v| v.parse().ok())
            && let Ok(batch) = crate::promql_batch::Batch::parse(body, now)
        {
            return Self { metrics: Some(batch.head_selections()), ..Default::default() };
        }
        if matches!(path, "/api/v1/query" | "/api/v1/query_range") {
            let params = crate::server::prometheus_params(query, body);
            if let Some(q) = params
                .get("query")
                .and_then(|q| crate::promql::parse(q).ok())
            {
                let time = |key| {
                    params
                        .get(key)
                        .and_then(|v| v.parse::<f64>().ok())
                        .filter(|n| n.is_finite())
                        .map(|v| (v * 1000.0).round() as i64)
                };
                let times = if path.ends_with("query_range") {
                    time("start").zip(time("end"))
                } else {
                    time("time").map(|t| (t, t))
                };
                return Self {
                    metrics: Some(q.head_selections(times)),
                    ..Default::default()
                };
            }
        }
        if matches!(path, "/loki/api/v1/query_range" | "/loki/api/v1/query") {
            return Self {
                logs: crate::api_loki::head_filter(query, body),
                ..Default::default()
            };
        }
        if let Some(id) = path
            .strip_prefix("/api/traces/")
            .or_else(|| path.strip_prefix("/api/v2/traces/"))
        {
            return Self {
                traces: crate::api_tempo::trace_candidates(id),
                ..Default::default()
            };
        }
        if path == "/v1/logs/read" {
            let refs = crate::server::log_reads::parse_refs(body).unwrap_or_default();
            return Self { source_refs: Some(crate::logs::group_source_refs(refs)), ..Default::default() };
        }
        if path == "/v1/logs/query" {
            let mut pos = 0;
            if let Ok(v) = parse_json_val(body, &mut pos)
                && let Some(obj) = v.as_obj()
            {
                let q = crate::logs::LogQuery {
                    min_t: obj
                        .get("min_t")
                        .and_then(crate::logs::json_ts_ns)
                        .unwrap_or(i64::MIN),
                    max_t: obj
                        .get("max_t")
                        .and_then(crate::logs::json_ts_ns)
                        .unwrap_or(i64::MAX),
                    ..Default::default()
                };
                return Self {
                    logs: Some(q),
                    ..Default::default()
                };
            }
        }
        Self::default()
    }
    pub(crate) fn decode_request(data: &[u8]) -> Result<Self, String> {
        let mut r = Frames(data);
        let target = std::str::from_utf8(r.frame()?).map_err(|e| e.to_string())?;
        let filter = Self::for_request(target, r.frame()?);
        if !r.0.is_empty() {
            return Err("trailing snapshot request".into());
        }
        Ok(filter)
    }
}

pub(crate) struct SnapshotBudget {
    memory: Arc<Budget>,
    max: u64,
    pub charge: Reservation,
}
impl SnapshotBudget {
    pub fn new(memory: Arc<Budget>, max: u64) -> Self {
        Self {
            charge: memory.reserve(0).unwrap(),
            memory,
            max,
        }
    }
    pub fn reserve(&mut self, bytes: u64) -> Result<(), storage::StoreError> {
        if self.charge.bytes().saturating_add(bytes) > self.max {
            return Err(storage::StoreError::ResourceExhausted(
                "peer snapshot exceeds limit; narrow the query".into(),
            ));
        }
        self.charge.absorb(
            self.memory
                .reserve(bytes)
                .map_err(|e| storage::StoreError::ResourceExhausted(e.to_string()))?,
        );
        Ok(())
    }
}
fn metadata_bytes(objects: &[ObjMeta]) -> u64 {
    objects
        .iter()
        .map(|o| {
            (std::mem::size_of::<ObjMeta>()
                + o.key.len()
                + o.level.len()
                + o.bloom.len()
                + o.routing.len()) as u64
        })
        .sum()
}

#[derive(Default)]
pub(crate) struct Snapshot {
    pub owner: String,
    pub revisions: [u64; 3],
    pub objects: [Option<Vec<ObjMeta>>; 3],
    pub metrics: Vec<SeriesData>,
    pub logs: Vec<StreamData>,
    pub traces: Vec<StreamData>,
    pub(crate) charges: Vec<Reservation>,
}
impl Snapshot {
    pub(crate) fn encode(&self, memory: &Arc<Budget>, max: u64) -> Result<Vec<u8>, String> {
        let mut out = b"TFL1".to_vec();
        frame(&mut out, self.owner.as_bytes(), max)?;
        for i in 0..3 {
            out.extend_from_slice(&self.revisions[i].to_le_bytes());
            let metadata = self.objects[i]
                .as_ref()
                .map(|objects| {
                    storage::encode_manifest_doc(&ManifestDoc {
                        write: 0,
                        tail: false,
                        objects: objects.clone(),
                        retired: Vec::new(),
                    })
                })
                .unwrap_or_default();
            frame(&mut out, &metadata, max)?;
        }
        frame(
            &mut out,
            &crate::remote_write::encode_v1(&self.metrics),
            max,
        )?;
        for streams in [&self.logs, &self.traces] {
            if streams.is_empty() {
                frame(&mut out, &[], max)?;
            } else {
                let (bytes, _charge) = crate::log_wal::encode(streams, memory)?;
                frame(&mut out, &bytes, max)?;
            }
        }
        let mut compressed = (out.len() as u32).to_le_bytes().to_vec();
        compressed.extend(crate::compression::compress(&out, 1)?);
        Ok(compressed)
    }
    fn decode(data: &[u8], memory: &Arc<Budget>, max: u64) -> Result<Self, String> {
        let n = u32::from_le_bytes(
            data.get(..4)
                .ok_or("truncated snapshot")?
                .try_into()
                .unwrap(),
        ) as u64;
        if n > max {
            return Err("resource exhausted: peer snapshot exceeds limit".into());
        }
        let raw_charge = memory
            .reserve(n)
            .map_err(|e| format!("resource exhausted: snapshot: {e}"))?;
        let raw = crate::compression::decompress_exact(&data[4..], n as usize)?;
        if raw.get(..4) != Some(b"TFL1") {
            return Err("unsupported peer snapshot version".into());
        }
        let mut r = Frames(&raw[4..]);
        let owner = std::str::from_utf8(r.frame()?)
            .map_err(|e| e.to_string())?
            .to_owned();
        let mut snapshot = Self {
            owner,
            charges: vec![raw_charge],
            ..Default::default()
        };
        for i in 0..3 {
            snapshot.revisions[i] = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
            let bytes = r.frame()?;
            if !bytes.is_empty() {
                snapshot.objects[i] = Some(
                    storage::decode_manifest_doc(bytes)
                        .map_err(|e| e.to_string())?
                        .objects,
                );
            }
        }
        let metrics = r.frame()?;
        if !metrics.is_empty() {
            let (batch, charge) = crate::remote_write::decode_body(metrics, 0, memory)?;
            snapshot.metrics = batch.to_series_data();
            snapshot.charges.push(charge);
        }
        for i in 0..2 {
            let bytes = r.frame()?;
            if bytes.is_empty() {
                continue;
            }
            let (streams, charge) = crate::log_wal::decode(bytes, memory)?;
            if i == 0 {
                snapshot.logs = streams;
            } else {
                snapshot.traces = streams;
            }
            snapshot.charges.push(charge);
        }
        if !r.0.is_empty() {
            return Err("trailing peer snapshot data".into());
        }
        Ok(snapshot)
    }
}
fn frame(out: &mut Vec<u8>, data: &[u8], max: u64) -> Result<(), String> {
    if (out.len() as u64)
        .saturating_add(data.len() as u64)
        .saturating_add(4)
        > max
    {
        return Err("resource exhausted: peer snapshot exceeds limit".into());
    }
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    Ok(())
}
struct Frames<'a>(&'a [u8]);
impl<'a> Frames<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let bytes = self.0.get(..n).ok_or("truncated peer snapshot")?;
        self.0 = &self.0[n..];
        Ok(bytes)
    }
    fn frame(&mut self) -> Result<&'a [u8], String> {
        let n = u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize;
        self.take(n)
    }
}

impl Fleet {
    fn peer_snapshot(
        &self,
        db: &UnifiedDb,
        tenant: &Tenant,
        member: &Member,
        mask: u8,
        target: &str,
        query_body: &[u8],
    ) -> Result<Snapshot, String> {
        let requested: [Option<CachedManifest>; 3] = {
            let cache = self.manifests.lock().unwrap();
            std::array::from_fn(|i| {
                cache
                    .get(&(tenant.id.clone(), member.id.clone(), i))
                    .filter(|c| c.revision != 0)
                    .cloned()
            })
        };
        let known = std::array::from_fn(|i| requested[i].as_ref().map_or(0, |c| c.revision));
        let mut snapshot = if member.id == self.node {
            db.owned_snapshot(
                &tenant.id,
                known,
                mask,
                &HeadFilter::for_request(target, query_body),
                self.max_snapshot_bytes,
            )?
        } else {
            let mut body = vec![mask];
            for revision in known {
                body.extend_from_slice(&revision.to_le_bytes());
            }
            frame(&mut body, target.as_bytes(), 16 << 20)?;
            frame(&mut body, query_body, 16 << 20)?;
            let auth = format!("Bearer {}", self.peer_token);
            let response = member.client.request(
                "POST",
                SNAPSHOT_PATH,
                &[
                    ("Authorization", &auth),
                    ("X-Scope-OrgID", &tenant.id),
                    ("X-Pika-Target", &member.id),
                ],
                &body,
                self.max_snapshot_bytes + (1 << 20),
                true,
            )?;
            if response.status != 200 {
                return Err(format!("peer {} returned {}", member.id, response.status));
            }
            Snapshot::decode(&response.body, &db.memory_budget(), self.max_snapshot_bytes)?
        };
        if snapshot.owner != member.id {
            return Err(format!("peer owner mismatch for {}", member.id));
        }
        let mut cache = self.manifests.lock().unwrap();
        for i in 0..3 {
            if mask & (1 << i) == 0 {
                continue;
            }
            let key = (tenant.id.clone(), member.id.clone(), i);
            if let Some(objects) = &snapshot.objects[i] {
                validate_objects(&tenant.id, &member.id, i, objects)?;
                self.cache_manifest(&mut cache, key, snapshot.revisions[i], objects);
            } else {
                let cached = requested[i]
                    .as_ref()
                    .filter(|c| c.revision == snapshot.revisions[i])
                    .ok_or("peer omitted an unknown manifest revision")?;
                snapshot.charges.push(
                    db.memory_budget()
                        .reserve(metadata_bytes(&cached.objects))
                        .map_err(|e| format!("resource exhausted: manifest snapshot: {e}"))?,
                );
                snapshot.objects[i] = Some(cached.objects.as_ref().clone());
            }
        }
        Ok(snapshot)
    }

    fn cache_manifest(
        &self,
        cache: &mut HashMap<(String, String, usize), CachedManifest>,
        key: (String, String, usize),
        revision: u64,
        objects: &[ObjMeta],
    ) {
        let bytes = metadata_bytes(objects) + 512;
        cache.remove(&key);
        // Cache admission is optional; a query still uses its pinned response if full.
        let charge = self.catalog_memory.reserve(bytes).or_else(|_| {
            cache.clear();
            self.catalog_memory.reserve(bytes)
        });
        if let Ok(charge) = charge {
            cache.insert(
                key,
                CachedManifest {
                    revision,
                    objects: Arc::new(objects.to_vec()),
                    at: Instant::now(),
                    _charge: Arc::new(charge),
                },
            );
        }
    }

    fn archive(
        &self,
        db: &UnifiedDb,
        tenant: &str,
        owner: &str,
        signal: usize,
    ) -> Result<Vec<ObjMeta>, String> {
        // Archive TTL entries must not evict the live revision for the same owner.
        let key = (tenant.to_owned(), owner.to_owned(), signal + 3);
        if let Some(c) = self
            .manifests
            .lock()
            .unwrap()
            .get(&key)
            .filter(|c| c.revision == 0 && c.at.elapsed() < self.catalog_ttl)
        {
            return Ok(c.objects.as_ref().clone());
        }
        let root = ["metrics", "logs", "traces"][signal];
        let path = format!("{root}/{tenant}/_manifest/{owner}.json");
        let mut objects = match db.metrics.engine().bucket().get(&path) {
            Ok(bytes) => {
                storage::decode_manifest_doc(&bytes)
                    .map_err(|e| e.to_string())?
                    .objects
            }
            Err(storage::StoreError::NotFound(_)) => Vec::new(),
            Err(e) => return Err(e.to_string()),
        };
        validate_objects(tenant, owner, signal, &objects)?;
        // Nothing expires an archived owner's objects; this node's retention applies instead.
        match signal {
            0 => db.metrics.engine().drop_expired(&mut objects),
            1 => db.logs.engine().drop_expired(&mut objects),
            _ => db.traces.logs_store().engine().drop_expired(&mut objects),
        }
        self.cache_manifest(&mut self.manifests.lock().unwrap(), key, 0, &objects);
        Ok(objects)
    }

    pub(crate) fn query_view(
        &self,
        db: &UnifiedDb,
        tenant: &Tenant,
        mask: u8,
        archive_only: bool,
        target: &str,
        body: &[u8],
    ) -> Result<UnifiedDb, String> {
        let mut combined = Snapshot::default();
        if !archive_only {
            // BM25 uses the whole tenant for IDF and document lengths. Ask even older
            // peers for an unfiltered head while evaluating the client's time range here.
            let request_corpus = db.logs.ranked_index_enabled()
                && target.split('?').next() == Some("/v1/logs/query")
                && parse_json_val(body, &mut 0).is_ok_and(|v| {
                    v.as_obj().and_then(|o| o.get("bm25")).and_then(|q| q.as_str()).is_some()
                });
            let body = if request_corpus { b"{}".as_slice() } else { body };
            let next = std::sync::atomic::AtomicUsize::new(0);
            let results = Mutex::new(Vec::new());
            let work = || loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                let Some(&id) = tenant.policy.readers.get(n) else {
                    break;
                };
                let result = self.peer_snapshot(db, tenant, &self.members[id], mask, target, body);
                if result.is_err() {
                    next.store(tenant.policy.readers.len(), Ordering::Relaxed);
                }
                results.lock().unwrap().push((n, result));
            };
            std::thread::scope(|scope| {
                for _ in 1..self.parallelism.min(tenant.policy.readers.len()) {
                    scope.spawn(&work);
                }
                work();
            });
            let mut results = results.into_inner().unwrap();
            results.sort_by_key(|(n, _)| *n);
            for (_, result) in results {
                let snapshot = result.map_err(|e| format!("live query incomplete: {e}"))?;
                combined.merge(snapshot);
            }
        }
        let mut owners = tenant.policy.archive_owners.clone();
        if archive_only {
            owners.extend(tenant.policy.readers.iter().map(|i| self.members[*i].id.clone()));
        }
        let jobs: Vec<_> = owners
            .into_iter()
            .flat_map(|owner| {
                (0..3)
                    .filter(move |i| mask & (1 << i) != 0)
                    .map(move |i| (owner.clone(), i))
            })
            .collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results = Mutex::new(Vec::new());
        let work = || loop {
            let n = next.fetch_add(1, Ordering::Relaxed);
            let Some((owner, signal)) = jobs.get(n) else {
                break;
            };
            let result = self
                .archive(db, &tenant.id, owner, *signal)
                .and_then(|objects| {
                    let charge = db
                        .memory_budget()
                        .reserve(metadata_bytes(&objects))
                        .map_err(|e| format!("resource exhausted: archive plan: {e}"))?;
                    Ok((*signal, objects, charge))
                });
            if result.is_err() {
                next.store(jobs.len(), Ordering::Relaxed);
            }
            results.lock().unwrap().push((n, result));
        };
        std::thread::scope(|scope| {
            for _ in 1..self.parallelism.min(jobs.len()) {
                scope.spawn(&work);
            }
            work();
        });
        let mut results = results.into_inner().unwrap();
        results.sort_by_key(|(n, _)| *n);
        for (_, result) in results {
            let (signal, objects, charge) = result?;
            combined.objects[signal]
                .get_or_insert_with(Vec::new)
                .extend(objects);
            combined.charges.push(charge);
        }
        Ok(db.query_view(&tenant.id, combined))
    }
}
impl Snapshot {
    fn merge(&mut self, other: Self) {
        for (dst, src) in self.objects.iter_mut().zip(other.objects) {
            dst.get_or_insert_with(Vec::new)
                .extend(src.unwrap_or_default());
        }
        self.metrics.extend(other.metrics);
        self.logs.extend(other.logs);
        self.traces.extend(other.traces);
        self.charges.extend(other.charges);
    }
    pub(crate) fn take_charges(&mut self) -> Vec<Reservation> {
        std::mem::take(&mut self.charges)
    }
}
fn validate_objects(
    tenant: &str,
    owner: &str,
    signal: usize,
    objects: &[ObjMeta],
) -> Result<(), String> {
    let root = ["metrics", "logs", "traces"][signal];
    let prefix = format!("{root}/{tenant}/");
    for o in objects {
        let parts: Vec<_> = o
            .key
            .strip_prefix(&prefix)
            .ok_or("peer object outside tenant")?
            .split('/')
            .collect();
        if parts.len() < 3 || parts[1] != owner || parts.iter().any(|s| *s == ".." || s.is_empty())
        {
            return Err("peer object outside owner".into());
        }
    }
    Ok(())
}

pub(crate) fn ingest_path(method: &str, path: &str) -> bool {
    method == "POST"
        && matches!(
            path,
            "/api/v1/write"
                | "/v1/metrics"
                | "/v1/metrics/write"
                | "/v1/logs"
                | "/v1/logs/ingest"
                | "/v1/logs/ndjson"
                | "/insert/jsonline"
                | "/loki/api/v1/push"
                | "/v1/traces"
                | "/v1/traces/ingest"
        )
}
/// Only signals this request can read are fetched. Unsupported surfaces fail closed in fleet mode.
pub(crate) fn query_mask(path: &str, body: &[u8]) -> Option<u8> {
    if path.starts_with("/loki/api/") || matches!(path, "/v1/logs/query" | "/v1/logs/read") {
        return Some(2);
    }
    if path.starts_with("/api/v1/")
        || path == "/v1/metrics/query"
        || path == "/v1/metrics/query_range"
    {
        return Some(1);
    }
    if path.starts_with("/api/traces/")
        || path.starts_with("/api/v2/traces/")
        || path == "/api/search"
        || path.starts_with("/api/v2/search/")
        || path.starts_with("/api/search/")
        || path.starts_with("/v1/traces/")
    {
        return Some(4);
    }
    if path == "/v1/sql" {
        let mut pos = 0;
        let value = parse_json_val(body, &mut pos).ok()?;
        let sql = value.as_obj()?.get("sql")?.as_str()?;
        #[cfg(feature = "sql-datafusion")]
        { return crate::datafusion_sql::signal_mask(sql); }
        #[cfg(not(feature = "sql-datafusion"))]
        { let _ = sql; return None; }
    }
    None
}

#[cfg(test)]
#[path = "fleet_tests.rs"]
mod tests;
