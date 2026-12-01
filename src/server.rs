//! Unified Multi-Signal HTTP/1.1 Server (`Metrics`, `Logs`, `Traces`, `Vectors`, and `SQL`).
//!
//! Endpoints:
//! - `POST /v1/logs/ingest` & `POST /v1/logs/query`
//! - `POST /v1/metrics/write`, `POST /v1/metrics/query`, `POST /v1/metrics/query_range`
//! - `POST /v1/traces/ingest`, `GET /v1/traces/:trace_id`, `POST /v1/traces/search`
//! - `POST /v1/namespaces/:ns/upsert`, `POST /v1/namespaces/:ns/query`
//! - `POST /v1/sql`
//! - `POST /v1/maintain`
//! - `GET /v1/stats` & `GET /healthz`

use crate::otlp::{extract_otlp_any_value, extract_otlp_attributes, parse_otlp_time_ns};
use crate::logs::{FieldsBuilder, LogEntry, LogQuery, StreamData};
use crate::metrics::{AggFunc, LabelMatcher, QueryAgg, Sample, SeriesData};
use crate::text::{JsonVal, parse_json_val};
use crate::db::UnifiedDb;
use crate::traces::{SearchRequest, Span, SpanKind, StatusCode};
use crate::vectors::{ByovRecordInput, CmpOp, VectorFilter};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;

pub struct HttpServer {
    db: Arc<UnifiedDb>,
    auth_token: Option<String>,
    connections: Option<Arc<crate::resources::Budget>>,
    request_memory: Arc<crate::resources::Budget>,
    fleet: Option<Arc<crate::fleet::Fleet>>,
}

impl HttpServer {
    pub fn new(db: Arc<UnifiedDb>) -> Self {
        let request_memory = db.resources().requests().clone();
        Self { db, auth_token: None, connections: None, request_memory, fleet: None }
    }

    pub fn with_fleet(mut self, fleet: Arc<crate::fleet::Fleet>) -> Result<Self, String> {
        if self.auth_token.is_some() { return Err("fleet credentials and --auth-token are exclusive".into()); }
        if self.db.metrics.engine().config().owner != fleet.node { return Err("fleet node must equal the database owner".into()); }
        self.fleet = Some(fleet);
        Ok(self)
    }

    /// Per-server ceiling within the runtime's shared request allowance.
    pub fn with_request_memory_limit(mut self, bytes: u64) -> Self {
        self.request_memory = crate::resources::Budget::child(self.db.resources().requests().clone(), bytes);
        self
    }

    /// Bounds active handlers (0 = unbounded); excess clients receive retryable backpressure.
    pub fn with_max_connections(mut self, limit: u64) -> Self {
        self.connections = (limit > 0).then(|| crate::resources::Budget::new(limit));
        self
    }

    pub fn with_auth_token(mut self, token: Option<String>) -> Result<Self, String> {
        if token.is_some() && self.fleet.is_some() { return Err("fleet credentials and --auth-token are exclusive".into()); }
        if token.as_ref().is_some_and(|t| t.is_empty() || t.chars().any(char::is_whitespace)) {
            return Err("auth token must be nonempty and contain no whitespace".into());
        }
        self.auth_token = token;
        Ok(self)
    }

    pub fn serve(&self, addr: &str, max_requests: Option<usize>) -> Result<(), String> {
        let listener = TcpListener::bind(addr).map_err(|e| e.to_string())?;
        self.serve_listener(listener, max_requests)
    }

    pub fn serve_listener(
        &self,
        listener: TcpListener,
        max_requests: Option<usize>,
    ) -> Result<(), String> {
        let mut count = 0usize;
        for stream_res in listener.incoming() {
            let Ok(stream) = stream_res else {
                continue;
            };
            let permit = match self.connections.as_ref().map(|c| c.reserve(1)).transpose() {
                Ok(permit) => permit,
                Err(_) => {
                    let mut stream = stream;
                    let _ = stream.set_write_timeout(Some(std::time::Duration::from_millis(100)));
                    let _ = write_json_response(&mut stream, 503, "{\"error\":\"server busy; retry request\"}");
                    continue;
                }
            };
            let request_memory = self.request_memory.clone();
            let db = self.db.clone();
            let token = self.auth_token.clone();
            let fleet = self.fleet.clone();
            if max_requests.is_some() {
                let _ = handle_connection(db, stream, token.as_deref(), request_memory, fleet.as_deref());
                count += 1;
                if let Some(max) = max_requests {
                    if count >= max {
                        break;
                    }
                }
            } else {
                std::thread::spawn(move || {
                    let _permit = permit;
                    let _ = handle_connection(db, stream, token.as_deref(), request_memory, fleet.as_deref());
                });
            }
        }
        Ok(())
    }
}

fn handle_connection(db: Arc<UnifiedDb>, mut stream: TcpStream, token: Option<&str>, request_memory: Arc<crate::resources::Budget>, fleet: Option<&crate::fleet::Fleet>) -> Result<(), String> {
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(30))).map_err(|e| e.to_string())?;
    stream.set_write_timeout(Some(std::time::Duration::from_secs(30))).map_err(|e| e.to_string())?;
    let mut buf = crate::resources::MemoryBuffer::new(request_memory.clone());
    if buf.resize_zeroed(MAX_HEADER).is_err() {
        return write_json_response(&mut stream, 503, "{\"error\":\"request memory exhausted; retry\"}");
    }
    // `n` bytes are buffered: a pipelined client's next request may follow the current body.
    let mut n = 0usize;
    while let Some(end) = handle_request(&db, &mut stream, token, &request_memory, &mut buf, &mut n, fleet)? {
        buf.copy_within(end..n, 0);
        n -= end;
    }
    Ok(())
}

const MAX_HEADER: usize = 32 << 10;
const MAX_BODY: usize = 16 << 20;

/// Serves one request from `buf[..n]` plus the stream. Returns where the request ended when
/// the connection stays open: an HTTP/1.1 request without `Connection: close` answered on
/// the ingest paths. Error responses and the other paths close as before.
fn handle_request(db: &Arc<UnifiedDb>, stream: &mut TcpStream, token: Option<&str>, request_memory: &Arc<crate::resources::Budget>,
    buf: &mut crate::resources::MemoryBuffer, n: &mut usize, fleet: Option<&crate::fleet::Fleet>) -> Result<Option<usize>, String> {
    let close = |r: Result<(), String>| r.map(|()| None);
    let hdr_end = loop {
        if let Some(pos) = buf[..*n].windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if *n == buf.len() {
            return close(write_json_response(stream, 431, "{\"error\":\"request headers exceed 32 KiB\"}"));
        }
        let r = stream.read(&mut buf[*n..]).map_err(|e| e.to_string())?;
        if r == 0 {
            return Ok(None);
        }
        *n += r;
    };

    let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]).to_string();
    let mut lines = hdr_str.lines();
    let req_line = lines.next().unwrap_or("");
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return close(write_json_response(stream, 400, "{\"error\":\"bad request\"}"));
    }
    let method = parts[0];
    let raw_target = parts[1];
    let http11 = parts.get(2) == Some(&"HTTP/1.1");
    let mut keep = http11;
    let (path, query_str) = raw_target
        .split_once('?')
        .unwrap_or((raw_target, ""));

    let mut origin = false;
    let mut authorization = String::new();
    let mut content_len = 0usize;
    let mut seen_length = false;
    let mut tenant = "default".to_string();
    let mut tenant_header = false;
    let (mut forwarded, mut target, mut source) = (false, String::new(), String::new());
    let mut is_gzip = false;
    let mut accept = String::new();
    let (mut content_type, mut content_encoding) = (String::new(), String::new());
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("x-tsdb-forwarded") { forwarded = v.trim() == "1"; }
            if k.trim().eq_ignore_ascii_case("x-tsdb-target") { target = v.trim().to_string(); }
            if k.trim().eq_ignore_ascii_case("x-tsdb-source") { source = v.trim().to_string(); }
            if k.trim().eq_ignore_ascii_case("transfer-encoding") {
                return close(write_json_response(stream, 400, "{\"error\":\"transfer encoding is not supported; send Content-Length\"}"));
            }
            if k.trim().eq_ignore_ascii_case("origin") { origin = true; }
            if k.trim().eq_ignore_ascii_case("authorization") {
                authorization = v.trim().to_string();
            }
            if k.trim().eq_ignore_ascii_case("content-length") {
                if seen_length || v.trim().is_empty() || !v.trim().bytes().all(|b| b.is_ascii_digit()) {
                    return close(write_json_response(stream, 400, "{\"error\":\"invalid or repeated Content-Length\"}"));
                }
                seen_length = true;
                content_len = match v.trim().parse() {
                    Ok(n) => n,
                    Err(_) => return close(write_json_response(stream, 400, "{\"error\":\"invalid Content-Length\"}")),
                };
            } else if k.trim().eq_ignore_ascii_case("x-scope-orgid")
                || k.trim().eq_ignore_ascii_case("x-tenant")
            {
                let id = v.trim();
                if fleet.is_some() && tenant_header && tenant != id {
                    return close(write_json_response(stream, 400, "{\"error\":\"conflicting tenant headers\"}"));
                }
                tenant = id.to_string();
                tenant_header = true;
            } else if k.trim().eq_ignore_ascii_case("content-encoding")
                && v.trim().eq_ignore_ascii_case("gzip")
            {
                is_gzip = true;
            } else if k.trim().eq_ignore_ascii_case("accept") {
                accept = v.trim().to_string();
            } else if k.trim().eq_ignore_ascii_case("connection") && v.trim().eq_ignore_ascii_case("close") {
                keep = false;
            }
            if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            } else if k.trim().eq_ignore_ascii_case("content-encoding") {
                content_encoding = v.trim().to_string();
            }
        }
    }

    let ingest = crate::fleet::ingest_path(method, path);
    let internal = forwarded || path.starts_with("/_fleet/");
    let mut fleet_tenant = None;
    let _permits;
    if let Some(fleet) = fleet.filter(|_| path != "/healthz") {
        let selected = match fleet.authorize(&authorization, tenant_header.then_some(tenant.as_str()), internal) {
            Ok(t) => t,
            Err(status) => return close(write_json_response(stream, status, "{\"error\":\"tenant authorization failed\"}")),
        };
        tenant = selected.id.clone();
        if internal && (target != fleet.node || (fleet.gateway && path != "/_fleet/v1/stats")) {
            return close(write_json_response(stream, 409, "{\"error\":\"writer identity mismatch or forwarding loop\"}"));
        }
        if !fleet.gateway && !fleet.is_local_reader(&selected.policy) {
            return close(write_json_response(stream, 403, "{\"error\":\"tenant is not assigned to this writer\"}"));
        }
        if internal && !ingest && path != crate::fleet::SNAPSHOT_PATH && path != "/_fleet/v1/stats" {
            return close(write_json_response(stream, 403, "{\"error\":\"unsupported internal operation\"}"));
        }
        _permits = match fleet.admit(&selected, ingest) {
            Ok(p) => p,
            Err(e) => return close(write_json_response(stream, 503, &format!("{{\"error\":{e:?}}}"))),
        };
        fleet_tenant = Some(selected);
    } else {
        if internal { return close(write_json_response(stream, 403, "{\"error\":\"fleet is not configured\"}")); }
        if path != "/healthz" && !authorized(token, &authorization) {
            return close(write_json_response(stream, 401, "{\"error\":\"unauthorized\"}"));
        }
    }

    if path == "/mcp" && origin {
        return close(write_json_response(stream, 403, "{\"error\":\"browser origins are not enabled\"}"));
    }
    if content_len > MAX_BODY {
        return close(write_json_response(stream, 413, "{\"error\":\"request body exceeds 16 MiB; split the batch\"}"));
    }
    let body_start = hdr_end + 4;
    let end = body_start + content_len;
    if end > buf.len() {
        if buf.resize_zeroed(end).is_err() {
            return close(write_json_response(stream, 503, "{\"error\":\"request memory exhausted; split batch or retry\"}"));
        }
    }
    while *n < end {
        let r = stream.read(&mut buf[*n..]).map_err(|e| e.to_string())?;
        if r == 0 {
            break;
        }
        *n += r;
    }
    if *n < end {
        return close(write_json_response(stream, 400, "{\"error\":\"truncated request body\"}"));
    }
    let kept = keep.then_some(end);
    let raw_body = &buf[body_start..end];
    if let (Some(fleet), Some(selected)) = (fleet, fleet_tenant.as_ref()) {
        if path == "/_fleet/v1/stats" {
            let counts = db.metrics.engine().bucket().stats();
            let json = format!("{{\"get\":{},\"range_get\":{},\"put\":{},\"list\":{},\"delete\":{},\"head\":{},\"put_bytes\":{},\"get_bytes\":{},\"ingest_retained_bytes\":{},\"wal_retained_bytes\":{}}}",
                counts.get, counts.range_get, counts.put, counts.list, counts.delete, counts.head, counts.put_bytes, counts.get_bytes,
                db.ingest_retained_bytes(), db.wal().map_or(0, |w| w.retained_bytes()));
            return write_response(stream, 200, "application/json", json.as_bytes(), keep).map(|()| kept);
        }
        if path == crate::fleet::SNAPSHOT_PATH {
            if method != "POST" || raw_body.len() < 25 || raw_body[0] == 0 || raw_body[0] > 7 {
                return close(write_json_response(stream, 400, "{\"error\":\"invalid snapshot request\"}"));
            }
            let known = std::array::from_fn(|i| u64::from_le_bytes(raw_body[1+i*8..9+i*8].try_into().unwrap()));
            let filter = match crate::fleet::HeadFilter::decode_request(&raw_body[25..]) {
                Ok(f) => f,
                Err(e) => return close(write_json_response(stream, 400, &format!("{{\"error\":{e:?}}}"))),
            };
            let result = db.owned_snapshot(&tenant, known, raw_body[0], &filter, fleet.max_snapshot_bytes).and_then(|s| s.encode(&db.memory_budget(), fleet.max_snapshot_bytes));
            return match result {
                Ok(bytes) => write_response(stream, 200, "application/octet-stream", &bytes, keep).map(|()| kept),
                Err(e) => close(write_json_response(stream, 503, &format!("{{\"error\":{e:?}}}"))),
            };
        }
        if fleet.gateway && ingest {
            return match fleet.forward(selected, raw_target, &source, &content_type, &content_encoding, raw_body) {
                Ok(response) => write_forward_response(stream, &response, keep).map(|()| kept),
                Err(_) => close(write_json_response(stream, 503, "{\"error\":\"writer unavailable; retry request\"}")),
            };
        }
    }
    if method == "POST" && path == "/v1/sql" && !crate::sql_addon::AVAILABLE {
        return close(write_json_response(stream, 501, &format!("{{\"error\":{:?}}}", crate::sql_addon::DISABLED)));
    }
    if method == "POST" && path == "/api/v1/write" && crate::remote_write::is_remote_write(&content_type, &content_encoding) {
        let r = crate::remote_write::handle_with_budget(db, &tenant, query_str, &content_type, &content_encoding, raw_body, request_memory);
        return crate::remote_write::write_http(stream, &r, keep).map(|()| kept);
    }
    let decompressed;
    let body: &[u8] = if is_gzip || (raw_body.len() >= 2 && raw_body[0] == 0x1f && raw_body[1] == 0x8b) {
        match gunzip_budgeted(raw_body, request_memory.clone()) {
            Ok(b) => {
                decompressed = b;
                &decompressed
            }
            Err(e) => {
                let status = if e.starts_with("resource exhausted:") { 503 } else { 400 };
                return close(write_json_response(stream, status, &format!("{{\"error\":{:?}}}", e)));
            }
        }
    } else {
        raw_body
    };

    // Resolve the batch before fan-out so writers prune against the coordinator's clock.
    let batch_now = (path == crate::promql_batch::PATH).then(crate::text::profile_store::now_ms);
    let batch = if let Some(now) = batch_now {
        match prepare_batch(method, body, now) {
            Ok(batch) => Some(batch),
            Err(r) => return close(write_response(stream, r.status, r.content_type, &r.body, false)),
        }
    } else { None };

    // Every owner evaluates an implicit instant query against the coordinator's timestamp.
    let pinned_query;
    let query_str = if fleet_tenant.is_some() && path == "/api/v1/query" && !prometheus_params(query_str, body).contains_key("time") {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
        pinned_query = format!("{query_str}&time={}.{:03}", now / 1000, now % 1000);
        pinned_query.as_str()
    } else { query_str };
    let query_target = match batch_now {
        Some(now) => format!("{path}?now_ms={now}"),
        None => format!("{path}?{query_str}"),
    };
    let view;
    let db = if let (Some(fleet), Some(selected)) = (fleet, fleet_tenant.as_ref()) {
        if !ingest {
            let Some(mask) = crate::fleet::query_mask(path, body) else {
                return close(write_json_response(stream, 403, "{\"error\":\"operation is not exposed by the tenant service\"}"));
            };
            if !matches!(method, "GET" | "POST") { return close(write_json_response(stream, 405, "{}")); }
            let archive = query_str.split('&').any(|p| p == "consistency=archive");
            // Loki ignores form bodies on GET; peer pruning must use the same parameters.
            let query_body = if method == "GET" && path.starts_with("/loki/api/") { &[][..] } else { body };
            view = match fleet.query_view(db, selected, mask, archive, &query_target, query_body) {
                Ok(view) => Arc::new(view),
                Err(e) if batch.is_some() => {
                    let r = prom_error_response(503, "unavailable", &e);
                    return close(write_response(stream, r.status, r.content_type, &r.body, false));
                }
                Err(e) => return close(write_json_response(stream, 503, &format!("{{\"error\":{e:?}}}"))),
            };
            &view
        } else { db }
    } else { db };

    let resp = match batch {
        Some(batch) => batch_response(db, &tenant, batch),
        None => crate::ingest_pb::route(db, method, path, query_str, &tenant, &content_type, body, request_memory)
            .unwrap_or_else(|| dispatch_stream(db, method, path, query_str, &tenant, &accept, body)),
    };
    let request = || format!("{method} {raw_target} {}", String::from_utf8_lossy(&body[..body.len().min(512)]));
    send(stream, resp, keep, http11, &request).map(|()| kept)
}

pub(crate) fn authorized(token: Option<&str>, header: &str) -> bool {
    let Some(token) = token else { return true };
    let Some((scheme, supplied)) = header.split_once(' ') else { return false };
    if !scheme.eq_ignore_ascii_case("Bearer") { return false; }
    let a = token.as_bytes();
    let b = supplied.as_bytes();
    let mut difference = a.len() ^ b.len();
    for (i, byte) in a.iter().enumerate() {
        difference |= (byte ^ b.get(i).copied().unwrap_or(0)) as usize;
    }
    difference == 0
}

pub(crate) struct Resp {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
    /// Set instead of `body` for a body encoded while it is sent; `fail` renders an error that
    /// occurs before the first byte.
    pub(crate) stream: Option<(Encode, fn(String) -> Resp)>,
    pub(crate) query_memory: Option<crate::resources::QueryMemory>,
}

impl Resp {
    pub fn json(status: u16, body: String) -> Self {
        Self { status, content_type: "application/json", body: body.into_bytes(), stream: None, query_memory: None }
    }
    pub(crate) fn json_body(body: Body, fail: fn(String) -> Resp) -> Self {
        match body {
            Body::Text(s) => Self::json(200, s),
            Body::Stream(encode) => Self { stream: Some((encode, fail)), ..Self::json(200, String::new()) },
        }
    }
}

/// Bodies reaching this size leave as chunked transfer in pieces of about this size, so a
/// response holds one piece rather than the whole body; smaller ones keep Content-Length.
pub(crate) const STREAM_CHUNK: usize = 1 << 20;

/// Responses cut off after their headers were sent.
pub(crate) static ABORTED_RESPONSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Writes a response body into a `BodySink`, calling `flush` between small appends.
pub(crate) type Encode = Box<dyn FnOnce(&mut BodySink) -> Result<(), String>>;

pub(crate) enum Body { Text(String), Stream(Encode) }

/// Response body buffer. Without a socket it collects the whole body; with one, the first full
/// piece sends the headers and every later one goes out as an HTTP/1.1 chunk.
pub(crate) struct BodySink<'a> {
    pub(crate) out: String,
    socket: Option<&'a mut dyn Write>,
    head: (u16, &'static str, bool),
    piece: usize,
    memory: Option<&'a crate::resources::QueryMemory>,
    charged: usize,
    pub(crate) sent: usize,
}

impl<'a> BodySink<'a> {
    pub(crate) fn new(socket: Option<&'a mut dyn Write>, head: (u16, &'static str, bool), piece: usize,
        memory: Option<&'a crate::resources::QueryMemory>) -> Self {
        Self { out: String::new(), socket, head, piece, memory, charged: 0, sent: 0 }
    }

    pub(crate) fn started(&self) -> bool { self.sent > 0 }

    /// Sends a full piece, and charges the buffer's growth to the query.
    #[inline]
    pub(crate) fn flush(&mut self) -> Result<(), String> {
        if self.out.capacity() > self.charged {
            if let Some(memory) = self.memory { memory.charge(self.out.capacity() - self.charged)?; }
            self.charged = self.out.capacity();
        }
        if self.out.len() < self.piece || self.socket.is_none() { return Ok(()); }
        self.send_piece()
    }

    fn send_piece(&mut self) -> Result<(), String> {
        let socket = self.socket.as_deref_mut().unwrap();
        if self.sent == 0 {
            let (status, content_type, keep) = self.head;
            write!(socket, "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n{}\r\n",
                reason(status), connection_header(keep)).map_err(|e| e.to_string())?;
        }
        write!(socket, "{:x}\r\n", self.out.len()).and_then(|_| socket.write_all(self.out.as_bytes()))
            .and_then(|_| socket.write_all(b"\r\n")).map_err(|e| e.to_string())?;
        self.sent += self.out.len();
        self.out.clear();
        Ok(())
    }

    /// Sends the last piece and the terminating chunk of a streamed body.
    fn finish(mut self) -> Result<(), String> {
        if !self.out.is_empty() { self.send_piece()?; }
        let socket = self.socket.take().unwrap();
        socket.write_all(b"0\r\n\r\n").and_then(|_| socket.flush()).map_err(|e| e.to_string())
    }
}

/// Runs `encode` into one buffer, for in-process callers and HTTP/1.0 clients.
pub(crate) fn collect(encode: Encode, memory: Option<&crate::resources::QueryMemory>) -> Result<String, String> {
    let mut sink = BodySink::new(None, (200, "", false), usize::MAX, memory);
    encode(&mut sink)?;
    sink.flush()?;
    Ok(sink.out)
}

/// Streams `encode` in `piece`-sized chunks and returns the body decoded from the wire.
#[cfg(test)]
pub(crate) fn streamed(encode: Encode, piece: usize) -> Vec<u8> {
    let mut wire = Vec::new();
    let mut sink = BodySink::new(Some(&mut wire), (200, "application/json", true), piece, None);
    encode(&mut sink).and_then(|()| sink.flush()).unwrap();
    assert!(sink.sent > 2 * piece, "body too small to stream: {} bytes", sink.sent);
    sink.finish().unwrap();
    let response = crate::storage::read_http_response(&mut std::io::Cursor::new(&wire), false, u64::MAX).unwrap();
    assert_eq!(response.headers.get("transfer-encoding").map(String::as_str), Some("chunked"));
    response.body
}

/// Prometheus error shape: Grafana reads `status`, and shows a bare `{"error":..}` as no data.
/// Prometheus pairs 503 with `unavailable`: a retryable server condition, not bad input.
pub(crate) fn prom_error(e: String) -> Resp {
    let (status, kind) = if e.starts_with("resource exhausted:") { (503, "unavailable") } else { (400, "bad_data") };
    prom_error_response(status, kind, &e)
}

fn prom_error_response(status: u16, kind: &str, message: &str) -> Resp {
    let mut out = format!("{{\"status\":\"error\",\"errorType\":\"{kind}\",\"error\":");
    crate::api_loki::json_str(&mut out, message);
    out.push('}');
    Resp::json(status, out)
}

fn prepare_batch(method: &str, body: &[u8], now_ms: i64) -> Result<crate::promql_batch::Batch, Resp> {
    if method != "POST" {
        return Err(prom_error_response(405, "bad_data", "use POST for a batch query"));
    }
    crate::promql_batch::Batch::parse(body, now_ms).map_err(prom_error)
}

fn batch_response(db: &UnifiedDb, tenant: &str, batch: crate::promql_batch::Batch) -> Resp {
    let memory = db.metrics.query_memory();
    let body = batch.evaluate(db.metrics.clone(), tenant, &memory);
    Resp { query_memory: Some(memory), ..Resp::json_body(body, prom_error) }
}

/// `dispatch` with bodies collected, for in-process callers.
pub(crate) fn dispatch(db: &UnifiedDb, method: &str, path: &str, query_str: &str, tenant: &str, accept: &str, body: &[u8]) -> Resp {
    let mut r = dispatch_stream(db, method, path, query_str, tenant, accept, body);
    if let Some((encode, fail)) = r.stream.take() {
        match collect(encode, r.query_memory.as_ref()) {
            Ok(text) => r.body = text.into_bytes(),
            Err(e) => return fail(e),
        }
    }
    r
}

/// Sends `resp`; a streamed body that fails after its headers aborts the connection (no
/// terminating chunk, and a reset) so the client cannot mistake the prefix for a result.
fn send(stream: &mut TcpStream, mut resp: Resp, keep: bool, http11: bool, request: &dyn Fn() -> String) -> Result<(), String> {
    let Some((encode, fail)) = resp.stream.take() else {
        return write_response(stream, resp.status, resp.content_type, &resp.body, keep);
    };
    let (status, content_type) = (resp.status, resp.content_type);
    let mut sink = BodySink::new(http11.then_some(&mut *stream as &mut dyn Write), (status, content_type, keep),
        STREAM_CHUNK, resp.query_memory.as_ref());
    let result = match encode(&mut sink).and_then(|()| sink.flush()) {
        Ok(()) if sink.started() => return sink.finish(),
        r => r,
    };
    let (sent, out) = (sink.sent, std::mem::take(&mut sink.out));
    drop(sink);
    match result {
        Ok(()) => write_response(stream, status, content_type, out.as_bytes(), keep),
        Err(e) if sent == 0 => {
            drop(out);
            let r = fail(e);
            write_response(stream, r.status, r.content_type, &r.body, keep)
        }
        Err(e) => {
            ABORTED_RESPONSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!("http: aborted response to {} after {sent} body bytes: {e}", request());
            abort(stream);
            Err(e)
        }
    }
}

/// Closes with a reset instead of a FIN once the caller drops the stream.
fn abort(stream: &TcpStream) {
    use std::os::fd::AsRawFd;
    let linger = libc::linger { l_onoff: 1, l_linger: 0 };
    // SAFETY: valid socket descriptor and a correctly sized option value.
    unsafe {
        libc::setsockopt(stream.as_raw_fd(), libc::SOL_SOCKET, libc::SO_LINGER, &linger as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::linger>() as libc::socklen_t);
    }
}

/// Routes compat APIs (Tempo, Prometheus metadata) first, then the native routes.
pub(crate) fn dispatch_stream(
    db: &UnifiedDb,
    method: &str,
    path: &str,
    query_str: &str,
    tenant: &str,
    accept: &str,
    body: &[u8],
) -> Resp {
    if path == crate::promql_batch::PATH {
        return match prepare_batch(method, body, crate::text::profile_store::now_ms()) {
            Ok(batch) => batch_response(db, tenant, batch),
            Err(resp) => resp,
        };
    }
    if method == "POST" && path == "/v1/sql" {
        if !crate::sql_addon::AVAILABLE { return Resp::json(501, format!("{{\"error\":{:?}}}", crate::sql_addon::DISABLED)); }
        let result = (|| {
            let value = parse_body_json(body).map_err(|message| crate::sql_addon::SqlError { status: 400, message })?;
            let sql = value.as_obj().and_then(|o| o.get("sql")).and_then(|v| v.as_str())
                .ok_or_else(|| crate::sql_addon::SqlError { status: 400, message: "missing 'sql' field".into() })?;
            db.query_sql(tenant, sql)
        })();
        return match result {
            Ok(result) => Resp { query_memory: result.memory.clone(), ..Resp::json(200, result.to_json()) },
            Err(e) => { let mut out = String::from("{\"error\":"); crate::api_loki::json_str(&mut out, &e.message); out.push('}'); Resp::json(e.status, out) }
        };
    }

    if path == "/mcp" { return crate::mcp::route(db, method, tenant, body); }
    if let Some(r) = crate::api_tempo::route(db, method, path, query_str, tenant, accept, body) {
        return r;
    }
    if let Some((status, json)) = crate::api_loki::route(db, method, path, query_str, tenant, body) {
        return Resp::json(status, json);
    }
    if matches!(method, "GET" | "POST") && matches!(path, "/api/v1/query" | "/api/v1/query_range") {
        return match handle_prometheus_query(db, tenant, path, query_str, body) {
            Ok((json, memory)) => Resp { query_memory: Some(memory), ..Resp::json_body(json, prom_error) },
            Err(e) => prom_error(e),
        };
    }
    match route_request(db, method, path, query_str, tenant, body) {
        Ok(json) => Resp::json(200, json),
        Err(err) => {
            let status = crate::remote_write::exhausted_status(&err)
                .unwrap_or(if err.starts_with("route not found") { 404 } else { 400 });
            Resp::json(status, format!("{{\"error\":{:?}}}", err))
        }
    }
}

pub fn gunzip_bytes(src: &[u8]) -> Result<Vec<u8>, String> {
    gunzip_budgeted(src, crate::resources::Budget::new(128 << 20)).map(|b| b.into_untracked_vec())
}
fn gunzip_budgeted(src: &[u8], budget: Arc<crate::resources::Budget>) -> Result<crate::resources::MemoryBuffer, String> {
    use std::ffi::c_void;
    #[repr(C)]
    struct ZStream {
        next_in: *const u8,
        avail_in: u32,
        total_in: usize,
        next_out: *mut u8,
        avail_out: u32,
        total_out: usize,
        msg: *const i8,
        state: *mut c_void,
        zalloc: Option<extern "C" fn(*mut c_void, u32, u32) -> *mut c_void>,
        zfree: Option<extern "C" fn(*mut c_void, *mut c_void)>,
        opaque: *mut c_void,
        data_type: i32,
        adler: usize,
        reserved: usize,
    }
    unsafe extern "C" {
        fn inflateInit2_(
            strm: *mut ZStream,
            window_bits: i32,
            version: *const i8,
            stream_size: i32,
        ) -> i32;
        fn inflate(strm: *mut ZStream, flush: i32) -> i32;
        fn inflateEnd(strm: *mut ZStream) -> i32;
    }
    let mut strm: ZStream = unsafe { std::mem::zeroed() };
    let zver = b"1.2.11\0";
    let rc = unsafe {
        inflateInit2_(
            &mut strm,
            15 + 16,
            zver.as_ptr() as *const i8,
            std::mem::size_of::<ZStream>() as i32,
        )
    };
    if rc != 0 {
        return Err(format!("inflateInit2 failed: {}", rc));
    }
    strm.next_in = src.as_ptr();
    strm.avail_in = src.len() as u32;
    let mut out = crate::resources::MemoryBuffer::new(budget);
    let mut chunk = [0u8; 32768];
    loop {
        strm.next_out = chunk.as_mut_ptr();
        strm.avail_out = chunk.len() as u32;
        let ret = unsafe { inflate(&mut strm, 0) };
        if ret != 0 && ret != 1 {
            unsafe { inflateEnd(&mut strm) };
            return Err(format!("gzip inflate error: {}", ret));
        }
        let have = chunk.len() - (strm.avail_out as usize);
        if out.len().saturating_add(have) > 64 << 20 {
            unsafe { inflateEnd(&mut strm) };
            return Err("gzip decoded body exceeds 64 MiB".into());
        }
        if let Err(e) = out.append(&chunk[..have]) {
            unsafe { inflateEnd(&mut strm) };
            return Err(format!("resource exhausted: gzip output: {e}"));
        }
        if ret == 1 || (strm.avail_in == 0 && have == 0) {
            break;
        }
    }
    unsafe { inflateEnd(&mut strm) };
    Ok(out)
}

/// Every 503 is a retryable overload or budget refusal; one second is the shortest delay the header expresses.
pub(crate) fn retry_after(status: u16) -> &'static str {
    if status == 503 { "Retry-After: 1\r\n" } else { "" }
}

/// HTTP/1.1 connections persist unless told otherwise.
pub(crate) fn connection_header(keep: bool) -> &'static str {
    if keep { "" } else { "Connection: close\r\n" }
}

fn write_json_response(stream: &mut TcpStream, status: u16, body: &str) -> Result<(), String> {
    write_response(stream, status, "application/json", body.as_bytes(), false)
}

fn write_forward_response(stream: &mut TcpStream, response: &crate::storage::HttpResponse, keep: bool) -> Result<(), String> {
    let mut head = format!("HTTP/1.1 {} Forwarded\r\nContent-Length: {}\r\n{}", response.status, response.body.len(), connection_header(keep));
    // Preserve protocol acknowledgments (remote-write v2 counts) and retry guidance.
    for (key, value) in &response.headers {
        if key == "content-type" || key == "retry-after" || key.starts_with("x-prometheus-remote-write-") {
            head.push_str(&format!("{key}: {value}\r\n"));
        }
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(&response.body)).and_then(|_| stream.flush()).map_err(|e| e.to_string())
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    keep: bool,
) -> Result<(), String> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}{}\r\n",
        status,
        reason(status),
        content_type,
        body.len(),
        retry_after(status),
        connection_header(keep)
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        409 => "Conflict",
        405 => "Method Not Allowed",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        501 => "Not Implemented",
        _ => "Error",
    }
}

pub(crate) fn parse_body_json(body: &[u8]) -> Result<JsonVal, String> {
    let mut pos = 0usize;
    parse_json_val(body, &mut pos)
}

fn route_request(
    db: &UnifiedDb,
    method: &str,
    path: &str,
    query_str: &str,
    tenant: &str,
    body: &[u8],
) -> Result<String, String> {
    match (method, path) {
        ("GET", "/healthz") => Ok("{\"status\":\"ok\"}".to_string()),
        ("GET", "/v1/tenants") => {
            let tenants = db.known_tenants();
            let items: Vec<String> = tenants.iter().map(|t| format!("{:?}", t)).collect();
            Ok(format!("{{\"tenants\":[{}]}}", items.join(",")))
        }
        ("GET", "/v1/namespaces") => {
            let ns_list = db.vectors.list_namespaces(tenant);
            let items: Vec<String> = ns_list.iter().map(|n| format!("{:?}", n)).collect();
            Ok(format!(
                "{{\"tenant\":{:?},\"namespaces\":[{}]}}",
                tenant,
                items.join(",")
            ))
        }
        ("GET", "/api/v1/status/cache") => {
            let m_st = db.metrics.cache().stats();
            let l_st = db.logs.cache().stats();
            let t_st = db.traces.logs_store().cache().stats();
            let disk = match db.metrics.engine().bucket().disk_cache_stats() {
                Some(d) => format!(
                    "{{\"hits\":{},\"misses\":{},\"bypassed\":{},\"evictions\":{},\"corrupt\":{},\"bytes\":{},\"capacity\":{},\"blocks\":{}}}",
                    d.hits, d.misses, d.bypassed, d.evictions, d.corrupt, d.bytes, d.capacity, d.blocks
                ),
                None => "null".to_string(),
            };
            Ok(format!(
                "{{\"metrics\":{{\"hits\":{},\"misses\":{},\"bytes\":{},\"capacity\":{}}},\"logs\":{{\"hits\":{},\"misses\":{},\"bytes\":{},\"capacity\":{}}},\"traces\":{{\"hits\":{},\"misses\":{},\"bytes\":{},\"capacity\":{}}},\"disk\":{}}}",
                m_st.hits, m_st.misses, m_st.cur_bytes, m_st.max_bytes,
                l_st.hits, l_st.misses, l_st.cur_bytes, l_st.max_bytes,
                t_st.hits, t_st.misses, t_st.cur_bytes, t_st.max_bytes,
                disk
            ))
        }
        ("GET", "/v1/stats") => {
            let m_st = db.metrics.cache().stats();
            let l_st = db.logs.cache().stats();
            let t_st = db.traces.logs_store().cache().stats();
            let raw_bytes = db.metrics.raw_ingested_bytes()
                + db.logs.raw_ingested_bytes()
                + db.traces.logs_store().raw_ingested_bytes();
            let m_objs = db.metrics.engine().list_objects(tenant).unwrap_or_default();
            let l_objs = db.logs.engine().list_objects(tenant).unwrap_or_default();
            let t_objs = db
                .traces
                .logs_store()
                .engine()
                .list_objects(tenant)
                .unwrap_or_default();
            let stored_bytes: u64 = m_objs
                .iter()
                .chain(l_objs.iter())
                .chain(t_objs.iter())
                .map(|m| m.size)
                .sum();
            let objects_count = m_objs.len() + l_objs.len() + t_objs.len();
            let ratio = if stored_bytes > 0 {
                (raw_bytes as f64) / (stored_bytes as f64)
            } else {
                0.0
            };
            let wal_bytes = db.wal().map(|w| w.active_bytes()).unwrap_or(0);
            let tenants_count = db.known_tenants().len();
            let vec_resident = db.vectors.resident_namespaces_count();
            Ok(format!(
                "{{\"status\":\"ok\",\"metrics_cache_hits\":{},\"logs_cache_hits\":{},\"traces_cache_hits\":{},\"cache_bytes\":{},\"cache_live_bytes\":{},\"raw_ingested_bytes\":{},\"stored_object_bytes\":{},\"compression_ratio\":{:.2},\"logs_ingested_rows\":{},\"metrics_ingested_samples\":{},\"objects_count\":{},\"wal_active_bytes\":{},\"tenants_count\":{},\"vector_resident_namespaces\":{}}}",
                m_st.hits,
                l_st.hits,
                t_st.hits,
                m_st.cur_bytes,
                db.logs.cache().live_bytes(),
                raw_bytes,
                stored_bytes,
                ratio,
                db.logs.ingested_rows(),
                db.metrics.ingested_samples(),
                objects_count,
                wal_bytes,
                tenants_count,
                vec_resident
            ))
        }
        ("POST", "/v1/maintain") => {
            let now_ns = if body.is_empty() {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                    .map_err(|e| e.to_string())?.as_nanos().min(i64::MAX as u128) as i64
            } else {
                let value = parse_body_json(body)?;
                let obj = value.as_obj().ok_or("expected JSON object")?;
                if let Some(value) = obj.get("now_ns") {
                    value.as_str().and_then(|s| s.parse().ok()).or_else(|| value.as_i64()).ok_or("invalid now_ns")?
                } else if let Some(value) = obj.get("now_ms") {
                    value.as_i64().and_then(|v| v.checked_mul(1_000_000)).ok_or("invalid now_ms")?
                } else { return Err("expected now_ns or now_ms".into()); }
            };
            db.flush_and_maintain_settled_ns(tenant, now_ns)?;
            Ok("{\"status\":\"maintained\"}".to_string())
        }
        ("POST", "/insert/jsonline") | ("POST", "/v1/logs/ndjson") => {
            let count = db.ingest_ndjson(tenant, body)?;
            if query_str.contains("flush=true") || query_str.contains("flush=1") {
                db.flush_logs(tenant)?;
            }
            Ok(format!("{{\"status\":\"ok\",\"ingested\":{}}}", count))
        }
        ("POST", "/loki/api/v1/push") => {
            let count = ingest_loki_push(db, tenant, body)?;
            if query_str.contains("flush=true") || query_str.contains("flush=1") {
                db.flush_logs(tenant)?;
            }
            Ok(format!("{{\"status\":\"ok\",\"ingested\":{}}}", count))
        }
        ("POST", "/v1/logs") => {
            let count = ingest_otlp_logs(db, tenant, body)?;
            if query_str.contains("flush=true") || query_str.contains("flush=1") {
                db.flush_logs(tenant)?;
            }
            Ok(format!("{{\"partialSuccess\":{{}},\"ingested\":{}}}", count))
        }
        ("POST", "/v1/metrics") => {
            let count = ingest_otlp_metrics(db, tenant, body)?;
            if query_str.contains("flush=true") || query_str.contains("flush=1") {
                db.flush_metrics(tenant)?;
            }
            Ok(format!(
                "{{\"partialSuccess\":{{}},\"ingested_samples\":{}}}",
                count
            ))
        }
        ("POST", "/v1/traces") => {
            let count = ingest_otlp_traces(db, tenant, body)?;
            if query_str.contains("flush=true") || query_str.contains("flush=1") {
                db.flush_traces(tenant)?;
            }
            Ok(format!(
                "{{\"partialSuccess\":{{}},\"ingested_spans\":{}}}",
                count
            ))
        }
        ("POST", "/api/v1/write") => {
            let trimmed = body
                .iter()
                .copied()
                .find(|b| !b.is_ascii_whitespace())
                .unwrap_or(b' ');
            if trimmed == b'{' {
                let val = parse_body_json(body)?;
                let obj = val.as_obj().ok_or("expected JSON object")?;
                let batch = parse_metrics_series_json(obj);
                let n = batch.len();
                db.append_metrics(tenant, &batch)?;
                if obj.get("flush").and_then(|v| v.as_bool()).unwrap_or(false)
                    || query_str.contains("flush=true")
                {
                    db.flush_metrics(tenant)?;
                }
                Ok(format!("{{\"status\":\"success\",\"written_series\":{}}}", n))
            } else {
                let text = std::str::from_utf8(body).map_err(|e| e.to_string())?;
                let samples = db.ingest_prometheus_text(tenant, text)?;
                if query_str.contains("flush=true") || query_str.contains("flush=1") {
                    db.flush_metrics(tenant)?;
                }
                Ok(format!(
                    "{{\"status\":\"success\",\"ingested_samples\":{}}}",
                    samples
                ))
            }
        }
        ("POST", "/v1/logs/ingest") => {
            let val = parse_body_json(body)?;
            let obj = val.as_obj().ok_or("expected JSON object")?;
            let mut labels = Vec::new();
            if let Some(lbl_obj) = obj.get("labels").and_then(|v| v.as_obj()) {
                for (k, v) in lbl_obj {
                    if let Some(s) = v.as_str() {
                        labels.push((k.clone(), s.to_string()));
                    }
                }
            }
            let mut entries = Vec::new();
            if let Some(JsonVal::Arr(arr)) = obj.get("entries") {
                for item in arr {
                    if let Some(eo) = item.as_obj() {
                        let t = eo.get("t").and_then(crate::logs::json_ts_ns).unwrap_or(0);
                        let line = eo
                            .get("line")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mut fields = FieldsBuilder::default();
                        if let Some(fo) = eo.get("fields").and_then(|v| v.as_obj()) {
                            for (fk, fv) in fo {
                                if let Some(fs) = fv.as_str() {
                                    fields.push(fk, fs);
                                }
                            }
                        }
                        entries.push(LogEntry { t, line, fields: fields.finish().0 });
                    }
                }
            }
            let count = entries.len();
            db.append_logs(tenant, &[StreamData { labels, entries }])?;
            if obj.get("flush").and_then(|v| v.as_bool()).unwrap_or(false) {
                db.flush_logs(tenant)?;
            }
            Ok(format!("{{\"ingested\":{}}}", count))
        }
        ("POST", "/v1/logs/query") => {
            let val = parse_body_json(body)?;
            let obj = val.as_obj().ok_or("expected JSON object")?;
            let min_t = obj.get("min_t").and_then(crate::logs::json_ts_ns).unwrap_or(i64::MIN);
            let max_t = obj.get("max_t").and_then(crate::logs::json_ts_ns).unwrap_or(i64::MAX);
            let limit = obj.get("limit").and_then(|v| v.as_i64()).unwrap_or(100) as usize;
            if let Some(bm25_q) = obj.get("bm25").and_then(|v| v.as_str()) {
                let hits = db
                    .logs
                    .bm25_search(tenant, bm25_q, min_t, max_t, &[], limit)?;
                let mut rows = Vec::new();
                for h in hits {
                    rows.push(format!(
                        "{{\"t\":{},\"score\":{:.4},\"line\":{:?}}}",
                        h.entry.t, h.score, h.entry.line
                    ));
                }
                return Ok(format!("{{\"hits\":[{}]}}", rows.join(",")));
            }
            let mut lq = LogQuery {
                min_t,
                max_t,
                limit,
                ..Default::default()
            };
            if let Some(contains) = obj.get("contains").and_then(|v| v.as_str()) {
                lq.line_contains.push(contains.to_string());
            }
            let streams = db.logs.query(tenant, &lq)?;
            let mut rows = Vec::new();
            for sd in streams {
                for e in sd.entries {
                    rows.push(format!("{{\"t\":{},\"line\":{:?}}}", e.t, e.line));
                }
            }
            Ok(format!("{{\"entries\":[{}]}}", rows.join(",")))
        }
        ("POST", "/v1/metrics/write") => {
            let val = parse_body_json(body)?;
            let obj = val.as_obj().ok_or("expected JSON object")?;
            let batch = parse_metrics_series_json(obj);
            let n = batch.len();
            db.append_metrics(tenant, &batch)?;
            if obj.get("flush").and_then(|v| v.as_bool()).unwrap_or(false) {
                db.flush_metrics(tenant)?;
            }
            Ok(format!("{{\"written_series\":{}}}", n))
        }
        ("POST", "/v1/metrics/query") | ("POST", "/v1/metrics/query_range") => {
            let val = parse_body_json(body)?;
            let obj = val.as_obj().ok_or("expected JSON object")?;
            let min_t = obj.get("min_t").and_then(|v| v.as_i64()).unwrap_or(0);
            let max_t = obj
                .get("max_t")
                .and_then(|v| v.as_i64())
                .unwrap_or(i64::MAX / 2);
            let mut matchers = Vec::new();
            if let Some(mo) = obj.get("match").and_then(|v| v.as_obj()) {
                for (k, v) in mo {
                    if let Some(s) = v.as_str() {
                        matchers.push(LabelMatcher::eq(k.clone(), s.to_string()));
                    }
                }
            }
            let series = if let Some(agg_str) = obj.get("agg").and_then(|v| v.as_str()) {
                let func = match agg_str {
                    "avg" => AggFunc::Avg,
                    "min" => AggFunc::Min,
                    "max" => AggFunc::Max,
                    "count" => AggFunc::Count,
                    "rate" => AggFunc::Rate,
                    _ => AggFunc::Sum,
                };
                let step_ms = obj.get("step_ms").and_then(|v| v.as_i64()).unwrap_or(1000);
                let mut by = Vec::new();
                if let Some(JsonVal::Arr(barr)) = obj.get("by") {
                    for b in barr {
                        if let Some(bs) = b.as_str() {
                            by.push(bs.to_string());
                        }
                    }
                }
                db.metrics.query_agg(
                    tenant,
                    min_t,
                    max_t,
                    &matchers,
                    &QueryAgg {
                        func,
                        by,
                        step_ms,
                        range_ms: step_ms,
                    },
                )?
            } else {
                db.metrics.select(tenant, min_t, max_t, &matchers)?
            };
            let mut s_json = Vec::new();
            for sd in series {
                let pts: Vec<String> = sd
                    .samples
                    .iter()
                    .map(|p| format!("[{},{}]", p.t, p.v))
                    .collect();
                s_json.push(format!("{{\"samples\":[{}]}}", pts.join(",")));
            }
            Ok(format!("{{\"series\":[{}]}}", s_json.join(",")))
        }
        ("POST", "/v1/traces/ingest") => {
            let val = parse_body_json(body)?;
            let obj = val.as_obj().ok_or("expected JSON object")?;
            let mut spans = Vec::new();
            if let Some(JsonVal::Arr(arr)) = obj.get("spans") {
                for item in arr {
                    if let Some(so) = item.as_obj() {
                        let trace_id = so
                            .get("trace_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let span_id = so
                            .get("span_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let parent_span_id = so
                            .get("parent_span_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let name = so
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let service = so
                            .get("service")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown")
                            .to_string();
                        let start_ns = so.get("start_ns").and_then(|v| v.as_i64()).unwrap_or(0);
                        let end_ns = so.get("end_ns").and_then(|v| v.as_i64()).unwrap_or(start_ns);
                        let status = so
                            .get("status")
                            .and_then(|v| v.as_str())
                            .map(StatusCode::parse)
                            .unwrap_or(StatusCode::Ok);
                        spans.push(Span {
                            trace_id,
                            span_id,
                            parent_span_id,
                            name,
                            kind: SpanKind::Server,
                            start_ns,
                            end_ns,
                            status,
                            status_message: String::new(),
                            scope: String::new(),
                            resource: vec![("service.name".into(), service)],
                            attributes: Vec::new(),
                            events: crate::otlp::events(so.get("events")),
                            links: crate::otlp::links(so.get("links")),
                        });
                    }
                }
            }
            let n = spans.len();
            db.append_traces(tenant, &spans)?;
            if obj.get("flush").and_then(|v| v.as_bool()).unwrap_or(false) {
                db.flush_traces(tenant)?;
            }
            Ok(format!("{{\"ingested_spans\":{}}}", n))
        }
        ("POST", "/v1/traces/search") => {
            let val = parse_body_json(body)?;
            let obj = val.as_obj().ok_or("expected JSON object")?;
            let req = SearchRequest {
                service: obj
                    .get("service")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                status: obj
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                min_duration_ns: obj
                    .get("min_duration_ns")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0),
                limit: obj.get("limit").and_then(|v| v.as_i64()).unwrap_or(20) as usize,
                ..Default::default()
            };
            let hits = db.traces.search(tenant, &req)?;
            let items: Vec<String> = hits
                .iter()
                .map(|h| {
                    format!(
                        "{{\"trace_id\":{:?},\"root_service\":{:?},\"root_name\":{:?},\"duration_ns\":{},\"span_count\":{}}}",
                        h.trace_id, h.root_service, h.root_name, h.duration_ns, h.span_count
                    )
                })
                .collect();
            Ok(format!("{{\"traces\":[{}]}}", items.join(",")))
        }
        _ => {
            if method == "GET" {
                if let Some(tid) = path.strip_prefix("/v1/traces/") {
                    if let Some(tr) = db.traces.find_trace(tenant, tid)? {
                        return Ok(format!(
                            "{{\"trace_id\":{:?},\"span_count\":{},\"root_count\":{}}}",
                            tr.trace_id,
                            tr.spans.len(),
                            tr.roots.len()
                        ));
                    } else {
                        return Err(format!("trace not found: {}", tid));
                    }
                }
            }
            if method == "POST" {
                if let Some(rest) = path.strip_prefix("/v1/namespaces/") {
                    if let Some(ns) = rest.strip_suffix("/upsert") {
                        let val = parse_body_json(body)?;
                        let obj = val.as_obj().ok_or("expected JSON object")?;
                        let mut records = Vec::new();
                        if let Some(JsonVal::Arr(arr)) = obj.get("upserts") {
                            for item in arr {
                                if let Some(ro) = item.as_obj() {
                                    let id = ro
                                        .get("id")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string();
                                    let vector =
                                        if let Some(JsonVal::Arr(varr)) = ro.get("vector") {
                                            Some(
                                                varr.iter()
                                                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                                                    .collect(),
                                            )
                                        } else {
                                            None
                                        };
                                    let mut attributes = HashMap::new();
                                    let mut text = String::new();
                                    if let Some(ao) = ro.get("attributes").and_then(|v| v.as_obj())
                                    {
                                        for (ak, av) in ao {
                                            if let Some(as_str) = av.as_str() {
                                                if ak == "text" {
                                                    text = as_str.to_string();
                                                }
                                                attributes.insert(ak.clone(), as_str.to_string());
                                            }
                                        }
                                    }
                                    records.push(ByovRecordInput {
                                        id,
                                        vector,
                                        text,
                                        attributes,
                                    });
                                }
                            }
                        }
                        let (ins, upd) = db.vectors.upsert_for_tenant(tenant, ns, records)?;
                        let active = db.vectors.active_rows_for_tenant(tenant, ns)?;
                        return Ok(format!(
                            "{{\"status\":\"ok\",\"tenant\":{:?},\"inserted\":{},\"updated_tombstones\":{},\"active_rows\":{}}}",
                            tenant, ins, upd, active
                        ));
                    } else if let Some(ns) = rest.strip_suffix("/query") {
                        let val = parse_body_json(body)?;
                        let obj = val.as_obj().ok_or("expected JSON object")?;
                        let top_k = obj.get("top_k").and_then(|v| v.as_i64()).unwrap_or(10) as usize;
                        let mut qvec = Vec::new();
                        if let Some(JsonVal::Arr(rb)) = obj.get("rank_by") {
                            if let Some(JsonVal::Arr(v_arr)) = rb.get(2) {
                                for x in v_arr {
                                    if let Some(f) = x.as_f64() {
                                        qvec.push(f as f32);
                                    }
                                }
                            }
                        }
                        let filter = if let Some(JsonVal::Arr(farr)) = obj.get("filters") {
                            if farr.len() == 3 {
                                let col = farr[0].as_str().unwrap_or("").to_string();
                                let val_s = farr[2].as_str().unwrap_or("").to_string();
                                Some(VectorFilter::CmpStr {
                                    col,
                                    op: CmpOp::Eq,
                                    val: val_s,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let hits = db
                            .vectors
                            .query_ann_for_tenant(tenant, ns, &qvec, top_k, 8, filter.as_ref())?;
                        let items: Vec<String> = hits
                            .iter()
                            .map(|h| {
                                format!(
                                    "{{\"id\":{:?},\"dist_score\":{:.4},\"text\":{:?}}}",
                                    h.id, h.score, h.text
                                )
                            })
                            .collect();
                        return Ok(format!("{{\"rows\":[{}]}}", items.join(",")));
                    }
                }
            }
            Err(format!("route not found: {} {}", method, path))
        }
    }
}

fn parse_metrics_series_json(obj: &HashMap<String, JsonVal>) -> Vec<SeriesData> {
    let mut batch = Vec::new();
    if let Some(JsonVal::Arr(arr)) = obj.get("series") {
        for item in arr {
            if let Some(so) = item.as_obj() {
                let mut labels = Vec::new();
                if let Some(lo) = so.get("labels").and_then(|v| v.as_obj()) {
                    for (k, v) in lo {
                        if let Some(s) = v.as_str() {
                            labels.push((k.clone(), s.to_string()));
                        }
                    }
                }
                let mut samples = Vec::new();
                if let Some(JsonVal::Arr(sarr)) = so.get("samples") {
                    for smp in sarr {
                        if let Some(po) = smp.as_obj() {
                            let t = po.get("t").and_then(|v| v.as_i64()).unwrap_or(0);
                            let v = po.get("v").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            samples.push(Sample { t, v });
                        }
                    }
                }
                batch.push(SeriesData { labels, samples });
            }
        }
    }
    batch
}

fn ingest_loki_push(db: &UnifiedDb, tenant: &str, body: &[u8]) -> Result<usize, String> {
    let JsonVal::Obj(mut obj) = parse_body_json(body)? else { return Err("expected JSON object".into()); };
    let mut streams = Vec::new();
    let mut count = 0usize;
    if let Some(JsonVal::Arr(s_arr)) = obj.remove("streams") {
        for s_item in s_arr {
            if let JsonVal::Obj(mut so) = s_item {
                let mut labels = Vec::new();
                if let Some(JsonVal::Obj(lo)) = so.remove("stream") {
                    for (k, v) in lo {
                        if let JsonVal::Str(s) = v {
                            labels.push((k, s));
                        }
                    }
                }
                let mut entries = Vec::new();
                if let Some(JsonVal::Arr(vals)) = so.remove("values") {
                    for v_item in vals {
                        if let JsonVal::Arr(mut pair) = v_item {
                            if pair.len() >= 2 {
                                let ts_ns = parse_otlp_time_ns(Some(&pair[0]));
                                let mut line = match std::mem::replace(&mut pair[1], JsonVal::Null) {
                                    JsonVal::Str(line) => line,
                                    _ => String::new(),
                                };
                                // Long escaped messages can leave almost half the parser buffer
                                // empty. That capacity would stay in the head until its next flush.
                                line.shrink_to_fit();
                                let mut fields = FieldsBuilder::default();
                                if pair.len() >= 3 {
                                    if let Some(meta) = pair[2].as_obj() {
                                        for (mk, mv) in meta {
                                            if let Some(ms) = mv.as_str() {
                                                fields.push(mk, ms);
                                            }
                                        }
                                    }
                                }
                                entries.push(LogEntry {
                                    t: ts_ns,
                                    line,
                                    fields: fields.finish().0,
                                });
                                count += 1;
                            }
                        }
                    }
                }
                if !entries.is_empty() {
                    streams.push(StreamData { labels, entries });
                }
            }
        }
    }
    if !streams.is_empty() {
        db.append_logs_owned(tenant, streams)?;
    }
    Ok(count)
}

fn ingest_otlp_logs(db: &UnifiedDb, tenant: &str, body: &[u8]) -> Result<usize, String> {
    let val = parse_body_json(body)?;
    let obj = val.as_obj().ok_or("expected JSON object")?;
    let mut streams = Vec::new();
    let mut count = 0usize;
    if let Some(JsonVal::Arr(rlogs)) = obj.get("resourceLogs") {
        for rl in rlogs {
            let Some(rl_obj) = rl.as_obj() else { continue };
            let res_attrs = extract_otlp_attributes(
                rl_obj
                    .get("resource")
                    .and_then(|r| r.as_obj())
                    .and_then(|ro| ro.get("attributes")),
            );
            // Loki's OTLP convention is `service_name` (Grafana Logs Drilldown keys on it); `service`
            // stays for existing SQL queries. OTel's default when the resource omits it is unknown_service.
            let service = res_attrs
                .iter()
                .find(|(k, _)| k == "service.name")
                .map_or_else(|| "unknown_service".to_string(), |(_, v)| v.clone());
            if let Some(JsonVal::Arr(slogs)) = rl_obj.get("scopeLogs") {
                for sl in slogs {
                    let Some(sl_obj) = sl.as_obj() else { continue };
                    let mut entries = Vec::new();
                    if let Some(JsonVal::Arr(records)) = sl_obj.get("logRecords") {
                        for rec in records {
                            let Some(ro) = rec.as_obj() else { continue };
                            // timeUnixNano 0 means unknown; fall back to the observed time.
                            let t = match parse_otlp_time_ns(ro.get("timeUnixNano")) {
                                0 => parse_otlp_time_ns(ro.get("observedTimeUnixNano")),
                                t => t,
                            };
                            let line = ro
                                .get("body")
                                .map(extract_otlp_any_value)
                                .unwrap_or_default();
                            let mut fields = FieldsBuilder::default();
                            if let Some(sev) = ro.get("severityText").and_then(|v| v.as_str()) {
                                fields.push("severity", sev);
                            }
                            if let Some(tid) = ro.get("traceId").and_then(|v| v.as_str()) {
                                if !tid.is_empty() {
                                    fields.push("trace_id", tid);
                                }
                            }
                            if let Some(sid) = ro.get("spanId").and_then(|v| v.as_str()) {
                                if !sid.is_empty() {
                                    fields.push("span_id", sid);
                                }
                            }
                            for (ak, av) in extract_otlp_attributes(ro.get("attributes")) {
                                fields.push(&ak, &av);
                            }
                            entries.push(LogEntry { t, line, fields: fields.finish().0 });
                            count += 1;
                        }
                    }
                    if !entries.is_empty() {
                        streams.push(StreamData {
                            labels: vec![
                                ("service".to_string(), service.clone()),
                                ("service_name".to_string(), service.clone()),
                            ],
                            entries,
                        });
                    }
                }
            }
        }
    }
    if !streams.is_empty() {
        db.append_logs(tenant, &streams)?;
    }
    Ok(count)
}

fn ingest_otlp_metrics(db: &UnifiedDb, tenant: &str, body: &[u8]) -> Result<usize, String> {
    let val = parse_body_json(body)?;
    let obj = val.as_obj().ok_or("expected JSON object")?;
    let mut batch = Vec::new();
    let mut count = 0usize;
    if let Some(JsonVal::Arr(rmetrics)) = obj.get("resourceMetrics") {
        for rm in rmetrics {
            let Some(rm_obj) = rm.as_obj() else { continue };
            let res_attrs = extract_otlp_attributes(
                rm_obj
                    .get("resource")
                    .and_then(|r| r.as_obj())
                    .and_then(|ro| ro.get("attributes")),
            );
            if let Some(JsonVal::Arr(smetrics)) = rm_obj.get("scopeMetrics") {
                for sm in smetrics {
                    let Some(sm_obj) = sm.as_obj() else { continue };
                    if let Some(JsonVal::Arr(metrics)) = sm_obj.get("metrics") {
                        for m in metrics {
                            let Some(mo) = m.as_obj() else { continue };
                            let name = mo
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("unknown");
                            for container_key in ["gauge", "sum"] {
                                if let Some(c_obj) = mo.get(container_key).and_then(|v| v.as_obj())
                                {
                                    if let Some(JsonVal::Arr(dps)) = c_obj.get("dataPoints") {
                                        for dp in dps {
                                            let Some(dpo) = dp.as_obj() else { continue };
                                            let mut labels =
                                                vec![("__name__".to_string(), name.to_string())];
                                            for (rk, rv) in &res_attrs {
                                                labels.push((rk.clone(), rv.clone()));
                                            }
                                            for (ak, av) in
                                                extract_otlp_attributes(dpo.get("attributes"))
                                            {
                                                labels.push((ak, av));
                                            }
                                            let t_ns = parse_otlp_time_ns(dpo.get("timeUnixNano"));
                                            let t_ms = if t_ns > 1_000_000_000_000_000 {
                                                t_ns / 1_000_000
                                            } else {
                                                t_ns
                                            };
                                            let v = dpo
                                                .get("asDouble")
                                                .and_then(|x| x.as_f64())
                                                .or_else(|| {
                                                    dpo.get("asInt").and_then(|x| {
                                                        x.as_f64().or_else(|| {
                                                            x.as_str()
                                                                .and_then(|s| s.parse::<f64>().ok())
                                                        })
                                                    })
                                                })
                                                .unwrap_or(0.0);
                                            batch.push(SeriesData {
                                                labels,
                                                samples: vec![Sample { t: t_ms, v }],
                                            });
                                            count += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if !batch.is_empty() {
        db.append_metrics(tenant, &batch)?;
    }
    Ok(count)
}

fn ingest_otlp_traces(db: &UnifiedDb, tenant: &str, body: &[u8]) -> Result<usize, String> {
    let val = parse_body_json(body)?;
    let obj = val.as_obj().ok_or("expected JSON object")?;
    let mut spans = Vec::new();
    if let Some(JsonVal::Arr(rspans)) = obj.get("resourceSpans") {
        for rs in rspans {
            let Some(rs_obj) = rs.as_obj() else { continue };
            let res_attrs = extract_otlp_attributes(
                rs_obj
                    .get("resource")
                    .and_then(|r| r.as_obj())
                    .and_then(|ro| ro.get("attributes")),
            );
            if let Some(JsonVal::Arr(sspans)) = rs_obj.get("scopeSpans") {
                for ss in sspans {
                    let Some(ss_obj) = ss.as_obj() else { continue };
                    let scope_name = ss_obj
                        .get("scope")
                        .and_then(|s| s.as_obj())
                        .and_then(|so| so.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if let Some(JsonVal::Arr(sp_arr)) = ss_obj.get("spans") {
                        for sp in sp_arr {
                            let Some(so) = sp.as_obj() else { continue };
                            let trace_id = so
                                .get("traceId")
                                .or_else(|| so.get("trace_id"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let span_id = so
                                .get("spanId")
                                .or_else(|| so.get("span_id"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let parent_span_id = so
                                .get("parentSpanId")
                                .or_else(|| so.get("parent_span_id"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let name = so
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let start_ns = parse_otlp_time_ns(
                                so.get("startTimeUnixNano").or_else(|| so.get("start_ns")),
                            );
                            let end_ns = parse_otlp_time_ns(
                                so.get("endTimeUnixNano").or_else(|| so.get("end_ns")),
                            )
                            .max(start_ns);
                            let status = so
                                .get("status")
                                .and_then(|st| st.as_obj())
                                .and_then(|sto| {
                                    sto.get("code")
                                        .and_then(|c| c.as_str())
                                        .map(|s| match s {
                                            "STATUS_CODE_ERROR" | "2" | "error" => StatusCode::Error,
                                            "STATUS_CODE_OK" | "1" | "ok" => StatusCode::Ok,
                                            _ => StatusCode::Unset,
                                        })
                                        .or_else(|| sto.get("code").and_then(|c| c.as_i64()).map(StatusCode::from_otlp))
                                })
                                .unwrap_or(StatusCode::Unset);
                            let status_message = so
                                .get("status")
                                .and_then(|st| st.as_obj())
                                .and_then(|sto| sto.get("message"))
                                .and_then(|m| m.as_str())
                                .unwrap_or("")
                                .to_string();
                            let kind = match so.get("kind") {
                                Some(JsonVal::Str(k)) => SpanKind::parse(
                                    &k.trim_start_matches("SPAN_KIND_").to_ascii_lowercase(),
                                ),
                                Some(v) => SpanKind::from_otlp(v.as_i64().unwrap_or(0)),
                                None => SpanKind::Unspecified,
                            };
                            let attributes = extract_otlp_attributes(so.get("attributes"));
                            spans.push(Span {
                                trace_id,
                                span_id,
                                parent_span_id,
                                name,
                                kind,
                                start_ns,
                                end_ns,
                                status,
                                status_message,
                                scope: scope_name.clone(),
                                resource: res_attrs.clone(),
                                attributes,
                                events: crate::otlp::events(so.get("events")),
                                links: crate::otlp::links(so.get("links")),
                            });
                        }
                    }
                }
            }
        }
    }
    let n = spans.len();
    if !spans.is_empty() {
        db.append_traces(tenant, &spans)?;
    }
    Ok(n)
}

pub(crate) fn url_decode_str(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_s) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex_s, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn parse_form_params(s: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in s.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(url_decode_str(k), url_decode_str(v));
    }
    map
}

pub(crate) fn parse_promql_selector(expr: &str) -> Vec<LabelMatcher> {
    use crate::metrics::MatchOp;
    let expr = expr.trim();
    let (name, mut rest) = match expr.find('{') {
        Some(b) => (expr[..b].trim(), &expr[b + 1..]),
        None => (expr, ""),
    };
    let mut matchers = Vec::new();
    if !name.is_empty() {
        matchers.push(LabelMatcher::eq("__name__", name));
    }
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        let Some(op_at) = rest.find(['=', '!']) else {
            break;
        };
        let key = rest[..op_at].trim();
        let (op, op_len) = match &rest[op_at..] {
            r if r.starts_with("=~") => (MatchOp::Regex, 2),
            r if r.starts_with("!~") => (MatchOp::NotRegex, 2),
            r if r.starts_with("!=") => (MatchOp::NotEq, 2),
            r if r.starts_with('=') => (MatchOp::Eq, 1),
            _ => break,
        };
        rest = rest[op_at + op_len..].trim_start();
        let Some(quote) = rest.chars().next().filter(|c| matches!(c, '"' | '\'' | '`')) else {
            break;
        };
        let mut value = String::new();
        let mut chars = rest[1..].char_indices();
        let mut consumed = None;
        while let Some((i, c)) = chars.next() {
            match c {
                '\\' if quote != '`' => {
                    if let Some((_, n)) = chars.next() {
                        value.push(match n {
                            'n' => '\n',
                            't' => '\t',
                            o => o,
                        });
                    }
                }
                c if c == quote => {
                    consumed = Some(1 + i + 1);
                    break;
                }
                c => value.push(c),
            }
        }
        let Some(n) = consumed else {
            break;
        };
        rest = &rest[n..];
        if !key.is_empty() && !key.contains('}') {
            matchers.push(LabelMatcher { name: key.to_string(), op, value });
        }
    }
    matchers
}

pub(crate) fn parse_prom_timestamp_ms(s: &str, default_ms: i64) -> i64 {
    let Ok(f) = s.parse::<f64>() else {
        return default_ms;
    };
    if f > 1e11 {
        f as i64
    } else {
        (f * 1000.0) as i64
    }
}

fn handle_prometheus_query(
    db: &UnifiedDb,
    tenant: &str,
    path: &str,
    query_str: &str,
    body: &[u8],
) -> Result<(Body, crate::resources::QueryMemory), String> {
    let params = prometheus_params(query_str, body);
    let memory = db.metrics.query_memory();
    let json = crate::promql::http_query_accounted(&db.metrics, tenant, path.ends_with("query_range"), &params, &memory)?;
    Ok((json, memory))
}

pub(crate) fn prometheus_params(query_str: &str, body: &[u8]) -> HashMap<String, String> {
    let mut params = parse_form_params(query_str);
    if !body.is_empty() {
        if let Ok(body_str) = std::str::from_utf8(body) {
            if body_str.trim_start().starts_with('{') {
                if let Ok(val) = parse_body_json(body) && let Some(obj) = val.as_obj() {
                    for (k, v) in obj {
                        if let Some(s) = v.as_str() {
                            params.insert(k.clone(), s.to_string());
                        } else if let Some(n) = v.as_f64() {
                            params.insert(k.clone(), n.to_string());
                        }
                    }
                }
            } else {
                for (k, v) in parse_form_params(body_str) {
                    params.insert(k, v);
                }
            }
        }
    }
    params
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemBucket;
    use std::fs;
    use std::path::PathBuf;
    use std::thread;

    #[test]
    fn query_response_keeps_shared_memory_reserved_until_written() {
        let dir = std::env::temp_dir().join(format!("query-memory-{}", std::process::id()));
        let cfg = crate::storage::EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
            memory_bytes: 64 << 10, ..Default::default()
        });
        let resources = cfg.resources.clone();
        let db = UnifiedDb::new_with_base_config(MemBucket::new(), &dir, cfg, 0).unwrap();
        let query = || dispatch(&db, "GET", "/api/v1/query", "query=vector(1)&time=1", "t", "", b"");
        let response = query();
        assert_eq!(response.status, 200);
        let held = resources.memory().used();
        assert!(held > response.body.len() as u64);
        let other = resources.memory().reserve((64 << 10) - held).unwrap();
        let rejected = query();
        assert_eq!(rejected.status, 503);
        assert!(String::from_utf8_lossy(&rejected.body).contains("metrics query memory"));
        assert!(String::from_utf8_lossy(&rejected.body).contains(r#""errorType":"unavailable""#));
        drop(other);
        assert_eq!(resources.memory().used(), held);
        drop(response);
        assert_eq!(resources.memory().used(), 0);
        assert_eq!(query().status, 200);
        assert_eq!(resources.memory().used(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    fn stream_resp(encode: Encode, memory: Option<crate::resources::QueryMemory>) -> Resp {
        Resp { query_memory: memory, ..Resp::json_body(Body::Stream(encode), prom_error) }
    }

    #[test]
    fn stream_failure_after_headers_aborts_without_final_chunk() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let (got_first, wait_first) = std::sync::mpsc::channel::<()>();
        let before = ABORTED_RESPONSES.load(std::sync::atomic::Ordering::Relaxed);
        let worker = thread::spawn(move || {
            let resp = stream_resp(Box::new(move |sink| {
                sink.out.push_str("{\"status\":\"success\",\"data\":[");
                while !sink.started() { sink.out.push_str("1234567,"); sink.flush()?; }
                wait_first.recv().unwrap();
                Err("chunk decode failed".into())
            }), None);
            send(&mut server, resp, true, true, &|| "GET /test".into())
        });
        let (mut wire, mut buf) = (Vec::new(), [0u8; 64 << 10]);
        while wire.len() < STREAM_CHUNK {
            let n = client.read(&mut buf).unwrap();
            wire.extend_from_slice(&buf[..n]);
        }
        got_first.send(()).unwrap();
        loop {
            match client.read(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => wire.extend_from_slice(&buf[..n]) }
        }
        assert_eq!(worker.join().unwrap().unwrap_err(), "chunk decode failed");
        assert!(wire.starts_with(b"HTTP/1.1 200 OK\r\n") && wire.windows(26).any(|w| w == b"Transfer-Encoding: chunked"));
        assert!(!wire.ends_with(b"0\r\n\r\n"));
        assert!(crate::storage::read_http_response(&mut std::io::Cursor::new(&wire), false, u64::MAX).is_err());
        assert!(ABORTED_RESPONSES.load(std::sync::atomic::Ordering::Relaxed) > before);
    }

    #[test]
    fn client_disconnect_stops_stream_and_releases_query_memory() {
        let budget = crate::resources::Budget::new(64 << 20);
        let memory = crate::resources::QueryMemory::new(budget.clone());
        memory.charge(8 << 20).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let (done, finished) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let resp = stream_resp(Box::new(|sink| loop { sink.out.push_str("[1,\"1\"],"); sink.flush()?; }), Some(memory));
            done.send(send(&mut server, resp, true, true, &|| "GET /endless".into())).unwrap();
        });
        let mut head = [0u8; 64];
        client.read_exact(&mut head).unwrap();
        assert!(budget.used() > 8 << 20);
        drop(client);
        assert!(finished.recv_timeout(std::time::Duration::from_secs(5)).unwrap().is_err());
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn json_nesting_is_bounded_before_stack_exhaustion() {
        let bytes = format!("{}0{}", "[".repeat(100), "]".repeat(100));
        let mut position = 0;
        let error = crate::text::parse_json_val(bytes.as_bytes(), &mut position).err().unwrap();
        assert!(error.contains("nesting exceeds"), "{error}");
    }

    #[test]
    fn gzip_output_shares_budget_and_releases_failed_expansion() {
        let compressed: &[u8] = &[31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 237, 193, 49, 1, 0, 0, 0, 194, 160, 172, 235, 95, 194, 26, 30, 64, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 175, 6, 135, 250, 226, 27, 160, 134, 1, 0];
        let budget = crate::resources::Budget::new(256 << 10);
        let decoded = gunzip_budgeted(compressed, budget.clone()).unwrap();
        assert_eq!(&*decoded, vec![b'a'; 100000]);
        assert!(budget.used() >= 100000);
        assert!(gunzip_budgeted(compressed, budget.clone()).is_err());
        drop(decoded);
        assert_eq!(budget.used(), 0);
        assert!(gunzip_budgeted(&compressed[..compressed.len() - 8], budget.clone()).is_err());
        assert_eq!(budget.used(), 0);
        let small = crate::resources::Budget::new(32 << 10);
        assert!(gunzip_budgeted(compressed, small.clone()).err().unwrap().starts_with("resource exhausted:"));
        assert_eq!(small.used(), 0);
    }

    #[test]
    fn request_memory_rejects_body_before_waiting_for_payload() {
        let dir = std::env::temp_dir().join(format!("request-memory-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(MemBucket::new(), &dir, "limit", 1 << 20).unwrap());
        let server = HttpServer::new(db).with_request_memory_limit(64 << 10);
        let budget = server.request_memory.clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || server.serve_listener(listener, Some(1)).unwrap());
        let mut socket = TcpStream::connect(addr).unwrap();
        socket.set_read_timeout(Some(std::time::Duration::from_millis(250))).unwrap();
        socket.write_all(b"POST /v1/logs HTTP/1.1\r\nContent-Length: 65536\r\n\r\n").unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 503"), "{response}");
        worker.join().unwrap();
        assert_eq!(budget.used(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn servers_share_request_memory_and_cannot_override_the_runtime_ceiling() {
        let dir = std::env::temp_dir().join(format!("shared-request-budget-{}", std::process::id()));
        let cfg = crate::storage::EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
            memory_bytes: 1024, request_memory_bytes: 96, ..Default::default()
        });
        let resources = cfg.resources.clone();
        let db = Arc::new(UnifiedDb::new_with_base_config(MemBucket::new(), &dir, cfg, 0).unwrap());
        let first = HttpServer::new(db.clone()).with_request_memory_limit(80);
        let second = HttpServer::new(db).with_request_memory_limit(1000);
        let a = first.request_memory.reserve(64).unwrap();
        assert!(second.request_memory.reserve(33).is_err());
        let b = second.request_memory.reserve(32).unwrap();
        assert_eq!(resources.requests().used(), 96);
        assert_eq!(resources.memory().used(), 96);
        drop((first, second));
        assert_eq!(resources.requests().used(), 96);
        drop((a, b));
        assert_eq!(resources.requests().used(), 0);
        assert_eq!(resources.memory().used(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    fn send_req(addr: &str, method: &str, path: &str, body: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method,
            path,
            addr,
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp.split_once("\r\n\r\n").unwrap().1.to_string()
    }

    #[test]
    fn optional_sql_and_native_metrics_share_the_server() {
        let dir = std::env::temp_dir().join(format!("sql-addon-http-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap());
        db.append_metrics("t", &[SeriesData { labels: vec![("__name__".into(), "queue".into())], samples: vec![Sample { t: 1000, v: 7. }] }]).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || HttpServer::new(db).serve_listener(listener, Some(2)).unwrap());
        for sql in [true, false] {
            let mut socket = TcpStream::connect(addr).unwrap();
            socket.set_read_timeout(Some(std::time::Duration::from_millis(500))).unwrap();
            let request = if sql {
                let body = r#"{"sql":"SELECT COUNT(*) FROM metrics"}"#;
                format!("POST /v1/sql HTTP/1.1\r\nX-Scope-OrgID: t\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
            } else { "GET /api/v1/query?query=queue&time=1 HTTP/1.1\r\nX-Scope-OrgID: t\r\nConnection: close\r\n\r\n".into() };
            socket.write_all(request.as_bytes()).unwrap();
            let mut response = String::new(); socket.read_to_string(&mut response).unwrap();
            let status = if sql && !crate::sql_addon::AVAILABLE { 501 } else { 200 };
            assert!(response.starts_with(&format!("HTTP/1.1 {status}")), "{response}");
            if sql && crate::sql_addon::AVAILABLE { assert!(response.contains(r#""rows":[["1"]]"#), "{response}"); }
            if !sql { assert!(response.contains(r#""7""#), "{response}"); }
        }
        worker.join().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn oversized_body_is_rejected_before_reading_payload() {
        let dir = std::env::temp_dir().join(format!("tsdb-body-limit-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(MemBucket::new(), &dir, "limit", 1 << 20).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            HttpServer::new(db).serve_listener(listener, Some(1)).unwrap();
        });
        let mut socket = TcpStream::connect(addr).unwrap();
        socket.set_read_timeout(Some(std::time::Duration::from_millis(250))).unwrap();
        socket.write_all(b"POST /v1/logs HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n").unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 413"));
        worker.join().unwrap();
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn http11_connections_persist_and_serve_pipelined_requests() {
        let dir = std::env::temp_dir().join(format!("tsdb-keepalive-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(MemBucket::new(), &dir, "ka", 1 << 20).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || HttpServer::new(db).serve_listener(listener, Some(1)).unwrap());
        let mut socket = TcpStream::connect(addr).unwrap();
        socket.set_read_timeout(Some(std::time::Duration::from_millis(500))).unwrap();
        let body = br#"{"streams":[{"stream":{"a":"b"},"values":[["1","x"]]}]}"#;
        let mut req = format!("POST /v1/logs HTTP/1.1\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        req.extend_from_slice(body);
        req.extend_from_slice(b"GET /healthz HTTP/1.1\r\n\r\nGET /healthz HTTP/1.0\r\n\r\n");
        socket.write_all(&req).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        worker.join().unwrap();
        let statuses: Vec<&str> = response.match_indices("HTTP/1.1 ").map(|(i, _)| &response[i + 9..i + 12]).collect();
        assert_eq!(statuses.len(), 3, "{response}");
        assert!(statuses.iter().all(|s| s.starts_with('2')), "{response}");
        assert_eq!(response.matches("Connection: close").count(), 1, "only the HTTP/1.0 request closes: {response}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn bearer_auth_guards_routes_and_leaves_health_public() {
        let bucket = crate::storage::MemBucket::new();
        let dir = std::env::temp_dir().join(format!("tsdb-auth-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(bucket, &dir, "auth", 1 << 20).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let worker = thread::spawn(move || {
            HttpServer::new(db).with_auth_token(Some("secret".into())).unwrap()
                .serve_listener(listener, Some(3)).unwrap();
        });
        assert!(send_req(&addr, "GET", "/healthz", "").contains("\"ok\""));
        assert!(send_req(&addr, "GET", "/v1/stats", "").contains("unauthorized"));
        let mut socket = TcpStream::connect(&addr).unwrap();
        socket.set_read_timeout(Some(std::time::Duration::from_millis(500))).unwrap();
        socket.write_all(b"GET /v1/stats HTTP/1.1\r\nAuthorization: Bearer secret\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"));
        worker.join().unwrap();
        assert!(!authorized(Some("secret"), "Bearer secre"));
        assert!(HttpServer::new(Arc::new(UnifiedDb::new(crate::storage::MemBucket::new(), &dir, "other", 1 << 20).unwrap()))
            .with_auth_token(Some(String::new())).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn spec_nanoseconds_preserve_early_timestamps() {
        let dir = std::env::temp_dir().join(format!("early_ns_{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        ingest_loki_push(&db, "t", br#"{"streams":[{"stream":{"service":"loki"},"values":[["123456789","early"]]}]}"#).unwrap();
        ingest_otlp_logs(&db, "t", br#"{"resourceLogs":[{"scopeLogs":[{"logRecords":[{"timeUnixNano":"987654321","body":{"stringValue":"early"}}]}]}]}"#).unwrap();
        let mut times: Vec<_> = db.logs.head_streams("t", &crate::logs::LogQuery::default()).into_iter()
            .flat_map(|s| s.entries.into_iter().map(|e| e.t)).collect();
        times.sort();
        assert_eq!(times, [123456789, 987654321]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn test_http_server_all_multi_signal_endpoints() {
        let dir = PathBuf::from(format!("/tmp/pikatel_srv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let db = Arc::new(UnifiedDb::new(bucket, &dir, "w1", 8 << 20).unwrap());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv_db = db.clone();
        let handle = thread::spawn(move || {
            let srv = HttpServer::new(srv_db);
            srv.serve_listener(listener, Some(10)).unwrap();
        });

        // 1. Healthz
        assert!(send_req(&addr, "GET", "/healthz", "").contains("\"ok\""));

        // 2. Logs ingest & query
        let r_log_in = send_req(
            &addr,
            "POST",
            "/v1/logs/ingest",
            "{\"labels\":{\"service\":\"api\"},\"entries\":[{\"t\":1000,\"line\":\"clickhouse query slow\",\"fields\":{\"repo\":\"ClickHouse/ClickHouse\"}}],\"flush\":true}",
        );
        assert!(r_log_in.contains("\"ingested\":1"));

        let r_log_q = send_req(
            &addr,
            "POST",
            "/v1/logs/query",
            "{\"bm25\":\"clickhouse query\",\"limit\":5}",
        );
        assert!(r_log_q.contains("clickhouse query slow"));

        // 3. Metrics write & query
        let r_met_in = send_req(
            &addr,
            "POST",
            "/v1/metrics/write",
            "{\"series\":[{\"labels\":{\"__name__\":\"http_reqs\",\"env\":\"prod\"},\"samples\":[{\"t\":1000,\"v\":42.0}]}],\"flush\":true}",
        );
        assert!(r_met_in.contains("\"written_series\":1"));

        let r_met_q = send_req(
            &addr,
            "POST",
            "/v1/metrics/query",
            "{\"min_t\":0,\"max_t\":2000,\"match\":{\"env\":\"prod\"}}",
        );
        assert!(r_met_q.contains("[1000,42]"));

        // 4. Traces ingest, get by id, and search
        let r_tr_in = send_req(
            &addr,
            "POST",
            "/v1/traces/ingest",
            "{\"spans\":[{\"trace_id\":\"t-999\",\"span_id\":\"s-1\",\"name\":\"GET /pay\",\"service\":\"payments\",\"start_ns\":1000,\"end_ns\":50000,\"status\":\"error\"}],\"flush\":true}",
        );
        assert!(r_tr_in.contains("\"ingested_spans\":1"));

        let r_tr_get = send_req(&addr, "GET", "/v1/traces/t-999", "");
        assert!(r_tr_get.contains("\"span_count\":1"));

        // 5. Vectors upsert & query
        let r_vec_up = send_req(
            &addr,
            "POST",
            "/v1/namespaces/code/upsert",
            "{\"upserts\":[{\"id\":\"fn_1\",\"vector\":[1.0,0.0,0.0,0.0],\"attributes\":{\"lang\":\"rust\",\"text\":\"simd decoder\"}}]}",
        );
        assert!(r_vec_up.contains("\"inserted\":1"));

        let r_vec_q = send_req(
            &addr,
            "POST",
            "/v1/namespaces/code/query",
            "{\"rank_by\":[\"vector\",\"ANN\",[1.0,0.0,0.0,0.0]],\"filters\":[\"lang\",\"Eq\",\"rust\"],\"top_k\":5}",
        );
        assert!(r_vec_q.contains("\"fn_1\""));

        // 6. Maintain & SQL
        let r_maint = send_req(&addr, "POST", "/v1/maintain", "{\"now_ms\":90000000}");
        assert!(r_maint.contains("\"maintained\""));

        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ecosystem_endpoints_loki_otlp_prom_and_ndjson() {
        let dir = PathBuf::from(format!("/tmp/pikatel_eco_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let wal_dir = dir.join("wal");
        let (db_raw, _) =
            UnifiedDb::new_with_wal(bucket, dir.join("vecs"), &wal_dir, "w1", 8 << 20).unwrap();
        let db = Arc::new(db_raw);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv_db = db.clone();
        let handle = thread::spawn(move || {
            let srv = HttpServer::new(srv_db);
            srv.serve_listener(listener, Some(8)).unwrap();
        });

        // 1. NDJSON ingest (/insert/jsonline) WITHOUT flush -> must be durable in WAL!
        let r_nd = send_req(
            &addr,
            "POST",
            "/insert/jsonline",
            "{\"_time\":1000,\"service\":\"edge\",\"_msg\":\"ndjson hello\",\"status\":\"200\"}\n",
        );
        assert!(r_nd.contains("\"ingested\":1"));

        // 2. Loki push (/loki/api/v1/push)
        let r_loki = send_req(
            &addr,
            "POST",
            "/loki/api/v1/push?flush=true",
            "{\"streams\":[{\"stream\":{\"service\":\"loki-svc\"},\"values\":[[\"2000\",\"loki line 1\"]]}]}",
        );
        assert!(r_loki.contains("\"ingested\":1"));

        // 3. OTLP/JSON logs (/v1/logs)
        let r_otlp_l = send_req(
            &addr,
            "POST",
            "/v1/logs?flush=true",
            "{\"resourceLogs\":[{\"resource\":{\"attributes\":[{\"key\":\"service.name\",\"value\":{\"stringValue\":\"otlp-svc\"}}]},\"scopeLogs\":[{\"logRecords\":[{\"timeUnixNano\":\"3000\",\"severityText\":\"ERROR\",\"body\":{\"stringValue\":\"otlp log body\"}}]}]}]}",
        );
        assert!(r_otlp_l.contains("\"ingested\":1"));

        // 4. OTLP/JSON traces (/v1/traces)
        let r_otlp_t = send_req(
            &addr,
            "POST",
            "/v1/traces?flush=true",
            "{\"resourceSpans\":[{\"resource\":{\"attributes\":[{\"key\":\"service.name\",\"value\":{\"stringValue\":\"otlp-tr\"}}]},\"scopeSpans\":[{\"spans\":[{\"traceId\":\"4bf92f3577b34da6a3ce929d0e0e4736\",\"spanId\":\"00f067aa0ba902b7\",\"name\":\"POST /checkout\",\"startTimeUnixNano\":\"10000\",\"endTimeUnixNano\":\"50000\",\"status\":{\"code\":2}}]}]}]}",
        );
        assert!(r_otlp_t.contains("\"ingested_spans\":1"));

        // 5. OTLP/JSON metrics (/v1/metrics)
        let r_otlp_m = send_req(
            &addr,
            "POST",
            "/v1/metrics?flush=true",
            "{\"resourceMetrics\":[{\"resource\":{\"attributes\":[{\"key\":\"service.name\",\"value\":{\"stringValue\":\"billing\"}}]},\"scopeMetrics\":[{\"metrics\":[{\"name\":\"queue_depth\",\"gauge\":{\"dataPoints\":[{\"timeUnixNano\":\"4000\",\"asDouble\":17.5}]}}]}]}]}",
        );
        assert!(r_otlp_m.contains("\"ingested_samples\":1"));

        // 6. Prometheus text exposition write (/api/v1/write) WITHOUT flush -> must be durable in WAL!
        let r_prom_w = send_req(
            &addr,
            "POST",
            "/api/v1/write",
            "http_requests_total{method=\"GET\",status=\"200\"} 123 5000\n",
        );
        assert!(r_prom_w.contains("\"ingested_samples\":1"));

        // 7. Prometheus query_range (/api/v1/query_range)
        let r_prom_q = send_req(
            &addr,
            "GET",
            "/api/v1/query_range?query=http_requests_total%7Bmethod%3D%22GET%22%7D&start=0&end=10&step=5",
            "",
        );
        assert!(r_prom_q.contains("\"resultType\":\"matrix\""));
        assert!(r_prom_q.contains("\"123\""));

        // 8. Stats (/v1/stats) with compression reporting and non-zero WAL active bytes
        let r_stats = send_req(&addr, "GET", "/v1/stats", "");
        assert!(r_stats.contains("\"raw_ingested_bytes\":"));
        assert!(r_stats.contains("\"stored_object_bytes\":"));
        assert!(r_stats.contains("\"compression_ratio\":"));
        assert!(db.wal().unwrap().active_bytes() > 0);

        handle.join().unwrap();

        // Simulate crash before flush: open a brand-new UnifiedDb on an empty MemBucket with the same WAL dir
        // and verify both the `/insert/jsonline` log and `/api/v1/write` Prometheus text sample are replayed!
        let (recovered_db, replayed) =
            UnifiedDb::new_with_wal(MemBucket::new(), dir.join("vecs2"), &wal_dir, "w1", 8 << 20)
                .unwrap();
        assert!(replayed >= 2);
        let lq = recovered_db
            .logs
            .query(
                "default",
                &LogQuery {
                    min_t: 0,
                    max_t: 2_000_000_000_000, // `_time: 1000` is seconds, stored as ns
                    line_contains: vec!["ndjson hello".into()],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(lq.len(), 1);
        let mq = recovered_db
            .metrics
            .select(
                "default",
                0,
                10_000,
                &[LabelMatcher::eq("__name__", "http_requests_total")],
            )
            .unwrap();
        assert_eq!(mq.len(), 1);
        assert_eq!(mq[0].samples[0].v, 123.0);

        let _ = fs::remove_dir_all(&dir);
    }
}
