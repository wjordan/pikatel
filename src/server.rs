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
mod namespaces;
pub(crate) mod log_reads;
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
            if k.trim().eq_ignore_ascii_case("x-pika-forwarded") { forwarded = v.trim() == "1"; }
            if k.trim().eq_ignore_ascii_case("x-pika-target") { target = v.trim().to_string(); }
            if k.trim().eq_ignore_ascii_case("x-pika-source") { source = v.trim().to_string(); }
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
                if !valid_tenant(id) {
                    return close(write_json_response(stream, 400, "{\"error\":\"invalid tenant\"}"));
                }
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
            if path == "/v1/logs/read" && let Err(e) = log_reads::parse_refs(body) {
                return close(write_json_response(stream, 400, &serde_json::json!({"error": e}).to_string()));
            }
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
        None => crate::ingest_pb::route(db, method, path, query_str, &tenant, &content_type, body, raw_body, request_memory)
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
    crate::text::json_str(&mut out, message);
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
    if method == "POST" && path == "/v1/logs/read" {
        fn fail(error: String) -> Resp {
            Resp::json(crate::remote_write::exhausted_status(&error).unwrap_or(400), serde_json::json!({"error": error}).to_string())
        }
        let memory = crate::resources::QueryMemory::new(db.resources().requests().clone());
        return match log_reads::read(&db.logs, tenant, body, &memory) {
            Ok(body) => Resp { query_memory: Some(memory), ..Resp::json_body(body, fail) },
            Err(e) => fail(e),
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
            Err(e) => { let mut out = String::from("{\"error\":"); crate::text::json_str(&mut out, &e.message); out.push('}'); Resp::json(e.status, out) }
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

fn parse_f32_array(val: &JsonVal, label: &str) -> Result<Vec<f32>, String> {
    let arr = val
        .as_arr()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("{label} must be a nonempty array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let JsonVal::Num(_, _, f) = item else {
            return Err(format!("{label} elements must be finite numbers"));
        };
        let x = *f as f32;
        if !x.is_finite() {
            return Err(format!("{label} elements must be finite numbers"));
        }
        out.push(x);
    }
    Ok(out)
}

fn parse_entry_vectors(
    val: &JsonVal,
    line: &str,
    fields: &crate::logs::Fields,
    batch_dim: &mut Option<u16>,
) -> Result<Vec<u8>, String> {
    let obj = val.as_obj().ok_or("entry vectors must be a JSON object")?;
    if obj.is_empty() {
        return Ok(Vec::new());
    }
    let mut keys: Vec<&String> = obj.keys().collect();
    keys.sort_unstable();
    let mut chunks: Vec<(&str, u32, u32, Vec<f32>)> = Vec::new();
    let mut check_dim = |len: usize| -> Result<u16, String> {
        let d = u16::try_from(len)
            .ok()
            .filter(|&d| d > 0)
            .ok_or("vector dimension must be between 1 and 65535")?;
        if let Some(prev) = *batch_dim {
            if prev != d {
                return Err(format!("vector dimension {d} does not match batch dimension {prev}"));
            }
        } else {
            *batch_dim = Some(d);
        }
        Ok(d)
    };
    let parse_u32 = |v: &JsonVal, name: &str| -> Result<u32, String> {
        match v {
            JsonVal::Num(_, n, f) if *f >= 0.0 && f.fract() == 0.0 => {
                u32::try_from(*n).map_err(|_| format!("vector chunk {name} exceeds u32"))
            }
            _ => Err(format!("vector chunk {name} must be a nonnegative integer")),
        }
    };
    let mut derived: Option<crate::logs::Fields> = None;
    for fname in keys {
        let fval = &obj[fname];
        let key = if fname == "_msg" { "" } else { fname.as_str() };
        let target_text = if key.is_empty() {
            line
        } else if let Some(v) = fields.get(key) {
            v
        } else {
            if derived.is_none() && line.trim_start().starts_with('{') {
                let mut d = crate::logs::Fields::default();
                crate::logs::extract_json_into(line, &mut d);
                derived = Some(d);
            }
            derived.as_ref().and_then(|d| d.get(key)).unwrap_or("")
        };
        let arr = fval
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or("each vectors field must be a float array or an array of chunk objects")?;
        match &arr[0] {
            JsonVal::Num(..) => {
                let vec = parse_f32_array(fval, "vector")?;
                check_dim(vec.len())?;
                let len = u32::try_from(target_text.len())
                    .map_err(|_| "vector field text exceeds u32")?;
                chunks.push((key, 0, len, vec));
            }
            JsonVal::Obj(..) => {
                for item in arr {
                    let co = item
                        .as_obj()
                        .ok_or("vector chunk entries must be JSON objects")?;
                    if co
                        .keys()
                        .any(|k| !matches!(k.as_str(), "start" | "len" | "vector"))
                    {
                        return Err("vector chunk accepts start, len, and vector".into());
                    }
                    let vec = parse_f32_array(
                        co.get("vector").ok_or("vector chunk requires vector")?,
                        "vector",
                    )?;
                    check_dim(vec.len())?;
                    let (start, len) = match (co.get("start"), co.get("len")) {
                        (None, None) => (
                            0u32,
                            u32::try_from(target_text.len())
                                .map_err(|_| "vector field text exceeds u32")?,
                        ),
                        (Some(sv), Some(lv)) => (parse_u32(sv, "start")?, parse_u32(lv, "len")?),
                        _ => return Err("vector chunk must specify both start and len or neither".into()),
                    };
                    let s = start as usize;
                    let e = s
                        .checked_add(len as usize)
                        .ok_or("vector chunk span overflow")?;
                    if target_text.get(s..e).is_none() {
                        return Err(format!(
                            "vector chunk span [{start}, {e}) is not a valid UTF-8 slice of field {:?}",
                            if key.is_empty() { "_msg" } else { key }
                        ));
                    }
                    chunks.push((key, start, len, vec));
                }
            }
            _ => {
                return Err(
                    "each vectors field must be a float array or an array of chunk objects".into(),
                );
            }
        }
    }
    let Some(dim) = *batch_dim else {
        return Ok(Vec::new());
    };
    let refs: Vec<(&str, u32, u32, &[f32])> = chunks
        .iter()
        .map(|(k, s, l, v)| (*k, *s, *l, v.as_slice()))
        .collect();
    log_object::vector_index::encode_row_byov(dim, &refs)
}

/// `fuse` lists 1–8 lexical, semantic or BYOV selectors, each ranked on its own and combined by
/// weighted reciprocal rank (`weight / (60 + rank)`).
fn fused_log_hits(
    db: &UnifiedDb, tenant: &str, bm25: Option<&str>, obj: &HashMap<String, JsonVal>, fuse: &JsonVal,
    time: (i64, i64), limit: usize, rows: bool,
) -> Result<Vec<crate::logs::FusedLogHit>, String> {
    use crate::logs::{Bm25Field, FusedSelector, HybridFusedQuery};
    let list = fuse.as_arr().filter(|list| (1..=8).contains(&list.len())).ok_or("fuse must list one to eight selectors")?;
    enum OwnedSelector<'a> {
        Bm25 { field: Option<Bm25Field<'a>>, query: &'a str, weight: f64 },
        Semantic { field: Bm25Field<'a>, query: &'a str, weight: f64 },
        Vector { field: Bm25Field<'a>, query: Vec<f32>, weight: f64 },
    }
    let mut owned = Vec::with_capacity(list.len());
    let mut needs_ranked = false;
    let mut needs_embedder = false;
    for selector in list {
        let s = selector.as_obj().ok_or("each fuse selector must be an object")?;
        if s.keys().any(|k| !matches!(k.as_str(), "all" | "line_only" | "field" | "weight" | "semantic" | "vector")) {
            return Err("fuse selector accepts all, line_only, field, weight, semantic, and vector".into());
        }
        let target = match (s.get("all"), s.get("line_only"), s.get("field")) {
            (Some(JsonVal::Bool(true)), None, None) => None,
            (None, Some(JsonVal::Bool(true)), None) => Some(Bm25Field::Line),
            (None, None, Some(JsonVal::Str(name))) if !name.is_empty() => Some(Bm25Field::Field(name.as_str())),
            _ => return Err(r#"each fuse selector requires {"all":true}, {"line_only":true}, or {"field":NAME}"#.into()),
        };
        let weight = match s.get("weight") {
            None => 1.0,
            Some(JsonVal::Num(_, _, f)) if f.is_finite() && *f > 0.0 => *f,
            Some(_) => return Err("selector weight must be a positive finite number".into()),
        };
        match (s.get("semantic"), s.get("vector")) {
            (Some(_), Some(_)) => return Err("choose either semantic or vector in a fuse selector".into()),
            (None, None) => {
                let q = bm25.ok_or("lexical fuse selectors require a BM25 query")?;
                needs_ranked = true;
                owned.push(OwnedSelector::Bm25 { field: target, query: q, weight });
            }
            (Some(val), None) => {
                let Some(field) = target else {
                    return Err("semantic selectors require line_only or field".into());
                };
                let q = match val {
                    JsonVal::Bool(true) => bm25.ok_or("semantic:true requires a top-level bm25 query")?,
                    JsonVal::Str(text) => text.as_str(),
                    _ => return Err("semantic must be true or a query string".into()),
                };
                needs_embedder = true;
                owned.push(OwnedSelector::Semantic { field, query: q, weight });
            }
            (None, Some(val)) => {
                let Some(field) = target else {
                    return Err("vector selectors require line_only or field".into());
                };
                let vec = parse_f32_array(val, "vector")?;
                owned.push(OwnedSelector::Vector { field, query: vec, weight });
            }
        }
    }
    if needs_ranked && !db.logs.ranked_index_enabled() {
        return Err("lexical fuse requires --log-term-index=ranked".into());
    }
    if needs_embedder && db.logs.embedder().is_none() {
        return Err("semantic search requires --embed-model-dir".into());
    }
    let uint = |from: &HashMap<String, JsonVal>, key: &str, default: usize, range: std::ops::RangeInclusive<usize>| match from.get(key) {
        None => Ok(default),
        Some(JsonVal::Num(_, n, f)) if f.fract() == 0.0 && usize::try_from(*n).is_ok_and(|n| *f >= 0.0 && range.contains(&n)) => Ok(*n as usize),
        Some(_) => Err(format!("{key} must be an integer from {} to {}", range.start(), range.end())),
    };
    let passages = match obj.get("passages") {
        None => None,
        Some(spec) => {
            let spec = spec.as_obj().ok_or("passages must be an object")?;
            if spec.keys().any(|key| !matches!(key.as_str(), "count" | "chars")) { return Err("passages accepts count and chars".into()); }
            Some((uint(spec, "count", 1, 1..=16)?, uint(spec, "chars", 512, 16..=65_536)?))
        }
    };
    let selectors: Vec<_> = owned.iter().map(|s| match s {
        OwnedSelector::Bm25 { field, query, weight } => FusedSelector::Bm25 { field: *field, query, weight: *weight },
        OwnedSelector::Semantic { field, query, weight } => FusedSelector::Semantic { field: *field, query, weight: *weight },
        OwnedSelector::Vector { field, query, weight } => FusedSelector::Vector { field: *field, query: query.as_slice(), weight: *weight },
    }).collect();
    let request = HybridFusedQuery {
        selectors: &selectors,
        time,
        depth: uint(obj, "fuse_depth", 60, 1..=10_000)?,
        limit,
        rows,
        passages,
    };
    Ok(db.logs.fused_search(tenant, &request)?)
}

fn fused_log_json(hits: &[crate::logs::FusedLogHit]) -> String {
    use crate::api_loki::{json_pairs, json_str};
    use std::fmt::Write;
    let mut out = String::from(r#"{"hits":["#);
    for (i, hit) in hits.iter().enumerate() {
        if i > 0 { out.push(','); }
        write!(out, r#"{{"id":"{}","t":"{}","score":{}"#, crate::digest::hex_encode(&hit.id), hit.t, hit.score).unwrap();
        if let Some((labels, entry)) = &hit.row {
            out.push_str(r#","line":"#);
            json_str(&mut out, &entry.line);
            out.push_str(r#","labels":"#);
            json_pairs(&mut out, labels.iter().map(|(k, v)| (k.as_str(), v.as_str())));
            out.push_str(r#","fields":"#);
            json_pairs(&mut out, entry.fields.iter());
        }
        if !hit.passages.is_empty() {
            out.push_str(r#","passages":["#);
            for (f, field) in hit.passages.iter().enumerate() {
                out.push_str(if f > 0 { ",[" } else { "[" });
                for (n, (text, score)) in field.iter().enumerate() {
                    out.push_str(if n > 0 { r#",{"text":"# } else { r#"{"text":"# });
                    json_str(&mut out, text);
                    write!(out, r#","score":{score}}}"#).unwrap();
                }
                out.push(']');
            }
            out.push(']');
        }
        out.push('}');
    }
    out.push_str("]}");
    out
}

pub(crate) fn gunzip_budgeted(src: &[u8], budget: Arc<crate::resources::Budget>) -> Result<crate::resources::MemoryBuffer, String> {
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

/// A tenant ID is one segment of every object key it owns: a `/` would put its objects
/// under another tenant's prefix.
fn valid_tenant(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id != "."
        && !id.contains("..")
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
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
    write_parts(stream, &mut [std::io::IoSlice::new(head.as_bytes()), std::io::IoSlice::new(&response.body)]).map_err(|e| e.to_string())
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
    write_parts(stream, &mut [std::io::IoSlice::new(head.as_bytes()), std::io::IoSlice::new(body)]).map_err(|e| e.to_string())
}

/// One `writev` for a head and body, so a small response leaves in one segment.
fn write_parts(stream: &mut impl Write, mut parts: &mut [std::io::IoSlice<'_>]) -> std::io::Result<()> {
    std::io::IoSlice::advance_slices(&mut parts, 0);
    while !parts.is_empty() {
        match stream.write_vectored(parts) {
            Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
            Ok(n) => std::io::IoSlice::advance_slices(&mut parts, n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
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
            if !crate::vectors::valid_namespace_component(tenant) {
                return Err("invalid vector tenant".into());
            }
            let ns_list = db.vectors.try_list_namespaces(tenant)?;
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
            let mut batch_vec_dim: Option<u16> = None;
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
                        let mut built = fields.finish().0;
                        if let Some(vval) = eo.get("vectors") {
                            let blob = parse_entry_vectors(vval, &line, &built, &mut batch_vec_dim)?;
                            if !blob.is_empty() {
                                built.set_byov(&blob);
                            }
                        }
                        entries.push(LogEntry { t, line, fields: built });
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
            let limit = match obj.get("limit") {
                None => 100,
                Some(JsonVal::Num(_, n, f)) if *f >= 0.0 && f.fract() == 0.0 => {
                    usize::try_from(*n).map_err(|_| "limit exceeds addressable rows")?
                }
                Some(_) => return Err("limit must be a nonnegative integer".into()),
            };
            let log_row = |entry: LogEntry, score: Option<f32>| {
                let mut row = format!("{{\"t\":{}", entry.t);
                if let Some(score) = score {
                    use std::fmt::Write;
                    write!(&mut row, ",\"score\":{score:.4}").unwrap();
                }
                row.push_str(",\"line\":");
                crate::text::json_str(&mut row, &entry.line);
                row.push('}');
                row
            };
            let flag = |key: &str| -> Result<bool, String> {
                obj.get(key).map(|v| v.as_bool().ok_or_else(|| format!("{key} must be a boolean")))
                    .transpose().map(|v| v.unwrap_or(false))
            };
            let refs_only = flag("refs_only")?;
            let line_only = flag("line_only")?;
            let name = obj.get("field").map(|v| v.as_str().filter(|s| !s.is_empty())
                .ok_or("field must be a nonempty string")).transpose()?;
            let field = match (line_only, name) {
                (true, None) => Some(crate::logs::Bm25Field::Line),
                (false, Some(name)) => Some(crate::logs::Bm25Field::Field(name)),
                (true, Some(_)) => return Err("choose either line_only or field".into()),
                (false, None) => None,
            };
            let bm25 = obj.get("bm25").and_then(|v| v.as_str());
            if let Some(fuse) = obj.get("fuse") {
                if field.is_some() { return Err("choose either fuse or a single field".into()); }
                let hits = fused_log_hits(db, tenant, bm25, obj, fuse, (min_t, max_t), limit, !refs_only)?;
                return Ok(fused_log_json(&hits));
            }
            if refs_only || field.is_some() {
                if bm25.is_none() { return Err("field selection and refs_only require a BM25 query".into()); }
                if !db.logs.ranked_index_enabled() { return Err("field selection and refs_only require --log-term-index=ranked".into()); }
            }
            if obj.contains_key("passages") || obj.contains_key("fuse_depth") {
                return Err("passages and fuse_depth require fuse".into());
            }
            if let Some(bm25_q) = bm25 {
                if refs_only {
                    use std::fmt::Write;
                    let refs = db.logs.bm25_refs(tenant, bm25_q, field, min_t, max_t, limit)?;
                    let mut out = String::from(r#"{"hits":["#);
                    for (i, r) in refs.iter().enumerate() {
                        if i > 0 { out.push(','); }
                        write!(out, r#"{{"id":"{}","t":"{}","score":{}}}"#, crate::digest::hex_encode(&r.id), r.t, r.score).unwrap();
                    }
                    out.push_str("]}");
                    return Ok(out);
                }
                let hits = match field {
                    Some(f) => db.logs.bm25_field_search(tenant, bm25_q, f, min_t, max_t, &[], limit)?,
                    None => db.logs.bm25_search(tenant, bm25_q, min_t, max_t, &[], limit)?,
                };
                if db.logs.ranked_index_enabled() {
                    use crate::{api_loki::json_pairs, text::json_str};
                    use std::fmt::Write;
                    let mut out = String::from(r#"{"hits":["#);
                    for (i, hit) in hits.iter().enumerate() {
                        if i > 0 { out.push(','); }
                        write!(out, r#"{{"id":"{}","t":{},"score":{},"line":"#, hit.logical_id(tenant), hit.entry.t, hit.score).unwrap();
                        json_str(&mut out, &hit.entry.line);
                        out.push_str(r#","labels":"#);
                        json_pairs(&mut out, hit.labels.iter().map(|(k, v)| (k.as_str(), v.as_str())));
                        out.push_str(r#","fields":"#);
                        json_pairs(&mut out, hit.entry.fields.iter());
                        out.push('}');
                    }
                    out.push_str("]}");
                    return Ok(out);
                }
                let rows: Vec<_> = hits.into_iter().map(|h| log_row(h.entry, Some(h.score))).collect();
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
                    rows.push(log_row(e, None));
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
                    if let Some((ns, action)) = rest.rsplit_once('/') {
                        if !crate::vectors::valid_namespace_component(tenant) || !crate::vectors::valid_namespace_component(ns) {
                            return Err("invalid vector tenant or namespace".into());
                        }
                        match action {
                            "upsert" => return namespaces::upsert(&db.vectors, tenant, ns, body),
                            "query" => return namespaces::query(&db.vectors, tenant, ns, body),
                            _ => {}
                        }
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
        assert!(finished.recv_timeout(std::time::Duration::from_millis(500)).unwrap().is_err());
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
    fn tenant_header_must_be_one_key_segment() {
        for ok in ["default", "team-a_1", "v1.2"] { assert!(valid_tenant(ok), "{ok}"); }
        for bad in ["", ".", "a..b", "a/b", "a/_manifest", "a\\b", "ctl\u{1}x", "a b", &"x".repeat(129)] { assert!(!valid_tenant(bad), "{bad:?}"); }

        let dir = std::env::temp_dir().join(format!("pikatel-tenant-header-{}", std::process::id()));
        let db = Arc::new(UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || HttpServer::new(db).serve_listener(listener, Some(1)).unwrap());
        let mut socket = TcpStream::connect(addr).unwrap();
        socket.set_read_timeout(Some(std::time::Duration::from_millis(500))).unwrap();
        socket.write_all(b"GET /api/v1/query?query=up&time=1 HTTP/1.1\r\nX-Scope-OrgID: a/b\r\nConnection: close\r\n\r\n").unwrap();
        let mut response = String::new(); socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 400") && response.contains("invalid tenant"), "{response}");
        worker.join().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn oversized_body_is_rejected_before_reading_payload() {
        let dir = std::env::temp_dir().join(format!("pikatel-body-limit-{}", std::process::id()));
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
        let dir = std::env::temp_dir().join(format!("pikatel-keepalive-{}", std::process::id()));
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
        let dir = std::env::temp_dir().join(format!("pikatel-auth-{}", std::process::id()));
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
    fn namespace_queries_rank_and_filter_active_rows_in_the_request_tenant() {
        use serde_json::{Value, json};
        let dir = std::env::temp_dir().join(format!("namespace-query-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w1", 8 << 20).unwrap();
        let post = |tenant, path, body: Value| {
            dispatch(&db, "POST", path, "", tenant, "", &serde_json::to_vec(&body).unwrap())
        };
        let query = |body| {
            let resp = post("a", "/v1/namespaces/runbooks/query", body);
            assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
            let value: Value = serde_json::from_slice(&resp.body).unwrap();
            value["rows"].as_array().unwrap().clone()
        };
        let write = "/v1/namespaces/runbooks/upsert";
        let batch = json!({"upserts":[
            {"id":"first","vector":[1,0,0,0],"text":"retry retry retry","attributes":{"lang":"go","priority":9,"reason":""}},
            {"id":"run","vector":[0,1,0,0],"text":"obsolete match","attributes":{"lang":"rust","priority":2}},
            {"id":"run","vector":[0,0,1,0],"text":"retry\nrunbook","attributes":{"lang":"rust","priority":1.5}},
            {"id":"last","vector":[0,1,0,0],"attributes":{"text":"separate","lang":"rust","priority":1.25}}
        ]});
        assert_eq!(post("a", write, batch).status, 200);
        assert_eq!(post("b", write, json!({"rows":[{"id":"other","text":"retry","attributes":{"lang":"rust","priority":2}}]})).status, 200);
        let filters = json!(["And", [
            ["lang","In",["rust"]],
            ["Or",["priority",">",1.4],["text","Glob","never*"]],
            ["Not",["id","Regex","^skip"]]
        ]]);
        for rank in [json!(["text","BM25","retry"]), json!(["vector","ANN",[1,0,0,0]])] {
            let rows = query(json!({"rank_by":rank, "filters":filters, "top_k":1}));
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["id"], "run");
            assert_eq!(rows[0]["text"], "retry\nrunbook");
            assert!(rows[0]["dist_score"].is_number());
        }
        let rows = query(json!({"filters":filters}));
        assert_eq!(rows, [json!({"id":"run","dist_score":1.0,"text":"retry\nrunbook","attributes":{"lang":"rust","priority":"1.5"}})]);
        for predicate in [json!(["reason","Eq",""]), json!(["reason","In",[""]])] {
            for mut body in [json!({}), json!({"query":"retry"}), json!({"vector":[0,1,0,0]})] {
                let ranked_by_text = body.get("query").is_some();
                body["filters"] = predicate.clone();
                let mut ids: Vec<_> = query(body).into_iter().map(|row| row["id"].as_str().unwrap().to_owned()).collect();
                ids.sort();
                if ranked_by_text { assert_eq!(ids, ["first", "run"]); }
                else { assert_eq!(ids, ["first", "last", "run"]); }
            }
        }
        assert_eq!(query(json!({"filters":["text","Regex","^RETRY.+retry$"], "top_k":usize::MAX})).len(), 1);
        assert_eq!(query(json!({"query":"retry", "top_k":usize::MAX})).len(), 2);
        assert!(query(json!({"query":"obsolete"})).is_empty());
        assert!(query(json!({"top_k":0})).is_empty());
        let invalid_batch = json!({"upserts":[{"id":"partial","vector":[0,1,0,0]},{"id":"wrong","vector":[1]}]});
        assert_eq!(post("a", write, invalid_batch).status, 400);
        assert!(query(json!({"filters":["id","Eq","partial"]})).is_empty());
        let malformed = [
            json!({"filters":["And",[["lang","Eq","go"],["broken"]]]}),
            json!({"filters":["id","Unknown","run"]}),
            json!({"rank_by":["vector","ANN",[1,"bad",0,0]]}),
            json!({"rank_by":["vector","ANN",[1]]}),
            json!({"rank_by":["id","BM25","retry"]}),
            json!({"top_k":-1}),
        ];
        for body in malformed {
            assert_eq!(post("a", "/v1/namespaces/runbooks/query", body).status, 400);
        }
        assert_eq!(post("a", "/v1/namespaces/b.runbooks/query", json!({})).status, 400);
        fs::remove_dir_all(dir).unwrap();
    }

    fn request_json(db: &UnifiedDb, method: &str, url: &str, body: &str) -> serde_json::Value {
        let (path, query) = url.split_once('?').unwrap_or((url, ""));
        let response = dispatch(db, method, path, query, "default", "", body.as_bytes());
        assert_eq!(response.status, 200, "{url}: {}", String::from_utf8_lossy(&response.body));
        serde_json::from_slice(&response.body).unwrap()
    }

    #[test]
    fn ranked_log_hits_keep_their_identity_across_compaction() {
        use serde_json::json;
        let dir = std::env::temp_dir().join(format!("ranked-route-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        db.logs.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        let post = |tenant, path, body: &str| {
            let r = dispatch(&db, "POST", path, "", tenant, "", body.as_bytes());
            assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
            serde_json::from_slice::<serde_json::Value>(&r.body).unwrap()
        };
        let line = "disk \"full\"\n";
        let batch = json!({"labels":{"app":"worker"},"entries":[
            {"t":1700000000,"line":line,"fields":{"request":"blocked"}}
        ]}).to_string();
        let search = |tenant| post(tenant, "/v1/logs/query", r#"{"bm25":"blocked","limit":1}"#);
        post("a", "/v1/logs/ingest", &batch);
        post("b", "/v1/logs/ingest", &batch);
        let fresh = search("a");
        let hit = &fresh["hits"][0];
        assert_eq!(hit["line"], line);
        assert_eq!(hit["labels"], json!({"app":"worker"}));
        assert_eq!(hit["fields"], json!({"request":"blocked"}));
        assert_eq!(hit["id"].as_str().unwrap().len(), 64);
        assert_ne!(hit["id"], search("b")["hits"][0]["id"]);
        assert!(hit["score"].as_f64().unwrap() > 0.0);
        db.flush_logs("a").unwrap();
        assert_eq!(search("a"), fresh);
        post("a", "/v1/maintain", r#"{"now_ns":"1700172800000000000"}"#);
        assert_eq!(search("a"), fresh);
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fused_ranking_equals_fusing_field_references_and_returns_covering_passages() {
        use serde_json::{Value, json};
        let dir = std::env::temp_dir().join(format!("fused-refs-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        let call = |path, body: Value| dispatch(&db, "POST", path, "", "acme", "", body.to_string().as_bytes());
        let post = |path, body: Value| {
            let resp = call(path, body);
            assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
            serde_json::from_slice::<Value>(&resp.body).unwrap()
        };
        let fuse = json!([{"line_only":true},{"field":"prompt"}]);
        assert_eq!(call("/v1/logs/query", json!({"bm25":"sleep","fuse":fuse})).status, 400);
        db.logs.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        db.logs.set_ranked_fields(vec!["prompt".to_string()]);
        let long = format!("{}deep sleep cycles{}", "é ".repeat(40), " z".repeat(40));
        let ingest = |entries: Value| post("/v1/logs/ingest", json!({"labels":{"agent":"test"},"entries":entries}));
        ingest(json!([
            {"t":1,"line":"sleep notes on rest and more","fields":{"prompt":"how to sleep"}},
            {"t":2,"line":"weather report","fields":{"prompt":"sleep sleep sleep schedule"}},
            {"t":3,"line":"sleep"},
            {"t":4,"line":long,"fields":{"prompt":"dream"}},
            {"t":5,"line":"five","fields":{"prompt":"other"}},
            {"t":6,"line":"six","fields":{"prompt":"other"}},
            {"t":7,"line":"seven","fields":{"prompt":"other"}},
            {"t":8,"line":"eight","fields":{"prompt":"other"}},
        ]));
        let check = || {
            // What a client computes from the two field rankings.
            let mut expected: Vec<(String, String, f64)> = Vec::new();
            for selector in [json!({"line_only":true}), json!({"field":"prompt"})] {
                let mut request = json!({"bm25":"sleep","refs_only":true,"limit":60});
                request.as_object_mut().unwrap().extend(selector.as_object().unwrap().clone());
                for (rank, hit) in post("/v1/logs/query", request)["hits"].as_array().unwrap().iter().enumerate() {
                    let (id, t) = (hit["id"].as_str().unwrap(), hit["t"].as_str().unwrap());
                    let gain = 1.0 / (61.0 + rank as f64);
                    match expected.iter_mut().find(|e| e.0 == id) {
                        Some(e) => e.2 += gain,
                        None => expected.push((id.into(), t.into(), gain)),
                    }
                }
            }
            expected.sort_by(|a, b| b.2.total_cmp(&a.2));
            let refs = post("/v1/logs/query", json!({"bm25":"sleep","fuse":fuse,"refs_only":true}));
            let refs = refs["hits"].as_array().unwrap();
            let got: Vec<_> = refs.iter().map(|h| {
                assert_eq!(h.as_object().unwrap().len(), 3);
                (h["id"].as_str().unwrap().to_string(), h["t"].as_str().unwrap().to_string(), h["score"].as_f64().unwrap())
            }).collect();
            assert_eq!(got, expected);
            // Both fields found t=1. Rows 3 and 2 lead one list each and keep the line's order.
            let seconds = |t: &str| t.parse::<i64>().unwrap() / 1_000_000_000;
            assert_eq!(got.iter().map(|h| seconds(&h.1)).collect::<Vec<_>>(), [1, 3, 2, 4]);
            assert_eq!(got[1].2, got[2].2);

            let request = json!({"bm25":"sleep","fuse":fuse,"limit":3,"fuse_depth":2,"passages":{"chars":16,"count":2}});
            let rows = post("/v1/logs/query", request.clone());
            let rows = rows["hits"].as_array().unwrap();
            // Two hits per field leave t=4, third in the line ranking, out of the fusion.
            assert_eq!(rows.iter().map(|h| seconds(h["t"].as_str().unwrap())).collect::<Vec<_>>(), [1, 3, 2]);
            let read = post("/v1/logs/read", json!({"refs": rows.iter().map(|h| json!({"id":h["id"],"t":h["t"]})).collect::<Vec<_>>()}));
            for (hit, source) in rows.iter().zip(read["entries"].as_array().unwrap()) {
                for key in ["id", "t", "line", "labels", "fields"] {
                    assert_eq!(hit[key], source[key]);
                }
            }
            let texts = |hit: &Value, field: usize| hit["passages"][field].as_array().unwrap().iter()
                .map(|p| (p["text"].as_str().unwrap().to_string(), p["score"].as_f64().unwrap() > 0.0)).collect::<Vec<_>>();
            assert_eq!(texts(&rows[0], 0), [("sleep notes on r".into(), true), ("on rest and more".into(), false)]);
            assert_eq!(texts(&rows[0], 1), [("how to sleep".into(), true)]);
            assert_eq!(texts(&rows[1], 0), [("sleep".into(), true)]);
            assert_eq!(texts(&rows[1], 1), []);
            assert_eq!(texts(&rows[2], 0), [("weather report".into(), false)]);
            let mut lean = request;
            lean.as_object_mut().unwrap().extend([("refs_only".to_string(), json!(true)), ("limit".to_string(), json!(4)), ("fuse_depth".to_string(), json!(60))]);
            let lean = post("/v1/logs/query", lean);
            let deep = &lean["hits"][3];
            assert_eq!((seconds(deep["t"].as_str().unwrap()), deep.get("line")), (4, None));
            // Twelve-character steps: "sleep" spans characters 85..90, whole only in the window from 84.
            assert_eq!(texts(deep, 0)[0], (" sleep cycles z ".into(), true));
            got
        };
        let expect = check();
        db.flush_logs("acme").unwrap();
        assert_eq!(expect, check());
        post("/v1/maintain", json!({"now_ns":"1700172800000000000"}));
        assert_eq!(expect, check());
        // A replayed row and a new row in the head join the compacted object without duplicates.
        ingest(json!([{"t":3,"line":"sleep"},{"t":9,"line":"nine","fields":{"prompt":"other"}}]));
        let mixed = check();
        assert_eq!(mixed.iter().map(|h| &h.0).collect::<Vec<_>>(), expect.iter().map(|h| &h.0).collect::<Vec<_>>());
        assert_eq!(expect.len(), 4);
        for bad in [
            json!({"fuse":fuse}),
            json!({"bm25":"x","fuse":[]}),
            json!({"bm25":"x","fuse":[{"field":""}]}),
            json!({"bm25":"x","fuse":[{"line_only":false}]}),
            json!({"bm25":"x","fuse":[{"line_only":true,"field":"prompt"}]}),
            json!({"bm25":"x","fuse":fuse,"line_only":true}),
            json!({"bm25":"x","fuse":fuse,"fuse_depth":0}),
            json!({"bm25":"x","fuse":fuse,"passages":{"chars":8}}),
            json!({"bm25":"x","fuse":fuse,"passages":{"size":64}}),
            json!({"bm25":"x","line_only":true,"passages":{}}),
        ] {
            assert_eq!(call("/v1/logs/query", bad.clone()).status, 400, "{bad}");
        }
        assert_eq!(post("/v1/logs/query", json!({"bm25":"?","fuse":fuse}))["hits"], json!([]));
        drop(db);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn hybrid_semantic_fuse_indexes_vec1_chunks_scores_head_and_returns_passages() {
        use crate::storage::ObjectStore;
        use serde_json::{Value, json};
        let dir = std::env::temp_dir().join(format!("hybrid-sem-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let model_dir = dir.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        // 6 tokens x 8 dims (Matryoshka-truncated to 4 dims); "espress"+"##o" shares direction with "coffee".
        let header = br#"{"embedding.weight":{"dtype":"F32","shape":[6,8],"data_offsets":[0,192]}} "#;
        let mut st = (header.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(header);
        let rows_f32: [[f32; 8]; 6] = [
            [0., 0., 0., 0., 0., 0., 0., 0.], // 0: [UNK]
            [1., 0., 0., 0., 9., 9., 9., 9.], // 1: coffee
            [0.95, 0.05, 0., 0., 0., 0., 0., 0.], // 2: espress
            [0.95, 0.05, 0., 0., 0., 0., 0., 0.], // 3: ##o
            [0., 1., 0., 0., 0., 0., 0., 0.], // 4: latency
            [0., 0., 1., 0., 0., 0., 0., 0.], // 5: noise
        ];
        for row in rows_f32 {
            for v in row {
                st.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(model_dir.join("model.safetensors"), st).unwrap();
        fs::write(
            model_dir.join("tokenizer.json"),
            br###"{"model":{"vocab":{"[UNK]":0,"coffee":1,"espress":2,"##o":3,"latency":4,"noise":5}}}"###,
        )
        .unwrap();

        let weights = Arc::new(crate::text::Model2VecWeights::load_dir_with_dim(&model_dir, Some(4)).unwrap());
        assert_eq!(weights.dim, 4);
        assert_eq!(weights.stride_dim, 8);

        let bucket = MemBucket::new();
        let db = UnifiedDb::new(bucket.clone(), dir.join("vec"), "w", 1 << 20).unwrap();
        let call = |path, body: Value| dispatch(&db, "POST", path, "", "acme", "", body.to_string().as_bytes());
        let post = |path, body: Value| {
            let r = call(path, body);
            assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
            serde_json::from_slice::<Value>(&r.body).unwrap()
        };

        // Semantic query fails cleanly before embedder is configured.
        assert_eq!(
            call("/v1/logs/query", json!({"fuse":[{"field":"prompt","semantic":"coffee"}]})).status,
            400
        );

        db.set_embedder(Some(weights));
        db.logs.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        db.logs.set_ranked_fields(vec!["prompt".into()]);
        db.logs.set_vector_fields(vec!["prompt".into(), "_msg".into()]);
        db.logs.set_vector_chunk_chars(24).unwrap();

        // Row 1: exact lexical + semantic coffee match.
        // Row 2: pure synonym ("espresso" -> WordPiece "espress"+"##o") late in the text, zero lexical match for "coffee".
        // Row 3: unrelated latency row.
        let late_synonym = format!("{} espresso", "noise ".repeat(6));
        post(
            "/v1/logs/ingest",
            json!({"labels":{"agent":"mem"}, "entries":[
                {"t":1, "line":"morning coffee brew", "fields":{"prompt":"coffee"}},
                {"t":2, "line":"general chat", "fields":{"prompt":late_synonym}},
                {"t":3, "line":"high latency alert", "fields":{"prompt":"latency"}}
            ]}),
        );

        let seconds = |t: &str| t.parse::<i64>().unwrap() / 1_000_000_000;
        let check_hybrid = |expect_byov: bool| {
            // Pure semantic query (no top-level bm25) finds both row 1 ("coffee") and row 2 ("espresso").
            let sem = post(
                "/v1/logs/query",
                json!({"fuse":[{"field":"prompt","semantic":"coffee"}], "passages":{"count":1,"chars":24}}),
            );
            let sem_hits = sem["hits"].as_array().unwrap();
            let sem_ts: Vec<i64> = sem_hits.iter().map(|h| seconds(h["t"].as_str().unwrap())).collect();
            assert_eq!(sem_ts, [1, 2], "pure semantic must find both coffee and espresso synonym");
            assert!(
                sem_hits[1]["passages"][0][0]["text"].as_str().unwrap().contains("espresso"),
                "semantic passage must return the late chunk containing espresso"
            );

            // Weighted hybrid BM25 + Semantic: row 1 gets both (1.0/61 + 0.5/61), row 2 gets semantic (0.5/62).
            let hyb = post(
                "/v1/logs/query",
                json!({
                    "bm25": "coffee",
                    "fuse": [
                        {"field": "prompt", "weight": 1.0},
                        {"field": "prompt", "semantic": true, "weight": 0.5}
                    ],
                    "refs_only": true,
                    "passages": {"count": 1, "chars": 24}
                }),
            );
            let hits = hyb["hits"].as_array().unwrap();
            assert_eq!(hits.len(), 2);
            assert_eq!(seconds(hits[0]["t"].as_str().unwrap()), 1);
            assert_eq!(seconds(hits[1]["t"].as_str().unwrap()), 2);
            assert!((hits[0]["score"].as_f64().unwrap() - (1.0 / 61.0 + 0.5 / 61.0)).abs() < 1e-12);
            assert!((hits[1]["score"].as_f64().unwrap() - (0.5 / 62.0)).abs() < 1e-12);
            assert!(hits[1]["passages"][1][0]["text"].as_str().unwrap().contains("espresso"));

            if expect_byov {
                let byov = post(
                    "/v1/logs/query",
                    json!({"fuse":[{"field":"prompt","vector":[1.0, 0.0, 0.0, 0.0]}]}),
                );
                let bts: Vec<i64> = byov["hits"].as_array().unwrap().iter()
                    .map(|h| seconds(h["t"].as_str().unwrap())).collect();
                assert_eq!(bts, [1, 2]);
            }
        };

        // 1. Unflushed head fallback.
        check_hybrid(false);
        // 2. Flushed + compacted into VEC1 object.
        db.flush_logs("acme").unwrap();
        post("/v1/maintain", json!({"now_ns": "1700172800000000000"}));
        let objs = db.logs.engine().list_objects("acme").unwrap();
        assert!(!objs.is_empty());
        let obj_bytes = bucket.get(&objs[0].key).unwrap();
        let insp = log_object::store_view::inspect(&obj_bytes).unwrap();
        assert!(insp.sections.iter().any(|(name, _)| *name == "vector field directory"));
        assert!(insp.sections.iter().any(|(name, _)| *name == "vector field chunks"));
        check_hybrid(true);

        // 3. Mixed compacted VEC1 + fresh unflushed head row.
        post(
            "/v1/logs/ingest",
            json!({"labels":{"agent":"mem"}, "entries":[{"t":4, "line":"head", "fields":{"prompt":"espresso"}}]}),
        );
        let mixed = post(
            "/v1/logs/query",
            json!({"fuse":[{"field":"prompt","semantic":"coffee"}]}),
        );
        let mts: Vec<i64> = mixed["hits"].as_array().unwrap().iter()
            .map(|h| seconds(h["t"].as_str().unwrap())).collect();
        assert!(mts.contains(&1) && mts.contains(&2) && mts.contains(&4));

        // 4. VectorStore namespace semantic upsert + query using the shared embedder.
        post(
            "/v1/namespaces/kb/upsert",
            json!({"upserts":[{"id":"e1","text":"espresso"},{"id":"l1","text":"latency"}]}),
        );
        let ns_hits = post("/v1/namespaces/kb/query", json!({"semantic":"coffee","top_k":1}));
        assert_eq!(ns_hits["rows"][0]["id"], "e1");
        let ns_rank = post("/v1/namespaces/kb/query", json!({"rank_by":["text","Semantic","coffee"],"top_k":1}));
        assert_eq!(ns_rank["rows"][0]["id"], "e1");

        // 5. Validation errors.
        for bad in [
            json!({"fuse":[{"field":"prompt","semantic":true}]}),
            json!({"fuse":[{"field":"prompt","semantic":"coffee","vector":[1.0]}]}),
            json!({"fuse":[{"field":"prompt","semantic":"coffee","weight":0}]}),
            json!({"fuse":[{"field":"prompt","semantic":"coffee","weight":-1.0}]}),
            json!({"fuse":[{"field":"prompt","vector":[]}]}),
            json!({"fuse":[{"field":"prompt","vector":[1.0, 2.0]}]}), // dim mismatch vs 4D VEC1
            json!({"fuse":[{"field":"prompt","semantic":"coffee","extra":1}]}),
        ] {
            assert_eq!(call("/v1/logs/query", bad.clone()).status, 400, "{bad}");
        }

        drop(db);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn ranked_field_references_preserve_order_and_identity_across_compaction() {
        use serde_json::json;
        let dir = std::env::temp_dir().join(format!("field-refs-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        let post = |path, body: serde_json::Value| {
            let body = body.to_string();
            let resp = dispatch(&db, "POST", path, "", "acme", "", body.as_bytes());
            assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
            serde_json::from_slice::<serde_json::Value>(&resp.body).unwrap()
        };
        let request = json!({"bm25":"sleep", "field":"prompt","refs_only":true});
        assert_eq!(
            dispatch(
                &db,
                "POST",
                "/v1/logs/query",
                "",
                "acme",
                "",
                request.to_string().as_bytes()
            )
            .status,
            400
        );
        db.logs
            .set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        db.logs.set_ranked_fields(vec!["prompt".to_string()]);
        post(
            "/v1/logs/ingest",
            json!({"labels":{"agent":"test"},"entries":[
                {"t":1700000000,"line":"zeta","fields":{"prompt":"sleep"}},
                {"t":1700000000,"line":"beta","fields":{"prompt":"sleep"}},
                {"t":1700000001,"line":"sleep"}
            ]}),
        );
        let check = || {
            let refs = post("/v1/logs/query", request.clone())["hits"]
                .as_array()
                .unwrap()
                .clone();
            assert_eq!(refs.len(), 2);
            let rows = post("/v1/logs/query", json!({"bm25":"sleep","field":"prompt"}));
            assert_eq!(rows["hits"][0]["line"], "beta");
            for (r, h) in refs.iter().zip(rows["hits"].as_array().unwrap()) {
                assert_eq!(
                    r,
                    &json!({"id":h["id"],"score":h["score"],"t":h["t"].to_string()})
                );
            }
            let line = post(
                "/v1/logs/query",
                json!({"bm25":"sleep","line_only":true,"refs_only":true}),
            );
            assert_eq!(line["hits"].as_array().unwrap().len(), 1);
            assert_ne!(line["hits"][0]["id"], refs[0]["id"]);
            refs
        };
        let expect = check();
        db.flush_logs("acme").unwrap();
        assert_eq!(expect, check());
        post("/v1/maintain", json!({"now_ns":"1700172800000000000"}));
        assert_eq!(expect, check());
        for bad in [
            json!({"bm25":"x","line_only":true,"field":"x"}),
            json!({"field":"x"}),
            json!({"bm25":"x","refs_only":1}),
            json!({"bm25":"x","field":""}),
        ] {
            assert_eq!(
                dispatch(
                    &db,
                    "POST",
                    "/v1/logs/query",
                    "",
                    "acme",
                    "",
                    bad.to_string().as_bytes()
                )
                .status,
                400
            );
        }
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn native_json_routes_read_back_ingested_signals() {
        use serde_json::json;
        let dir = std::env::temp_dir().join(format!("native-routes-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        let post = |url, body| request_json(&db, "POST", url, body);

        let line = "slow query\0: \"a\"\n\u{1b}";
        let batch = json!({"labels":{"service":"api"},"entries":[{"t":1000,"line":line}],"flush":true}).to_string();
        post("/v1/logs/ingest", &batch);
        assert_eq!(post("/v1/logs/query", r#"{"bm25":"slow"}"#)["hits"][0]["line"], line);
        assert_eq!(post("/v1/logs/query", r#"{"contains":"slow"}"#)["entries"][0]["line"], line);
        for limit in ["-1", "-0.5", "0.5", r#""two""#] {
            let body = format!(r#"{{"bm25":"slow","limit":{limit}}}"#);
            assert_eq!(dispatch(&db, "POST", "/v1/logs/query", "", "default", "", body.as_bytes()).status, 400);
        }
        post("/v1/traces/ingest", r#"{"spans":[{"trace_id":"trace1","span_id":"s1","name":"pay","service":"api","start_ns":1000,"end_ns":50000}],"flush":true}"#);
        assert_eq!(request_json(&db, "GET", "/v1/traces/trace1", "")["span_count"], 1);

        post("/v1/metrics/write", r#"{"series":[{"labels":{"env":"prod"},"samples":[{"t":1000,"v":42}]}],"flush":true}"#);
        post("/v1/metrics?flush=true", r#"{"resourceMetrics":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"billing"}}]},"scopeMetrics":[{"metrics":[{"name":"depth","gauge":{"dataPoints":[{"timeUnixNano":"1700000000000000000","asDouble":17.5}]}}]}]}]}"#);
        assert_eq!(post("/v1/metrics/query", r#"{"match":{"env":"prod"}}"#)["series"], json!([{"samples":[[1000,42]]}]));
        assert_eq!(post("/v1/metrics/query", r#"{"match":{"service.name":"billing"}}"#)["series"], json!([{"samples":[[1700000000000_i64,17.5]]}]));

        assert_eq!(post("/v1/maintain", r#"{"now_ms":90000000}"#)["status"], "maintained");
        let stats = request_json(&db, "GET", "/v1/stats", "");
        assert!(stats["raw_ingested_bytes"].as_u64().unwrap() > 0);
        assert!(stats["stored_object_bytes"].as_u64().unwrap() > 0);
        assert!(stats["compression_ratio"].is_number());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unflushed_text_and_ndjson_writes_survive_restart() {
        let dir = std::env::temp_dir().join(format!("ingest-wal-{}", std::process::id()));
        let open = || UnifiedDb::new_with_wal(MemBucket::new(), dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
        let (db, _) = open();
        request_json(&db, "POST", "/insert/jsonline", r#"{"_time":1000,"_msg":"ndjson hello"}"#);
        request_json(&db, "POST", "/api/v1/write", "requests{method=\"GET\"} 123 5000\n");
        drop(db);

        let (db, replayed) = open();
        assert_eq!(replayed, 2);
        let logs = request_json(&db, "POST", "/v1/logs/query", r#"{"contains":"ndjson hello"}"#);
        assert_eq!(logs["entries"][0]["line"], "ndjson hello");
        let metrics = request_json(&db, "GET", "/api/v1/query_range?query=requests%7Bmethod%3D%22GET%22%7D&start=5&end=5&step=1", "");
        assert_eq!(metrics["data"]["result"][0]["values"], serde_json::json!([[5, "123"]]));
        drop(db);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn byov_ingest_works_across_head_wal_raw_compaction_and_recompaction_with_all_and_line_only() {
        use crate::storage::ObjectStore;
        use serde_json::json;

        let dir = std::env::temp_dir().join(format!("byov-e2e-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let open_db = |bucket: Arc<MemBucket>| {
            let (db, replayed) = UnifiedDb::new_with_wal(
                bucket,
                dir.join("vec"),
                dir.join("wal"),
                "w",
                16 << 20,
            )
            .unwrap();
            db.logs
                .set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
            // Deliberately leave --log-ranked-fields empty AND --embed-model-dir unset!
            (db, replayed)
        };
        let call = |db: &UnifiedDb, path: &str, body: serde_json::Value| {
            let s = body.to_string();
            dispatch(db, "POST", path, "", "ops", "", s.as_bytes())
        };
        let post = |db: &UnifiedDb, path: &str, body: serde_json::Value| {
            let resp = call(db, path, body);
            assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
            serde_json::from_slice::<serde_json::Value>(&resp.body).unwrap()
        };

        let (db, _) = open_db(bucket.clone());
        let doc1_notes = "prefix noise. database connection pool exhausted under load";
        let span_start = doc1_notes.find("database").unwrap();
        let span_len = doc1_notes.len() - span_start;

        // 1. Ingest with BYOV vectors (both whole-field _msg and multi-chunk spans on "notes").
        let ingest1 = json!({
            "labels": {"service": "checkout"},
            "entries": [
                {
                    "t": 1700000000,
                    "line": "checkout timeout after upstream stall",
                    "fields": {"notes": doc1_notes},
                    "vectors": {
                        "_msg": [1.0, 0.0, 0.0, 0.0],
                        "notes": [
                            {"start": 0, "len": span_start, "vector": [0.0, 0.0, 0.0, 1.0]},
                            {"start": span_start, "len": span_len, "vector": [0.0, 1.0, 0.0, 0.0]}
                        ]
                    }
                },
                {
                    "t": 1700000001,
                    "line": "tls handshake certificate expired on ingress",
                    "fields": {"notes": "renew wildcard cert"},
                    "vectors": {
                        "_msg": [0.0, 0.0, 1.0, 0.0],
                        "notes": [0.0, 0.0, 1.0, 0.0]
                    }
                }
            ]
        });
        assert_eq!(post(&db, "/v1/logs/ingest", ingest1)["ingested"], 2);

        let verify_queries = |db: &UnifiedDb, stage: &str| {
            // Hybrid {"all": true} lexical + BYOV vector on _msg.
            let q1 = post(
                db,
                "/v1/logs/query",
                json!({
                    "bm25": "upstream",
                    "fuse": [
                        {"all": true, "weight": 1.0},
                        {"line_only": true, "vector": [1.0, 0.0, 0.0, 0.0], "weight": 1.0}
                    ],
                    "limit": 2,
                    "passages": {"count": 1, "chars": 128}
                }),
            );
            assert_eq!(q1["hits"][0]["line"], "checkout timeout after upstream stall", "{stage}");
            // Verify internal BYOV_COLUMN never leaks into returned fields.
            let fields_obj = q1["hits"][0]["fields"].as_object().unwrap();
            assert!(!fields_obj.contains_key(log_object::vector_index::BYOV_COLUMN), "{stage}");
            assert_eq!(fields_obj.get("notes").and_then(|v| v.as_str()), Some(doc1_notes), "{stage}");

            // Multi-chunk BYOV query on "notes" selects the exact winning chunk span!
            let q2 = post(
                db,
                "/v1/logs/query",
                json!({
                    "fuse": [{"field": "notes", "vector": [0.0, 1.0, 0.0, 0.0]}],
                    "limit": 1,
                    "passages": {"count": 1, "chars": 200}
                }),
            );
            assert_eq!(q2["hits"][0]["line"], "checkout timeout after upstream stall", "{stage}");
            assert_eq!(
                q2["hits"][0]["passages"][0][0]["text"],
                "database connection pool exhausted under load",
                "{stage}"
            );

            // Second doc via BYOV on _msg.
            let q3 = post(
                db,
                "/v1/logs/query",
                json!({
                    "fuse": [{"line_only": true, "vector": [0.0, 0.0, 1.0, 0.0]}],
                    "limit": 1
                }),
            );
            assert_eq!(
                q3["hits"][0]["line"],
                "tls handshake certificate expired on ingress",
                "{stage}"
            );
        };

        // Stage 1: Unflushed head.
        verify_queries(&db, "head");
        drop(db);

        // Stage 2: WAL replay into fresh db.
        let (db, replayed) = open_db(bucket.clone());
        assert_eq!(replayed, 1);
        verify_queries(&db, "wal-replay");

        // Stage 3: Raw flush on disk.
        db.flush_logs("ops").unwrap();
        verify_queries(&db, "raw-disk");

        // Stage 4: Compact to 1d (BYOV_COLUMN moves into VEC1 and is stripped from zform blocks).
        post(&db, "/v1/maintain", json!({"now_ns": "1700172800000000000"}));
        let objs = db.logs.engine().list_objects("ops").unwrap();
        assert_eq!(objs.len(), 1);
        let raw_bytes = bucket.get(&objs[0].key).unwrap();
        let view = log_object::store_view::NativeView::whole(raw_bytes).unwrap();
        let vdir = view.vector_fields().unwrap();
        assert_eq!(vdir.dim, 4);
        assert_eq!(vdir.model_fingerprint, 0);
        assert!(vdir.fields.contains_key(""));
        assert!(vdir.fields.contains_key("notes"));
        assert!(
            !view.has_stored_column(log_object::vector_index::BYOV_COLUMN),
            "compacted zform object must strip BYOV_COLUMN"
        );
        verify_queries(&db, "compacted-vec1");

        // Stage 5: Ingest a second BYOV batch, flush, and re-compact (merges existing VEC1 + new raw BYOV!).
        let ingest2 = json!({
            "labels": {"service": "checkout"},
            "entries": [
                {
                    "t": 1700000005,
                    "line": "disk quota exceeded on journal volume",
                    "vectors": {"_msg": [0.0, 0.0, 0.0, 1.0]}
                }
            ],
            "flush": true
        });
        assert_eq!(post(&db, "/v1/logs/ingest", ingest2)["ingested"], 1);
        post(&db, "/v1/maintain", json!({"now_ns": "1700259200000000000"}));
        verify_queries(&db, "recompacted-vec1");
        let q_new = post(
            &db,
            "/v1/logs/query",
            json!({
                "fuse": [{"line_only": true, "vector": [0.0, 0.0, 0.0, 1.0]}],
                "limit": 1
            }),
        );
        assert_eq!(q_new["hits"][0]["line"], "disk quota exceeded on journal volume");

        // Stage 6: Fieldless object without --log-ranked-fields uses aggregate index for line_only!
        let fieldless = json!({
            "labels": {"service": "sshd"},
            "entries": [
                {"t": 1700000010, "line": "Failed password for invalid user admin"},
                {"t": 1700000011, "line": "Accepted publickey for deploy from 10.0.0.5"}
            ],
            "flush": true
        });
        let resp_fl = dispatch(&db, "POST", "/v1/logs/ingest", "", "fieldless", "", fieldless.to_string().as_bytes());
        assert_eq!(resp_fl.status, 200);
        let resp_m = dispatch(&db, "POST", "/v1/maintain", "", "fieldless", "", br#"{"now_ns":"1700172800000000000"}"#);
        assert_eq!(resp_m.status, 200);
        let fl_objs = db.logs.engine().list_objects("fieldless").unwrap();
        assert_eq!(fl_objs.len(), 1);
        let fl_view = log_object::store_view::NativeView::whole(bucket.get(&fl_objs[0].key).unwrap()).unwrap();
        assert!(fl_view.logical_fields_empty().unwrap(), "fieldless object must certify zero logical fields");
        assert!(fl_view.ranked_fields().unwrap().fields.is_empty(), "no per-field postings without --log-ranked-fields");
        let resp_q = dispatch(
            &db,
            "POST",
            "/v1/logs/query",
            "",
            "fieldless",
            "",
            br#"{"bm25":"invalid user","fuse":[{"line_only":true},{"all":true}],"limit":1}"#,
        );
        assert_eq!(resp_q.status, 200, "{}", String::from_utf8_lossy(&resp_q.body));
        let fl_hits: serde_json::Value = serde_json::from_slice(&resp_q.body).unwrap();
        assert_eq!(fl_hits["hits"][0]["line"], "Failed password for invalid user admin");

        // Stage 7: Validation errors on BYOV ingest and {"all": true}.
        for bad_ingest in [
            json!({"labels":{"s":"a"},"entries":[{"t":1,"line":"hi","vectors":{"_msg":[]}}]}),
            json!({"labels":{"s":"a"},"entries":[{"t":1,"line":"hi","vectors":{"_msg":[{"start":0,"len":99,"vector":[1.0,0.0]}]}}]}),
            json!({"labels":{"s":"a"},"entries":[{"t":1,"line":"hi","vectors":{"_msg":[1.0,0.0]}},{"t":2,"line":"yo","vectors":{"_msg":[1.0,0.0,0.0]}}]}),
            json!({"labels":{"s":"a"},"entries":[{"t":1,"line":"hi","vectors":{"_msg":[{"start":0,"vector":[1.0,0.0]}]}}]}),
        ] {
            assert_eq!(call(&db, "/v1/logs/ingest", bad_ingest.clone()).status, 400, "{bad_ingest}");
        }
        for bad_query in [
            json!({"bm25":"x","fuse":[{"all":true,"line_only":true}]}),
            json!({"fuse":[{"all":true,"vector":[1.0,0.0,0.0,0.0]}]}),
            json!({"bm25":"x","fuse":[{"all":true,"semantic":true}]}),
        ] {
            assert_eq!(call(&db, "/v1/logs/query", bad_query.clone()).status, 400, "{bad_query}");
        }

        drop(db);
        let _ = fs::remove_dir_all(dir);
    }
}
