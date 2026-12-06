//! Protobuf push bodies: Loki `logproto.PushRequest` (snappy block) and OTLP/HTTP
//! `ExportTraceServiceRequest`. Each decodes to the rows its JSON route stores.

use crate::logs::{FieldsBuilder, LogEntry, StreamData};
use crate::remote_write::{Field, MAX_DECODED, Pb, exhausted_status, snappy_decode_budgeted};
use crate::resources::Budget;
use crate::server::Resp;
use crate::db::UnifiedDb;
use crate::traces::{Span, SpanEvent, SpanKind, SpanLink, StatusCode};
use std::sync::Arc;

type Failure = (u16, String);

fn media(content_type: &str) -> &str {
    content_type.split(';').next().unwrap_or("").trim()
}

fn is_protobuf(content_type: &str) -> bool {
    let m = media(content_type);
    m.eq_ignore_ascii_case("application/x-protobuf") || m.eq_ignore_ascii_case("application/protobuf")
}

/// Loki reads every non-JSON push as protobuf; a JSON body sent without a JSON type stays JSON
/// so untyped clients of the JSON route keep working.
fn loki_protobuf(content_type: &str, body: &[u8]) -> bool {
    !media(content_type).eq_ignore_ascii_case("application/json")
        && (is_protobuf(content_type) || body.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{'))
}

/// The response to a protobuf push, or None when the request belongs to the JSON routes.
/// `raw` is `body` as it arrived, before any gzip decoding.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route(db: &UnifiedDb, method: &str, path: &str, query_str: &str, tenant: &str, content_type: &str,
    body: &[u8], raw: &[u8], budget: &Arc<Budget>) -> Option<Resp> {
    if method != "POST" { return None; }
    let flush = query_str.contains("flush=true") || query_str.contains("flush=1");
    let result = match path {
        "/loki/api/v1/push" if loki_protobuf(content_type, body) => push_loki(db, tenant, body, budget, flush)
            .map(|()| Resp { content_type: "text/plain", ..Resp::json(204, String::new()) }),
        // An empty body is an encoded empty ExportTraceServiceResponse.
        "/v1/traces" if is_protobuf(content_type) => push_traces(db, tenant, body, raw, flush)
            .map(|()| Resp { content_type: "application/x-protobuf", ..Resp::json(200, String::new()) }),
        _ => return None,
    };
    Some(result.unwrap_or_else(|(status, e)| Resp::json(status, format!("{{\"error\":{e:?}}}"))))
}

fn bad(e: String) -> Failure { (exhausted_status(&e).unwrap_or(400), e) }
/// Store failures are retryable, unlike bad input.
fn failed(e: impl ToString) -> Failure { let e = e.to_string(); (exhausted_status(&e).unwrap_or(500), e) }

/// Starts a log WAL record holding a Loki push body as it arrived.
pub(crate) const LOKI_WAL_MAGIC: &[u8] = b"TLP1";

pub(crate) fn is_loki_wal_record(payload: &[u8]) -> bool { payload.starts_with(LOKI_WAL_MAGIC) }

/// The rows of a Loki push body's WAL record.
pub(crate) fn replay_loki(payload: &[u8], memory: &Arc<Budget>) -> Result<(Vec<StreamData>, crate::resources::Reservation), String> {
    let (raw, charge) = snappy_decode_budgeted(&payload[LOKI_WAL_MAGIC.len()..], MAX_DECODED, memory)?;
    Ok((loki_streams(&raw)?, charge))
}

fn push_loki(db: &UnifiedDb, tenant: &str, body: &[u8], budget: &Arc<Budget>, flush: bool) -> Result<(), Failure> {
    let (raw, _charge) = snappy_decode_budgeted(body, MAX_DECODED, budget).map_err(bad)?;
    let streams = loki_streams(&raw).map_err(bad)?;
    drop(raw);
    db.append_loki_push(tenant, streams, body).map_err(failed)?;
    if flush { db.flush_logs(tenant).map_err(failed)?; }
    Ok(())
}

/// Starts a traces WAL record holding an OTLP protobuf export body as it arrived, gzipped or not.
pub(crate) const OTLP_WAL_MAGIC: &[u8] = b"TTP1";

pub(crate) fn is_otlp_wal_record(payload: &[u8]) -> bool { payload.starts_with(OTLP_WAL_MAGIC) }

/// The spans of an OTLP export body's WAL record. A protobuf message never starts with the gzip magic.
pub(crate) fn replay_otlp(payload: &[u8], memory: &Arc<Budget>) -> Result<Vec<Span>, String> {
    let body = &payload[OTLP_WAL_MAGIC.len()..];
    if !body.starts_with(&[0x1f, 0x8b]) { return otlp_spans(body); }
    otlp_spans(&crate::server::gunzip_budgeted(body, memory.clone())?)
}

fn push_traces(db: &UnifiedDb, tenant: &str, body: &[u8], raw: &[u8], flush: bool) -> Result<(), Failure> {
    let spans = otlp_spans(body).map_err(bad)?;
    if !spans.is_empty() { db.append_otlp_push(tenant, &spans, raw).map_err(failed)?; }
    if flush { db.flush_traces(tenant).map_err(failed)?; }
    Ok(())
}

/// Calls `f` with each length-delimited field `num` of message `b`.
fn each<'a>(b: &'a [u8], num: u64, mut f: impl FnMut(&'a [u8]) -> Result<(), String>) -> Result<(), String> {
    let mut pb = Pb::new(b);
    while let Some((n, field)) = pb.next()? {
        if let (true, Field::Bytes(v)) = (n == num, field) { f(v)?; }
    }
    Ok(())
}

/// `from_utf8` checks ASCII a word at a time; the lossy scan goes byte by byte.
fn lossy(b: &[u8]) -> std::borrow::Cow<'_, str> {
    std::str::from_utf8(b).map_or_else(|_| String::from_utf8_lossy(b), Into::into)
}

fn text(b: &[u8]) -> String {
    lossy(b).into_owned()
}

fn loki_streams(raw: &[u8]) -> Result<Vec<StreamData>, String> {
    let mut streams = Vec::new();
    each(raw, 1, |stream| {
        let (mut labels, mut entries) = (Vec::new(), Vec::new());
        let mut pb = Pb::new(stream);
        while let Some((num, field)) = pb.next()? {
            match (num, field) {
                (1, Field::Bytes(b)) => labels = parse_labels(b)?,
                (2, Field::Bytes(b)) => entries.push(loki_entry(b)?),
                _ => {}
            }
        }
        if !entries.is_empty() { streams.push(StreamData { labels, entries }); }
        Ok(())
    })?;
    Ok(streams)
}

fn loki_entry(b: &[u8]) -> Result<LogEntry, String> {
    let (mut t, mut line, mut fields) = (0i64, String::new(), FieldsBuilder::default());
    let mut pb = Pb::new(b);
    while let Some((num, field)) = pb.next()? {
        match (num, field) {
            (1, Field::Bytes(ts)) => {
                let (mut secs, mut nanos) = (0i64, 0i64);
                let mut pb = Pb::new(ts);
                while let Some((num, field)) = pb.next()? {
                    match (num, field) {
                        (1, Field::Varint(v)) => secs = v as i64,
                        (2, Field::Varint(v)) => nanos = i64::from(v as i32),
                        _ => {}
                    }
                }
                t = secs.saturating_mul(1_000_000_000).saturating_add(nanos);
            }
            (2, Field::Bytes(s)) => line = text(s),
            (3, Field::Bytes(pair)) => {
                let (mut name, mut value) = (&[][..], &[][..]);
                let mut pb = Pb::new(pair);
                while let Some((num, field)) = pb.next()? {
                    match (num, field) {
                        (1, Field::Bytes(s)) => name = s,
                        (2, Field::Bytes(s)) => value = s,
                        _ => {}
                    }
                }
                fields.push(&lossy(name), &lossy(value));
            }
            _ => {}
        }
    }
    Ok(LogEntry { t, line, fields: fields.finish().0 })
}

/// Parses the label text Loki clients send: `{name="value", ...}` with Go-quoted values.
fn parse_labels(b: &[u8]) -> Result<Vec<(String, String)>, String> {
    let s = std::str::from_utf8(b).map_err(|_| "stream labels are not UTF-8".to_string())?.trim();
    let bad = || format!("invalid stream labels {s:?}");
    let mut out = Vec::new();
    if s.is_empty() { return Ok(out); }
    let mut rest = s.strip_prefix('{').and_then(|r| r.strip_suffix('}')).ok_or_else(bad)?.trim_start();
    while !rest.is_empty() {
        let (name, after) = rest.split_once('=').ok_or_else(bad)?;
        let name = name.trim_end();
        if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') { return Err(bad()); }
        let after = after.trim_start().strip_prefix('"').ok_or_else(bad)?;
        let (value, n) = unquote(after).ok_or_else(bad)?;
        out.push((name.to_string(), value));
        let tail = after[n..].trim_start();
        rest = match tail.strip_prefix(',') {
            Some(r) => r.trim_start(),
            None if tail.is_empty() => tail,
            None => return Err(bad()),
        };
    }
    Ok(out)
}

/// Decodes a Go-quoted string body up to its closing quote; returns it and the bytes consumed.
fn unquote(s: &str) -> Option<(String, usize)> {
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Some((out, i + 1)),
            '\\' => {
                let (_, e) = chars.next()?;
                out.push(match e {
                    'n' => '\n', 't' => '\t', 'r' => '\r', 'a' => '\x07', 'b' => '\x08', 'f' => '\x0c', 'v' => '\x0b',
                    '\\' | '"' | '\'' => e,
                    'x' | 'u' | 'U' => {
                        let n = match e { 'x' => 2, 'u' => 4, _ => 8 };
                        let v = u32::from_str_radix(s.get(i + 2..i + 2 + n)?, 16).ok()?;
                        for _ in 0..n { chars.next(); }
                        // `\x` above 0x7f escapes one byte of invalid UTF-8.
                        char::from_u32(v).filter(|_| e != 'x' || v < 0x80).unwrap_or('\u{fffd}')
                    }
                    _ => return None,
                });
            }
            c => out.push(c),
        }
    }
    None
}

fn hex(b: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(b.len() * 2);
    for &x in b {
        out.push(DIGITS[(x >> 4) as usize] as char);
        out.push(DIGITS[(x & 15) as usize] as char);
    }
    out
}

/// Out-of-range times read as 0, as the JSON route's integer parse does.
fn ns(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(0)
}

fn otlp_spans(body: &[u8]) -> Result<Vec<Span>, String> {
    let mut spans = Vec::new();
    each(body, 1, |rs| {
        let mut resource = Vec::new();
        each(rs, 1, |r| each(r, 1, |kv| key_value(&mut resource, kv)))?;
        each(rs, 2, |ss| {
            let mut scope = String::new();
            each(ss, 1, |s| each(s, 1, |name| { scope = text(name); Ok(()) }))?;
            each(ss, 2, |sp| { spans.push(span(sp, &scope, &resource)?); Ok(()) })
        })
    })?;
    Ok(spans)
}

/// Text forms match the JSON route: arrays, kvlists and bytes read as empty.
fn key_value(out: &mut Vec<(String, String)>, b: &[u8]) -> Result<(), String> {
    let (mut key, mut value) = (&[][..], None);
    let mut pb = Pb::new(b);
    while let Some((num, field)) = pb.next()? {
        match (num, field) {
            (1, Field::Bytes(s)) => key = s,
            (2, Field::Bytes(v)) => value = Some(v),
            _ => {}
        }
    }
    let Some(value) = value.filter(|_| !key.is_empty()) else { return Ok(()) };
    let mut text_value = String::new();
    let mut pb = Pb::new(value);
    while let Some((num, field)) = pb.next()? {
        text_value = match (num, field) {
            (1, Field::Bytes(s)) => text(s),
            (2, Field::Varint(v)) => (v != 0).to_string(),
            (3, Field::Varint(v)) => (v as i64).to_string(),
            (4, Field::Fixed64(v)) => f64::from_bits(v).to_string(),
            _ => String::new(),
        };
    }
    out.push((text(key), text_value));
    Ok(())
}

fn span(b: &[u8], scope: &str, resource: &[(String, String)]) -> Result<Span, String> {
    let mut s = Span {
        trace_id: String::new(), span_id: String::new(), parent_span_id: String::new(), name: String::new(),
        kind: SpanKind::Unspecified, start_ns: 0, end_ns: 0, status: StatusCode::Unset, status_message: String::new(),
        scope: scope.to_string(), resource: resource.to_vec(), attributes: Vec::new(), events: Vec::new(), links: Vec::new(),
    };
    let mut pb = Pb::new(b);
    while let Some((num, field)) = pb.next()? {
        match (num, field) {
            (1, Field::Bytes(v)) => s.trace_id = hex(v),
            (2, Field::Bytes(v)) => s.span_id = hex(v),
            (4, Field::Bytes(v)) => s.parent_span_id = hex(v),
            (5, Field::Bytes(v)) => s.name = text(v),
            (6, Field::Varint(v)) => s.kind = SpanKind::from_otlp(v as i64),
            (7, Field::Fixed64(v)) => s.start_ns = ns(v),
            (8, Field::Fixed64(v)) => s.end_ns = ns(v),
            (9, Field::Bytes(v)) => key_value(&mut s.attributes, v)?,
            (11, Field::Bytes(v)) => {
                let mut e = SpanEvent { time_ns: 0, name: String::new(), attributes: Vec::new() };
                let mut pb = Pb::new(v);
                while let Some((num, field)) = pb.next()? {
                    match (num, field) {
                        (1, Field::Fixed64(t)) => e.time_ns = ns(t),
                        (2, Field::Bytes(n)) => e.name = text(n),
                        (3, Field::Bytes(kv)) => key_value(&mut e.attributes, kv)?,
                        _ => {}
                    }
                }
                s.events.push(e);
            }
            (13, Field::Bytes(v)) => {
                let mut l = SpanLink { trace_id: String::new(), span_id: String::new(), attributes: Vec::new() };
                let mut pb = Pb::new(v);
                while let Some((num, field)) = pb.next()? {
                    match (num, field) {
                        (1, Field::Bytes(id)) => l.trace_id = hex(id),
                        (2, Field::Bytes(id)) => l.span_id = hex(id),
                        (4, Field::Bytes(kv)) => key_value(&mut l.attributes, kv)?,
                        _ => {}
                    }
                }
                s.links.push(l);
            }
            (15, Field::Bytes(v)) => {
                let mut pb = Pb::new(v);
                while let Some((num, field)) = pb.next()? {
                    match (num, field) {
                        (2, Field::Bytes(m)) => s.status_message = text(m),
                        (3, Field::Varint(c)) => s.status = StatusCode::from_otlp(c as i64),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    s.end_ns = s.end_ns.max(s.start_ns);
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::dispatch;
    use crate::storage::MemBucket;
    use crate::varint::append_uvarint as varint;

    const TA: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
    const TB: &str = "0000000000000000a1b2c3d4e5f60718";
    const T0: i64 = 1_700_000_000_000_000_000;

    fn bytes(out: &mut Vec<u8>, num: u64, b: &[u8]) { varint(out, num << 3 | 2); varint(out, b.len() as u64); out.extend_from_slice(b); }
    fn uint(out: &mut Vec<u8>, num: u64, v: u64) { varint(out, num << 3); varint(out, v); }
    fn fixed(out: &mut Vec<u8>, num: u64, v: u64) { varint(out, num << 3 | 1); out.extend_from_slice(&v.to_le_bytes()); }
    fn msg(f: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> { let mut m = Vec::new(); f(&mut m); m }
    fn id(h: &str) -> Vec<u8> { (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect() }
    /// Literal-only snappy block.
    fn snappy(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(&mut out, raw.len() as u64);
        for chunk in raw.chunks(256) {
            out.extend_from_slice(&[60 << 2, (chunk.len() - 1) as u8]);
            out.extend_from_slice(chunk);
        }
        out
    }

    fn db(name: &str) -> (UnifiedDb, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("pikatel_ingest_pb_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        (UnifiedDb::new(MemBucket::new(), &dir, "w", 8 << 20).unwrap(), dir)
    }
    fn budget() -> Arc<Budget> { Budget::new(64 << 20) }
    fn post(db: &UnifiedDb, path: &str, query: &str, tenant: &str, content_type: &str, body: &[u8]) -> Resp {
        route(db, "POST", path, query, tenant, content_type, body, body, &budget()).expect("protobuf route")
    }

    fn push_request() -> Vec<u8> {
        let entry = |secs: u64, nanos: u64, line: &str, meta: &[(&str, &str)]| msg(|e| {
            bytes(e, 1, &msg(|t| { uint(t, 1, secs); uint(t, 2, nanos) }));
            bytes(e, 2, line.as_bytes());
            for (k, v) in meta { bytes(e, 3, &msg(|p| { bytes(p, 1, k.as_bytes()); bytes(p, 2, v.as_bytes()) })); }
        });
        msg(|r| {
            bytes(r, 1, &msg(|s| {
                bytes(s, 1, br#"{app="api", env="prod"}"#);
                bytes(s, 2, &entry(1_700_000_000, 5, "GET /a ok", &[]));
                bytes(s, 2, &entry(1_700_000_010, 0, "GET /b timeout", &[("trace_id", "abc")]));
                uint(s, 3, 42);
            }));
            bytes(r, 1, &msg(|s| {
                bytes(s, 1, concat!(r#"{app="web",path="a\"b\\c\nd\"#, r#"u00e9"}"#).as_bytes());
                bytes(s, 2, &entry(1_700_000_020, 7, "héllo", &[]));
            }));
        })
    }
    const PUSH_JSON: &str = r#"{"streams":[
        {"stream":{"app":"api","env":"prod"},"values":[["1700000000000000005","GET /a ok"],["1700000010000000000","GET /b timeout",{"trace_id":"abc"}]]},
        {"stream":{"app":"web","path":"a\"b\\c\ndé"},"values":[["1700000020000000007","héllo"]]}]}"#;

    #[test]
    fn loki_protobuf_push_matches_json() {
        let (db, dir) = db("loki");
        let json = dispatch(&db, "POST", "/loki/api/v1/push", "", "json", "", PUSH_JSON.as_bytes());
        assert_eq!((json.status, json.body.as_slice()), (200, &br#"{"status":"ok","ingested":3}"#[..]));
        let pb = post(&db, "/loki/api/v1/push", "", "pb", "application/x-protobuf", &snappy(&push_request()));
        assert_eq!((pb.status, pb.body.len()), (204, 0), "{}", String::from_utf8_lossy(&pb.body));
        let streams = |tenant| {
            let mut s = db.logs.head_streams(tenant, &crate::logs::LogQuery::default());
            s.sort_by(|a, b| a.labels.cmp(&b.labels));
            s
        };
        assert_eq!(streams("pb"), streams("json"));
        let pb_streams = streams("pb");
        assert_eq!(pb_streams[1].labels[1], ("path".into(), "a\"b\\c\nd\u{e9}".into()));
        assert_eq!((pb_streams[0].entries[0].t, pb_streams[0].entries[1].fields.get("trace_id")), (1_700_000_000_000_000_005, Some("abc")));
        db.flush_logs("json").unwrap();
        db.flush_logs("pb").unwrap();
        let query = |tenant| dispatch(&db, "GET", "/loki/api/v1/query_range",
            "query=%7Bapp%3D~%22.%2B%22%7D&start=1699999999&end=1700000100&direction=forward", tenant, "", b"").body;
        let (a, b) = (query("json"), query("pb"));
        assert!(String::from_utf8_lossy(&a).contains("GET /b timeout"), "{}", String::from_utf8_lossy(&a));
        assert_eq!(String::from_utf8_lossy(&b), String::from_utf8_lossy(&a));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn wal_keeps_loki_push_bodies_and_replays_their_rows() {
        let dir = std::env::temp_dir().join(format!("pikatel_ingest_pb_wal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let open = || UnifiedDb::new_with_wal(MemBucket::new(), dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
        let body = snappy(&push_request());
        let heads = |db: &UnifiedDb| db.logs.head_streams("t", &crate::logs::LogQuery::default());
        let want = {
            let (db, _) = open();
            assert_eq!(post(&db, "/loki/api/v1/push", "", "t", "application/x-protobuf", &body).status, 204);
            let mut records = 0;
            db.wal().unwrap().replay(|_, _, payload| {
                assert_eq!(payload, [LOKI_WAL_MAGIC, &body].concat());
                records += 1;
                Ok(())
            }).unwrap();
            assert_eq!(records, 1);
            heads(&db)
        };
        let (db, replayed) = open();
        assert_eq!((replayed, heads(&db)), (1, want));
        drop(db);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn kv(out: &mut Vec<u8>, num: u64, key: &str, value: impl FnOnce(&mut Vec<u8>)) {
        bytes(out, num, &msg(|k| { bytes(k, 1, key.as_bytes()); bytes(k, 2, &msg(value)) }));
    }

    fn export_request() -> Vec<u8> {
        let resource = |r: &mut Vec<u8>, service: &str| bytes(r, 1, &msg(|res| {
            kv(res, 1, "service.name", |v| bytes(v, 1, service.as_bytes()));
            kv(res, 1, "host.cpus", |v| uint(v, 3, 8));
        }));
        msg(|req| {
            bytes(req, 1, &msg(|rs| {
                resource(rs, "frontend");
                bytes(rs, 2, &msg(|ss| {
                    bytes(ss, 1, &msg(|s| bytes(s, 1, b"lib")));
                    bytes(ss, 2, &msg(|sp| {
                        bytes(sp, 1, &id(TA));
                        bytes(sp, 2, &id("00f067aa0ba902b7"));
                        bytes(sp, 3, b"vendor=x");
                        bytes(sp, 5, b"GET /checkout");
                        uint(sp, 6, 2);
                        fixed(sp, 7, T0 as u64);
                        fixed(sp, 8, (T0 + 120_000_000) as u64);
                        kv(sp, 9, "http.method", |v| bytes(v, 1, b"GET"));
                        kv(sp, 9, "http.status_code", |v| uint(v, 3, 500));
                        kv(sp, 9, "ratio", |v| fixed(v, 4, 0.25f64.to_bits()));
                        kv(sp, 9, "cached", |v| uint(v, 2, 1));
                        kv(sp, 9, "neg", |v| uint(v, 3, -3i64 as u64));
                        kv(sp, 9, "list", |v| bytes(v, 5, &msg(|a| bytes(a, 1, &msg(|x| bytes(x, 1, b"x"))))));
                        bytes(sp, 11, &msg(|e| {
                            fixed(e, 1, (T0 + 123) as u64);
                            bytes(e, 2, "exception\nλ".as_bytes());
                            kv(e, 3, "message", |v| bytes(v, 1, b"a\"b"));
                        }));
                        bytes(sp, 13, &msg(|l| {
                            bytes(l, 1, &id(TB));
                            bytes(l, 2, &id("0102030405060708"));
                            kv(l, 4, "attempt", |v| uint(v, 3, 7));
                        }));
                        bytes(sp, 15, &msg(|st| { bytes(st, 2, b"boom"); uint(st, 3, 2) }));
                    }));
                }));
            }));
            bytes(req, 1, &msg(|rs| {
                resource(rs, "payments");
                bytes(rs, 2, &msg(|ss| bytes(ss, 2, &msg(|sp| {
                    bytes(sp, 1, &id(TA));
                    bytes(sp, 2, &id("1111111111111111"));
                    bytes(sp, 4, &id("00f067aa0ba902b7"));
                    bytes(sp, 5, b"charge");
                    uint(sp, 6, 3);
                    fixed(sp, 7, (T0 + 10_000_000) as u64);
                    fixed(sp, 8, (T0 + 40_000_000) as u64);
                    bytes(sp, 15, &msg(|st| uint(st, 3, 1)));
                }))));
            }));
        })
    }

    fn export_json() -> String {
        let res = |service: &str| format!(r#""resource":{{"attributes":[{{"key":"service.name","value":{{"stringValue":"{service}"}}}},{{"key":"host.cpus","value":{{"intValue":"8"}}}}]}}"#);
        format!(r#"{{"resourceSpans":[
            {{{},"scopeSpans":[{{"scope":{{"name":"lib"}},"spans":[{{"traceId":"{TA}","spanId":"00f067aa0ba902b7","traceState":"vendor=x","name":"GET /checkout","kind":2,
              "startTimeUnixNano":"{}","endTimeUnixNano":"{}",
              "attributes":[{{"key":"http.method","value":{{"stringValue":"GET"}}}},{{"key":"http.status_code","value":{{"intValue":"500"}}}},
                {{"key":"ratio","value":{{"doubleValue":0.25}}}},{{"key":"cached","value":{{"boolValue":true}}}},{{"key":"neg","value":{{"intValue":"-3"}}}},
                {{"key":"list","value":{{"arrayValue":{{"values":[{{"stringValue":"x"}}]}}}}}}],
              "events":[{{"timeUnixNano":"{}","name":"exception\nλ","attributes":[{{"key":"message","value":{{"stringValue":"a\"b"}}}}]}}],
              "links":[{{"traceId":"{TB}","spanId":"0102030405060708","attributes":[{{"key":"attempt","value":{{"intValue":"7"}}}}]}}],
              "status":{{"code":2,"message":"boom"}}}}]}}]}},
            {{{},"scopeSpans":[{{"spans":[{{"traceId":"{TA}","spanId":"1111111111111111","parentSpanId":"00f067aa0ba902b7","name":"charge","kind":3,
              "startTimeUnixNano":"{}","endTimeUnixNano":"{}","status":{{"code":1}}}}]}}]}}]}}"#,
            res("frontend"), T0, T0 + 120_000_000, T0 + 123, res("payments"), T0 + 10_000_000, T0 + 40_000_000)
    }

    #[test]
    fn otlp_protobuf_traces_match_json() {
        let (db, dir) = db("traces");
        let json = dispatch(&db, "POST", "/v1/traces", "", "json", "", export_json().as_bytes());
        assert_eq!(json.status, 200, "{}", String::from_utf8_lossy(&json.body));
        let pb = post(&db, "/v1/traces", "", "pb", "application/x-protobuf", &export_request());
        assert_eq!((pb.status, pb.content_type, pb.body.len()), (200, "application/x-protobuf", 0), "{}", String::from_utf8_lossy(&pb.body));
        let trace = |tenant| db.traces.find_trace(tenant, TA).unwrap().unwrap();
        assert_eq!(trace("pb"), trace("json"));
        let root = trace("pb").spans.into_iter().find(|s| s.parent_span_id.is_empty()).unwrap();
        let attrs: std::collections::BTreeMap<_, _> = root.attributes.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(attrs.into_iter().collect::<Vec<_>>(), [("cached", "true"), ("http.method", "GET"), ("http.status_code", "500"),
            ("list", ""), ("neg", "-3"), ("ratio", "0.25")]);
        assert_eq!((root.events.len(), root.links[0].trace_id.as_str()), (1, TB));
        let get = |tenant, path: &str, query: &str| {
            let r = dispatch(&db, "GET", path, query, tenant, "", b"");
            assert_eq!(r.status, 200, "{path}: {}", String::from_utf8_lossy(&r.body));
            String::from_utf8(r.body).unwrap()
        };
        let by_id = format!("/api/traces/{TA}");
        assert_eq!(get("pb", &by_id, ""), get("json", &by_id, ""));
        let q = r#"q={ resource.service.name = "frontend" && span.http.status_code = 500 && status = error }&start=1699999999&end=1700000100"#
            .replace(' ', "%20").replace('"', "%22").replace('{', "%7B").replace('}', "%7D").replace('&', "%26").replace("%26start", "&start").replace("%26end", "&end");
        let search = get("pb", "/api/search", &q);
        assert!(search.contains(TA), "{search}");
        assert_eq!(search, get("json", "/api/search", &q));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// gzip member holding one stored deflate block.
    fn gzip(raw: &[u8]) -> Vec<u8> {
        unsafe extern "C" { fn crc32(crc: std::ffi::c_ulong, buf: *const u8, len: u32) -> std::ffi::c_ulong; }
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 1];
        let n = raw.len() as u16;
        gz.extend_from_slice(&n.to_le_bytes());
        gz.extend_from_slice(&(!n).to_le_bytes());
        gz.extend_from_slice(raw);
        gz.extend_from_slice(&(unsafe { crc32(0, raw.as_ptr(), raw.len() as u32) } as u32).to_le_bytes());
        gz.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        gz
    }

    #[test]
    fn wal_keeps_otlp_push_bodies_and_replays_their_spans() {
        let dir = std::env::temp_dir().join(format!("pikatel_ingest_pb_otlp_wal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let open = || UnifiedDb::new_with_wal(MemBucket::new(), dir.join("vec"), dir.join("wal"), "w", 1 << 20).unwrap();
        let (body, gz) = (export_request(), gzip(&export_request()));
        let heads = |db: &UnifiedDb, tenant| db.traces.logs_store().head_streams(tenant, &crate::logs::LogQuery::default());
        let want = {
            let (db, _) = open();
            for (tenant, raw) in [("t", &body), ("g", &gz)] {
                let r = route(&db, "POST", "/v1/traces", "", tenant, "application/x-protobuf", &body, raw, &budget()).unwrap();
                assert_eq!(r.status, 200);
            }
            let mut records = Vec::new();
            db.wal().unwrap().replay(|_, _, payload| { records.push(payload.to_vec()); Ok(()) }).unwrap();
            assert_eq!(records, [[OTLP_WAL_MAGIC, &body].concat(), [OTLP_WAL_MAGIC, &gz].concat()]);
            assert_eq!(heads(&db, "t"), heads(&db, "g"));
            heads(&db, "t")
        };
        let (db, replayed) = open();
        assert_eq!((replayed, heads(&db, "t"), heads(&db, "g")), (2, want.clone(), want));
        assert_eq!(db.traces.find_trace("g", TA).unwrap().unwrap().spans.len(), 2);
        drop(db);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn malformed_protobuf_bodies_are_rejected() {
        let (db, dir) = db("malformed");
        let loki = |body: &[u8]| post(&db, "/loki/api/v1/push", "", "t", "application/x-protobuf", body).status;
        assert_eq!(loki(b"\xff\xff\xff\xff\xff\xff"), 400, "not snappy");
        assert_eq!(loki(&snappy(&[0x0a, 0x05, 0x0a])), 400, "truncated message");
        for labels in [&br#"{app=api}"#[..], br#"app="a""#, br#"{app="a" env="b"}"#, br#"{a-b="c"}"#, br#"{app="a\q"}"#, br#"{app="a}"#] {
            let req = msg(|r| bytes(r, 1, &msg(|s| { bytes(s, 1, labels); bytes(s, 2, &msg(|e| bytes(e, 2, b"x"))) })));
            assert_eq!(loki(&snappy(&req)), 400, "{}", String::from_utf8_lossy(labels));
        }
        let traces = post(&db, "/v1/traces", "", "t", "application/x-protobuf", &[0x0a, 0x10, 0x0a]);
        assert_eq!(traces.status, 400);
        assert!(db.logs.head_streams("t", &crate::logs::LogQuery::default()).is_empty());
        // Untyped JSON stays on the JSON route; protobuf types never reach it.
        assert!(route(&db, "POST", "/loki/api/v1/push", "", "t", "", br#" {"streams":[]}"#, b"", &budget()).is_none());
        assert!(route(&db, "POST", "/v1/traces", "", "t", "application/json", b"{}", b"{}", &budget()).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn http_routes_by_content_type_and_gunzips_traces() {
        use std::io::{Read, Write};
        let (db, dir) = db("http");
        let db = Arc::new(db);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = Arc::clone(&db);
        let worker = std::thread::spawn(move || crate::server::HttpServer::new(server).serve_listener(listener, Some(3)).unwrap());
        let send = |path: &str, headers: &str, body: &[u8]| {
            let mut socket = std::net::TcpStream::connect(addr).unwrap();
            socket.set_read_timeout(Some(std::time::Duration::from_millis(500))).unwrap();
            let mut req = format!("POST {path} HTTP/1.1\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()).into_bytes();
            req.extend_from_slice(body);
            socket.write_all(&req).unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            response
        };
        let r = send("/loki/api/v1/push", "Content-Type: application/x-protobuf\r\n", &snappy(&push_request()));
        assert!(r.starts_with("HTTP/1.1 204"), "{r}");
        let r = send("/loki/api/v1/push", "", PUSH_JSON.as_bytes());
        assert!(r.starts_with("HTTP/1.1 200") && r.ends_with(r#"{"status":"ok","ingested":3}"#), "{r}");
        let r = send("/v1/traces", "Content-Type: application/x-protobuf\r\nContent-Encoding: gzip\r\n", &gzip(&export_request()));
        assert!(r.starts_with("HTTP/1.1 200") && r.contains("Content-Type: application/x-protobuf\r\nContent-Length: 0\r\n"), "{r}");
        worker.join().unwrap();
        assert_eq!(db.traces.find_trace("default", TA).unwrap().unwrap().spans.len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }
}
