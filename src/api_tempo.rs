//! Grafana-compatible read APIs: the Tempo HTTP API (trace by id, search with a TraceQL subset,
//! tag discovery) and the Prometheus metadata endpoints (labels, label values, series).
//!
//! Span storage mirrors OTLP ingest: resource attributes are stream labels, span attributes are
//! `.`-prefixed fields, intrinsics are the `traces::F_*` fields, the span name is the entry line.

use crate::otlp::{push_js, push_kvs};
use crate::logs::{LogEntry, LogQuery, NumCmpOp, StreamData};
use crate::metrics::{LabelMatcher, Labels, labels_key};
use crate::server::{Body, BodySink, Resp, parse_form_params, parse_prom_timestamp_ms, parse_promql_selector, url_decode_str};
use crate::db::UnifiedDb;
use crate::traces::{
    ATTR_PREFIX, F_DURATION, F_KIND, F_STATUS, F_TRACE_ID, MatchedSpan, MatchedSpans, Span, StatusCode, Trace, TraceSummary,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

const TEMPO_BUILDINFO: &str = r#"{"version":"2.6.0","revision":"pikatel","branch":"","buildUser":"","buildDate":"","goVersion":""}"#;
const PROM_BUILDINFO: &str = r#"{"version":"2.53.0","revision":"pikatel","branch":"","buildUser":"","buildDate":"","goVersion":""}"#;
/// Tag discovery decodes span blocks (the `.tspan` index has no attribute-name directory), so
/// bound the scan.
const TAG_SCAN_CAP: usize = 10_000;

/// Handles the compat routes; `None` hands the request to the native router.
pub(crate) fn route(
    db: &UnifiedDb,
    method: &str,
    path: &str,
    query: &str,
    tenant: &str,
    accept: &str,
    body: &[u8],
) -> Option<Resp> {
    let get = method == "GET";
    if (get || method == "POST") && path.starts_with("/api/v1/") {
        let params = || {
            let mut p = form_pairs(query);
            p.extend(form_pairs(std::str::from_utf8(body).unwrap_or("")));
            p
        };
        let r = match path {
            "/api/v1/labels" => prom_labels(db, tenant, &params(), None),
            "/api/v1/series" => prom_series(db, tenant, &params()),
            "/api/v1/status/buildinfo" => Ok(PROM_BUILDINFO.to_string()),
            "/api/v1/metadata" => Ok("{}".to_string()),
            // Grafana's Explore probes these on every query; no rules or exemplars are stored.
            "/api/v1/rules" => Ok(r#"{"groups":[]}"#.to_string()),
            "/api/v1/query_exemplars" => Ok("[]".to_string()),
            _ => match path.strip_prefix("/api/v1/label/").and_then(|r| r.strip_suffix("/values")) {
                Some(name) => prom_labels(db, tenant, &params(), Some(&url_decode_str(name))),
                None => return None,
            },
        };
        return Some(match r {
            Ok(data) => Resp::json(200, format!(r#"{{"status":"success","data":{data}}}"#)),
            Err(e) => {
                let (status, kind) = if e.starts_with("resource exhausted:") { (503, "unavailable") } else { (400, "bad_data") };
                Resp::json(status, format!(r#"{{"status":"error","errorType":"{kind}","error":{}}}"#, js(&e)))
            }
        });
    }
    if !get || !path.starts_with("/api/") {
        return None;
    }
    let pb = accept.contains("application/protobuf");
    let r = match path {
        "/api/echo" => {
            return Some(Resp { content_type: "text/plain", body: b"echo".to_vec(), ..Resp::json(200, String::new()) });
        }
        "/api/status/buildinfo" => Ok(Resp::json(200, TEMPO_BUILDINFO.to_string())),
        "/api/search" => search(db, tenant, query),
        "/api/search/tags" => search_tags(db, tenant, query, false),
        "/api/v2/search/tags" => search_tags(db, tenant, query, true),
        _ => {
            let tag_of = |prefix: &str| path.strip_prefix(prefix).and_then(|r| r.strip_suffix("/values"));
            if let Some(id) = path.strip_prefix("/api/traces/") {
                trace_by_id(db, tenant, id, false, pb)
            } else if let Some(id) = path.strip_prefix("/api/v2/traces/") {
                trace_by_id(db, tenant, id, true, pb)
            } else if let Some(tag) = tag_of("/api/search/tag/") {
                tag_values(db, tenant, tag, query, false)
            } else if let Some(tag) = tag_of("/api/v2/search/tag/") {
                tag_values(db, tenant, tag, query, true)
            } else {
                return None;
            }
        }
    };
    Some(r.unwrap_or_else(tempo_error))
}

fn tempo_error(e: String) -> Resp {
    Resp::json(400, format!(r#"{{"error":{}}}"#, js(&e)))
}

/// JSON string literal (Rust `{:?}` escapes are not valid JSON for control characters).
fn js(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    push_js(&mut o, s);
    o
}

fn js_list<'a>(items: impl IntoIterator<Item = &'a String>) -> String {
    items.into_iter().map(|s| js(s)).collect::<Vec<_>>().join(",")
}

/// Repeated-key form decoding (`match[]` may appear several times).
fn form_pairs(s: &str) -> Vec<(String, String)> {
    s.split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (url_decode_str(k), url_decode_str(v))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Prometheus metadata
// ---------------------------------------------------------------------------

fn prom_matching_series(
    db: &UnifiedDb,
    tenant: &str,
    params: &[(String, String)],
) -> Result<Vec<Labels>, String> {
    let param = |k: &str| params.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let min_t = param("start").map_or(i64::MIN, |s| parse_prom_timestamp_ms(s, i64::MIN));
    let max_t = param("end").map_or(i64::MAX, |s| parse_prom_timestamp_ms(s, i64::MAX));
    let mut selectors: Vec<Vec<LabelMatcher>> = params
        .iter()
        .filter(|(k, _)| k == "match[]")
        .map(|(_, v)| parse_promql_selector(v))
        .collect();
    if selectors.is_empty() {
        selectors.push(Vec::new());
    }
    let mut out: BTreeMap<String, Labels> = BTreeMap::new();
    for sel in &selectors {
        for l in db.metrics.series_labels(tenant, min_t, max_t, sel)? {
            out.entry(labels_key(&l)).or_insert(l);
        }
    }
    Ok(out.into_values().collect())
}

/// `/api/v1/labels` (`name == None`) or `/api/v1/label/{name}/values`.
fn prom_labels(
    db: &UnifiedDb,
    tenant: &str,
    params: &[(String, String)],
    name: Option<&str>,
) -> Result<String, String> {
    let mut set = BTreeSet::new();
    for labels in prom_matching_series(db, tenant, params)? {
        for (k, v) in labels {
            match name {
                None => set.insert(k),
                Some(n) if n == k => set.insert(v),
                Some(_) => false,
            };
        }
    }
    Ok(format!("[{}]", js_list(&set)))
}

fn prom_series(db: &UnifiedDb, tenant: &str, params: &[(String, String)]) -> Result<String, String> {
    if !params.iter().any(|(k, _)| k == "match[]") {
        return Err("no match[] parameter provided".to_string());
    }
    let items: Vec<String> = prom_matching_series(db, tenant, params)?
        .iter()
        .map(|l| {
            let kv: Vec<String> = l.iter().map(|(k, v)| format!("{}:{}", js(k), js(v))).collect();
            format!("{{{}}}", kv.join(","))
        })
        .collect();
    Ok(format!("[{}]", items.join(",")))
}

// ---------------------------------------------------------------------------
// Trace by id
// ---------------------------------------------------------------------------

/// Tempo ids are hex, zero-padded to 128 bits; spans keep whatever id string was ingested, so try
/// the raw id, lowercase, and the 32- and 16-char padded forms.
pub(crate) fn trace_candidates(raw: &str) -> Vec<String> {
    let mut cands = vec![raw.to_string()];
    let lower = raw.to_ascii_lowercase();
    if !lower.is_empty() && lower.len() <= 32 && lower.bytes().all(|b| b.is_ascii_hexdigit()) {
        let trimmed = lower.trim_start_matches('0');
        cands.extend([format!("{lower:0>32}"), format!("{trimmed:0>16}"), lower]);
    }
    cands
}

fn lookup_trace(db: &UnifiedDb, tenant: &str, raw: &str) -> Result<Option<Trace>, String> {
    let mut seen = BTreeSet::new();
    for c in trace_candidates(raw) {
        if seen.insert(c.clone()) {
            if let Some(t) = db.traces.find_trace(tenant, &c)? {
                return Ok(Some(t));
            }
        }
    }
    Ok(None)
}

fn trace_by_id(db: &UnifiedDb, tenant: &str, id: &str, v2: bool, pb: bool) -> Result<Resp, String> {
    let Some(trace) = lookup_trace(db, tenant, id)? else {
        return Ok(Resp::json(
            404,
            format!(r#"{{"error":"trace not found","traceID":{}}}"#, js(id)),
        ));
    };
    Ok(if pb {
        Resp { content_type: "application/protobuf", body: trace_pb(&trace, v2), ..Resp::json(200, String::new()) }
    } else {
        Resp::json_body(Body::Stream(Box::new(move |sink| write_trace_json(sink, &trace, v2))), tempo_error)
    })
}

type ScopeGroup<'a> = (&'a str, Vec<&'a Span>);

/// Groups spans into OTLP resource batches, then by instrumentation scope, in start order.
fn batches(trace: &Trace) -> Vec<(&Labels, Vec<ScopeGroup<'_>>)> {
    let mut out: Vec<(&Labels, Vec<ScopeGroup>)> = Vec::new();
    // Hundreds of services can share one trace: find a span's batch by hash, not by scan.
    let mut index: HashMap<&Labels, usize> = HashMap::new();
    for sp in &trace.spans {
        let bi = *index.entry(&sp.resource).or_insert_with(|| {
            out.push((&sp.resource, Vec::new()));
            out.len() - 1
        });
        let scopes = &mut out[bi].1;
        match scopes.iter_mut().find(|(n, _)| *n == sp.scope) {
            Some((_, spans)) => spans.push(sp),
            None => scopes.push((&sp.scope, vec![sp])),
        }
    }
    out
}

fn push_span(o: &mut String, sp: &Span) {
    o.push_str(r#"{"traceId":"#);
    push_js(o, &sp.trace_id);
    o.push_str(r#","spanId":"#);
    push_js(o, &sp.span_id);
    if !sp.parent_span_id.is_empty() {
        o.push_str(r#","parentSpanId":"#);
        push_js(o, &sp.parent_span_id);
    }
    o.push_str(r#","name":"#);
    push_js(o, &sp.name);
    let _ = write!(o, r#","kind":"SPAN_KIND_{}","startTimeUnixNano":"{}","endTimeUnixNano":"{}","attributes":["#,
        sp.kind.as_str().to_ascii_uppercase(), sp.start_ns, sp.end_ns);
    push_kvs(o, &sp.attributes);
    o.push(']');
    if !sp.events.is_empty() {
        o.push_str(r#","events":"#);
        o.push_str(&crate::otlp::events_json(&sp.events));
    }
    if !sp.links.is_empty() {
        o.push_str(r#","links":"#);
        o.push_str(&crate::otlp::links_json(&sp.links));
    }
    o.push_str(r#","status":{"#);
    if sp.status != StatusCode::Unset {
        let _ = write!(o, r#""code":"STATUS_CODE_{}""#, sp.status.as_str().to_ascii_uppercase());
        if !sp.status_message.is_empty() {
            o.push_str(r#","message":"#);
            push_js(o, &sp.status_message);
        }
    }
    o.push_str("}}");
}

/// v1 (`/api/traces`) uses Tempo's legacy `batches` key; v2 wraps `resourceSpans` in `trace`.
fn write_trace_json(sink: &mut BodySink, trace: &Trace, v2: bool) -> Result<(), String> {
    sink.out.push_str(if v2 { r#"{"trace":{"resourceSpans":["# } else { r#"{"batches":["# });
    for (i, (res, scopes)) in batches(trace).iter().enumerate() {
        let o = &mut sink.out;
        o.push_str(if i == 0 { r#"{"resource":{"attributes":["# } else { r#",{"resource":{"attributes":["# });
        push_kvs(o, res);
        o.push_str(r#"]},"scopeSpans":["#);
        for (j, (name, spans)) in scopes.iter().enumerate() {
            let o = &mut sink.out;
            o.push_str(if j == 0 { r#"{"scope":{"name":"# } else { r#",{"scope":{"name":"# });
            push_js(o, name);
            o.push_str(r#"},"spans":["#);
            for (k, sp) in spans.iter().enumerate() {
                if k > 0 { sink.out.push(','); }
                push_span(&mut sink.out, sp);
                sink.flush()?;
            }
            sink.out.push_str("]}");
        }
        sink.out.push_str("]}");
    }
    sink.out.push_str(if v2 { "]}}" } else { "]}" });
    Ok(())
}

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn pb_bytes(out: &mut Vec<u8>, field: u64, b: &[u8]) {
    pb_varint(out, field << 3 | 2);
    pb_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn pb_msg(out: &mut Vec<u8>, field: u64, f: impl FnOnce(&mut Vec<u8>)) {
    let mut m = Vec::new();
    f(&mut m);
    pb_bytes(out, field, &m);
}

fn pb_kvs(out: &mut Vec<u8>, field: u64, kvs: &[(String, String)]) {
    for (k, v) in kvs {
        pb_msg(out, field, |kv| {
            pb_bytes(kv, 1, k.as_bytes());
            pb_msg(kv, 2, |any| pb_bytes(any, 1, v.as_bytes()));
        });
    }
}

/// Hex ids decode to raw bytes; anything else is sent as its UTF-8 bytes.
fn id_bytes(id: &str) -> Vec<u8> {
    let b = id.as_bytes();
    if b.len() % 2 != 0 || !b.iter().all(u8::is_ascii_hexdigit) {
        return b.to_vec();
    }
    (0..b.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&id[i..i + 2], 16).unwrap_or(0))
        .collect()
}

/// OTLP protobuf (`tempopb.Trace`; v2 wraps it as `TraceByIDResponse.trace`), which is what
/// Grafana's Tempo datasource requests via `Accept: application/protobuf`.
fn trace_pb(trace: &Trace, v2: bool) -> Vec<u8> {
    let mut t = Vec::new();
    for (res, scopes) in batches(trace) {
        pb_msg(&mut t, 1, |rs| {
            pb_msg(rs, 1, |r| pb_kvs(r, 1, res));
            for (name, spans) in scopes {
                pb_msg(rs, 2, |ss| {
                    // Always present: Grafana's Tempo plugin dereferences the scope unchecked.
                    pb_msg(ss, 1, |sc| {
                        if !name.is_empty() {
                            pb_bytes(sc, 1, name.as_bytes());
                        }
                    });
                    for sp in spans {
                        pb_msg(ss, 2, |o| {
                            pb_bytes(o, 1, &id_bytes(&sp.trace_id));
                            pb_bytes(o, 2, &id_bytes(&sp.span_id));
                            if !sp.parent_span_id.is_empty() {
                                pb_bytes(o, 4, &id_bytes(&sp.parent_span_id));
                            }
                            pb_bytes(o, 5, sp.name.as_bytes());
                            pb_varint(o, 6 << 3);
                            pb_varint(o, sp.kind as u64);
                            for (f, ns) in [(7u64, sp.start_ns), (8, sp.end_ns)] {
                                pb_varint(o, f << 3 | 1);
                                o.extend_from_slice(&(ns as u64).to_le_bytes());
                            }
                            pb_kvs(o, 9, &sp.attributes);
                            for event in &sp.events {
                                pb_msg(o, 11, |e| {
                                    pb_varint(e, 1 << 3 | 1);
                                    e.extend_from_slice(&(event.time_ns as u64).to_le_bytes());
                                    pb_bytes(e, 2, event.name.as_bytes());
                                    pb_kvs(e, 3, &event.attributes);
                                });
                            }
                            for link in &sp.links {
                                pb_msg(o, 13, |l| {
                                    pb_bytes(l, 1, &id_bytes(&link.trace_id));
                                    pb_bytes(l, 2, &id_bytes(&link.span_id));
                                    pb_kvs(l, 4, &link.attributes);
                                });
                            }
                            pb_msg(o, 15, |st| {
                                if !sp.status_message.is_empty() {
                                    pb_bytes(st, 2, sp.status_message.as_bytes());
                                }
                                if sp.status != StatusCode::Unset {
                                    pb_varint(st, 3 << 3);
                                    pb_varint(st, sp.status as u64);
                                }
                            });
                        });
                    }
                });
            }
        });
    }
    if !v2 {
        return t;
    }
    let mut out = Vec::new();
    pb_bytes(&mut out, 1, &t);
    out
}

// ---------------------------------------------------------------------------
// TraceQL subset
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    Re,
    Nre,
}

#[derive(Clone, Debug, PartialEq)]
enum Field {
    Resource(String),
    Span(String),
    /// `.attr`: span attribute, falling back to the resource attribute.
    Any(String),
    Name,
    Status,
    Kind,
    Duration,
    Root,
}

#[derive(Debug)]
struct Pred {
    field: Field,
    op: Op,
    text: String,
    /// Numeric literal value; durations are in nanoseconds.
    num: Option<f64>,
    re: Option<crate::promql::Regex>,
}

impl Pred {
    fn eq(field: Field, text: String) -> Self {
        Self { field, op: Op::Eq, text, num: None, re: None }
    }

    fn eval(&self, res: &Labels, e: &LogEntry) -> bool {
        let Some(v) = resolve(&self.field, res, e) else {
            return false;
        };
        let ord = match self.op {
            Op::Re => return self.re.as_ref().is_some_and(|re| re.is_match(v)),
            Op::Nre => return !self.re.as_ref().is_some_and(|re| re.is_match(v)),
            _ => match self.num {
                Some(n) => match v.parse::<f64>().ok().and_then(|x| x.partial_cmp(&n)) {
                    Some(o) => o,
                    None => return false,
                },
                None => v.cmp(self.text.as_str()),
            },
        };
        match self.op {
            Op::Eq => ord.is_eq(),
            Op::Ne => ord.is_ne(),
            Op::Gt => ord.is_gt(),
            Op::Ge => ord.is_ge(),
            Op::Lt => ord.is_lt(),
            _ => ord.is_le(),
        }
    }
}

fn label<'a>(res: &'a Labels, k: &str) -> Option<&'a str> {
    res.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
}

fn resolve<'a>(f: &Field, res: &'a Labels, e: &'a LogEntry) -> Option<&'a str> {
    let field = |k: &str| e.fields.get(k);
    match f {
        Field::Resource(k) => label(res, k),
        Field::Span(k) => field(&format!("{ATTR_PREFIX}{k}")),
        Field::Any(k) => field(&format!("{ATTR_PREFIX}{k}")).or_else(|| label(res, k)),
        Field::Name => Some(e.line.as_str()),
        Field::Status => field(F_STATUS),
        Field::Kind => field(F_KIND),
        Field::Duration => field(F_DURATION),
        Field::Root => Some(if field(crate::traces::F_PARENT_ID).unwrap_or("").is_empty() { "-1" } else { "0" }),
    }
}

fn parse_field(s: &str) -> Result<Field, String> {
    let scoped = |p: &str| s.strip_prefix(p).filter(|k| !k.is_empty()).map(str::to_string);
    Ok(match s {
        "name" | "span:name" => Field::Name,
        "status" | "span:status" => Field::Status,
        "kind" | "span:kind" => Field::Kind,
        "duration" | "span:duration" => Field::Duration,
        "nestedSetParent" | "span:nestedSetParent" => Field::Root,
        _ => match (scoped("resource."), scoped("span."), scoped(".")) {
            (Some(k), _, _) => Field::Resource(k),
            (_, Some(k), _) => Field::Span(k),
            (_, _, Some(k)) => Field::Any(k),
            _ => {
                return Err(format!(
                    "unsupported TraceQL attribute or intrinsic `{s}`: supported are resource.<attr>, span.<attr>, .<attr>, name, status, kind, duration"
                ));
            }
        },
    })
}

#[derive(Debug, PartialEq)]
enum Tok {
    LBrace,
    RBrace,
    And,
    Or,
    Pipe,
    Paren,
    Op(Op),
    Ident(String),
    Str(String),
    Num(String, f64),
}

/// Lexes a `"..."` (with escapes) or `` `...` `` literal at the start of `s`; returns it and the
/// byte length consumed.
fn lex_str(s: &str) -> Result<(String, usize), String> {
    let quote = s.chars().next().unwrap_or('"');
    let mut out = String::new();
    let mut it = s.char_indices().skip(1);
    while let Some((i, c)) = it.next() {
        match c {
            '\\' if quote == '"' => match it.next() {
                Some((_, 'n')) => out.push('\n'),
                Some((_, 't')) => out.push('\t'),
                Some((_, o)) => out.push(o),
                None => break,
            },
            c if c == quote => return Ok((out, i + 1)),
            c => out.push(c),
        }
    }
    Err("unterminated string literal".to_string())
}

fn lex(q: &str) -> Result<Vec<Tok>, String> {
    let b = q.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let at = |s: &str| b[i..].starts_with(s.as_bytes());
        let ident_end = |from: usize, ok: &dyn Fn(u8) -> bool| {
            from + b[from..].iter().take_while(|&&c| ok(c)).count()
        };
        let (tok, n) = match b[i] {
            c if c.is_ascii_whitespace() => {
                i += 1;
                continue;
            }
            b'{' => (Tok::LBrace, 1),
            b'}' => (Tok::RBrace, 1),
            b'(' | b')' => (Tok::Paren, 1),
            _ if at("&&") => (Tok::And, 2),
            _ if at("||") => (Tok::Or, 2),
            b'|' => (Tok::Pipe, 1),
            _ if at("=~") => (Tok::Op(Op::Re), 2),
            _ if at("!~") => (Tok::Op(Op::Nre), 2),
            _ if at("!=") => (Tok::Op(Op::Ne), 2),
            _ if at(">=") => (Tok::Op(Op::Ge), 2),
            _ if at("<=") => (Tok::Op(Op::Le), 2),
            b'=' => (Tok::Op(Op::Eq), 1),
            b'>' => (Tok::Op(Op::Gt), 1),
            b'<' => (Tok::Op(Op::Lt), 1),
            b'"' | b'`' => {
                let (s, n) = lex_str(&q[i..])?;
                (Tok::Str(s), n)
            }
            c if c.is_ascii_digit() || (c == b'-' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) => {
                let end = ident_end(i + 1, &|c| c.is_ascii_alphanumeric() || c == b'.' || c >= 0x80);
                let text = &q[i..end];
                let num = match text.parse::<f64>() {
                    Ok(v) => v,
                    Err(_) => parse_go_duration(text)? as f64,
                };
                (Tok::Num(text.to_string(), num), end - i)
            }
            c if c == b'.' || c == b'_' || c.is_ascii_alphabetic() => {
                let end = ident_end(i, &|c| c.is_ascii_alphanumeric() || b"._:/-".contains(&c));
                (Tok::Ident(q[i..end].to_string()), end - i)
            }
            _ => {
                let c = q[i..].chars().next().unwrap_or('?');
                return Err(format!("unexpected character {c:?} in TraceQL"));
            }
        };
        out.push(tok);
        i += n;
    }
    Ok(out)
}

fn parse_traceql(q: &str) -> Result<Vec<Pred>, String> {
    let toks = lex(q)?;
    if toks.is_empty() {
        return Ok(Vec::new());
    }
    if toks.contains(&Tok::Or) {
        return Err("TraceQL `||` is not supported: use one span-set of `&&`-joined predicates".into());
    }
    if toks.contains(&Tok::Pipe) {
        return Err(
            "TraceQL pipelines and aggregates (`| count()`, `| rate()`, `| select()`, ...) are not supported"
                .into(),
        );
    }
    if toks.contains(&Tok::Paren) {
        return Err("TraceQL parentheses and functions are not supported".into());
    }
    let close = toks.iter().position(|t| *t == Tok::RBrace);
    let Some(close) = close.filter(|_| toks[0] == Tok::LBrace) else {
        return Err("TraceQL query must be a single span-set `{ ... }`".into());
    };
    if close + 1 != toks.len() || toks[1..close].contains(&Tok::LBrace) {
        return Err(
            "only a single span-set is supported: nested span-sets and span-set operators (&&, >>, ~, ...) are not"
                .into(),
        );
    }
    let body = &toks[1..close];
    if body.is_empty() {
        return Ok(Vec::new());
    }
    body.split(|t| *t == Tok::And)
        .filter(|p| !matches!(p, [Tok::Ident(s)] if s == "true"))
        .map(|p| {
            let [Tok::Ident(lhs), Tok::Op(op), rhs] = p else {
                return Err(format!("expected `<attribute> <op> <value>` in TraceQL, got {p:?}"));
            };
            let field = parse_field(lhs)?;
            let (text, num) = match rhs {
                Tok::Str(s) | Tok::Ident(s) => (s.clone(), None),
                Tok::Num(t, v) => (t.clone(), Some(*v)),
                other => return Err(format!("expected a value after `{lhs}`, got {other:?}")),
            };
            if field == Field::Duration && (num.is_none() || matches!(op, Op::Re | Op::Nre)) {
                return Err(format!("`{lhs}` compares against a duration like `100ms`"));
            }
            if field == Field::Root && !(num == Some(0.0) && matches!(op, Op::Lt | Op::Ge)) {
                return Err("nestedSetParent supports only < 0 (root) and >= 0 (child)".into());
            }
            let re = match op {
                Op::Re | Op::Nre => Some(crate::promql::Regex::new(&text)?),
                _ => None,
            };
            Ok(Pred { field, op: *op, text, num, re })
        })
        .collect()
}

/// Legacy `tags=` logfmt (`service.name=api name="GET /x" error=true`), all equality.
fn parse_tags(s: &str) -> Result<Vec<Pred>, String> {
    let mut preds = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else {
            return Err(format!("bad tags `{s}`: expected space-separated key=value pairs"));
        };
        let key = rest[..eq].trim();
        rest = &rest[eq + 1..];
        let val = if rest.starts_with('"') {
            let (v, n) = lex_str(rest)?;
            rest = &rest[n..];
            v
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let v = rest[..end].to_string();
            rest = &rest[end..];
            v
        };
        rest = rest.trim_start();
        if key.is_empty() || key.contains(char::is_whitespace) {
            return Err(format!("bad tags `{s}`: expected space-separated key=value pairs"));
        }
        let lower = val.to_ascii_lowercase();
        preds.push(match key {
            "name" => Pred::eq(Field::Name, val),
            "status" | "status.code" => {
                Pred::eq(Field::Status, lower.trim_start_matches("status_code_").to_string())
            }
            "error" if lower == "true" => Pred::eq(Field::Status, "error".into()),
            "kind" => Pred::eq(Field::Kind, lower.trim_start_matches("span_kind_").to_string()),
            k => Pred::eq(Field::Any(k.to_string()), val),
        });
    }
    Ok(preds)
}

/// Go `time.ParseDuration` forms: `100ms`, `1.5s`, `1h30m`, `250us`/`250µs`, `10ns`.
fn parse_go_duration(s: &str) -> Result<i64, String> {
    let bad = || format!("invalid duration `{s}`");
    let mut rest = s.trim();
    if rest.is_empty() {
        return Err(bad());
    }
    let mut total = 0f64;
    while !rest.is_empty() {
        let n = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).ok_or_else(bad)?;
        let v: f64 = rest[..n].parse().map_err(|_| bad())?;
        rest = &rest[n..];
        let u = rest.find(|c: char| c.is_ascii_digit() || c == '.').unwrap_or(rest.len());
        let mult = match &rest[..u] {
            "ns" => 1.0,
            "us" | "µs" => 1e3,
            "ms" => 1e6,
            "s" => 1e9,
            "m" => 60e9,
            "h" => 3600e9,
            _ => return Err(bad()),
        };
        total += v * mult;
        rest = &rest[u..];
    }
    Ok(total as i64)
}

/// Pushes the equality/duration predicates the log store can prune on; everything is re-checked
/// by `Pred::eval` afterwards.
/// The query carrying what `preds` push down, and whether that is all of them, so that rows it
/// returns need no re-check.
fn log_query(preds: &[Pred], min_t: i64, max_t: i64, limit: usize) -> (LogQuery, Option<String>, bool) {
    let mut q = LogQuery { min_t, max_t, limit, ..Default::default() };
    let mut name_eq: Option<String> = None;
    let mut exact = true;
    let num_op = |op| match op {
        Op::Eq => NumCmpOp::Eq,
        Op::Ne => NumCmpOp::NotEq,
        Op::Gt => NumCmpOp::Gt,
        Op::Ge => NumCmpOp::Gte,
        Op::Lt => NumCmpOp::Lt,
        _ => NumCmpOp::Lte,
    };
    for p in preds {
        let text = p.text.clone();
        match (&p.field, p.op) {
            (Field::Duration, op) if !matches!(op, Op::Re | Op::Nre) => {
                q.field_num_cmp.push((F_DURATION.to_string(), num_op(op), p.num.unwrap_or(0.0)));
            }
            // `NumCmpOp` equality has a tolerance that `Pred::eval` lacks, so such rows are re-checked.
            (Field::Span(k), op) if p.num.is_some() && !matches!(op, Op::Re | Op::Nre) => {
                q.field_num_cmp.push((format!("{ATTR_PREFIX}{k}"), num_op(op), p.num.unwrap_or(0.0)));
                exact &= !matches!(op, Op::Eq | Op::Ne);
            }
            (_, Op::Eq) if p.num.is_some() => exact = false,
            (Field::Resource(k), Op::Eq) if !text.is_empty() => q.matchers.push(LabelMatcher::eq(k.clone(), text)),
            (Field::Span(k), Op::Eq) => q.field_eq.push((format!("{ATTR_PREFIX}{k}"), text)),
            (Field::Status, Op::Eq) => q.field_eq.push((F_STATUS.to_string(), text)),
            (Field::Kind, Op::Eq) => q.field_eq.push((F_KIND.to_string(), text)),
            (Field::Name, Op::Eq) => match &name_eq {
                None => name_eq = Some(text),
                Some(prev) if prev == &text => {}
                Some(_) => {
                    q.line_contains.push(text);
                    exact = false;
                }
            },
            _ => exact = false,
        }
    }
    (q, name_eq, exact)
}

/// Spans matching every predicate in `[min_t, max_t]` ns; `cap` bounds the pre-filter scan (0 =
/// unbounded). Given `fields`, entries may carry only those and the ones `preds` read.
fn matching_spans(
    db: &UnifiedDb,
    tenant: &str,
    preds: &[Pred],
    min_t: i64,
    max_t: i64,
    cap: usize,
    fields: Option<&[&str]>,
) -> Result<Vec<StreamData>, String> {
    let (mut q, name_eq, _) = log_query(preds, min_t, max_t, cap);
    if let Some(ne) = name_eq && !ne.is_empty() {
        q.line_contains.push(ne);
    }
    if let Some(fields) = fields {
        let read = preds.iter().filter_map(|p| match &p.field {
            Field::Span(k) | Field::Any(k) => Some(format!("{ATTR_PREFIX}{k}")),
            Field::Status => Some(F_STATUS.into()),
            Field::Kind => Some(F_KIND.into()),
            Field::Duration => Some(F_DURATION.into()),
            Field::Root => Some(crate::traces::F_PARENT_ID.into()),
            Field::Resource(_) | Field::Name => None,
        });
        q.project = fields.iter().map(|f| f.to_string()).chain(read).collect();
    }
    let mut streams = db.traces.logs_store().query(tenant, &q)?;
    for StreamData { labels, entries } in &mut streams {
        entries.retain(|e| preds.iter().all(|p| p.eval(labels, e)));
    }
    streams.retain(|sd| !sd.entries.is_empty());
    Ok(streams)
}

/// Tempo `start`/`end` are unix seconds; 0 or absent means unbounded.
fn time_range(p: &HashMap<String, String>) -> Result<(i64, i64), String> {
    let secs = |k: &str| -> Result<i64, String> {
        match p.get(k).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            None => Ok(0),
            Some(s) => s.parse::<i64>().map_err(|_| format!("invalid {k} `{s}`: want unix seconds")),
        }
    };
    let (start, end) = (secs("start")?, secs("end")?);
    Ok((
        if start > 0 { start.saturating_mul(1_000_000_000) } else { i64::MIN },
        if end > 0 { end.saturating_mul(1_000_000_000) } else { i64::MAX },
    ))
}

// ---------------------------------------------------------------------------
// Search and tags
// ---------------------------------------------------------------------------

fn search(db: &UnifiedDb, tenant: &str, query: &str) -> Result<Resp, String> {
    let p = parse_form_params(query);
    let get = |k: &str| p.get(k).map(|s| s.trim()).filter(|s| !s.is_empty());
    let preds = match (get("q"), get("tags")) {
        (Some(q), _) => parse_traceql(q)?,
        (None, Some(t)) => parse_tags(t)?,
        _ => Vec::new(),
    };
    let num = |k: &str, default: usize| -> Result<usize, String> {
        get(k).map_or(Ok(default), |s| s.parse().map_err(|_| format!("invalid {k} `{s}`")))
    };
    let (limit, spss) = (num("limit", 20)?.max(1), num("spss", 3)?);
    let min_dur = get("minDuration").map(parse_go_duration).transpose()?.unwrap_or(0);
    let max_dur = get("maxDuration").map(parse_go_duration).transpose()?.unwrap_or(i64::MAX);
    let (min_t, max_t) = time_range(&p)?;

    // Phase one ranks traces by their latest matching span. With every predicate pushed down
    // the ids stream off the stored column and the matched spans are counted in phase two,
    // or here when the limit leaves phase two no trace ids to narrow by; otherwise the spans
    // are read as entries and counted here.
    let (q, name_eq, exact) = log_query(&preds, min_t, max_t, 0);
    // Per trace: latest matching span, and on the entries path the distinct matched spans.
    let mut by_tid: HashMap<Vec<u8>, (i64, Option<(MatchedSpans, BTreeSet<String>)>)> = HashMap::new();
    let mut note = |tid: &[u8], t: i64, span: Option<(&str, &dyn Fn() -> MatchedSpan)>| {
        if tid.is_empty() {
            return;
        }
        let (latest, m) = match by_tid.get_mut(tid) {
            Some(e) => e,
            None => by_tid.entry(tid.to_vec()).or_insert((i64::MIN, span.map(|_| Default::default()))),
        };
        *latest = (*latest).max(t);
        if let (Some((m, seen)), Some((span_id, span))) = (m, span) {
            if seen.insert(span_id.to_string()) {
                m.count += 1;
                crate::traces::list_span(&mut m.spans, spss, span, t, span_id.as_bytes());
            }
        }
    };
    let one_pass = exact && limit >= crate::traces::NARROW_IDS;
    if exact && !one_pass {
        db.traces.logs_store().scan_fields_line_eq(tenant, &q, name_eq.as_deref(), &[F_TRACE_ID], None, &mut |_, t, v| {
            note(v[0], t, None);
            true
        })?;
    } else if !exact {
        let fields = [F_TRACE_ID, crate::traces::F_SPAN_ID, F_DURATION];
        for sd in matching_spans(db, tenant, &preds, min_t, max_t, 0, Some(&fields))? {
            for e in &sd.entries {
                let field = |k: &str| e.fields.get(k).unwrap_or_default().to_string();
                let span_id = field(crate::traces::F_SPAN_ID);
                note(field(F_TRACE_ID).as_bytes(), e.t, Some((&span_id, &|| MatchedSpan {
                    span_id: span_id.clone(),
                    name: e.line.clone(),
                    start_ns: e.t,
                    duration_ns: field(F_DURATION).parse().unwrap_or(0),
                    service: label(&sd.labels, "service.name").unwrap_or("").to_string(),
                })));
            }
        }
    }
    let lossy = |tid: &[u8]| String::from_utf8_lossy(tid).into_owned();
    let mut cands: Vec<(String, i64, Option<MatchedSpans>)> = match one_pass {
        true => db.traces.matched_traces(tenant, &q, name_eq.as_deref(), spss)?.into_iter().map(|(tid, t, m)| (lossy(&tid), t, Some(m))).collect(),
        false => by_tid.into_iter().map(|(tid, (t, m))| (lossy(&tid), t, m.map(|(m, _)| m))).collect(),
    };
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Phase two summarises the top traces the limit still needs, and on the pushed-down path
    // reads their matched spans; a further round covers traces the duration bounds drop.
    // minDuration/maxDuration bound the whole trace (Tempo semantics), so they apply after the summary.
    let mut body = String::from(r#"{"traces":["#);
    let (mut kept, mut next) = (0, 0);
    while kept < limit && next < cands.len() {
        let round = &cands[next..(next + limit - kept).min(cands.len())];
        next += round.len();
        let ids: Vec<&str> = round.iter().map(|(tid, _, _)| tid.as_str()).collect();
        let found = db.traces.summarize_many(tenant, &ids)?;
        let counted = match exact && !one_pass {
            true => db.traces.matched_spans(tenant, &q, name_eq.as_deref(), &ids, ids.len() < cands.len(), spss)?,
            false => Vec::new(),
        };
        for (i, ((_, _, m), found)) in round.iter().zip(found).enumerate() {
            let Some(s) = found else { continue };
            let m = m.as_ref().unwrap_or_else(|| &counted[i]);
            if s.duration_ns >= min_dur && s.duration_ns <= max_dur && m.count > 0 {
                if kept > 0 {
                    body.push(',');
                }
                kept += 1;
                summary_json(&mut body, &s, m, spss);
            }
        }
    }
    body.push_str(r#"],"metrics":{}}"#);
    Ok(Resp::json(200, body))
}

fn summary_json(out: &mut String, s: &TraceSummary, m: &MatchedSpans, spss: usize) {
    use std::fmt::Write;
    let mut span_set = String::from(r#"{"spans":["#);
    for (i, sp) in m.spans.iter().take(spss).enumerate() {
        let _ = write!(
            span_set,
            r#"{}{{"spanID":{},"name":{},"startTimeUnixNano":"{}","durationNanos":"{}","attributes":[{{"key":"service.name","value":{{"stringValue":{}}}}}]}}"#,
            if i > 0 { "," } else { "" },
            js(&sp.span_id),
            js(&sp.name),
            sp.start_ns,
            sp.duration_ns,
            js(&sp.service)
        );
    }
    let _ = write!(span_set, r#"],"matched":{}}}"#, m.count);
    let _ = write!(
        out,
        r#"{{"traceID":{},"rootServiceName":{},"rootTraceName":{},"startTimeUnixNano":"{}","durationMs":{},"spanSet":{span_set},"spanSets":[{span_set}]}}"#,
        js(&s.trace_id),
        js(&s.root_service),
        js(&s.root_name),
        s.start_ns,
        s.duration_ns / 1_000_000
    );
}

/// Spans for tag discovery; `q` narrows like Tempo's autocomplete filter, and an unparsable `q`
/// (common mid-edit) widens to all spans as Tempo does.
fn tag_scan(db: &UnifiedDb, tenant: &str, p: &HashMap<String, String>) -> Result<Vec<StreamData>, String> {
    let preds = p.get("q").and_then(|q| parse_traceql(q).ok()).unwrap_or_default();
    let (min_t, max_t) = time_range(p)?;
    matching_spans(db, tenant, &preds, min_t, max_t, TAG_SCAN_CAP, None)
}

fn search_tags(db: &UnifiedDb, tenant: &str, query: &str, v2: bool) -> Result<Resp, String> {
    let p = parse_form_params(query);
    let (mut resource, mut span) = (BTreeSet::new(), BTreeSet::new());
    for sd in tag_scan(db, tenant, &p)? {
        resource.extend(sd.labels.into_iter().map(|(k, _)| k));
        for e in sd.entries {
            span.extend(e.fields.keys().filter_map(|k| k.strip_prefix(ATTR_PREFIX).map(str::to_string)));
        }
    }
    if !v2 {
        let all: BTreeSet<String> = resource.into_iter().chain(span).collect();
        return Ok(Resp::json(200, format!(r#"{{"tagNames":[{}]}}"#, js_list(&all))));
    }
    let intrinsic: BTreeSet<String> = ["duration", "kind", "name", "status"].map(String::from).into();
    let scope = p.get("scope").map_or("", |s| s.as_str());
    let scopes: Vec<String> = [("resource", resource), ("span", span), ("intrinsic", intrinsic)]
        .into_iter()
        .filter(|(n, _)| matches!(scope, "" | "all") || scope == *n)
        .map(|(n, tags)| format!(r#"{{"name":"{n}","tags":[{}]}}"#, js_list(&tags)))
        .collect();
    Ok(Resp::json(200, format!(r#"{{"scopes":[{}],"metrics":{{}}}}"#, scopes.join(","))))
}

/// Complete service and operation lists. Read resource labels from the block directory
/// when it proves a matching span exists. A time window between two spans needs a row scan.
fn discovery_values(db: &UnifiedDb, tenant: &str, field: &Field, params: &HashMap<String, String>) -> Result<BTreeSet<String>, String> {
    let preds = params.get("q").and_then(|q| parse_traceql(q).ok()).unwrap_or_default();
    let (min_t, max_t) = time_range(params)?;
    let (q, _, _) = log_query(&preds, min_t, max_t, 0);
    let labels_only = preds.iter().all(|p| matches!(p.field, Field::Resource(_))
        && matches!(p.op, Op::Eq) && p.num.is_none() && !p.text.is_empty());
    let store = db.traces.logs_store();
    let mut vals = BTreeSet::new();
    if *field == Field::Name && labels_only {
        store.scan_field(tenant, &q, "_msg", &mut |_, _, name| {
            if let Ok(name) = std::str::from_utf8(name) && !vals.contains(name) { vals.insert(name.to_owned()); }
            true
        })?;
        return Ok(vals);
    }

    let collect = |vals: &mut BTreeSet<String>, labels: &Labels, e: &LogEntry| {
        if preds.iter().all(|p| p.eval(labels, e))
            && let Some(value) = resolve(field, labels, e) && !vals.contains(value)
        {
            vals.insert(value.to_owned());
        }
    };
    // A flush between reading the head and listing objects can only repeat a value.
    store.visit_head(tenant, &q, |labels, e| collect(&mut vals, labels, e));
    let indexed = matches!(field, Field::Resource(_)) && labels_only;
    let mut plan = store.plan_block_reads(tenant, &q, indexed)?;
    let mut scan = Vec::new();
    for (i, b) in plan.blocks.iter().enumerate() {
        if let Field::Resource(key) = field && indexed && (min_t <= b.min_t || b.max_t <= max_t) {
            if let Some(v) = label(&b.labels, key) { vals.insert(v.to_owned()); }
        } else {
            scan.push(i);
        }
    }
    let mut error = None;
    store.read_blocks_each(&mut plan, &scan, None, |block, entries| match entries {
        Ok(entries) => { for e in &entries { collect(&mut vals, &block.labels, e); } }
        Err(e) => error = Some(e),
    });
    if let Some(e) = error { return Err(e); }
    Ok(vals)
}

fn tag_values(db: &UnifiedDb, tenant: &str, tag: &str, query: &str, v2: bool) -> Result<Resp, String> {
    let tag = url_decode_str(tag);
    // v1 tag names are unscoped (`service.name`, `http.method`).
    let field = parse_field(&tag).unwrap_or_else(|_| Field::Any(tag.clone()));
    let params = parse_form_params(query);
    let mut vals = BTreeSet::new();
    if matches!(field, Field::Resource(_) | Field::Name) || matches!(&field, Field::Any(k) if k == "service.name") {
        vals = discovery_values(db, tenant, &field, &params)?;
    } else if field != Field::Duration {
        for sd in tag_scan(db, tenant, &params)? {
            for e in &sd.entries {
                if let Some(v) = resolve(&field, &sd.labels, e) {
                    vals.insert(v.to_string());
                }
            }
        }
    }
    if !v2 {
        return Ok(Resp::json(200, format!(r#"{{"tagValues":[{}]}}"#, js_list(&vals))));
    }
    let ty = if matches!(field, Field::Status | Field::Kind) { "keyword" } else { "string" };
    let items: Vec<String> = vals.iter().map(|v| format!(r#"{{"type":"{ty}","value":{}}}"#, js(v))).collect();
    Ok(Resp::json(200, format!(r#"{{"tagValues":[{}],"metrics":{{}}}}"#, items.join(","))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{JsonVal, parse_json_val};
    use crate::server::dispatch;
    use crate::storage::MemBucket;

    const TA: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
    const TB: &str = "0000000000000000a1b2c3d4e5f60718";
    const T0: i64 = 1_700_000_000_000_000_000;

    fn otlp_span(tid: &str, sid: &str, parent: &str, name: &str, kind: u8, start: i64, ms: i64, status: &str, attrs: &str) -> String {
        format!(
            r#"{{"traceId":"{tid}","spanId":"{sid}","parentSpanId":"{parent}","name":"{name}","kind":{kind},"startTimeUnixNano":"{start}","endTimeUnixNano":"{}","attributes":[{attrs}]{status}}}"#,
            start + ms * 1_000_000
        )
    }

    fn otlp(service: &str, spans: &[String]) -> String {
        format!(
            r#"{{"resourceSpans":[{{"resource":{{"attributes":[{{"key":"service.name","value":{{"stringValue":"{service}"}}}}]}},"scopeSpans":[{{"scope":{{"name":"lib"}},"spans":[{}]}}]}}]}}"#,
            spans.join(",")
        )
    }

    /// Trace A (flushed): frontend root `GET /checkout` 120ms error -> payments `charge` 30ms.
    /// Trace B (head only): frontend `GET /health` 2ms, unset status. Plus three metric series.
    fn setup(name: &str) -> (UnifiedDb, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("pikatel_api_tempo_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w1", 8 << 20).unwrap();
        let s = |b: &str, extra: &str| {
            let r = dispatch(&db, "POST", "/v1/traces", extra, "default", "", b.as_bytes());
            assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        };
        let http = r#"{"key":"http.method","value":{"stringValue":"GET"}},{"key":"http.status_code","value":{"intValue":"500"}}"#;
        s(&otlp("frontend", &[otlp_span(TA, "00f067aa0ba902b7", "", "GET /checkout", 2, T0, 120, r#","status":{"code":2,"message":"boom"}"#, http)]), "");
        s(&otlp("payments", &[otlp_span(TA, "1111111111111111", "00f067aa0ba902b7", "charge", 3, T0 + 10_000_000, 30, r#","status":{"code":1}"#, r#"{"key":"rpc.system","value":{"stringValue":"grpc"}}"#)]), "flush=true");
        s(&otlp("frontend", &[otlp_span(TB, "2222222222222222", "", "GET /health", 2, T0 + 5_000_000_000, 2, "", "")]), "");

        let m = |body: &str, path: &str| assert_eq!(dispatch(&db, "POST", path, "", "default", "", body.as_bytes()).status, 200);
        m(r#"{"series":[{"labels":{"__name__":"http_requests_total","job":"api","code":"200"},"samples":[{"t":1000,"v":1}]},{"labels":{"__name__":"http_requests_total","job":"api","code":"500"},"samples":[{"t":1000,"v":2}]}],"flush":true}"#, "/v1/metrics/write");
        m("up{job=\"node\"} 1 50000\n", "/api/v1/write");
        (db, dir)
    }

    fn call(db: &UnifiedDb, method: &str, path: &str, query: &str, body: &str) -> (u16, JsonVal) {
        let r = dispatch(db, method, path, query, "default", "", body.as_bytes());
        let mut pos = 0;
        let v = parse_json_val(&r.body, &mut pos).unwrap_or_else(|e| panic!("{path}: {e}: {}", String::from_utf8_lossy(&r.body)));
        (r.status, v)
    }

    fn get(v: &JsonVal, path: &[&str]) -> JsonVal {
        let mut cur = v.clone();
        for k in path {
            cur = match k.parse::<usize>() {
                Ok(i) => cur.as_arr().and_then(|a| a.get(i)).cloned(),
                Err(_) => cur.as_obj().and_then(|o| o.get(*k)).cloned(),
            }
            .unwrap_or_else(|| panic!("missing {k} in {path:?}"));
        }
        cur
    }

    fn strs(v: &JsonVal) -> Vec<String> {
        v.as_arr().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
    }

    fn search_ids(db: &UnifiedDb, query: &str) -> Vec<String> {
        let (st, v) = call(db, "GET", "/api/search", query, "");
        assert_eq!(st, 200, "{query}");
        get(&v, &["traces"]).as_arr().unwrap().iter().map(|t| get(t, &["traceID"]).as_str().unwrap().to_string()).collect()
    }

    fn q(traceql: &str) -> String {
        format!("q={}", traceql.bytes().map(|b| format!("%{b:02X}")).collect::<String>())
    }

    #[test]
    fn events_and_links_survive_wal_compaction_and_tempo_responses() {
        let dir = std::env::temp_dir().join(format!("pikatel_trace_details_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bucket = MemBucket::new();
        let open = || UnifiedDb::new_with_wal(bucket.clone(), dir.join("vectors"), dir.join("wal"), "w", 1 << 20).unwrap();
        let (db, _) = open();
        let details = format!(r#","events":[{{"timeUnixNano":"{}","name":"exception\nλ","attributes":[{{"key":"message","value":{{"stringValue":"a\"b"}}}}]}},{{"timeUnixNano":"{}","name":"done"}}],"links":[{{"traceId":"{TB}","spanId":"0102030405060708","attributes":[{{"key":"attempt","value":{{"intValue":"7"}}}}]}}]"#, T0 + 123, T0 + 456);
        let input = otlp("svc", &[otlp_span(TA, "00f067aa0ba902b7", "", "op", 2, T0, 1, &details, "")]);
        assert_eq!(dispatch(&db, "POST", "/v1/traces", "", "default", "", input.as_bytes()).status, 200);
        let expected = db.traces.find_trace("default", TA).unwrap().unwrap();
        let span = &expected.spans[0];
        assert_eq!(span.events.len(), 2);
        assert_eq!(span.events[0].time_ns, T0 + 123);
        assert_eq!(span.events[0].name, "exception\nλ");
        assert_eq!(span.events[0].attributes, [("message".into(), "a\"b".into())]);
        assert_eq!(span.links[0].trace_id, TB);
        assert_eq!(span.links[0].attributes, [("attempt".into(), "7".into())]);
        drop(db);
        let (db, replayed) = open();
        assert!(replayed > 0);
        assert_eq!(db.traces.find_trace("default", TA).unwrap().unwrap(), expected);
        db.flush_traces("default").unwrap();
        db.traces.maintain("default", T0 + 48 * 3600 * 1_000_000_000).unwrap();
        assert_eq!(db.traces.find_trace("default", TA).unwrap().unwrap(), expected);
        let (status, json) = call(&db, "GET", &format!("/api/v2/traces/{TA}"), "", "");
        assert_eq!(status, 200);
        let span = get(&json, &["trace", "resourceSpans", "0", "scopeSpans", "0", "spans", "0"]);
        assert_eq!(get(&span, &["events", "0", "timeUnixNano"]).as_str(), Some((T0 + 123).to_string().as_str()));
        assert_eq!(get(&span, &["events", "0", "name"]).as_str(), Some("exception\nλ"));
        assert_eq!(get(&span, &["links", "0", "traceId"]).as_str(), Some(TB));
        let pb = dispatch(&db, "GET", &format!("/api/v2/traces/{TA}"), "", "default", "application/protobuf", b"");
        assert_eq!(pb.status, 200);
        // An event with only its timestamp and name: span field 11, fixed64 field 1, string field 2.
        let mut event = vec![0x5a, 15, 0x09];
        event.extend_from_slice(&(T0 + 456).to_le_bytes());
        event.extend_from_slice(&[0x12, 4, b'd', b'o', b'n', b'e']);
        assert!(pb.body.windows(event.len()).any(|w| w == event));
        assert!(pb.body.windows(16).any(|w| w == id_bytes(TB)));
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_echo_buildinfo_and_trace_by_id() {
        let (db, dir) = setup("byid");
        let echo = dispatch(&db, "GET", "/api/echo", "", "default", "", b"");
        assert_eq!((echo.status, echo.body.as_slice(), echo.content_type), (200, &b"echo"[..], "text/plain"));
        assert!(get(&call(&db, "GET", "/api/status/buildinfo", "", "").1, &["version"]).as_str().is_some());

        let (st, v) = call(&db, "GET", &format!("/api/traces/{TA}"), "", "");
        assert_eq!(st, 200);
        let batches = get(&v, &["batches"]);
        assert_eq!(batches.as_arr().unwrap().len(), 2, "one batch per service");
        let fe = batches.as_arr().unwrap().iter().find(|b| get(b, &["resource", "attributes", "0", "value", "stringValue"]).as_str() == Some("frontend")).unwrap();
        let root = get(fe, &["scopeSpans", "0", "spans", "0"]);
        assert_eq!(get(fe, &["scopeSpans", "0", "scope", "name"]).as_str(), Some("lib"));
        assert_eq!(get(&root, &["traceId"]).as_str(), Some(TA));
        assert_eq!(get(&root, &["kind"]).as_str(), Some("SPAN_KIND_SERVER"));
        assert_eq!(get(&root, &["status", "code"]).as_str(), Some("STATUS_CODE_ERROR"));
        assert_eq!(get(&root, &["status", "message"]).as_str(), Some("boom"));
        assert_eq!(get(&root, &["startTimeUnixNano"]).as_str(), Some(T0.to_string().as_str()));
        assert_eq!(get(&root, &["endTimeUnixNano"]).as_str(), Some((T0 + 120_000_000).to_string().as_str()));
        let attrs: Vec<_> = get(&root, &["attributes"]).as_arr().unwrap().iter().map(|a| get(a, &["key"]).as_str().unwrap().to_string()).collect();
        assert_eq!(attrs, ["http.method", "http.status_code"]);

        // Short (64-bit) form of a zero-padded id, v2 JSON shape, unset status.
        let (st, v) = call(&db, "GET", "/api/v2/traces/A1B2C3D4E5F60718", "", "");
        assert_eq!(st, 200);
        let span = get(&v, &["trace", "resourceSpans", "0", "scopeSpans", "0", "spans", "0"]);
        assert_eq!(get(&span, &["name"]).as_str(), Some("GET /health"));
        assert!(get(&span, &["status"]).as_obj().unwrap().is_empty());

        let (st, v) = call(&db, "GET", "/api/traces/deadbeefdeadbeefdeadbeefdeadbeef", "", "");
        assert_eq!(st, 404);
        assert_eq!(get(&v, &["error"]).as_str(), Some("trace not found"));

        // Protobuf: TraceByIDResponse{trace: Trace{resourceSpans...}} carrying raw id bytes.
        let pb = dispatch(&db, "GET", &format!("/api/v2/traces/{TA}"), "", "default", "application/protobuf", b"");
        assert_eq!((pb.status, pb.content_type), (200, "application/protobuf"));
        assert_eq!(pb.body[0], 0x0a);
        let tid = id_bytes(TA);
        assert!(pb.body.windows(16).any(|w| w == tid.as_slice()));
        assert!(pb.body.windows(13).any(|w| w == b"GET /checkout"));
        // An unnamed scope is still encoded (empty message `0a 00` before the spans): Grafana's
        // Tempo plugin dereferences it.
        let tc = "cccccccccccccccccccccccccccccccc";
        let body = otlp("svc", &[otlp_span(tc, "3333333333333333", "", "op", 1, T0, 1, "", "")]).replace(r#""scope":{"name":"lib"},"#, "");
        assert_eq!(dispatch(&db, "POST", "/v1/traces", "", "default", "", body.as_bytes()).status, 200);
        let v1 = dispatch(&db, "GET", &format!("/api/traces/{tc}"), "", "default", "application/protobuf", b"");
        assert_eq!(v1.status, 200);
        assert!(v1.body.windows(3).any(|w| w == [0x0a, 0x00, 0x12]), "{:02x?}", v1.body);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn trace_json_groups_and_escapes() {
        use crate::traces::SpanKind;
        let span = |sid: &str, parent: &str, svc: &str, scope: &str, status: StatusCode, msg: &str| Span {
            trace_id: "t".into(), span_id: sid.into(), parent_span_id: parent.into(), name: "a\"b\\\n\u{1}é".into(),
            kind: SpanKind::Server, start_ns: 1, end_ns: 2, status, status_message: msg.into(), scope: scope.into(),
            resource: vec![("service.name".into(), svc.into())], attributes: vec![("k".into(), "v\t".into()), ("x".into(), "y".into())],
            events: vec![], links: vec![],
        };
        let trace = crate::traces::assemble_trace("t", vec![
            span("1", "", "a", "s", StatusCode::Error, "m\r"), span("2", "1", "b", "", StatusCode::Unset, ""), span("3", "1", "a", "s2", StatusCode::Ok, ""),
        ]);
        let sp = |sid: &str, parent: &str, status: &str| format!(
            r#"{{"traceId":"t","spanId":"{sid}"{parent},"name":"a\"b\\\n\u0001é","kind":"SPAN_KIND_SERVER","startTimeUnixNano":"1","endTimeUnixNano":"2","attributes":[{{"key":"k","value":{{"stringValue":"v\t"}}}},{{"key":"x","value":{{"stringValue":"y"}}}}],"status":{{{status}}}}}"#,
            parent = if parent.is_empty() { String::new() } else { format!(r#","parentSpanId":"{parent}""#) });
        let res = |svc: &str, scopes: &str| format!(r#"{{"resource":{{"attributes":[{{"key":"service.name","value":{{"stringValue":"{svc}"}}}}]}},"scopeSpans":[{scopes}]}}"#);
        let a = res("a", &format!(r#"{{"scope":{{"name":"s"}},"spans":[{}]}},{{"scope":{{"name":"s2"}},"spans":[{}]}}"#,
            sp("1", "", r#""code":"STATUS_CODE_ERROR","message":"m\r""#), sp("3", "1", r#""code":"STATUS_CODE_OK""#)));
        let b = res("b", &format!(r#"{{"scope":{{"name":""}},"spans":[{}]}}"#, sp("2", "1", "")));
        assert_eq!(trace_json(&trace, false), format!(r#"{{"batches":[{a},{b}]}}"#));
        assert_eq!(trace_json(&trace, true), format!(r#"{{"trace":{{"resourceSpans":[{a},{b}]}}}}"#));
        let t = trace.clone();
        let body = crate::server::streamed(Box::new(move |sink| write_trace_json(sink, &t, true)), 64);
        assert_eq!(String::from_utf8(body).unwrap(), trace_json(&trace, true));
    }

    fn trace_json(trace: &Trace, v2: bool) -> String {
        let t = trace.clone();
        crate::server::collect(Box::new(move |sink| write_trace_json(sink, &t, v2)), None).unwrap()
    }

    #[test]
    fn test_search_traceql_and_legacy() {
        let (db, dir) = setup("search");
        let (st, v) = call(&db, "GET", "/api/search", &q(r#"{ resource.service.name = "payments" && span.rpc.system = "grpc" }"#), "");
        assert_eq!(st, 200);
        let t = get(&v, &["traces", "0"]);
        assert_eq!(get(&t, &["traceID"]).as_str(), Some(TA));
        assert_eq!(get(&t, &["rootServiceName"]).as_str(), Some("frontend"));
        assert_eq!(get(&t, &["rootTraceName"]).as_str(), Some("GET /checkout"));
        assert_eq!(get(&t, &["startTimeUnixNano"]).as_str(), Some(T0.to_string().as_str()));
        assert_eq!(get(&t, &["durationMs"]).as_i64(), Some(120));
        assert_eq!(get(&t, &["spanSet", "spans", "0", "name"]).as_str(), Some("charge"));
        assert!(get(&v, &["metrics"]).as_obj().is_some());

        for (traceql, want) in [
            ("{}", vec![TB, TA]),
            ("{nestedSetParent<0 && true}", vec![TB, TA]),
            ("{nestedSetParent>=0}", vec![TA]),
            ("{ name =~ \"(charge|GET /h[a-z]+)\" }", vec![TB, TA]),
            ("{ duration > 100ms }", vec![TA]),
            ("{ span:duration <= 2ms }", vec![TB]),
            ("{ status = error }", vec![TA]),
            ("{ status = unset }", vec![TB]),
            ("{ kind = client }", vec![TA]),
            ("{ .http.status_code >= 500 }", vec![TA]),
            ("{ span.http.status_code = 500 }", vec![TA]),
            ("{ span.http.status_code = 500.0000000001 }", vec![]),
            ("{ span.http.status_code != 500 }", vec![]),
            ("{ span.http.status_code < 500 }", vec![]),
            ("{ .service.name = \"payments\" }", vec![TA]),
            ("{ name =~ \"GET /.*\" }", vec![TB, TA]),
            ("{ name =~ \"charge|nope\" && kind != server }", vec![TA]),
            ("{ resource.service.name != \"payments\" && name = \"GET /health\" }", vec![TB]),
            ("{ span.http.method = \"POST\" }", vec![]),
        ] {
            assert_eq!(search_ids(&db, &q(traceql)), want, "{traceql}");
            // A limit of `NARROW_IDS` or more counts the matched spans in phase one.
            let body = |limit: usize| dispatch(&db, "GET", "/api/search", &format!("{}&limit={limit}", q(traceql)), "default", "", b"").body;
            assert_eq!(body(20), body(crate::traces::NARROW_IDS), "{traceql}");
        }
        assert_eq!(search_ids(&db, &format!("{}&limit=1", q("{}"))).len(), 1);
        let (s, e) = (T0 / 1_000_000_000, T0 / 1_000_000_000 + 1);
        assert_eq!(search_ids(&db, &format!("{}&start={s}&end={e}", q("{}"))), [TA]);

        // Legacy tags + trace-level duration bounds.
        assert_eq!(search_ids(&db, "tags=service.name%3Dfrontend%20name%3D%22GET%20%2Fhealth%22"), [TB]);
        assert_eq!(search_ids(&db, "tags=error%3Dtrue"), [TA]);
        assert_eq!(search_ids(&db, "minDuration=100ms"), [TA]);
        assert_eq!(search_ids(&db, "tags=service.name%3Dpayments&minDuration=100ms"), [TA], "child is 30ms but trace is 120ms");
        assert_eq!(search_ids(&db, "maxDuration=10ms"), [TB]);

        for (bad, needle) in [
            ("{ .a = 1 } || { .b = 2 }", "||"),
            ("{ .a = 1 || .b = 2 }", "||"),
            ("{ } | count() > 1", "pipelines"),
            ("{ .a = 1 } && { .b = 2 }", "single span-set"),
            ("{ { .a = 1 } }", "single span-set"),
            ("{ .a =~ \"[\" }", "unsupported regex"),
            ("{ traceDuration > 1s }", "unsupported TraceQL attribute"),
            ("{ duration > \"x\" }", "duration"),
        ] {
            let (st, v) = call(&db, "GET", "/api/search", &q(bad), "");
            assert_eq!(st, 400, "{bad}");
            assert!(get(&v, &["error"]).as_str().unwrap().contains(needle), "{bad}: {v:?}");
        }
        assert_eq!(call(&db, "GET", "/api/search", "minDuration=fast", "").0, 400);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_search_tags_and_values() {
        let (db, dir) = setup("tags");
        let (_, v) = call(&db, "GET", "/api/v2/search/tags", "", "");
        let scope = |i: &str| strs(&get(&v, &["scopes", i, "tags"]));
        assert_eq!(get(&v, &["scopes", "0", "name"]).as_str(), Some("resource"));
        assert_eq!(scope("0"), ["service.name"]);
        assert_eq!(scope("1"), ["http.method", "http.status_code", "rpc.system"]);
        assert_eq!(scope("2"), ["duration", "kind", "name", "status"]);
        let (_, v) = call(&db, "GET", "/api/v2/search/tags", "scope=span", "");
        assert_eq!(get(&v, &["scopes"]).as_arr().unwrap().len(), 1);
        let (_, v) = call(&db, "GET", "/api/search/tags", "", "");
        assert_eq!(strs(&get(&v, &["tagNames"])), ["http.method", "http.status_code", "rpc.system", "service.name"]);

        let values = |path: &str, query: &str| -> Vec<(String, String)> {
            let (st, v) = call(&db, "GET", path, query, "");
            assert_eq!(st, 200);
            get(&v, &["tagValues"]).as_arr().unwrap().iter().map(|t| (get(t, &["type"]).as_str().unwrap().into(), get(t, &["value"]).as_str().unwrap().into())).collect()
        };
        let s = |v: &str| ("string".to_string(), v.to_string());
        let kw = |v: &str| ("keyword".to_string(), v.to_string());
        assert_eq!(values("/api/v2/search/tag/resource.service.name/values", ""), [s("frontend"), s("payments")]);
        assert_eq!(values("/api/v2/search/tag/resource.service.name/values", &q(r#"{ span.rpc.system = "grpc" }"#)), [s("payments")]);
        assert_eq!(values("/api/v2/search/tag/span.http.method/values", ""), [s("GET")]);
        assert_eq!(values("/api/v2/search/tag/status/values", ""), [kw("error"), kw("ok"), kw("unset")]);
        assert_eq!(values("/api/v2/search/tag/kind/values", ""), [kw("client"), kw("server")]);
        assert!(values("/api/v2/search/tag/name/values", "start=1&end=2").is_empty());

        let (_, v) = call(&db, "GET", "/api/search/tag/service.name/values", "", "");
        assert_eq!(strs(&get(&v, &["tagValues"])), ["frontend", "payments"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn discovery_reads_past_the_span_cap_and_checks_partial_blocks() {
        let (db, dir) = setup("complete_discovery");
        let store = db.traces.logs_store();
        let entry = |t, name: &str| LogEntry { t, line: name.into(), fields: Default::default() };
        let mut entries: Vec<_> = (0..=TAG_SCAN_CAP).map(|i| entry(T0 + i as i64, "frequent")).collect();
        entries.push(entry(T0 + 10_000_000_000, "late"));
        store.append("other", &[StreamData { labels: vec![("service.name".into(), "batch".into())], entries }]);
        let values = |tag: &str, query: &str| {
            let reply = tag_values(&db, "other", tag, query, false).unwrap();
            let data = parse_json_val(&reply.body, &mut 0).unwrap();
            strs(&get(&data, &["tagValues"]))
        };
        for flushed in [false, true] {
            if flushed { store.flush("other").unwrap(); }
            assert_eq!(values("name", ""), ["frequent", "late"]);
            assert_eq!(values("name", &q(r#"{ name =~ "la.*" }"#)), ["late"]);
            assert_eq!(values("resource.service.name", ""), ["batch"]);
            assert!(values("resource.service.name", "start=1700000001&end=1700000002").is_empty());
            assert_eq!(values("resource.service.name", "start=1700000009&end=1700000010"), ["batch"]);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_prometheus_metadata() {
        let (db, dir) = setup("prom");
        let data = |method: &str, path: &str, query: &str, body: &str| {
            let (st, v) = call(&db, method, path, query, body);
            assert_eq!((st, get(&v, &["status"]).as_str()), (200, Some("success")), "{path}?{query}");
            get(&v, &["data"])
        };
        assert_eq!(strs(&data("GET", "/api/v1/labels", "", "")), ["__name__", "code", "job"]);
        assert_eq!(strs(&data("POST", "/api/v1/labels", "", "match%5B%5D=up")), ["__name__", "job"]);
        assert_eq!(strs(&data("GET", "/api/v1/label/__name__/values", "", "")), ["http_requests_total", "up"]);
        assert_eq!(strs(&data("GET", "/api/v1/label/job/values", "start=0&end=10", "")), ["api"], "up is at t=50s");
        assert_eq!(strs(&data("GET", "/api/v1/label/code/values", "match[]=http_requests_total{code!=\"200\"}", "")), ["500"]);

        let series = data("GET", "/api/v1/series", "match%5B%5D=%7Bjob%3D~%22api%7Cnode%22%2Ccode%3D~%22.*%22%7D&match%5B%5D=up", "");
        assert_eq!(series.as_arr().unwrap().len(), 3);
        let series = data("POST", "/api/v1/series", "", "match%5B%5D=http_requests_total%7Bcode%3D%22500%22%7D");
        assert_eq!(get(&series, &["0", "code"]).as_str(), Some("500"));
        assert_eq!(get(&series, &["0", "job"]).as_str(), Some("api"));
        let (st, v) = call(&db, "GET", "/api/v1/series", "", "");
        assert_eq!((st, get(&v, &["status"]).as_str()), (400, Some("error")));

        assert!(get(&data("GET", "/api/v1/status/buildinfo", "", ""), &["version"]).as_str().is_some());
        assert!(data("GET", "/api/v1/metadata", "", "").as_obj().unwrap().is_empty());
        assert!(data("GET", "/api/v1/rules", "", "").as_obj().unwrap()["groups"].as_arr().unwrap().is_empty());
        assert!(data("POST", "/api/v1/query_exemplars", "", "query=up").as_arr().unwrap().is_empty());
        assert_eq!(call(&db, "POST", "/api/v1/query", "", "query=1%2B1&time=4").0, 200, "Grafana health probe");
        let (st, v) = call(&db, "POST", "/api/v1/query_range", "", "query=quantile_over_time%280.9%2Cup%5B1m%5D%29&start=0&end=10&step=1");
        assert_eq!((st, get(&v, &["status"]).as_str()), (400, Some("error")), "unsupported PromQL must not look like no data");
        assert_eq!(call(&db, "GET", "/api/metrics/query_range", "q=%7B%7D", "").0, 404);
        // Native Prometheus routes still fall through.
        let (st, v) = call(&db, "GET", "/api/v1/query", "query=up&time=60", "");
        assert_eq!((st, get(&v, &["data", "result", "0", "metric", "job"]).as_str()), (200, Some("node")));
        let _ = std::fs::remove_dir_all(dir);
    }
}
