//! Loki HTTP read API over `LogsStore`: `query_range`, `query`, `labels`, `label/{name}/values`,
//! `series`, `index/stats` (and a 501 `tail`), with a LogQL subset. Log timestamps are
//! nanoseconds, mirroring `POST /loki/api/v1/push`.

use crate::logs::{BlockRef, Direction, LogEntry, LogQuery, NumCmpOp, ScanStats, StreamStat};
use crate::metrics::{LabelMatcher, Labels, MatchOp};
use crate::server::url_decode_str;
use crate::sql::UnifiedDb;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

const NS: i64 = 1_000_000_000;
const HOUR: i64 = 3600 * NS;
const MAX_POINTS: i64 = 11_000;

type Resp = (u16, String);

pub(crate) fn route(
    db: &UnifiedDb,
    method: &str,
    path: &str,
    query_str: &str,
    tenant: &str,
    body: &[u8],
) -> Option<Resp> {
    let sub = path.strip_prefix("/loki/api/v1/")?;
    if (method != "GET" && method != "POST") || sub == "push" {
        return None;
    }
    let mut p = parse_params(query_str);
    if method == "POST" {
        p.extend(parse_params(std::str::from_utf8(body).unwrap_or("")));
    }
    let cx = Ctx { db, tenant, scan: Default::default() };
    let res = match sub {
        "query_range" => query(&cx, &p, true),
        "query" => query(&cx, &p, false),
        "labels" | "label" => label_names(&cx, &p),
        "series" => series(&cx, &p),
        "index/stats" => index_stats(&cx, &p),
        "index/volume" => index_volume(&cx, &p),
        // Grafana's Explore and Logs Drilldown probe these; empty answers keep the panels quiet.
        "index/volume_range" => Ok(success("matrix", "")),
        "patterns" => Ok("{\"status\":\"success\",\"data\":[]}".into()),
        "detected_labels" => Ok("{\"detectedLabels\":[]}".into()),
        "detected_fields" => Ok("{\"fields\":[],\"limit\":1000}".into()),
        "tail" => {
            return Some(err_resp(
                501,
                "tail (websocket streaming) is not supported; poll query_range instead",
            ));
        }
        _ => match sub.strip_prefix("label/").and_then(|r| r.strip_suffix("/values")) {
            Some(name) => label_values(&cx, &p, &url_decode_str(name)),
            None => return Some(err_resp(404, &format!("unsupported Loki endpoint {sub:?}"))),
        },
    };
    Some(match res {
        Ok(body) => (200, body),
        Err(e) => err_resp(400, &e),
    })
}

struct Ctx<'a> {
    db: &'a UnifiedDb,
    tenant: &'a str,
    /// Blocks the request's log reads saw and read, reported as Loki's store chunk counts.
    scan: std::cell::Cell<ScanStats>,
}

impl Ctx<'_> {
    fn add_scan(&self, s: ScanStats) {
        let mut total = self.scan.get();
        total.add(s);
        self.scan.set(total);
    }
}

fn err_resp(code: u16, msg: &str) -> Resp {
    let mut s = format!("{{\"code\":{code},\"status\":\"error\",\"message\":");
    json_str(&mut s, msg);
    s.push('}');
    (code, s)
}

// ---- params & time ----------------------------------------------------------

type Params = Vec<(String, String)>;

fn parse_params(s: &str) -> Params {
    s.split('&')
        .filter(|kv| !kv.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (url_decode_str(k), url_decode_str(v))
        })
        .collect()
}

fn param<'a>(p: &'a Params, name: &str) -> Option<&'a str> {
    p.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str()).filter(|v| !v.is_empty())
}

fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// Loki's rules: float seconds if it has a '.', integers of <=10 digits are seconds, longer
/// integers are nanoseconds, else RFC3339.
fn parse_time(s: &str) -> Result<i64, String> {
    let bad = || format!("cannot parse {s:?} to a valid timestamp");
    if let Some((a, b)) = s.split_once('.') {
        if !a.is_empty() && a.bytes().all(|c| c.is_ascii_digit()) && b.bytes().all(|c| c.is_ascii_digit()) {
            let frac: String = b.chars().chain(std::iter::repeat('0')).take(9).collect();
            return Ok(a.parse::<i64>().map_err(|_| bad())? * NS + frac.parse::<i64>().unwrap_or(0));
        }
        if let Ok(f) = s.parse::<f64>() {
            return Ok((f * 1e9) as i64);
        }
    }
    if let Ok(n) = s.parse::<i64>() {
        return Ok(if s.trim_start_matches('-').len() <= 10 { n * NS } else { n });
    }
    crate::logs::parse_rfc3339_ns(s).ok_or_else(bad)
}

/// Prometheus-style durations: `5m`, `1h30m`, `250ms`, `1d`, `1w`, `1y`.
fn parse_duration(s: &str) -> Result<i64, String> {
    let bad = || format!("invalid duration {s:?}");
    let b = s.as_bytes();
    let (mut i, mut total) = (0usize, 0f64);
    if b.is_empty() {
        return Err(bad());
    }
    while i < b.len() {
        let st = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
            i += 1;
        }
        let num: f64 = s[st..i].parse().map_err(|_| bad())?;
        let us = i;
        while i < b.len() && b[i].is_ascii_alphabetic() {
            i += 1;
        }
        let unit = match &s[us..i] {
            "ns" => 1,
            "us" => 1_000,
            "ms" => 1_000_000,
            "s" => NS,
            "m" => 60 * NS,
            "h" => HOUR,
            "d" => 24 * HOUR,
            "w" => 7 * 24 * HOUR,
            "y" => 365 * 24 * HOUR,
            _ => return Err(bad()),
        };
        total += num * unit as f64;
    }
    Ok(total as i64)
}

/// Returns `(start, end)` honoring `start`, `end`, and `since`.
fn time_range(p: &Params, default_since: i64) -> Result<(i64, i64), String> {
    let end = param(p, "end").map(parse_time).transpose()?.unwrap_or_else(now_ns);
    let since = param(p, "since").map(parse_duration).transpose()?.unwrap_or(default_since);
    let start = param(p, "start").map(parse_time).transpose()?.unwrap_or(end - since);
    if end < start {
        return Err("end timestamp must not be before or equal to start time".into());
    }
    Ok((start, end))
}

// ---- JSON output -----------------------------------------------------------

pub(crate) fn json_str(out: &mut String, s: &str) {
    out.push('"');
    let (bytes, mut start, mut i) = (s.as_bytes(), 0, 0);
    // Escapes are ASCII, so every cut falls on a character boundary.
    while i < bytes.len() {
        // Skip eight bytes at a time while none is a control byte, quote or backslash.
        if let Some(word) = bytes.get(i..i + 8) {
            const ONES: u64 = 0x0101_0101_0101_0101;
            let w = u64::from_le_bytes(word.try_into().unwrap());
            let zero = |v: u64| v.wrapping_sub(ONES) & !v;
            if (w.wrapping_sub(0x20 * ONES) & !w | zero(w ^ (b'"' as u64 * ONES)) | zero(w ^ (b'\\' as u64 * ONES))) & (0x80 * ONES) == 0 {
                i += 8;
                continue;
            }
        }
        let byte = bytes[i];
        i += 1;
        if byte >= 0x20 && byte != b'"' && byte != b'\\' { continue; }
        out.push_str(&s[start..i - 1]);
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            byte => { let _ = write!(out, "\\u{byte:04x}"); }
        }
        start = i;
    }
    out.push_str(&s[start..]);
    out.push('"');
}

/// Emit ordinary UTF-8 runs directly; escapes use at most six stack bytes.
pub(crate) fn write_json_str(out: &mut impl std::io::Write, value: &str) -> std::io::Result<()> {
    out.write_all(b"\"")?;
    let bytes = value.as_bytes();
    let mut start = 0;
    for (i, &byte) in bytes.iter().enumerate() {
        if byte >= 0x20 && byte != b'"' && byte != b'\\' { continue; }
        out.write_all(&bytes[start..i])?;
        match byte {
            b'"' => out.write_all(b"\\\"")?,
            b'\\' => out.write_all(b"\\\\")?,
            b'\n' => out.write_all(b"\\n")?,
            b'\r' => out.write_all(b"\\r")?,
            b'\t' => out.write_all(b"\\t")?,
            byte => {
                const HEX: &[u8] = b"0123456789abcdef";
                out.write_all(&[b'\\', b'u', b'0', b'0', HEX[(byte >> 4) as usize], HEX[(byte & 15) as usize]])?;
            }
        }
        start = i + 1;
    }
    out.write_all(&bytes[start..])?;
    out.write_all(b"\"")
}

fn json_labels(out: &mut String, labels: &[(String, String)]) {
    out.push('{');
    for (i, (k, v)) in labels.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_str(out, k);
        out.push(':');
        json_str(out, v);
    }
    out.push('}');
}

fn sec_str(t: i64) -> String {
    let ms = t.div_euclid(1_000_000);
    let (s, r) = (ms.div_euclid(1000), ms.rem_euclid(1000));
    if r == 0 {
        s.to_string()
    } else {
        format!("{s}.{r:03}").trim_end_matches('0').to_string()
    }
}

fn val_str(v: f64) -> String {
    if v.is_nan() {
        "NaN".into()
    } else if v.is_infinite() {
        if v > 0.0 { "+Inf".into() } else { "-Inf".into() }
    } else {
        format!("{v}")
    }
}

fn success(result_type: &str, result: &str) -> String {
    format!(
        "{{\"status\":\"success\",\"data\":{{\"resultType\":\"{result_type}\",\"result\":[{result}],\"stats\":{{}}}}}}"
    )
}

/// `success` reporting the request's block reads as Loki's store chunk stats.
fn success_scanned(cx: &Ctx, result_type: &str, result: &str) -> String {
    format!("{}{result}{}", success_head(result_type), scanned_tail(cx))
}

fn success_head(result_type: &str) -> String {
    format!("{{\"status\":\"success\",\"data\":{{\"resultType\":\"{result_type}\",\"result\":[")
}

fn scanned_tail(cx: &Ctx) -> String {
    let s = cx.scan.get();
    format!(
        "],\"stats\":{{\"querier\":{{\"store\":{{\"totalChunksRef\":{},\"totalChunksDownloaded\":{}}}}}}}}}}}",
        s.blocks, s.blocks_read
    )
}

// ---- LogQL AST ---------------------------------------------------------------

#[derive(Debug)]
struct Pat(crate::promql::Regex);

impl Pat {
    fn parse(raw: &str, anchored: bool) -> Result<Pat, String> {
        if anchored {
            crate::promql::Regex::new(raw).map(Pat)
        } else {
            let (flags, body) = raw.strip_prefix("(?i)").map_or(("", raw), |s| ("(?i)", s));
            crate::promql::Regex::new(&format!("{flags}.*(?:{body}).*")).map(Pat)
        }
    }

    fn matches(&self, s: &str) -> bool { self.0.is_match(s) }
}

#[derive(Debug)]
struct Matcher {
    name: String,
    op: MatchOp,
    value: String,
    pat: Option<Pat>,
}

impl Matcher {
    fn new(name: String, op: MatchOp, value: String) -> Result<Self, String> {
        let pat = match op {
            MatchOp::Regex | MatchOp::NotRegex => Some(Pat::parse(&value, true)?),
            _ => None,
        };
        Ok(Self { name, op, value, pat })
    }

    fn matches_value(&self, v: &str) -> bool {
        match (&self.op, &self.pat) {
            (MatchOp::Eq, _) => v == self.value,
            (MatchOp::NotEq, _) => v != self.value,
            (MatchOp::Regex, Some(p)) => p.matches(v),
            (_, p) => !p.as_ref().is_some_and(|p| p.matches(v)),
        }
    }

    fn matches(&self, labels: &[(String, String)]) -> bool {
        self.matches_value(labels.iter().find(|(k, _)| *k == self.name).map_or("", |(_, v)| v))
    }

    /// The store's own regex matcher handles plain alternations and one-sided `.*`; pushing
    /// those lets it skip non-matching blocks before decoding them.
    fn store_matcher(&self) -> Option<LabelMatcher> {
        let push = self.pat.is_none() || crate::promql::store_regex_exact(&self.value);
        push.then(|| LabelMatcher { name: self.name.clone(), op: self.op.clone(), value: self.value.clone() })
    }
}

#[derive(Debug)]
enum Stage {
    Contains(bool, String),
    LineRe(bool, Pat),
    ContainsAny(bool, Vec<String>),
    Json,
    Logfmt { strict: bool, keep_empty: bool },
    Filter(String, LabelCmp),
    Drop(Vec<String>),
    Keep(Vec<String>),
}

impl Stage {
    /// Whether a `| drop` / `| keep` stage leaves label `k` in place.
    fn retains(&self, k: &str) -> bool {
        match self {
            Stage::Drop(names) => !names.iter().any(|n| n == k),
            Stage::Keep(names) => names.iter().any(|n| n == k),
            _ => true,
        }
    }
}

#[derive(Debug)]
enum LabelCmp {
    Str(Matcher),
    Num(NumCmpOp, f64),
}

#[derive(Debug)]
struct LogExpr {
    matchers: Vec<Matcher>,
    stages: Vec<Stage>,
}

#[derive(Clone, Copy, Debug)]
enum RangeFn {
    Count,
    Rate,
    Bytes,
    BytesRate,
}

#[derive(Clone, Copy, Debug)]
enum AggOp {
    Sum,
    Min,
    Max,
    Avg,
    Count,
}

#[derive(Debug)]
enum Expr {
    Log(LogExpr),
    Range(RangeFn, LogExpr, i64),
    Agg(AggOp, Vec<String>, Box<Expr>),
    Num(f64),
    Vector(f64),
    Bin(char, Box<Expr>, Box<Expr>),
}

/// Label lookup for filters and grouping: stream labels first, then the store's parsed fields
/// (JSON keys, structured metadata), matching `a_b` against a nested field stored as `a.b`.
fn lookup<'a>(labels: &'a Labels, fields: &'a crate::logs::Fields, name: &str) -> Option<&'a str> {
    labels
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
        .or_else(|| fields.get(name))
        .or_else(|| {
            fields
                .iter()
                .find(|(k, _)| matches_field_name(k, name))
                .map(|(_, v)| v)
        })
}

fn matches_field_name(k: &str, name: &str) -> bool {
    k.len() == name.len() && k.bytes().zip(name.bytes()).all(|(a, b)| a == b || (b == b'_' && !a.is_ascii_alphanumeric()))
}

/// Loki's extracted-label key rule: non `[A-Za-z0-9_]` to `_`, and `_` before a leading digit.
fn sanitize(k: &str) -> String {
    let lead = k.starts_with(|c: char| c.is_ascii_digit()).then_some('_');
    lead.into_iter().chain(k.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })).collect()
}

/// Loki's `| logfmt`: `k=v` and `k="quoted"` pairs appended to `out` (last duplicate wins),
/// renamed `<k>_extracted` when they collide with a stream label. Bare keys and empty values
/// are skipped unless `keep_empty`. Malformed pairs (empty or quoted key, unterminated quote)
/// are skipped; `strict` stops at the first one and sets `__error__` as Loki does. A JSON line
/// is left alone since Grafana appends `| logfmt` to every query.
fn logfmt(line: &str, stream: &Labels, strict: bool, keep_empty: bool, out: &mut Labels) {
    if line.trim_start().starts_with('{') {
        return;
    }
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] <= b' ' {
            i += 1;
            continue;
        }
        let ks = i;
        while i < b.len() && b[i] > b' ' && b[i] != b'=' && b[i] != b'"' {
            i += 1;
        }
        let key = &line[ks..i];
        let mut bad = key.is_empty() || b.get(i) == Some(&b'"');
        let mut val = String::new();
        if !bad && b.get(i) == Some(&b'=') {
            i += 1;
            if b.get(i) == Some(&b'"') {
                i += 1;
                let vs = i;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                if i >= b.len() {
                    bad = true;
                } else {
                    let mut cs = line[vs..i].chars();
                    while let Some(c) = cs.next() {
                        val.push(match c {
                            '\\' => match cs.next() {
                                Some('n') => '\n',
                                Some('t') => '\t',
                                Some('r') => '\r',
                                Some(e) => e,
                                None => break,
                            },
                            c => c,
                        });
                    }
                    i += 1;
                }
            } else {
                let vs = i;
                while i < b.len() && b[i] > b' ' {
                    i += 1;
                }
                val.push_str(&line[vs..i]);
            }
        }
        if bad {
            if strict {
                out.retain(|(k, _)| k != "__error__");
                out.push(("__error__".into(), "LogfmtParserErr".into()));
                return;
            }
            while i < b.len() && b[i] > b' ' {
                i += 1;
            }
            continue;
        }
        if val.is_empty() && !keep_empty {
            continue;
        }
        let mut k = sanitize(key);
        if stream.iter().any(|(sk, _)| *sk == k) {
            k.push_str("_extracted");
        }
        out.retain(|(ok, _)| *ok != k);
        out.push((k, val));
    }
}

impl LogExpr {
    /// The store query for the selector and the `|=` filters the store can prune blocks by.
    fn store_query(&self, min_t: i64, max_t: i64) -> LogQuery {
        LogQuery {
            min_t,
            max_t,
            matchers: self.matchers.iter().filter_map(Matcher::store_matcher).collect(),
            line_contains: self
                .stages
                .iter()
                .filter_map(|s| match s {
                    Stage::Contains(false, n) => Some(n.clone()),
                    _ => None,
                })
                .collect(),
            line_any: self.stages.iter().find_map(|s| match s {
                Stage::ContainsAny(false, terms) => Some(terms.clone()),
                _ => None,
            }).unwrap_or_default(),
            // JSON-derived fields can be narrowed by their spelling. Logfmt has its own parser.
            field_literals: self.stages.iter().filter_map(|s| match s {
                Stage::Filter(name, LabelCmp::Str(m)) if m.op == MatchOp::Eq && crate::logs::derivable_literal(&m.value) =>
                    Some((name.clone(), m.value.clone())),
                _ => None,
            }).filter(|_| !self.stages.iter().any(|s| matches!(s, Stage::Logfmt { .. }))).collect(),
            limit: 0,
            ..Default::default()
        }
    }

    /// Feeds `rows` the stored rows in `[min_t, max_t]` of every stream the selector keeps,
    /// using the index or timestamp columns for counts grouped by stream labels.
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        cx: &Ctx,
        min_t: i64,
        max_t: i64,
        count_labels: Option<&[String]>,
        exact_filtered_count: bool,
        whole_window: &dyn Fn(&BlockRef) -> bool,
        count: &mut dyn FnMut(&BlockRef, Result<&[i64], usize>),
        single_field: Option<(&str, &mut dyn FnMut(&BlockRef, &[i64], &[u8], &[(u32, u32)]))>,
        rows: &mut dyn FnMut(&Labels, Vec<LogEntry>),
    ) -> Result<(), String> {
        let q = self.store_query(min_t, max_t);
        let logs = &cx.db.logs;
        // Grouping keys are usually stream labels, which the count index lists per block; a
        // block whose labels lack one opens its object later and reads rows. Keys after
        // `| json` are usually fields, so those objects open at once.
        let index = count_labels.is_some()
            && !exact_filtered_count
            && !self.stages.iter().any(|s| matches!(s, Stage::Json));
        let mut plan = logs.plan_block_reads(cx.tenant, &q, index)?;
        let (mut timestamps, mut read) = (Vec::new(), Vec::new());
        let label_check = count_labels;
        for i in 0..plan.blocks.len() {
            let b = &plan.blocks[i];
            if !self.matchers.iter().all(|m| m.matches(&b.labels)) {
                continue;
            }
            if label_check.is_some_and(|names| names.iter().all(|k| b.labels.iter().any(|(l, _)| l == k))) {
                if !exact_filtered_count {
                    if whole_window(b) {
                        count(b, Err(b.rows));
                        continue;
                    }
                    if b.ts_range.is_some() {
                        timestamps.push(i);
                        continue;
                    }
                } else if plan.block_has_exact_lines(i) {
                    let n = plan.narrowed_len(i);
                    let b = &plan.blocks[i];
                    if whole_window(b) {
                        count(b, Err(n));
                        continue;
                    }
                    if b.ts_range.is_some() {
                        timestamps.push(i);
                        continue;
                    }
                }
            }
            read.push(i);
        }
        // An object with no catalog of its fields is an older one, read whole. `| json` names
        // a field by `sanitize`, a bare grouping by `matches_field_name`.
        let pick = |k: &str| count_labels.is_some_and(|names| names.iter().any(|name| matches_field_name(k, name) || sanitize(k) == *name));
        if let Some((_, sf_cb)) = single_field {
            read = logs.read_single_field_each(&mut plan, &read, &pick, |b, ts, arena, spans| sf_cb(b, ts, arena, spans));
        }
        logs.read_blocks_each(&mut plan, &read, count_labels.map(|_| &pick as &crate::logs::FieldPick), |b, entries| match entries {
            Ok(entries) => rows(&b.labels, entries),
            Err(e) => eprintln!("logs: skipping a block of {e}"),
        });
        logs.read_block_times_filtered(&mut plan, &timestamps, exact_filtered_count, |block, times| count(block, Ok(times)))?;
        cx.add_scan(plan.stats);
        for sd in logs.head_streams(cx.tenant, &q) {
            if self.matchers.iter().all(|m| m.matches(&sd.labels)) {
                rows(&sd.labels, sd.entries);
            }
        }
        Ok(())
    }

    /// Runs the stages in order over one entry: `None` if filtered out, else the `| logfmt`
    /// labels. A label filter sees only labels a previous `| drop` / `| keep` left in place.
    fn run(&self, labels: &Labels, e: &LogEntry) -> Option<Labels> {
        let mut parsed = Labels::new();
        let mut removed: Vec<&Stage> = Vec::new();
        for s in &self.stages {
            let pass = match s {
                Stage::Contains(neg, n) => e.line.contains(n.as_str()) != *neg,
                Stage::ContainsAny(neg, terms) => terms.iter().any(|term| e.line.contains(term)) != *neg,
                Stage::LineRe(neg, p) => p.matches(&e.line) != *neg,
                Stage::Logfmt { strict, keep_empty } => {
                    logfmt(&e.line, labels, *strict, *keep_empty, &mut parsed);
                    true
                }
                Stage::Filter(name, cmp) => {
                    let v = if removed.iter().any(|r| !r.retains(name)) {
                        None
                    } else {
                        parsed.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_str()).or_else(|| lookup(labels, &e.fields, name))
                    };
                    match cmp {
                        LabelCmp::Str(m) => m.matches_value(v.unwrap_or("")),
                        LabelCmp::Num(op, rhs) => v.and_then(|v| v.parse::<f64>().ok()).is_some_and(|l| op.eval(l, *rhs)),
                    }
                }
                Stage::Drop(_) | Stage::Keep(_) => {
                    removed.push(s);
                    true
                }
                Stage::Json => true,
            };
            if !pass {
                return None;
            }
        }
        Some(parsed)
    }

    fn reshapes(&self) -> bool {
        self.stages.iter().any(|s| matches!(s, Stage::Json | Stage::Logfmt { .. } | Stage::Drop(_) | Stage::Keep(_)))
    }

    /// Output labels: `| json` adds every parsed field (Loki renames collisions to
    /// `<name>_extracted`), then the `| logfmt` labels from `run`; `hint` names missing from the
    /// result are filled from parsed fields so `sum by (level)` groups JSON logs without an
    /// explicit parser stage. Given `only`, the result keeps just those names.
    fn out_labels(&self, labels: &Labels, e: &LogEntry, parsed: &Labels, hint: &[String], only: Option<&[String]>) -> Labels {
        let mut out: Labels = labels.iter().filter(|(k, _)| only.is_none_or(|only| only.contains(k))).cloned().collect();
        if self.stages.iter().any(|s| matches!(s, Stage::Json)) {
            for (k, v) in &e.fields {
                let mut n = sanitize(k);
                if labels.iter().any(|(lk, _)| *lk == n) {
                    n.push_str("_extracted");
                }
                if only.is_none_or(|only| only.contains(&n)) {
                    out.push((n, v.to_string()));
                }
            }
        }
        for (k, v) in parsed {
            out.retain(|(ok, _)| ok != k);
            out.push((k.clone(), v.clone()));
        }
        for h in hint {
            if !out.iter().any(|(k, _)| k == h) {
                if let Some(v) = lookup(labels, &e.fields, h) {
                    out.push((h.clone(), v.to_string()));
                }
            }
        }
        for s in &self.stages {
            out.retain(|(k, _)| s.retains(k));
        }
        if let Some(only) = only {
            out.retain(|(k, _)| only.contains(k));
        }
        crate::metrics::canonical_labels(&mut out);
        out
    }
}

// ---- LogQL parser ------------------------------------------------------------

struct P<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while let Some(c) = self.s[self.i..].chars().next().filter(|c| c.is_whitespace()) {
            self.i += c.len_utf8();
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.ws();
        self.s[self.i..].chars().next()
    }
    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        let ok = self.s[self.i..].starts_with(t);
        if ok {
            self.i += t.len();
        }
        ok
    }
    fn err(&self, msg: impl std::fmt::Display) -> String {
        format!("parse error at position {}: {msg}", self.i + 1)
    }
    fn expect(&mut self, t: &str) -> Result<(), String> {
        if self.eat(t) { Ok(()) } else { Err(self.err(format!("expected {t:?}"))) }
    }
    fn ident(&mut self) -> Option<&'a str> {
        self.ws();
        let r = &self.s[self.i..];
        let n = r
            .char_indices()
            .find(|&(j, c)| !(c == '_' || c.is_ascii_alphabetic() || (j > 0 && c.is_ascii_digit())))
            .map_or(r.len(), |(j, _)| j);
        (n > 0).then(|| {
            self.i += n;
            &r[..n]
        })
    }
    fn string(&mut self) -> Result<String, String> {
        self.ws();
        let r = &self.s[self.i..];
        if let Some(raw) = r.strip_prefix('`') {
            let end = raw.find('`').ok_or_else(|| self.err("unterminated raw string"))?;
            self.i += end + 2;
            return Ok(raw[..end].to_string());
        }
        if !r.starts_with('"') {
            return Err(self.err("expected string"));
        }
        let mut out = String::new();
        let mut it = r.char_indices().skip(1);
        while let Some((j, c)) = it.next() {
            match c {
                '"' => {
                    self.i += j + 1;
                    return Ok(out);
                }
                '\\' => match it.next().map(|(_, c)| c) {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some(c) => out.push(c),
                    None => break,
                },
                c => out.push(c),
            }
        }
        Err(self.err("unterminated string"))
    }
    fn number(&mut self) -> Result<f64, String> {
        self.ws();
        let r = &self.s[self.i..];
        let n = r.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(r.len());
        if r[n..].starts_with(|c: char| c.is_ascii_alphabetic()) {
            return Err(self.err("duration and byte-size literals are not supported here"));
        }
        let v = r[..n].parse().map_err(|_| self.err("expected number"))?;
        self.i += n;
        Ok(v)
    }
    fn range(&mut self) -> Result<i64, String> {
        self.expect("[")?;
        let end = self.s[self.i..].find(']').ok_or_else(|| self.err("expected ']'"))?;
        let d = parse_duration(self.s[self.i..self.i + end].trim()).map_err(|e| self.err(e))?;
        self.i += end + 1;
        Ok(d)
    }

    fn expr(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op = if self.eat("+") { '+' } else if self.eat("-") { '-' } else { return Ok(l) };
            l = Expr::Bin(op, Box::new(l), Box::new(self.mul()?));
        }
    }
    fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        loop {
            let op = if self.eat("*") { '*' } else if self.eat("/") { '/' } else { return Ok(l) };
            l = Expr::Bin(op, Box::new(l), Box::new(self.unary()?));
        }
    }
    fn unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some('(') => {
                self.i += 1;
                let e = self.expr()?;
                self.expect(")")?;
                return Ok(e);
            }
            Some('{') => return Ok(Expr::Log(self.log_expr()?)),
            Some(c) if c.is_ascii_digit() => return Ok(Expr::Num(self.number()?)),
            _ => {}
        }
        let name = self.ident().ok_or_else(|| self.err("expected expression"))?;
        let rf = match name {
            "vector" => {
                self.expect("(")?;
                let n = self.number()?;
                self.expect(")")?;
                return Ok(Expr::Vector(n));
            }
            "count_over_time" => RangeFn::Count,
            "rate" => RangeFn::Rate,
            "bytes_over_time" => RangeFn::Bytes,
            "bytes_rate" => RangeFn::BytesRate,
            "sum" | "min" | "max" | "avg" | "count" => {
                let op = match name {
                    "sum" => AggOp::Sum,
                    "min" => AggOp::Min,
                    "max" => AggOp::Max,
                    "avg" => AggOp::Avg,
                    _ => AggOp::Count,
                };
                let mut by = self.grouping()?;
                self.expect("(")?;
                let inner = self.expr()?;
                self.expect(")")?;
                if by.is_none() {
                    by = self.grouping()?;
                }
                return Ok(Expr::Agg(op, by.unwrap_or_default(), Box::new(inner)));
            }
            _ => {
                return Err(self.err(format!(
                    "{name:?} is not supported; supported: count_over_time, rate, bytes_over_time, \
                     bytes_rate, sum/min/max/avg/count [by (...)], vector(), + - * /"
                )));
            }
        };
        self.expect("(")?;
        let sel = self.selector()?;
        let mut range = if self.peek() == Some('[') { Some(self.range()?) } else { None };
        let stages = self.stages()?;
        if range.is_none() {
            range = Some(self.range()?);
        }
        self.expect(")")?;
        Ok(Expr::Range(rf, LogExpr { matchers: sel, stages }, range.unwrap()))
    }
    fn grouping(&mut self) -> Result<Option<Vec<String>>, String> {
        let save = self.i;
        match self.ident() {
            Some("by") => {}
            Some("without") => return Err(self.err("`without` grouping is not supported; use `by`")),
            _ => {
                self.i = save;
                return Ok(None);
            }
        }
        self.expect("(")?;
        let mut names = Vec::new();
        while !self.eat(")") {
            names.push(self.ident().ok_or_else(|| self.err("expected label name"))?.to_string());
            if !self.eat(",") {
                self.expect(")")?;
                break;
            }
        }
        Ok(Some(names))
    }
    fn log_expr(&mut self) -> Result<LogExpr, String> {
        let matchers = self.selector()?;
        Ok(LogExpr { matchers, stages: self.stages()? })
    }
    fn selector(&mut self) -> Result<Vec<Matcher>, String> {
        self.expect("{")?;
        let mut ms = Vec::new();
        while !self.eat("}") {
            let name = self.ident().ok_or_else(|| self.err("expected label name"))?.to_string();
            let op = self.match_op().ok_or_else(|| self.err("expected =, !=, =~ or !~"))?;
            let v = self.string()?;
            ms.push(Matcher::new(name, op, v).map_err(|e| self.err(e))?);
            if !self.eat(",") {
                self.expect("}")?;
                break;
            }
        }
        if ms.iter().all(|m| m.matches_value("")) {
            return Err(self.err(
                "queries require at least one regexp or equality matcher that does not have an empty-compatible value",
            ));
        }
        Ok(ms)
    }
    fn match_op(&mut self) -> Option<MatchOp> {
        [("=~", MatchOp::Regex), ("!~", MatchOp::NotRegex), ("!=", MatchOp::NotEq), ("=", MatchOp::Eq)]
            .into_iter()
            .find(|(t, _)| self.eat(t))
            .map(|(_, op)| op)
    }
    fn stages(&mut self) -> Result<Vec<Stage>, String> {
        let mut out = Vec::new();
        loop {
            if self.eat("|=") {
                out.push(Stage::Contains(false, self.string()?));
            } else if self.eat("!=") {
                out.push(Stage::Contains(true, self.string()?));
            } else if self.eat("|~") || self.eat("!~") {
                let neg = self.s[..self.i].ends_with("!~");
                let pattern = self.string()?;
                let regex = Pat::parse(&pattern, false).map_err(|e| self.err(e))?;
                let terms: Vec<_> = pattern.split('|').collect();
                if terms.len() <= 64 && terms.iter().all(|s| !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || "_-:/ ,=@".contains(c))) {
                    out.push(Stage::ContainsAny(neg, terms.into_iter().map(str::to_owned).collect()));
                } else {
                    out.push(Stage::LineRe(neg, regex));
                }
            } else if self.eat("|") {
                let kw = self.ident().ok_or_else(|| self.err("expected pipeline stage"))?;
                out.push(match kw {
                    "json" => {
                        if matches!(self.peek(), Some(c) if c.is_ascii_alphabetic()) {
                            return Err(self.err("`| json` with parameters is not supported"));
                        }
                        Stage::Json
                    }
                    "logfmt" => {
                        let (mut strict, mut keep_empty) = (false, false);
                        loop {
                            if self.eat("--strict") {
                                strict = true;
                            } else if self.eat("--keep-empty") {
                                keep_empty = true;
                            } else {
                                break;
                            }
                        }
                        if matches!(self.peek(), Some(c) if c.is_ascii_alphabetic() || c == '_') {
                            return Err(self.err("`| logfmt` with parameters is not supported"));
                        }
                        Stage::Logfmt { strict, keep_empty }
                    }
                    "drop" | "keep" => {
                        let mut names = vec![self.ident().ok_or_else(|| self.err("expected label name"))?.to_string()];
                        while self.eat(",") {
                            names.push(self.ident().ok_or_else(|| self.err("expected label name"))?.to_string());
                        }
                        if matches!(self.peek(), Some('=' | '!')) {
                            return Err(self.err(format!("`| {kw}` with matchers is not supported")));
                        }
                        if kw == "drop" { Stage::Drop(names) } else { Stage::Keep(names) }
                    }
                    "regexp" | "pattern" | "unpack" | "line_format" | "label_format" | "decolorize" | "unwrap"
                    | "distinct" => {
                        return Err(self.err(format!(
                            "`| {kw}` is not supported; supported stages: |= != |~ !~, | json, | logfmt, | drop, | keep, label filters"
                        )));
                    }
                    name => self.label_filter(name.to_string())?,
                });
            } else {
                return Ok(out);
            }
        }
    }
    fn label_filter(&mut self, name: String) -> Result<Stage, String> {
        let ops = [
            ("==", NumCmpOp::Eq),
            ("!=", NumCmpOp::NotEq),
            (">=", NumCmpOp::Gte),
            ("<=", NumCmpOp::Lte),
            ("=~", NumCmpOp::Eq),
            ("!~", NumCmpOp::Eq),
            (">", NumCmpOp::Gt),
            ("<", NumCmpOp::Lt),
            ("=", NumCmpOp::Eq),
        ];
        let (tok, nop) = ops.into_iter().find(|(t, _)| self.eat(t)).ok_or_else(|| self.err("expected label filter operator"))?;
        if matches!(self.peek(), Some('"' | '`')) {
            let op = match tok {
                "=" | "==" => MatchOp::Eq,
                "!=" => MatchOp::NotEq,
                "=~" => MatchOp::Regex,
                "!~" => MatchOp::NotRegex,
                _ => return Err(self.err(format!("operator {tok} needs a number"))),
            };
            let v = self.string()?;
            let m = Matcher::new(name.clone(), op, v).map_err(|e| self.err(e))?;
            return Ok(Stage::Filter(name, LabelCmp::Str(m)));
        }
        if tok == "=~" || tok == "!~" {
            return Err(self.err("regex label filter needs a string"));
        }
        Ok(Stage::Filter(name, LabelCmp::Num(nop, self.number()?)))
    }
}

fn parse_logql(s: &str) -> Result<Expr, String> {
    let mut p = P { s, i: 0 };
    let e = p.expr()?;
    if p.peek().is_some() {
        return Err(p.err("unexpected input; this LogQL subset does not support it"));
    }
    Ok(e)
}

fn parse_selector_param(q: &str) -> Result<Vec<Matcher>, String> {
    match parse_logql(q)? {
        Expr::Log(le) => Ok(le.matchers),
        _ => Err("expected a stream selector".into()),
    }
}

// ---- evaluation --------------------------------------------------------------

enum Val {
    Scalar(f64),
    /// Values aligned to the evaluation timestamps; `None` = no sample at that step.
    Series(Vec<(Labels, Vec<Option<f64>>)>),
}

/// Appends rows at `(time, bytes)` to `pts` as weighted points `(time, rows, bytes)`, one per
/// run of rows between consecutive window `edges` (sorted), since every window holds all of
/// such a run or none of it. Rows outside every window are dropped.
fn push_runs(edges: &[i64], pts: &mut Vec<(i64, u64, u64)>, rows: impl Iterator<Item = (i64, u64)>) {
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for (t, b) in rows {
        if lo < t && t <= hi {
            let p = pts.last_mut().unwrap();
            p.1 += 1;
            p.2 += b;
            continue;
        }
        // Window `(s - range, s]` holds `t` the same way for every `t` in `(edges[j-1], edges[j]]`.
        let j = edges.partition_point(|&e| e < t);
        (lo, hi) = (i64::MAX, i64::MIN);
        if j > 0 && j < edges.len() {
            (lo, hi) = (edges[j - 1], edges[j]);
            pts.push((t, 1, b));
        }
    }
}

/// `summed`: the caller sums series by `hint` alone, so other labels may be dropped early.
fn eval(cx: &Ctx, e: &Expr, ts: &[i64], hint: &[String], summed: bool) -> Result<Val, String> {
    Ok(match e {
        Expr::Num(n) => Val::Scalar(*n),
        Expr::Vector(n) => Val::Series(vec![(Vec::new(), vec![Some(*n); ts.len()])]),
        Expr::Log(_) => return Err("log query used where a metric query is expected".into()),
        Expr::Range(f, le, range) => {
            let mut groups: HashMap<Labels, Vec<(i64, u64, u64)>> = HashMap::new();
            let empty = LogEntry { t: 0, line: String::new(), fields: Default::default() };
            let json = le.stages.iter().any(|s| matches!(s, Stage::Json));
            // Under a sum, `| json` need derive only the grouping fields. A `_extracted` key
            // names a field a label shadows, which only the whole row holds.
            let only = (summed && !(json && hint.iter().any(|h| h.ends_with("_extracted")))).then_some(hint);
            let keyed = !le.stages.iter().any(|s| matches!(s, Stage::Logfmt { .. } | Stage::Drop(_) | Stage::Keep(_)))
                && (!json || only.is_some());
            // A block whose labels hold every grouping key gives all its rows one key.
            let fixed = |labels: &Labels| keyed && hint.iter().all(|h| labels.iter().any(|(k, _)| k == h));
            // A block with no window edge inside it counts the same in every window, so a bare
            // count reads only its row count. `[lo, hi)` holds an edge `e` when lo <= e < hi.
            let by_meta = matches!(f, RangeFn::Count | RangeFn::Rate) && keyed && le.stages.iter().all(|s| matches!(s, Stage::Json));
            let pos_contains = le.stages.iter().any(|s| matches!(s, Stage::Contains(false, n) if !n.is_empty()));
            let pos_any = le.stages.iter().filter(|s| matches!(s, Stage::ContainsAny(false, _))).count();
            let exact_filtered = matches!(f, RangeFn::Count | RangeFn::Rate)
                && keyed
                && !by_meta
                && !(pos_contains && pos_any > 0)
                && pos_any <= 1
                && le.stages.iter().all(|s| match s {
                    Stage::Json => true,
                    Stage::Contains(false, n) => !n.is_empty(),
                    Stage::ContainsAny(false, terms) => !terms.is_empty() && !terms.iter().any(String::is_empty),
                    _ => false,
                });
            let no_edge = |lo: i64, hi: i64, shift: i64| {
                let i = ts.partition_point(|&t| t - shift < lo);
                i == ts.len() || ts[i] - shift >= hi
            };
            let mut counted = BTreeMap::<Labels, Vec<(i64, u64, u64)>>::new();
            let whole_window = |b: &BlockRef| no_edge(b.min_t, b.max_t, 0) && no_edge(b.min_t, b.max_t, *range);
            let (start, end) = (ts[0] - range + 1, *ts.last().unwrap());
            let mut edges: Vec<i64> = ts.iter().flat_map(|&t| [t - range, t]).collect();
            edges.sort_unstable();
            edges.dedup();
            let mut count = |b: &BlockRef, res: Result<&[i64], usize>| {
                match res {
                    Ok(times) => {
                        if !times.is_empty() {
                            let key = le.out_labels(&b.labels, &empty, &Labels::new(), hint, only);
                            let pts = counted.entry(key).or_default();
                            push_runs(&edges, pts, times.iter().map(|&t| (t, 0)));
                        }
                    }
                    Err(n) => {
                        if n > 0 {
                            let key = le.out_labels(&b.labels, &empty, &Labels::new(), hint, only);
                            counted.entry(key).or_default().push((b.max_t, n as u64, 0));
                        }
                    }
                }
            };
            // Single-field grouped JSON counts aggregate by raw JSON lexeme per block first,
            // unquoting and building `Labels` once per distinct value instead of once per row.
            let single_json_group: Option<&str> = (by_meta
                && only.is_some()
                && hint.len() == 1
                && matches!(le.stages.as_slice(), [Stage::Json]))
                .then(|| hint[0].as_str());
            let mut raw_groups: HashMap<Vec<u8>, Vec<(i64, u64, u64)>> = HashMap::new();
            let mut sf_handler = |_: &BlockRef, block_ts: &[i64], arena: &[u8], spans: &[(u32, u32)]| {
                if block_ts.is_empty() { return; }
                let mut by_lex: HashMap<&[u8], Vec<i64>> = HashMap::new();
                for (&t, &(s, e)) in block_ts.iter().zip(spans) {
                    let lex = &arena[s as usize..e as usize];
                    by_lex.entry(lex).or_default().push(t);
                }
                for (lex, gts) in by_lex {
                    let pts = match raw_groups.get_mut(lex) {
                        Some(pts) => pts,
                        None => raw_groups.entry(lex.to_vec()).or_default(),
                    };
                    push_runs(&edges, pts, gts.into_iter().map(|t| (t, 0)));
                }
            };
            let count_hint = (by_meta || exact_filtered).then_some(hint);
            le.scan(
                cx,
                start,
                end,
                count_hint,
                exact_filtered,
                &whole_window,
                &mut count,
                single_json_group.map(|g| (g, &mut sf_handler as &mut dyn FnMut(&BlockRef, &[i64], &[u8], &[(u32, u32)]))),
                &mut |labels, entries| {
                    if fixed(labels) {
                        let pts = groups.entry(le.out_labels(labels, &empty, &Labels::new(), hint, only)).or_default();
                        push_runs(&edges, pts, entries.iter().filter(|en| le.run(labels, en).is_some()).map(|en| (en.t, en.line.len() as u64)));
                        return;
                    }
                    for en in &entries {
                        let Some(parsed) = le.run(labels, en) else { continue };
                        groups.entry(le.out_labels(labels, en, &parsed, hint, only)).or_default().push((en.t, 1, en.line.len() as u64));
                    }
                },
            )?;
            if let Some(gkey) = single_json_group {
                for (lex, pts) in raw_groups {
                    let key: Labels = match crate::logs::parse_derived_json_lexeme(&lex) {
                        Some(val) => vec![(gkey.to_string(), val)],
                        None => Vec::new(),
                    };
                    groups.entry(key).or_default().extend(pts);
                }
            }
            for (key, pts) in counted {
                groups.entry(key).or_default().extend(pts);
            }
            let secs = *range as f64 / NS as f64;
            let mut out = Vec::new();
            let mut groups: Vec<_> = groups.into_iter().collect();
            groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for (labels, mut pts) in groups {
                pts.sort_unstable_by_key(|p| p.0);
                let (mut cum, mut cumb) = (vec![0u64; pts.len() + 1], vec![0u64; pts.len() + 1]);
                for (i, p) in pts.iter().enumerate() {
                    cum[i + 1] = cum[i] + p.1;
                    cumb[i + 1] = cumb[i] + p.2;
                }
                let (mut lo, mut hi) = (0, 0);
                let vals: Vec<Option<f64>> = ts
                    .iter()
                    .map(|&t| {
                        while hi < pts.len() && pts[hi].0 <= t {
                            hi += 1;
                        }
                        while lo < hi && pts[lo].0 <= t - range {
                            lo += 1;
                        }
                        let (n, b) = ((cum[hi] - cum[lo]) as f64, (cumb[hi] - cumb[lo]) as f64);
                        (hi > lo).then_some(match f {
                            RangeFn::Count => n,
                            RangeFn::Rate => n / secs,
                            RangeFn::Bytes => b,
                            RangeFn::BytesRate => b / secs,
                        })
                    })
                    .collect();
                out.push((labels, vals));
            }
            Val::Series(out)
        }
        Expr::Agg(op, by, inner) => {
            let Val::Series(ss) = eval(cx, inner, ts, by, matches!(op, AggOp::Sum))? else {
                return Err("aggregation over a scalar".into());
            };
            let mut groups: BTreeMap<Labels, Vec<(f64, u32)>> = BTreeMap::new();
            for (labels, vals) in ss {
                let key: Labels = labels.into_iter().filter(|(k, _)| by.contains(k)).collect();
                let acc = groups.entry(key).or_insert_with(|| vec![(0.0, 0); ts.len()]);
                for (a, v) in acc.iter_mut().zip(vals) {
                    let Some(v) = v else { continue };
                    a.0 = match (op, a.1) {
                        (AggOp::Count, _) => a.0 + 1.0,
                        (_, 0) => v,
                        (AggOp::Min, _) => a.0.min(v),
                        (AggOp::Max, _) => a.0.max(v),
                        (AggOp::Sum | AggOp::Avg, _) => a.0 + v,
                    };
                    a.1 += 1;
                }
            }
            Val::Series(
                groups
                    .into_iter()
                    .map(|(k, acc)| {
                        let vals = acc
                            .into_iter()
                            .map(|(s, n)| (n > 0).then(|| if matches!(op, AggOp::Avg) { s / n as f64 } else { s }))
                            .collect();
                        (k, vals)
                    })
                    .collect(),
            )
        }
        Expr::Bin(op, l, r) => {
            let f = |a: f64, b: f64| match op {
                '+' => a + b,
                '-' => a - b,
                '*' => a * b,
                _ => a / b,
            };
            let map = |ss: Vec<(Labels, Vec<Option<f64>>)>, g: &dyn Fn(f64) -> f64| {
                Val::Series(ss.into_iter().map(|(k, v)| (k, v.into_iter().map(|x| x.map(g)).collect())).collect())
            };
            match (eval(cx, l, ts, &[], false)?, eval(cx, r, ts, &[], false)?) {
                (Val::Scalar(a), Val::Scalar(b)) => Val::Scalar(f(a, b)),
                (Val::Series(s), Val::Scalar(b)) => map(s, &|a| f(a, b)),
                (Val::Scalar(a), Val::Series(s)) => map(s, &|b| f(a, b)),
                (Val::Series(ls), Val::Series(rs)) => Val::Series(
                    ls.into_iter()
                        .filter_map(|(k, lv)| {
                            let (_, rv) = rs.iter().find(|(rk, _)| *rk == k)?;
                            let v = lv.iter().zip(rv).map(|(a, b)| Some(f((*a)?, (*b)?))).collect();
                            Some((k, v))
                        })
                        .collect(),
                ),
            }
        }
    })
}

// ---- handlers ----------------------------------------------------------------

pub(crate) fn head_filter(query: &str, body: &[u8]) -> Option<LogQuery> {
    let mut p = parse_params(query);
    p.extend(parse_params(std::str::from_utf8(body).ok()?));
    // Metric LogQL expressions can contain multiple windows; leave those unpruned here.
    let Expr::Log(le) = parse_logql(param(&p, "query")?).ok()? else { return None; };
    let start = param(&p, "start").and_then(|s| parse_time(s).ok()).unwrap_or(i64::MIN);
    let end = param(&p, "end").and_then(|s| parse_time(s).ok()).unwrap_or(i64::MAX);
    let mut q = le.store_query(start, end);
    // Pipeline stages can change the line before a later filter; only push down selectors.
    q.line_contains.clear();
    q.line_any.clear();
    q.field_literals.clear();
    Some(q)
}

fn query(cx: &Ctx, p: &Params, ranged: bool) -> Result<String, String> {
    let expr = parse_logql(param(p, "query").ok_or("missing query parameter")?)?;
    let (start, end, step) = if ranged {
        let (start, end) = time_range(p, HOUR)?;
        let step = match param(p, "step") {
            Some(s) => s.parse::<f64>().map(|f| (f * 1e9) as i64).or_else(|_| parse_duration(s))?,
            None => (((end - start) / NS / 250) * NS).max(NS),
        };
        if step <= 0 {
            return Err("zero or negative query resolution step widths are not accepted".into());
        }
        (start, end, step)
    } else {
        let t = param(p, "time").map(parse_time).transpose()?.unwrap_or_else(now_ns);
        (t, t, NS)
    };
    if let Expr::Log(le) = &expr {
        if !ranged {
            return Err("log queries are not supported as an instant query type, please change your query to a range query type".into());
        }
        let limit = param(p, "limit").map(|s| s.parse::<usize>().map_err(|_| format!("invalid limit {s:?}"))).transpose()?.unwrap_or(100);
        let backward = param(p, "direction").is_none_or(|d| d.eq_ignore_ascii_case("backward"));
        return select_logs(cx, le, start, end, limit, backward);
    }
    if (end - start) / step + 1 > MAX_POINTS {
        return Err("exceeded maximum resolution of 11,000 points per timeseries. Try decreasing the query resolution (?step=XX)".into());
    }
    let ts: Vec<i64> = (0..=(end - start) / step).map(|k| start + k * step).collect();
    let series = match eval(cx, &expr, &ts, &[], false)? {
        Val::Scalar(v) => vec![(Vec::new(), vec![Some(v); ts.len()])],
        Val::Series(s) => s,
    };
    let mut out = String::new();
    for (labels, vals) in &series {
        let pts: Vec<String> = ts
            .iter()
            .zip(vals)
            .filter_map(|(t, v)| v.map(|v| format!("[{},\"{}\"]", sec_str(*t), val_str(v))))
            .collect();
        if pts.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str("{\"metric\":");
        json_labels(&mut out, labels);
        if ranged {
            let _ = write!(out, ",\"values\":[{}]}}", pts.join(","));
        } else {
            let _ = write!(out, ",\"value\":{}}}", pts[0]);
        }
    }
    Ok(success_scanned(cx, if ranged { "matrix" } else { "vector" }, &out))
}

fn select_logs(cx: &Ctx, le: &LogExpr, start: i64, end: i64, limit: usize, backward: bool) -> Result<String, String> {
    let dir = if backward { Direction::Backward } else { Direction::Forward };
    let mut q = le.store_query(start, end);
    q.lines_only = le.stages.iter().all(|s| matches!(s, Stage::Contains(..) | Stage::ContainsAny(..) | Stage::LineRe(..)));
    let mut stream = |labels: &Labels| le.matchers.iter().all(|m| m.matches(labels));
    let mut keep = |labels: &Labels, e: &LogEntry| le.run(labels, e).is_some();
    let field = |key: &str| le.stages.iter().any(|s| matches!(s, Stage::Filter(name, _) if matches_field_name(key, name)));
    // Literal equality already selected candidates. Projecting whole blocks again also
    // loses ambiguous escaped keys that the candidate scan left to the row parser.
    let field_only = q.field_literals.is_empty() && !le.stages.is_empty() && le.stages.iter().all(|s| matches!(s, Stage::Filter(..)));
    let (labels, rows, stats) = cx.db.logs.query_ordered_where(cx.tenant, &q, dir, limit, field_only.then_some(&field), &mut stream, le.stages.is_empty(), &mut keep)?;
    cx.add_scan(stats);
    // Without reshaping stages a stream's rows share its output labels, found once.
    let reshapes = le.reshapes();
    let (mut groups, mut group_of) = (Vec::<(Labels, Vec<(i64, String)>)>::new(), HashMap::<Labels, usize>::new());
    let mut of_stream: Vec<Option<usize>> = vec![None; labels.len()];
    let mut bytes = 0;
    for (lid, en) in rows {
        let g = match of_stream[lid].filter(|_| !reshapes) {
            Some(g) => g,
            None => {
                let parsed = le.run(&labels[lid], &en).unwrap_or_default();
                let out = le.out_labels(&labels[lid], &en, &parsed, &[], None);
                let g = *group_of.entry(out).or_insert_with_key(|out| {
                    groups.push((out.clone(), Vec::new()));
                    groups.len() - 1
                });
                of_stream[lid] = Some(g);
                g
            }
        };
        bytes += en.line.len() + 32;
        groups[g].1.push((en.t, en.line));
    }
    groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut out = String::with_capacity(bytes + 256 * groups.len() + 256);
    out.push_str(&success_head("streams"));
    for (i, (labels, rows)) in groups.iter().enumerate() {
        out.push_str(if i > 0 { ",{\"stream\":" } else { "{\"stream\":" });
        json_labels(&mut out, labels);
        out.push_str(",\"values\":[");
        for (i, (t, line)) in rows.iter().enumerate() {
            out.push_str(if i > 0 { ",[\"" } else { "[\"" });
            out.push_str(itoa(*t, &mut [0; 20]));
            out.push_str("\",");
            json_str(&mut out, line);
            out.push(']');
        }
        out.push_str("]}");
    }
    out.push_str(&scanned_tail(cx));
    Ok(out)
}

/// `v` in decimal, written into the end of `buf`.
fn itoa(v: i64, buf: &mut [u8; 20]) -> &str {
    let (mut n, mut at) = (v.unsigned_abs(), buf.len());
    loop {
        at -= 1;
        buf[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 { break; }
    }
    if v < 0 {
        at -= 1;
        buf[at] = b'-';
    }
    std::str::from_utf8(&buf[at..]).expect("ASCII digits")
}

fn streams(cx: &Ctx, p: &Params, selectors: &[Vec<Matcher>]) -> Result<Vec<StreamStat>, String> {
    let (start, end) = time_range(p, 6 * HOUR)?;
    if selectors.is_empty() {
        return Ok(cx.db.logs.stream_stats(cx.tenant, start, end, &[])?);
    }
    let mut seen: BTreeMap<Labels, StreamStat> = BTreeMap::new();
    for sel in selectors {
        let pushed: Vec<LabelMatcher> = sel.iter().filter_map(Matcher::store_matcher).collect();
        for st in cx.db.logs.stream_stats(cx.tenant, start, end, &pushed)? {
            if sel.iter().all(|m| m.matches(&st.labels)) {
                seen.entry(st.labels.clone()).or_insert(st);
            }
        }
    }
    Ok(seen.into_values().collect())
}

fn query_selectors(p: &Params) -> Result<Vec<Vec<Matcher>>, String> {
    param(p, "query").map(parse_selector_param).into_iter().collect()
}

fn string_list<'a>(items: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::from("{\"status\":\"success\",\"data\":[");
    for (i, s) in items.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_str(&mut out, s);
    }
    out.push_str("]}");
    out
}

fn label_names(cx: &Ctx, p: &Params) -> Result<String, String> {
    let sts = streams(cx, p, &query_selectors(p)?)?;
    let names: std::collections::BTreeSet<&str> = sts.iter().flat_map(|s| s.labels.iter().map(|(k, _)| k.as_str())).collect();
    Ok(string_list(names))
}

fn label_values(cx: &Ctx, p: &Params, name: &str) -> Result<String, String> {
    let sts = streams(cx, p, &query_selectors(p)?)?;
    let vals: std::collections::BTreeSet<&str> =
        sts.iter().flat_map(|s| s.labels.iter().filter(|(k, _)| k == name).map(|(_, v)| v.as_str())).collect();
    Ok(string_list(vals))
}

fn series(cx: &Ctx, p: &Params) -> Result<String, String> {
    let sels = p
        .iter()
        .filter(|(k, v)| (k == "match[]" || k == "match") && !v.is_empty())
        .map(|(_, v)| parse_selector_param(v))
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = String::from("{\"status\":\"success\",\"data\":[");
    for (i, st) in streams(cx, p, &sels)?.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_labels(&mut out, &st.labels);
    }
    out.push_str("]}");
    Ok(out)
}

/// Loki's `index/volume`: stream bytes summed per `targetLabels` (default: the selector's label
/// names), largest first.
fn index_volume(cx: &Ctx, p: &Params) -> Result<String, String> {
    let sels = query_selectors(p)?;
    let by: Vec<String> = match param(p, "targetLabels") {
        Some(t) => t.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        None => sels.iter().flatten().map(|m| m.name.clone()).collect(),
    };
    let mut groups: BTreeMap<Labels, u64> = BTreeMap::new();
    for st in streams(cx, p, &sels)? {
        let key: Labels = st.labels.iter().filter(|(k, _)| by.contains(k)).cloned().collect();
        *groups.entry(key).or_default() += st.bytes;
    }
    let mut rows: Vec<_> = groups.into_iter().filter(|(k, _)| !k.is_empty()).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let limit = param(p, "limit").and_then(|l| l.parse().ok()).unwrap_or(100usize);
    let t = time_range(p, 6 * HOUR)?.1 as f64 / NS as f64;
    let mut out = String::new();
    for (i, (labels, bytes)) in rows.iter().take(limit).enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"metric\":");
        json_labels(&mut out, labels);
        let _ = write!(out, ",\"value\":[{t},\"{bytes}\"]}}");
    }
    Ok(success("vector", &out))
}

/// Counts come from block metadata: `chunks` are store blocks and `bytes` are compressed
/// block bytes for flushed data (uncompressed line bytes for the head).
fn index_stats(cx: &Ctx, p: &Params) -> Result<String, String> {
    let sts = streams(cx, p, &query_selectors(p)?)?;
    let sum = |f: fn(&StreamStat) -> u64| sts.iter().map(f).sum::<u64>();
    Ok(format!(
        "{{\"streams\":{},\"chunks\":{},\"bytes\":{},\"entries\":{}}}",
        sts.len(),
        sum(|s| s.chunks),
        sum(|s| s.bytes),
        sum(|s| s.entries)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{JsonVal, parse_json_val};
    use crate::server::dispatch;
    use crate::storage::MemBucket;

    const T0: i64 = 1_700_000_000 * NS;

    #[test]
    fn json_strings_escape_at_every_offset() {
        for special in ["\"", "\\", "\n", "\u{1f}", "é", "雪"] {
            for at in 0..20 {
                let text = format!("{}{special}{}", "a".repeat(at), "b".repeat(19 - at));
                let mut fast = String::new();
                json_str(&mut fast, &text);
                let mut plain = Vec::new();
                write_json_str(&mut plain, &text).unwrap();
                assert_eq!(fast.as_bytes(), plain, "{text:?}");
            }
        }
    }

    #[test]
    fn json_serialization_streams_escaped_rows_with_no_memory_allowance() {
        use crate::resources::{ScratchPool, SpillBuffer};
        let dir = std::env::temp_dir();
        let pool = ScratchPool::new(0, 1 << 20);
        let mut data = SpillBuffer::new(pool.clone(), 0);
        write_json_str(&mut data.writer(&dir), "é雪\"\\\n\r\t\0").unwrap();
        let mut output = Vec::new();
        data.copy_to(&mut output).unwrap();
        assert_eq!(std::str::from_utf8(&output).unwrap(), r#""é雪\"\\\n\r\t\u0000""#);
        assert_eq!(pool.memory.used(), 0);
        drop(data);
        assert_eq!(pool.disk.used(), 0);

        let pool = ScratchPool::new(0, 4);
        let mut data = SpillBuffer::new(pool.clone(), 0);
        assert!(write_json_str(&mut data.writer(&dir), "too large").is_err());
        drop(data);
        assert_eq!(pool.disk.used(), 0);
    }

    fn db(name: &str) -> UnifiedDb {
        let dir = std::env::temp_dir().join(format!("pikatel_loki_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w1", 8 << 20).unwrap();
        // First stream flushed to the bucket, second stays in the head buffer: reads cover both.
        let push = |body: String, q: &str| {
            let r = dispatch(&db, "POST", "/loki/api/v1/push", q, "default", "", body.as_bytes());
            assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        };
        let api: Vec<String> = [
            (0, "info", "GET /a ok"),
            (10, "error", "GET /b timeout"),
            (20, "info", "GET /c ok"),
            (70, "error", "POST /d timeout"),
        ]
        .iter()
        .map(|(s, lvl, msg)| {
            let line = format!("{{\"level\":\"{lvl}\",\"msg\":\"{msg}\",\"http\":{{\"status\":500}}}}");
            format!("[\"{}\",{}]", T0 + s * NS, json_quote(&line))
        })
        .collect();
        push(
            format!("{{\"streams\":[{{\"stream\":{{\"app\":\"api\",\"env\":\"prod\"}},\"values\":[{}]}}]}}", api.join(",")),
            "flush=true",
        );
        push(
            format!(
                "{{\"streams\":[{{\"stream\":{{\"app\":\"web\",\"env\":\"dev\"}},\"values\":[[\"{}\",\"web hello\"],[\"{}\",\"web \\u001b[31mred\"]]}}]}}",
                T0 + 5 * NS,
                T0 + 65 * NS
            ),
            "",
        );
        db
    }

    fn json_quote(s: &str) -> String {
        let mut o = String::new();
        json_str(&mut o, s);
        o
    }

    fn get(db: &UnifiedDb, path: &str, params: &[(&str, &str)]) -> (u16, JsonVal) {
        let qs: Vec<String> = params.iter().map(|(k, v)| format!("{k}={}", enc(v))).collect();
        let r = dispatch(db, "GET", path, &qs.join("&"), "default", "", b"");
        let mut pos = 0;
        let v = parse_json_val(&r.body, &mut pos)
            .unwrap_or_else(|e| panic!("bad json {e}: {}", String::from_utf8_lossy(&r.body)));
        (r.status, v)
    }

    fn enc(s: &str) -> String {
        s.bytes()
            .map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") })
            .collect()
    }

    fn data(v: &JsonVal) -> &JsonVal {
        assert_eq!(v.as_obj().unwrap()["status"].as_str(), Some("success"));
        &v.as_obj().unwrap()["data"]
    }

    fn result(v: &JsonVal, ty: &str) -> Vec<JsonVal> {
        let d = data(v).as_obj().unwrap();
        assert_eq!(d["resultType"].as_str(), Some(ty));
        assert!(d["stats"].as_obj().is_some());
        d["result"].as_arr().unwrap().to_vec()
    }

    fn labels_of(item: &JsonVal, key: &str) -> Vec<(String, String)> {
        let mut l: Vec<_> = item.as_obj().unwrap()[key]
            .as_obj()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect();
        l.sort();
        l
    }

    fn values(item: &JsonVal) -> Vec<(String, String)> {
        item.as_obj().unwrap()["values"]
            .as_arr()
            .unwrap()
            .iter()
            .map(|p| {
                let p = p.as_arr().unwrap();
                let t = p[0].as_str().map(String::from).unwrap_or_else(|| format!("{}", p[0].as_f64().unwrap()));
                (t, p[1].as_str().unwrap().to_string())
            })
            .collect()
    }

    const S: &str = "1700000000";
    const E: &str = "1700000100";

    #[test]
    fn shared_regex_label_and_line_matching() {
        let re = Pat::parse("(a|b|c.*)", true).unwrap();
        assert!(re.matches("cat") && re.matches("a") && !re.matches("za"));
        let re = Pat::parse("(?i)time[o]{1,2}ut", false).unwrap();
        assert!(re.matches("request TIMEOUT after 3s"));
        assert!(!Pat::parse("^timeout$", false).unwrap().matches("timeout now"));
    }

    #[test]
    fn query_range_streams_direction_limit_and_filters() {
        let db = db("streams");
        let (st, v) = get(&db, "/loki/api/v1/query_range", &[("query", "{app=~\"api|web\"}"), ("start", S), ("end", E), ("limit", "3")]);
        assert_eq!(st, 200);
        let res = result(&v, "streams");
        let mut all: Vec<(String, String)> = res.iter().flat_map(values).collect();
        assert_eq!(all.len(), 3);
        // Backward by default: the newest three across both streams, each stream newest-first.
        for r in &res {
            let ts: Vec<i64> = values(r).iter().map(|(t, _)| t.parse().unwrap()).collect();
            assert!(ts.windows(2).all(|w| w[0] > w[1]));
        }
        all.sort();
        assert_eq!(all[0].0, (T0 + 20 * NS).to_string());
        assert!(all.iter().any(|(_, l)| l == "web \u{1b}[31mred"));

        let (_, v) = get(
            &db,
            "/loki/api/v1/query_range",
            &[("query", "{env=\"prod\"} |= \"timeout\" != \"/b\""), ("start", S), ("end", E), ("direction", "forward")],
        );
        let res = result(&v, "streams");
        assert_eq!(res.len(), 1);
        assert_eq!(labels_of(&res[0], "stream"), vec![("app".into(), "api".into()), ("env".into(), "prod".into())]);
        let vals = values(&res[0]);
        assert_eq!(vals.len(), 1);
        assert_eq!(vals[0].0, (T0 + 70 * NS).to_string());

        let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", "{app=\"api\"} |~ \"(?i)get /a|get /c\""), ("start", S), ("end", E), ("direction", "forward")]);
        assert_eq!(values(&result(&v, "streams")[0]).len(), 2);
    }

    #[test]
    fn line_alternatives_match_substrings_across_flushed_and_buffered_streams() {
        let db = db("line_alternatives");
        for (pipeline, expected) in [
            (r#"|~ "time|timeout|hello""#, 3),
            (r#"!~ "timeout|hello""#, 3),
            (r#"|~ "timeout|hello" |~ "GET|web""#, 2),
            (r#"|~ "timeout|""#, 6),
            (r#"|~ "G.T|hello""#, 4),
        ] {
            let query = format!(r#"{{app=~".+"}} {pipeline}"#);
            let (status, v) = get(&db, "/loki/api/v1/query_range", &[("query", &query), ("start", S), ("end", E)]);
            assert_eq!(status, 200);
            assert_eq!(result(&v, "streams").iter().flat_map(values).count(), expected, "{pipeline}");
        }
    }

    #[test]
    fn projected_filters_respect_exact_and_sanitized_field_names() {
        let db = db("field_alias");
        let lines = [
            r#"{"actor":{"id":"nested"},"actor_id":"exact"}"#,
            r#"{"actor":{"id":"nested"}}"#,
            r#"{"actor_id":"other"}"#,
        ];
        push_lines(&db, r#"{"app":"alias"}"#, &lines);
        db.logs.flush("default").unwrap();
        db.logs.maintain("default", T0 + 2 * 86400 * NS).unwrap();
        for (value, expected) in [("nested", lines[1]), ("exact", lines[0]), ("other", lines[2])] {
            let query = format!(r#"{{app="alias"}} | actor_id="{value}""#);
            let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", &query), ("start", S), ("end", E)]);
            let got: Vec<_> = result(&v, "streams").iter().flat_map(values).map(|(_, line)| line).collect();
            assert_eq!(got, [expected]);
        }
    }

    #[test]
    fn json_equality_uses_decoded_values_in_buffered_raw_and_compacted_rows() {
        let db = db("escaped_equality");
        let lines = [
            r#"{"actor":{"login":"a\u0062c"},"env":"prod"}"#,
            r#"{"actor":{"login":"abc"},"env":"test"}"#,
            r#"{"actor":{"login":"other"},"note":"abc","env":"prod"}"#,
        ];
        push_lines(&db, r#"{"app":"lookup"}"#, &lines);
        let escaped_key = r#"{"a\u0063tor":{"login":"ab\u0063"},"env":"prod"}"#;
        push_lines(&db, r#"{"app":"ambiguous"}"#, &[escaped_key]);
        let check = || {
            for parser in ["", "| json"] {
                let query = format!(r#"{{app="lookup"}} {parser} | actor_login="abc" | env="prod""#);
                let (status, v) = get(&db, "/loki/api/v1/query_range", &[("query", &query), ("start", S), ("end", E)]);
                assert_eq!(status, 200);
                let got: Vec<_> = result(&v, "streams").iter().flat_map(values).map(|(_, line)| line).collect();
                assert_eq!(got, [lines[0]], "{query}");
                let query = format!(r#"{{app="ambiguous"}} {parser} | actor_login="abc""#);
                let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", &query), ("start", S), ("end", E)]);
                assert_eq!(result(&v, "streams").iter().flat_map(values).map(|(_, l)| l).collect::<Vec<_>>(), [escaped_key]);
            }
        };
        check();
        db.logs.flush("default").unwrap();
        check();
        db.logs.maintain("default", T0 + 2 * 86400 * NS).unwrap();
        check();
    }

    #[test]
    fn a_field_filter_finds_values_the_line_does_not_spell() {
        let db = db("field_literal");
        let body = format!(
            r#"{{"streams":[{{"stream":{{"app":"lit"}},"values":[["{0}",{1}],["{0}",{2}],["{0}","bare",{{"who":"meta"}}]]}},{{"stream":{{"app":"lit","who":"label"}},"values":[["{0}","bare"]]}}]}}"#,
            T0 + 30 * NS, json_quote(r#"{"who":"a\u003cb"}"#), json_quote(r#"{"who":"plain"}"#));
        let r = dispatch(&db, "POST", "/loki/api/v1/push", "", "default", "", body.as_bytes());
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        let check = || {
            for value in ["a<b", "plain", "meta", "label"] {
                let found: usize = streams_of(&db, &format!(r#"{{app="lit"}} | json | who="{value}""#)).iter().map(|s| s.1).sum();
                assert_eq!(found, 1, "{value}");
            }
            assert!(streams_of(&db, r#"{app="lit"} | json | who="absent""#).is_empty());
        };
        // As flushed, rows are tested one by one; once compacted, the line file is searched.
        db.logs.flush("default").unwrap();
        check();
        db.logs.maintain("default", T0 + 2 * 86400 * NS).unwrap();
        check();
    }

    #[test]
    fn json_stage_and_label_filters() {
        let db = db("json");
        let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", "{app=\"api\"} | json | level=\"error\" | http_status >= 500"), ("start", S), ("end", E)]);
        let res = result(&v, "streams");
        assert_eq!(res.len(), 2, "| json splits streams by extracted labels (msg differs)");
        for r in &res {
            let l = labels_of(r, "stream");
            assert!(l.contains(&("level".into(), "error".into())));
            assert!(l.contains(&("http_status".into(), "500".into())));
        }
        let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", "{app=\"api\"} | json | drop msg | level!=\"error\""), ("start", S), ("end", E)]);
        let res = result(&v, "streams");
        assert_eq!(res.len(), 1);
        assert_eq!(values(&res[0]).len(), 2);
    }

    #[test]
    fn non_ascii_lines_and_json_fields_round_trip() {
        let db = db("utf8");
        let line = r#"{"msg":"héllo wörld 日本 😀","actor":{"login":"Zoë"}}"#;
        push_lines(&db, r#"{"app":"u"}"#, &[line]);
        let q = r#"{app="u"} | json | actor_login="Zoë""#;
        let qs = format!("query={}&start={S}&end={E}", enc(q));
        let r = dispatch(&db, "GET", "/loki/api/v1/query_range", &qs, "default", "", b"");
        let body = String::from_utf8(r.body).unwrap();
        // The response carries the line and the extracted labels as raw UTF-8.
        assert!(body.contains(r#""actor_login":"Zoë""#), "{body}");
        assert!(body.contains(r#""msg":"héllo wörld 日本 😀""#), "{body}");
        assert!(body.contains(&json_quote(line)), "{body}");
    }

    #[test]
    fn metric_queries_matrix_and_vector() {
        let db = db("metric");
        // Grafana's log-volume query shape.
        let (st, v) = get(
            &db,
            "/loki/api/v1/query_range",
            &[("query", "sum by (level) (count_over_time({app=~\"api|web\"} | drop __error__[1m]))"), ("start", S), ("end", E), ("step", "60s")],
        );
        assert_eq!(st, 200, "{v:?}");
        let res = result(&v, "matrix");
        let by: BTreeMap<String, Vec<(String, String)>> = res
            .iter()
            .map(|r| {
                let l = labels_of(r, "metric");
                (l.first().map(|(_, v)| v.clone()).unwrap_or_default(), values(r))
            })
            .collect();
        // Steps at +0s, +60s; windows (t-60s, t].
        assert_eq!(by["info"], vec![("1700000000".into(), "1".into()), ("1700000060".into(), "1".into())]);
        assert_eq!(by["error"], vec![("1700000060".into(), "1".into())]);
        assert_eq!(by[""], vec![("1700000060".into(), "1".into())], "web lines have no level");

        let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", "rate({app=\"api\"}[100s])"), ("start", "1700000080"), ("end", "1700000080"), ("step", "1")]);
        let res = result(&v, "matrix");
        assert_eq!(values(&res[0]), vec![("1700000080".into(), "0.04".into())]);

        let (_, v) = get(&db, "/loki/api/v1/query", &[("query", "sum(count_over_time({env=\"prod\"} |= \"timeout\" [2m])) * 10"), ("time", "1700000100")]);
        let res = result(&v, "vector");
        assert_eq!(res.len(), 1);
        let val = res[0].as_obj().unwrap()["value"].as_arr().unwrap().to_vec();
        assert_eq!(val[1].as_str(), Some("20"));

        // Grafana's datasource health check.
        let (_, v) = get(&db, "/loki/api/v1/query", &[("query", "vector(1)+vector(1)"), ("time", S)]);
        let res = result(&v, "vector");
        assert_eq!(res[0].as_obj().unwrap()["value"].as_arr().unwrap()[1].as_str(), Some("2"));
    }

    #[test]
    fn bare_counts_inside_one_window_come_from_block_metadata() {
        let db = db("meta_counts");
        let run = |q: &str, step: &str| {
            let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", q), ("start", E), ("end", E), ("step", step)]);
            let store = &data(&v).as_obj().unwrap()["stats"].as_obj().unwrap()["querier"].as_obj().unwrap()["store"];
            let downloaded = store.as_obj().unwrap()["totalChunksDownloaded"].as_f64().unwrap();
            let vals: Vec<String> = result(&v, "matrix").iter().flat_map(values).map(|(_, n)| n).collect();
            (vals, downloaded)
        };
        // The flushed api block spans +0s..+70s, inside the one window (-500s, +100s].
        assert_eq!(run("count_over_time({app=\"api\"}[10m])", "1"), (vec!["4".to_string()], 0.0));
        assert_eq!(run("sum by (env) (count_over_time({app=\"api\"}[10m]))", "1"), (vec!["4".to_string()], 0.0));
        // A window edge inside the block, a grouping label from fields, or a line filter decodes it.
        assert_eq!(run("count_over_time({app=\"api\"}[60s])", "1"), (vec!["1".to_string()], 1.0));
        assert_eq!(run("sum by (level) (count_over_time({app=\"api\"}[10m]))", "1").1, 1.0);
        assert_eq!(run("count_over_time({app=\"api\"} |= \"GET\" [10m])", "1"), (vec!["3".to_string()], 1.0));
        // A label outside the selector groups by timestamps; a field opens the object for rows.
        let groups = |q: &str| {
            let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", q), ("start", E), ("end", E), ("step", "1")]);
            result(&v, "matrix").iter().map(|s| (labels_of(s, "metric"), values(s)[0].1.clone())).collect::<Vec<_>>()
        };
        assert_eq!(groups("sum by (env) (count_over_time({app=~\".+\"}[60s]))"),
            vec![(l(&[("env", "dev")]), "1".to_string()), (l(&[("env", "prod")]), "1".to_string())]);
        assert_eq!(groups("sum by (level) (count_over_time({app=\"api\"}[60s]))"), vec![(l(&[("level", "error")]), "1".to_string())]);
        assert_eq!(groups("sum by (http_status) (count_over_time({app=\"api\"} | json [10m]))"), vec![(l(&[("http_status", "500")]), "4".to_string())]);
        assert_eq!(groups("count by (app) (count_over_time({app=\"api\"} | json [10m]))"), vec![(l(&[("app", "api")]), "4".to_string())]);
    }

    #[test]
    fn labels_values_series_stats_and_tail() {
        let db = db("meta");
        let r = &[("start", S), ("end", E)];
        let names = |v: &JsonVal| -> Vec<String> { data(v).as_arr().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect() };
        assert_eq!(names(&get(&db, "/loki/api/v1/labels", r).1), vec!["app", "env"]);
        assert_eq!(names(&get(&db, "/loki/api/v1/label/app/values", r).1), vec!["api", "web"]);
        assert_eq!(
            names(&get(&db, "/loki/api/v1/label/app/values", &[("start", S), ("end", E), ("query", "{env=\"dev\"}")]).1),
            vec!["web"]
        );
        // Out-of-range window sees nothing.
        assert!(names(&get(&db, "/loki/api/v1/labels", &[("start", "1600000000"), ("end", "1600000100")]).1).is_empty());

        let (_, v) = get(&db, "/loki/api/v1/series", &[("match[]", "{app=\"web\"}"), ("start", S), ("end", E)]);
        let d = data(&v).as_arr().unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].as_obj().unwrap()["env"].as_str(), Some("dev"));

        let (st, v) = get(&db, "/loki/api/v1/index/stats", &[("query", "{env=~\"prod|dev\"}"), ("start", S), ("end", E)]);
        assert_eq!(st, 200);
        let o = v.as_obj().unwrap();
        assert_eq!(o["streams"].as_i64(), Some(2));
        assert_eq!(o["entries"].as_i64(), Some(6));

        let (st, v) = get(&db, "/loki/api/v1/tail", &[("query", "{app=\"api\"}")]);
        assert_eq!(st, 501);
        assert_eq!(v.as_obj().unwrap()["status"].as_str(), Some("error"));
    }

    /// The calls Grafana's Loki health check, Explore and Logs Drilldown make.
    #[test]
    fn grafana_probe_endpoints() {
        let db = db("grafana");
        let r = &[("start", S), ("end", E)];
        let (st, v) = get(&db, "/loki/api/v1/query", &[("query", "vector(1)+vector(1)"), ("time", "4000000000")]);
        assert_eq!((st, result(&v, "vector").len()), (200, 1));

        let (st, v) = get(&db, "/loki/api/v1/index/volume", &[("query", "{app=~\".+\"}"), ("start", S), ("end", E)]);
        assert_eq!(st, 200);
        let vol = result(&v, "vector");
        assert_eq!(vol.len(), 2);
        assert_eq!(labels_of(&vol[0], "metric").len(), 1, "grouped by the selector's label only");
        let (_, v) = get(&db, "/loki/api/v1/index/volume", &[("query", "{env=\"dev\"}"), ("targetLabels", "app"), ("start", S), ("end", E)]);
        assert_eq!(labels_of(&result(&v, "vector")[0], "metric"), [("app".into(), "web".into())]);

        for path in ["patterns", "detected_labels", "detected_fields", "index/volume_range"] {
            let (st, _) = get(&db, &format!("/loki/api/v1/{path}"), &[("query", "{app=\"api\"}"), ("start", S), ("end", E)]);
            assert_eq!(st, 200, "{path}");
        }
        assert_eq!(get(&db, "/loki/api/v1/drilldown-limits", r).0, 404);
    }

    #[test]
    fn unsupported_queries_are_400_with_reason() {
        let db = db("errors");
        for (q, needle) in [
            ("{app=~\"[\"}", "unsupported regex"),
            ("{app=\"api\"} | label_format a=b", "label_format"),
            ("{app=\"api\"} | logfmt a, b", "parameters"),
            ("{app=\"api\"} | keep level=\"x\"", "matchers"),
            ("{app=\"\"}", "empty-compatible"),
            ("topk(3, count_over_time({app=\"api\"}[1m]))", "not supported"),
            ("sum without (app) (count_over_time({app=\"api\"}[1m]))", "without"),
        ] {
            let (st, v) = get(&db, "/loki/api/v1/query_range", &[("query", q), ("start", S), ("end", E)]);
            assert_eq!(st, 400, "{q}");
            let msg = v.as_obj().unwrap()["message"].as_str().unwrap().to_string();
            assert!(msg.contains(needle), "{q}: {msg}");
        }
        let (st, _) = get(&db, "/loki/api/v1/query", &[("query", "{app=\"api\"}")]);
        assert_eq!(st, 400);
    }

    fn push_lines(db: &UnifiedDb, stream: &str, lines: &[&str]) {
        let vals: Vec<String> = lines.iter().enumerate().map(|(i, l)| format!("[\"{}\",{}]", T0 + (30 + i as i64) * NS, json_quote(l))).collect();
        let body = format!("{{\"streams\":[{{\"stream\":{stream},\"values\":[{}]}}]}}", vals.join(","));
        let r = dispatch(db, "POST", "/loki/api/v1/push", "", "default", "", body.as_bytes());
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    }

    fn streams_of(db: &UnifiedDb, q: &str) -> Vec<(Vec<(String, String)>, usize)> {
        let (st, v) = get(db, "/loki/api/v1/query_range", &[("query", q), ("start", S), ("end", E)]);
        assert_eq!(st, 200, "{q}");
        let mut out: Vec<_> = result(&v, "streams").iter().map(|r| (labels_of(r, "stream"), values(r).len())).collect();
        out.sort();
        out
    }

    fn l(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn logfmt_stage_extracts_and_filters() {
        let db = db("logfmt");
        push_lines(
            &db,
            r#"{"app":"lf"}"#,
            &[
                r#"level=error msg="disk \"sda\" full" status=500 app=x 1st=y http.code=7"#,
                "level=info msg=ok status=200 empty=",
                "plain text without pairs",
                r#"broken="unterminated level=warn"#,
            ],
        );
        assert_eq!(
            streams_of(&db, r#"{app="lf"} | logfmt | level="error""#),
            [(l(&[("_1st", "y"), ("app", "lf"), ("app_extracted", "x"), ("http_code", "7"), ("level", "error"), ("msg", "disk \"sda\" full"), ("status", "500")]), 1)]
        );
        assert_eq!(streams_of(&db, r#"{app="lf"} | logfmt | status >= 200 | status < 500"#), [(l(&[("app", "lf"), ("level", "info"), ("msg", "ok"), ("status", "200")]), 1)]);
        // Lines that are not logfmt keep only their stream labels and raise no error.
        let all = streams_of(&db, r#"{app="lf"} | logfmt"#);
        assert_eq!(all.iter().map(|(_, n)| n).sum::<usize>(), 4);
        assert!(all.contains(&(l(&[("app", "lf")]), 2)), "{all:?}");
        assert_eq!(
            streams_of(&db, r#"{app="lf"} |= "plain" | logfmt --keep-empty"#),
            [(l(&[("app", "lf"), ("pairs", ""), ("plain", ""), ("text", ""), ("without", "")]), 1)]
        );
        assert_eq!(streams_of(&db, r#"{app="lf"} | logfmt --strict | __error__!="""#), [(l(&[("__error__", "LogfmtParserErr"), ("app", "lf")]), 1)]);

        let (_, v) = get(&db, "/loki/api/v1/query_range", &[("query", r#"sum by (level) (count_over_time({app="lf"} | logfmt [1m]))"#), ("start", S), ("end", E), ("step", "60")]);
        let mut levels: Vec<String> = result(&v, "matrix").iter().map(|r| labels_of(r, "metric").first().map(|p| p.1.clone()).unwrap_or_default()).collect();
        levels.sort();
        assert_eq!(levels, ["", "error", "info"]);
    }

    /// Grafana Logs Drilldown appends `| logfmt` to every query, JSON streams included.
    #[test]
    fn logfmt_on_json_lines_is_harmless() {
        let db = db("logfmt_json");
        assert_eq!(streams_of(&db, r#"{app="api"} | logfmt"#), [(l(&[("app", "api"), ("env", "prod")]), 4)]);
        let res = streams_of(&db, r#"{app="api"} | json | logfmt | drop __error__, __error_details__ | level="error""#);
        assert_eq!(res.iter().map(|(_, n)| n).sum::<usize>(), 2);
        assert!(res.iter().all(|(ls, _)| ls.contains(&("level".into(), "error".into()))));
    }

    #[test]
    fn keep_stage() {
        let db = db("keep");
        assert_eq!(
            streams_of(&db, r#"{app="api"} | json | keep app, level"#),
            [(l(&[("app", "api"), ("level", "error")]), 2), (l(&[("app", "api"), ("level", "info")]), 2)]
        );
        // A filter after `| keep` no longer sees dropped labels.
        assert!(streams_of(&db, r#"{app="api"} | json | keep app | level="error""#).is_empty());
        assert_eq!(streams_of(&db, r#"{app="api"} | keep env"#), [(l(&[("env", "prod")]), 4)]);
    }

    #[test]
    fn otlp_logs_land_under_service_name() {
        let db = db("otlp");
        let body = r#"{"resourceLogs":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"checkout"}}]},"scopeLogs":[{"logRecords":[{"timeUnixNano":"1700000040000000000","body":{"stringValue":"level=warn msg=slow"}}]}]}]}"#;
        let r = dispatch(&db, "POST", "/v1/logs", "", "default", "", body.as_bytes());
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        let (_, v) = get(&db, "/loki/api/v1/labels", &[("start", S), ("end", E)]);
        let names: Vec<&str> = data(&v).as_arr().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        assert!(names.contains(&"service_name"), "{names:?}");
        assert_eq!(
            streams_of(&db, r#"{service_name=~".+"} | logfmt"#),
            [(l(&[("level", "warn"), ("msg", "slow"), ("service", "checkout"), ("service_name", "checkout")]), 1)]
        );
        let (_, v) = get(&db, "/loki/api/v1/index/volume", &[("query", r#"{service_name=~".+"}"#), ("start", S), ("end", E)]);
        assert_eq!(labels_of(&result(&v, "vector")[0], "metric"), l(&[("service_name", "checkout")]));
    }

    #[test]
    fn rows_merge_into_one_point_per_run_between_window_edges() {
        // Windows (0, 10] and (5, 15]: edges 0, 5, 10, 15.
        let mut pts = Vec::new();
        push_runs(&[0, 5, 10, 15], &mut pts, [(0, 1), (1, 1), (5, 1), (6, 2), (9, 1), (10, 1), (15, 1), (16, 1), (3, 1)].into_iter());
        assert_eq!(pts, vec![(1, 2, 2), (6, 3, 4), (15, 1, 1), (3, 1, 1)]);
    }

    #[test]
    fn time_and_duration_parsing() {
        assert_eq!(parse_time("1700000000").unwrap(), T0);
        assert_eq!(parse_time("1700000000000000000").unwrap(), T0);
        assert_eq!(parse_time("1700000000.25").unwrap(), T0 + 250_000_000);
        assert_eq!(parse_time("2023-11-14T22:13:20Z").unwrap(), T0);
        assert!(parse_time("yesterday").is_err());
        assert_eq!(parse_duration("1h30m").unwrap(), 90 * 60 * NS);
        assert_eq!(parse_duration("250ms").unwrap(), 250_000_000);
        assert_eq!(sec_str(T0 + 500_000_000), "1700000000.5");
    }
}
