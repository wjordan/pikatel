//! Log ingestion, object storage, selective queries and lexical/vector scoring.

use crate::bloom::token_hash;
use crate::cache::{ObjectCache, Piece};
use crate::metrics::{
    LabelMatcher, Labels, canonical_labels,
};
use log_object::spool::stream_key;
use crate::text::store_view::{self, BlockRows as NativeRows, Edge, NativeView, RawObject};
#[cfg(test)]
use crate::text::store_view::RawBuilder;
use crate::text::profile_store::{AutoTrainer, Current, ProfileStore, TrainPolicy};
use crate::text::{term_index, CompactOpts, ProjText, Target, TimeUnit};
use crate::storage::{
    Engine, EngineConfig, FetchPolicy, LEVEL_DRAFT, LEVEL_RAW, MergeJob, ObjMeta, ObjectStore, SignalCodec, StoreError,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
pub use crate::log_fields::{Fields, FieldsBuilder};
use crate::mem_gauges;

mod ranked;
pub use ranked::{FusedLogHit, FusedQuery, FusedSelector, HybridFusedQuery};
mod source_reads;
pub(crate) use source_reads::{SourceRefs, group_source_refs};

const TSLOG_FOOTER_LEN: usize = store_view::FOOTER_LEN;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LogEntry {
    /// Nanoseconds since the Unix epoch; ingest paths convert through `normalize_ts_ns`.
    pub t: i64,
    pub line: String,
    pub fields: Fields,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamData {
    pub labels: Labels,
    pub entries: Vec<LogEntry>,
}

/// Multiplier to nanoseconds for a timestamp of magnitude `abs`: below 1e11 is seconds
/// (through year 5138), below 1e14 milliseconds, below 1e17 microseconds, else nanoseconds.
/// Nanosecond values before 1973 (< 1e17) are misread; no live sender produces them.
fn ts_unit_ns(abs: u64) -> i64 {
    match abs {
        0..100_000_000_000 => 1_000_000_000,
        100_000_000_000..100_000_000_000_000 => 1_000_000,
        100_000_000_000_000..100_000_000_000_000_000 => 1_000,
        _ => 1,
    }
}

/// Converts an integer timestamp of unknown unit to nanoseconds since the Unix epoch.
pub fn normalize_ts_ns(raw: i64) -> i64 {
    raw.saturating_mul(ts_unit_ns(raw.unsigned_abs()))
}

/// Float variant of `normalize_ts_ns`, keeping fractions (`1700000000.25` seconds).
pub fn normalize_ts_ns_f64(raw: f64) -> i64 {
    if !raw.is_finite() {
        return 0;
    }
    let whole = raw.trunc();
    let mul = ts_unit_ns(raw.abs() as u64);
    // Scale the fraction separately: f64 cannot hold a nanosecond epoch exactly.
    normalize_ts_ns(whole as i64).saturating_add(((raw - whole) * mul as f64).round() as i64)
}

/// Parses an integer, float, or RFC3339 timestamp string to nanoseconds.
pub fn parse_ts_ns(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Ok(n) = s.parse::<i64>() {
        return Some(normalize_ts_ns(n));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Some(normalize_ts_ns_f64(f));
    }
    parse_rfc3339_ns(s)
}

/// Timestamp from a JSON number or string, normalized to nanoseconds.
pub fn json_ts_ns(v: &crate::text::JsonVal) -> Option<i64> {
    match v {
        crate::text::JsonVal::Num(i, _, f) if f.fract() == 0.0 => Some(normalize_ts_ns(*i)),
        crate::text::JsonVal::Num(_, _, f) => Some(normalize_ts_ns_f64(*f)),
        crate::text::JsonVal::Str(s) => parse_ts_ns(s),
        _ => None,
    }
}

/// RFC3339 to nanoseconds, keeping fraction digits below the millisecond parser's resolution.
pub fn parse_rfc3339_ns(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    let ms = crate::text::ingest_raw::parse_rfc3339_ms(b)?;
    let mut sub = 0i64;
    if b.get(19) == Some(&b'.') {
        let mut scale = 100_000;
        for &c in b[20..].iter().take_while(|c| c.is_ascii_digit()).skip(3).take(6) {
            sub += (c - b'0') as i64 * scale;
            scale /= 10;
        }
    }
    ms.checked_mul(1_000_000)?.checked_add(sub)
}

/// Formats nanoseconds since the epoch as RFC3339 UTC with nanosecond precision.
pub fn format_rfc3339_ns(t: i64) -> String {
    let (secs, nanos) = (t.div_euclid(1_000_000_000), t.rem_euclid(1_000_000_000));
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{nanos:09}Z",
        sod / 3600,
        sod / 60 % 60,
        sod % 60
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumCmpOp {
    Eq,
    NotEq,
    Gt,
    Gte,
    Lt,
    Lte,
}

impl NumCmpOp {
    pub fn eval(&self, lhs: f64, rhs: f64) -> bool {
        match self {
            NumCmpOp::Eq => (lhs - rhs).abs() < 1e-9,
            NumCmpOp::NotEq => (lhs - rhs).abs() >= 1e-9,
            NumCmpOp::Gt => lhs > rhs,
            NumCmpOp::Gte => lhs >= rhs,
            NumCmpOp::Lt => lhs < rhs,
            NumCmpOp::Lte => lhs <= rhs,
        }
    }

    /// Whether some number in `[lo, hi]` passes against `rhs`.
    pub fn may_pass(&self, lo: f64, hi: f64, rhs: f64) -> bool {
        match self {
            NumCmpOp::Eq => lo - rhs < 1e-9 && rhs - hi < 1e-9,
            NumCmpOp::NotEq => !(lo == hi && (lo - rhs).abs() < 1e-9),
            NumCmpOp::Gt => hi > rhs,
            NumCmpOp::Gte => hi >= rhs,
            NumCmpOp::Lt => lo < rhs,
            NumCmpOp::Lte => lo <= rhs,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LogQuery {
    pub min_t: i64,
    pub max_t: i64,
    pub matchers: Vec<LabelMatcher>,
    pub line_contains: Vec<String>,
    /// When nonempty, a line must contain at least one of these literal substrings.
    pub line_any: Vec<String>,
    pub line_words: Vec<String>,
    /// `(name, value)` pairs the caller's own filter requires of a field read from the row: the
    /// value sits in a stream label or stored field of that name, or is derived from the line. These only prune; the caller still tests each row.
    pub field_literals: Vec<(String, String)>,
    pub field_eq: Vec<(String, String)>,
    pub field_num_cmp: Vec<(String, NumCmpOp, f64)>,
    pub limit: usize,
    /// When non-empty, entries carry only these fields and the ones the query tests; the line
    /// always comes along.
    pub project: Vec<String>,
    /// Entries carry their line and no fields, which the caller does not read; rows equal in
    /// stream, time and line are then one row.
    pub lines_only: bool,
}

impl Default for LogQuery {
    fn default() -> Self {
        Self {
            min_t: i64::MIN,
            max_t: i64::MAX,
            matchers: Vec::new(),
            line_contains: Vec::new(),
            line_words: Vec::new(),
            line_any: Vec::new(),
            field_literals: Vec::new(),
            field_eq: Vec::new(),
            field_num_cmp: Vec::new(),
            limit: 1000,
            project: Vec::new(),
            lines_only: false,
        }
    }
}

impl LogQuery {
    fn scan(&self) -> Scan<'_> {
        Scan {
            min_t: self.min_t,
            max_t: self.max_t,
            matchers: &self.matchers,
            attribute: None,
            needles: &self.line_contains,
            any: &self.line_any,
            words: &self.line_words,
            literals: &self.field_literals,
            field_eq: &self.field_eq,
            field_num_cmp: &self.field_num_cmp,
            project: &self.project,
            lines_only: self.lines_only,
        }
    }

    /// No line or field test, so rows can come from a projection of their fields.
    fn scan_free(&self) -> bool {
        self.line_any.is_empty() && self.line_contains.is_empty() && self.line_words.is_empty() && self.field_eq.is_empty() && self.field_num_cmp.is_empty()
    }

    pub fn matches_entry(&self, e: &LogEntry) -> bool {
        if e.t < self.min_t || e.t > self.max_t {
            return false;
        }
        if !self.scan().line_passes(&e.line) {
            return false;
        }
        for (fk, fv) in &self.field_eq {
            if e.fields.get(fk) != Some(fv.as_str()) {
                return false;
            }
        }
        for (fk, op, rhs) in &self.field_num_cmp {
            let Some(val_str) = e.fields.get(fk) else {
                return false;
            };
            let Ok(lhs) = val_str.parse::<f64>() else {
                return false;
            };
            if !op.eval(lhs, *rhs) {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug, Default)]
pub struct StreamStat {
    pub labels: Labels,
    pub chunks: u64,
    pub entries: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct RankedLogRef {
    pub id: [u8; 32],
    pub t: i64,
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct ScoredLogHit {
    pub score: f32,
    pub labels: Labels,
    pub entry: LogEntry,
}

impl ScoredLogHit {
    /// A tenant-scoped logical row ID. Physical ordinals change when objects merge.
    pub fn logical_id(&self, tenant: &str) -> String {
        crate::digest::hex_encode(&self.entry.digest(tenant, &self.labels))
    }
}

impl LogEntry {
    fn digest(&self, tenant: &str, labels: &Labels) -> [u8; 32] {
        logical_row_digest(tenant, labels, self.t, &self.line, self.fields.iter())
    }
}

pub(crate) fn logical_row_digest<'a>(
    tenant: &str, labels: &[(String, String)], t: i64, line: &str,
    fields: impl Iterator<Item = (&'a str, &'a str)>,
) -> [u8; 32] {
    use crate::digest::Sha256;
    fn part(hash: &mut Sha256, value: &str) {
        hash.update(&(value.len() as u64).to_le_bytes());
        hash.update(value.as_bytes());
    }
    let mut hash = Sha256::new();
    hash.update(b"pikatel/log-row/1");
    part(&mut hash, tenant);
    hash.update(&(labels.len() as u64).to_le_bytes());
    for (key, value) in labels {
        part(&mut hash, key);
        part(&mut hash, value);
    }
    hash.update(&t.to_le_bytes());
    part(&mut hash, line);
    for (key, value) in fields {
        part(&mut hash, key);
        part(&mut hash, value);
    }
    hash.finish()
}

pub(crate) fn log_attribute<'a>(labels: &'a Labels, fields: &'a Fields, key: &str) -> Option<&'a str> {
    labels.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str()).or_else(|| fields.get(key))
}

#[derive(Clone, Copy)]
pub(crate) enum LogRank { Bm25, Vector, Hybrid }

#[derive(Clone, Copy, Debug)]
pub enum Bm25Field<'a> {
    Line,
    Field(&'a str),
}

pub(crate) struct RankedLogFilter<'a> {
    pub time: (i64, i64),
    pub matchers: &'a [LabelMatcher],
    /// A stream label shadows a row field with the same name.
    pub attribute: Option<(&'a str, &'a str)>,
}

/// Automatically extracts scalar fields from a JSON log line (including 1-level nested objects
/// like `actor.login`, `repo.name`, `http.status_code`) so structured JSON logs automatically
/// benefit from columnar sub-column compression and field indexing without manual profiles.
pub fn auto_extract_json_fields(line: &str, fields: &mut BTreeMap<String, String>) {
    extract_json_beside(line, &Fields::default(), fields);
}

/// `auto_extract_json_fields` into row fields, leaving fields `fields` already holds.
pub fn extract_json_into(line: &str, fields: &mut Fields) {
    derive_fields(line, fields);
}

fn derive_fields(line: &str, fields: &mut Fields) -> bool {
    let Some(members) = json_members(line) else { return true };
    let dotted = members.iter().any(|m| m.key.contains('.'));
    if !dotted && fields.is_empty() && fields.byov_bytes().is_empty() {
        let mut b = crate::log_fields::FieldsBuilder::with_capacity(line.len(), members.len());
        emit_members(&members, &Fields::default(), &mut b, false);
        *fields = b.finish().0;
    } else {
        let mut derived = BTreeMap::new();
        emit_members(&members, fields, &mut derived, dotted);
        if !derived.is_empty() {
            fields.extend(derived);
        }
    }
    !dotted
}

/// `auto_extract_json_fields` as if `fields` also held `existing`.
fn extract_json_beside(line: &str, existing: &Fields, fields: &mut BTreeMap<String, String>) -> bool {
    let Some(members) = json_members(line) else { return true };
    let dotted = members.iter().any(|m| m.key.contains('.'));
    emit_members(&members, existing, fields, dotted);
    !dotted
}

/// A root member of a JSON log line, reduced to what fields are derived from.
struct Member<'a> {
    key: Cow<'a, str>,
    val: MemberVal<'a>,
}

enum MemberVal<'a> {
    Text(Cow<'a, str>),
    /// An object's members, each with its text if it is a scalar.
    Obj(Vec<(Cow<'a, str>, Option<Cow<'a, str>>)>),
    Other,
}

/// The root members of a line that is a JSON object, each repeated key keeping its last
/// value. Builds no tree: values below the second level are checked and passed over.
fn json_members(line: &str) -> Option<Vec<Member<'_>>> {
    let s = line.trim();
    if !s.starts_with('{') || !s.ends_with('}') {
        return None;
    }
    let mut pos = 1;
    let mut members = Vec::new();
    json_object(s, &mut pos, 0, |s, pos, key| {
        let val = match s.as_bytes().get(*pos) {
            Some(b'{') => {
                *pos += 1;
                let mut subs = Vec::new();
                json_object(s, pos, 1, |s, pos, key| Ok(subs.push((key, json_value_text(s, pos, 2)?))))?;
                keep_last(&mut subs, |(k, _)| k);
                MemberVal::Obj(subs)
            }
            _ => json_value_text(s, pos, 1)?.map_or(MemberVal::Other, MemberVal::Text),
        };
        members.push(Member { key, val });
        Ok(())
    }).ok()?;
    keep_last(&mut members, |m| &m.key);
    Some(members)
}

/// Calls `member` with each key of the object at `depth` whose `{` precedes `pos`, positioned
/// at the key's value after whitespace; it must consume the value.
fn json_object<'a>(s: &'a str, pos: &mut usize, depth: usize,
    mut member: impl FnMut(&'a str, &mut usize, Cow<'a, str>) -> Result<(), String>) -> Result<(), String> {
    use crate::text::skip_ws;
    let b = s.as_bytes();
    skip_ws(b, pos);
    if b.get(*pos) == Some(&b'}') {
        *pos += 1;
        return Ok(());
    }
    loop {
        let key = json_str(s, pos)?;
        skip_ws(b, pos);
        if b.get(*pos) != Some(&b':') {
            return Err("expected ':'".into());
        }
        *pos += 1;
        if depth + 1 >= 64 { return Err("JSON nesting exceeds 64 levels".into()); }
        skip_ws(b, pos);
        if *pos >= b.len() { return Err("EOF in JSON".into()); }
        member(s, pos, key)?;
        skip_ws(b, pos);
        match b.get(*pos) {
            Some(b',') => *pos += 1,
            Some(b'}') => { *pos += 1; return Ok(()); }
            _ => return Err("expected ',' or '}'".into()),
        }
    }
}

/// A JSON string, borrowed from `s` when it has no escapes.
fn json_str<'a>(s: &'a str, pos: &mut usize) -> Result<Cow<'a, str>, String> {
    let b = s.as_bytes();
    crate::text::skip_ws(b, pos);
    if b.get(*pos) == Some(&b'"') {
        let start = *pos + 1;
        if let Some(n) = b[start..].iter().position(|&c| c == b'"' || c == b'\\') && b[start + n] == b'"' {
            *pos = start + n + 1;
            return Ok(Cow::Borrowed(&s[start..start + n]));
        }
    }
    crate::text::parse_json_str(b, pos).map(Cow::Owned)
}

/// The derived text of the value at `pos`, which is at `depth` and not an object at depth 1:
/// strings of at most 256 bytes, numbers and booleans.
fn json_value_text<'a>(s: &'a str, pos: &mut usize, depth: usize) -> Result<Option<Cow<'a, str>>, String> {
    let b = s.as_bytes();
    Ok(match b[*pos] {
        b'"' => Some(json_str(s, pos)?).filter(|t| t.len() <= 256),
        b'{' | b'[' => {
            crate::text::skip_json_value(b, pos, depth)?;
            None
        }
        b't' => { *pos += 4; Some(Cow::Borrowed("true")) }
        b'f' => { *pos += 5; Some(Cow::Borrowed("false")) }
        b'n' => { *pos += 4; None }
        _ => {
            let start = *pos;
            while *pos < b.len() && matches!(b[*pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                *pos += 1;
            }
            let n = &s[start..*pos];
            // A plain decimal that `json_scalar_text` would print back unchanged.
            if !n.is_empty() && n.len() <= 19 && n.bytes().all(|c| c.is_ascii_digit()) && (n.len() == 1 || !n.starts_with('0')) {
                Some(Cow::Borrowed(n))
            } else {
                let f = n.parse::<f64>().unwrap_or(0.0);
                let num = crate::text::JsonVal::Num(n.parse().unwrap_or(f as i64), n.parse().unwrap_or(f as u64), f);
                json_scalar_text(&num).map(Cow::Owned)
            }
        }
    })
}

/// Drops all but the last of each run of items with equal keys, as a map insert would.
fn keep_last<T>(items: &mut Vec<T>, key: impl Fn(&T) -> &str) {
    let n = items.len();
    let unique = if n <= 16 {
        (0..n).all(|i| items[i + 1..].iter().all(|later| key(later) != key(&items[i])))
    } else {
        let mut seen = HashSet::with_capacity(n);
        items.iter().all(|t| seen.insert(key(t)))
    };
    if unique { return; }
    let mut seen = HashSet::new();
    let mut keep: Vec<bool> = items.iter().rev().map(|t| seen.insert(key(t))).collect();
    drop(seen);
    keep.reverse();
    let mut keep = keep.into_iter();
    items.retain(|_| keep.next().unwrap_or(true));
}

/// Where derived fields go; `has` is only asked when a key may already be there.
trait FieldSink {
    fn is_empty(&self) -> bool;
    fn has(&self, key: &str) -> bool;
    fn put(&mut self, key: &str, value: &str);
}

impl FieldSink for BTreeMap<String, String> {
    fn is_empty(&self) -> bool { BTreeMap::is_empty(self) }
    fn has(&self, key: &str) -> bool { self.contains_key(key) }
    fn put(&mut self, key: &str, value: &str) { self.insert(key.to_owned(), value.to_owned()); }
}

impl FieldSink for crate::log_fields::FieldsBuilder {
    fn is_empty(&self) -> bool { crate::log_fields::FieldsBuilder::is_empty(self) }
    fn has(&self, key: &str) -> bool { self.contains_key(key) }
    fn put(&mut self, key: &str, value: &str) { self.push(key, value); }
}

/// Root scalars as their key, an object's scalars as `key.member`, leaving keys `fields` or
/// `existing` hold.
fn emit_members(members: &[Member], existing: &Fields, fields: &mut impl FieldSink, dotted: bool) {
    let can_collide = dotted || !fields.is_empty() || !existing.is_empty();
    let has = |fields: &dyn FieldSink, k: &str| can_collide && (fields.has(k) || existing.contains_key(k));
    let fields = fields as &mut dyn FieldSink;
    let mut order: Vec<&Member> = members.iter().collect();
    // A longer literal prefix is more specific when several paths flatten to the same key.
    if dotted { order.sort_by_key(|m| std::cmp::Reverse(m.key.len())); }
    let mut path = String::new();
    for m in order {
        if m.key.is_empty() || has(&*fields, &m.key) {
            continue;
        }
        match &m.val {
            MemberVal::Obj(subs) => for (sk, sv) in subs {
                path.clear();
                path.extend([&m.key[..], ".", sk]);
                if let Some(t) = sv && !has(&*fields, &path) {
                    fields.put(&path, t);
                }
            },
            MemberVal::Text(t) => fields.put(&m.key, t),
            MemberVal::Other => {}
        }
    }
}

/// A longer literal prefix is more specific when several paths flatten to the same key.
fn log_members<K: AsRef<str>, V>(mut members: impl Iterator<Item = (K, V)>, dotted: bool) -> impl Iterator<Item = (K, V)> {
    let ordered = if dotted {
        let mut ordered: Vec<_> = members.by_ref().collect();
        ordered.sort_unstable_by_key(|(key, _)| std::cmp::Reverse(key.as_ref().len()));
        ordered
    } else { Vec::new() };
    ordered.into_iter().chain(members)
}

fn extract_json_obj_fields(
    obj: &HashMap<String, crate::text::JsonVal>,
    existing: &Fields,
    fields: &mut BTreeMap<String, String>,
    dotted: bool,
) {
    let text = |v| json_field_text(v).map(Cow::Owned);
    let members: Vec<Member> = obj.iter().map(|(k, v)| Member {
        key: Cow::Borrowed(k),
        val: match v {
            crate::text::JsonVal::Obj(sub) => MemberVal::Obj(sub.iter().map(|(sk, sv)| (Cow::Borrowed(&sk[..]), text(sv))).collect()),
            v => text(v).map_or(MemberVal::Other, MemberVal::Text),
        },
    }).collect();
    emit_members(&members, existing, fields, dotted);
}

pub(crate) fn parse_derived_json_lexeme(raw: &[u8]) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let text = String::from_utf8_lossy(raw);
    crate::text::parse_json_val(text.as_bytes(), &mut 0).ok().as_ref().and_then(json_field_text)
}

/// A JSON scalar's text as a derived field; None for values no field is derived from.
fn json_field_text(v: &crate::text::JsonVal) -> Option<String> {
    if matches!(v, crate::text::JsonVal::Str(s) if s.len() > 256) { return None; }
    json_scalar_text(v)
}

fn json_scalar_text(v: &crate::text::JsonVal) -> Option<String> {
    use crate::text::JsonVal;
    match v {
        JsonVal::Str(s) => Some(s.clone()),
        JsonVal::Num(i, u, n) if n.fract() == 0.0 => Some(if *i < 0 { i.to_string() } else { u.to_string() }),
        JsonVal::Num(_, _, n) => Some(n.to_string()),
        JsonVal::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn log_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').filter(|word| word.len() >= 2)
}

/// Tokenizes text into lowercase ASCII words of at least two bytes.
pub fn tokenize_terms(text: &str) -> Vec<String> {
    log_words(text).map(str::to_ascii_lowercase).collect()
}

/// Count query terms and, when requested, hash the same tokens into the 64D embedding.
/// The embedding qualifies field terms with their key. Lexical matches use the bare value.
fn score_log_entry<const EMBED: bool>(entry: &LogEntry, terms: &[String], counts: &mut [usize]) -> (f32, [i8; 64]) {
    counts.fill(0);
    let mut length = 0;
    let mut acc = [0.0; 64];
    let (mut previous, mut current) = (String::new(), String::new());
    let values = std::iter::once((None, entry.line.as_str())).chain(entry.fields.iter().map(|(k, v)| (Some(k), v)));
    for (key, value) in values {
        for word in log_words(value) {
            length += 1usize;
            for (term, count) in terms.iter().zip(counts.iter_mut()) {
                *count += usize::from(word.eq_ignore_ascii_case(term));
            }
            if EMBED {
                current.clear();
                if let Some(k) = key {
                    current.push_str(k);
                    current.push('=');
                }
                current.extend(word.bytes().map(|b| b.to_ascii_lowercase() as char));
                if !previous.is_empty() {
                    let h = token_hash(&previous, &current);
                    acc[h as usize & 63] += if (h >> 8) & 1 == 0 { 0.75 } else { -0.75 };
                }
                let h = token_hash("_tok", &current);
                acc[h as usize & 63] += if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
                acc[(h >> 16) as usize & 63] += if (h >> 24) & 1 == 0 { 0.5 } else { -0.5 };
                std::mem::swap(&mut previous, &mut current);
            }
        }
    }
    let norm = 1.2 * (0.25 + 0.75 * (length as f32 / 16.0));
    let lexical = counts.iter().filter(|&&n| n > 0).map(|&n| {
        let tf = n as f32;
        tf * 2.2 / (tf + norm)
    }).sum();
    (lexical, if EMBED { quantize_vec64(&acc) } else { [0; 64] })
}

/// Hashes log words and adjacent word pairs into a normalized, quantized vector.
pub fn embed_entry_vec64(entry: &LogEntry) -> [i8; 64] {
    score_log_entry::<true>(entry, &[], &mut []).1
}

pub fn embed_query_vec64(query: &str) -> [i8; 64] {
    let dummy = LogEntry {
        t: 0,
        line: query.to_string(),
        fields: Fields::default(),
    };
    embed_entry_vec64(&dummy)
}

fn quantize_vec64(v: &[f32; 64]) -> [i8; 64] {
    let mut norm_sq = 0.0f32;
    for &x in v {
        norm_sq += x * x;
    }
    let inv = if norm_sq > 1e-12 {
        1.0 / norm_sq.sqrt()
    } else {
        0.0
    };
    let mut out = [0i8; 64];
    for i in 0..64 {
        let scaled = (v[i] * inv * 127.0).round().clamp(-127.0, 127.0);
        out[i] = scaled as i8;
    }
    out
}

#[inline]
pub fn dot_i8_64(a: &[i8; 64], b: &[i8; 64]) -> f32 {
    let mut sum = 0i32;
    for i in 0..64 {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    (sum as f32) / (127.0 * 127.0)
}

// ============================================================================
// Native objects: rows <-> LogEntry, ranged opens, LogsCodec
// ============================================================================

/// Field key marking a row whose fields are stored whole instead of derived from its line.
const WHOLE_FIELDS: &str = "\u{1}whole";
/// Stored name of a field literally called `_msg`, which is the message column's name.
const MSG_FIELD: &str = "\u{1}_msg";
const RAW_COMPRESSION_LEVEL: i32 = 3;

/// The fields stored for `e`: those `auto_extract_json_fields` would not derive from its line.
/// When the line would derive a field `e` lacks, every field is stored and the row is marked.
/// Appends them to `out`.
fn stored_fields<'a>(e: &'a LogEntry, derived: &mut BTreeMap<String, String>, out: &mut Vec<(&'a str, &'a [u8])>) {
    derived.clear();
    auto_extract_json_fields(&e.line, derived);
    let whole = derived.keys().any(|k| !e.fields.contains_key(k));
    for (k, v) in &e.fields {
        if k.is_empty() || v.is_empty() || (!whole && derived.get(k).map(String::as_str) == Some(v)) {
            continue;
        }
        out.push((if k == "_msg" { MSG_FIELD } else { k }, v.as_bytes()));
    }
    if whole {
        out.push((WHOLE_FIELDS, b"1".as_slice()));
    }
    let byov = e.fields.byov_bytes();
    if !byov.is_empty() {
        out.push((log_object::vector_index::BYOV_COLUMN, byov));
    }
}

/// Row `i` of a decoded native block, its derivable fields re-derived from the line; with
/// `want`, only those fields, and the line is parsed only when one of them is not stored.
pub(crate) fn entry_from_row(t: i64, msg: Vec<u8>, cols: &[(String, Vec<Vec<u8>>)], i: usize, want: Option<&[&str]>) -> LogEntry {
    let line = String::from_utf8(msg).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
    let stored = cols.iter().map(|(k, vs)| (k.as_str(), vs[i].as_slice()));
    let mut fields: Fields = logical_fields(&line, stored, want).into_iter().collect();
    if want.is_none() {
        if let Some((_, vs)) = cols.iter().find(|(k, _)| k == log_object::vector_index::BYOV_COLUMN) {
            if !vs[i].is_empty() {
                fields.set_byov(&vs[i]);
            }
        }
    }
    LogEntry { t, line, fields }
}

fn logical_fields<'a>(
    line: &str, cols: impl Iterator<Item = (&'a str, &'a [u8])> + Clone, want: Option<&[&str]>,
) -> BTreeMap<String, String> {
    fn name(n: &str) -> &str { if n == MSG_FIELD { "_msg" } else { n } }
    let stored = |k: &str| cols.clone().any(|(n, v)| name(n) == k && !v.is_empty());
    let mut fields = BTreeMap::new();
    if !cols.clone().any(|(n, v)| n == WHOLE_FIELDS && !v.is_empty())
        && want.is_none_or(|w| w.iter().any(|k| !stored(k)))
    {
        auto_extract_json_fields(line, &mut fields);
        if let Some(w) = want {
            fields.retain(|k, _| w.contains(&k.as_str()));
        }
    }
    for (n, v) in cols {
        if v.is_empty() || n == WHOLE_FIELDS || n == log_object::vector_index::BYOV_COLUMN {
            continue;
        }
        let k = name(n);
        if want.is_none_or(|w| w.contains(&k)) {
            fields.insert(k.to_string(), String::from_utf8_lossy(v).into_owned());
        }
    }
    fields
}

pub(crate) fn index_ranked_log_row(
    index: &mut log_object::ranked_index::FieldBuilders, tenant: &str, labels: &[(String, String)],
    rows: &log_object::spool::BlockRows, i: usize,
) -> Result<(), String> {
    let line = String::from_utf8_lossy(rows.msg(i));
    let stored = rows.names.iter().enumerate().map(|(c, name)| (name.as_str(), rows.val(c, i)));
    let fields = logical_fields(&line, stored, None);
    index.push_projected(line.as_bytes(), &fields, || {
        logical_row_digest(tenant, labels, rows.ts[i], &line, fields.iter().map(|(k, v)| (k.as_str(), v.as_str())))
    })
}

pub(crate) fn index_vector_log_row(
    index: &mut log_object::vector_index::VectorFieldBuilders,
    model: Option<&crate::text::Model2VecWeights>,
    rows: &log_object::spool::BlockRows,
    i: usize,
) -> Result<(), String> {
    let line = String::from_utf8_lossy(rows.msg(i));
    let stored = rows.names.iter().enumerate().map(|(c, name)| (name.as_str(), rows.val(c, i)));
    let fields = logical_fields(&line, stored, None);
    let byov = rows
        .names
        .iter()
        .position(|n| n == log_object::vector_index::BYOV_COLUMN)
        .map(|c| rows.val(c, i))
        .filter(|b| !b.is_empty());
    match model {
        Some(m) => {
            let embed = |text: &str, out: &mut [f32]| m.embed_str(text, out);
            index.push_projected_with_byov(&line, &fields, byov, Some(&embed))
        }
        None => index.push_projected_with_byov(&line, &fields, byov, None),
    }
}

/// The stored column holding field `k`.
fn stored_name(k: &str) -> &str {
    if k == "_msg" { MSG_FIELD } else { k }
}

fn rows_to_entries((ts, msgs, cols): NativeRows, keep: Option<&[bool]>, want: Option<&[&str]>) -> Vec<LogEntry> {
    ts.into_iter()
        .zip(msgs)
        .enumerate()
        .filter(|(i, _)| keep.is_none_or(|k| k[*i]))
        .map(|(i, (t, m))| entry_from_row(t, m, &cols, i, want))
        .collect()
}

/// Rows `s` rejects before any entry is built: outside the time range, with a stored field
/// value failing an equality or numeric test, or with a line failing the line tests or
/// lacking a `literals` value that only it could hold, which spares parsing it for fields.
/// Stored values shadow derived ones, so those rejections are final; empty or missing
/// columns leave the row to `matches_entry`.
fn row_mask((ts, msgs, cols): &NativeRows, labels: &Labels, s: &Scan) -> Option<Vec<bool>> {
    let col = |k: &str| cols.iter().find(|(c, _)| c == stored_name(k)).map(|(_, v)| v);
    let eqs: Vec<_> = s.field_eq.iter().filter_map(|(k, v)| col(k).map(|c| (c, v.as_bytes()))).collect();
    let nums: Vec<_> = s.field_num_cmp.iter().filter_map(|(k, op, rhs)| col(k).map(|c| (c, *op, *rhs))).collect();
    let lines = !(s.needles.is_empty() && s.any.is_empty() && s.words.is_empty());
    // Per literal a label cannot hold, the stored columns that could hold it for a row; a
    // projection may have left such a column undecoded.
    let literals: Vec<(&str, Vec<&Vec<Vec<u8>>>)> = s.literals.iter()
        .filter(|(name, value)| s.project.is_empty() && derivable_literal(value) && !labels.iter().any(|(k, _)| same_field(k, name)))
        .map(|(name, value)| {
            let named = |c: &str| same_field(if c == MSG_FIELD { "_msg" } else { c }, name);
            (value.as_str(), cols.iter().filter(|(c, _)| named(c)).map(|(_, v)| v).collect())
        }).collect();
    if eqs.is_empty() && nums.is_empty() && !lines && literals.is_empty() && ts.iter().all(|&t| t >= s.min_t && t <= s.max_t) {
        return None;
    }
    let num = |v: &[u8]| std::str::from_utf8(v).ok().and_then(|x| x.parse::<f64>().ok());
    Some((0..ts.len())
        .map(|i| {
            ts[i] >= s.min_t
                && ts[i] <= s.max_t
                && eqs.iter().all(|(c, v)| c[i].is_empty() || c[i].as_slice() == *v)
                && nums.iter().all(|(c, op, rhs)| c[i].is_empty() || num(&c[i]).is_some_and(|lhs| op.eval(lhs, *rhs)))
                // A line that is not UTF-8 is tested once it is made text.
                && ((!lines && literals.is_empty()) || std::str::from_utf8(&msgs[i]).map_or(true, |line| {
                    (!lines || s.line_passes(line))
                        && (literals.iter().all(|(value, stored)| stored.iter().any(|c| !c[i].is_empty()) || line.contains(value))
                            || line.contains('\\'))
                }))
        })
        .collect())
}

/// Block `b`'s rows with no line and only `cols` as fields, valued as `entry_from_row` values
/// them; None when the block's planned `_msg` cannot project them.
fn project_entries(view: &NativeView, b: usize, cols: &[&str]) -> Result<Option<Vec<LogEntry>>, String> {
    // Derived fields are top-level keys or keys one object down.
    if cols.iter().any(|c| c.split('.').count() > 2 || c.split('.').any(str::is_empty)) {
        return Ok(None);
    }
    let mut stored: Vec<&str> = cols.iter().map(|k| stored_name(k)).collect();
    stored.push(WHOLE_FIELDS);
    let Some(p) = view.project(b, &stored, cols)? else { return Ok(None) };
    Ok(Some(projected_entries(p, cols)))
}

fn projected_entries(p: store_view::Projection, cols: &[&str]) -> Vec<LogEntry> {
    let whole = p.stored[cols.len()].as_ref();
    let mut out: Vec<LogEntry> = p.ts.iter().map(|&t| LogEntry { t, line: String::new(), fields: Fields::default() }).collect();
    for (c, col) in cols.iter().enumerate() {
        for (i, e) in out.iter_mut().enumerate() {
            let (kind, text) = &p.derived[c][i];
            let parse = |s: &str| crate::text::parse_json_val(s.as_bytes(), &mut 0).ok().as_ref().and_then(json_field_text);
            let v = match &p.stored[c] {
                Some(v) if !v[i].is_empty() => Some(String::from_utf8_lossy(&v[i]).into_owned()),
                _ if whole.is_some_and(|w| !w[i].is_empty()) || text.is_empty() => None,
                _ => {
                    let text = String::from_utf8_lossy(text);
                    match kind {
                        ProjText::Absent => None,
                        ProjText::Json => parse(&text),
                    }
                }
            };
            if let Some(v) = v {
                e.fields.insert(col, &v);
            }
        }
    }
    out
}

/// `streams` as one native raw object, or None when they hold no rows, with the tokens
/// `LogsCodec::summary_tokens` would read back from it for `summary_fields`. Each stream's rows
/// are dropped once its blocks are encoded, so a flushing head shrinks as the object grows.
fn encode_raw(streams: Vec<StreamData>, summary_fields: &[String]) -> Result<Option<(RawObject, HashSet<u64>)>, String> {
    use crate::text::ingest_raw::{ObjectAssembler, BlockEncoder, encode_raw_block_slices, split_block_ranges};
    let mut grouped: BTreeMap<String, (Labels, Vec<LogEntry>)> = BTreeMap::new();
    for mut s in streams {
        canonical_labels(&mut s.labels);
        let key = stream_key(&s.labels);
        let group = &mut grouped.entry(key).or_insert_with(|| (s.labels, Vec::new())).1;
        if group.is_empty() { *group = s.entries } else { group.append(&mut s.entries) }
    }
    let mut asm = ObjectAssembler::new(Vec::with_capacity(4 << 20));
    let mut zenc = BlockEncoder::new(RAW_COMPRESSION_LEVEL);
    let (mut min_t, mut max_t) = (i64::MAX, i64::MIN);
    let mut derived = BTreeMap::new();
    let (mut blocks, mut tokens) = (0, HashSet::new());
    let mut field_names = std::collections::BTreeSet::new();
    for (_, (labels, mut entries)) in grouped {
        if entries.is_empty() { continue; }
        entries.sort_by_key(|e| e.t);
        min_t = min_t.min(entries[0].t);
        max_t = max_t.max(entries.last().unwrap().t);
        // Every row's stored fields back to back; row `i` ends at `ends[i]`.
        let (mut flat, mut ends) = (Vec::new(), Vec::with_capacity(entries.len()));
        for e in &entries {
            for (k, _) in &e.fields { if !field_names.contains(k) { field_names.insert(k.to_owned()); } }
            stored_fields(e, &mut derived, &mut flat);
            ends.push(flat.len());
        }
        tokens.extend(labels.iter().map(|(k, v)| token_hash(k, v)));
        for (k, v) in flat.iter().filter(|(k, _)| summary_fields.iter().any(|f| f == k)) {
            tokens.insert(token_hash(k, &String::from_utf8_lossy(v)));
        }
        let fields = |i: usize| &flat[if i == 0 { 0 } else { ends[i - 1] }..ends[i]];
        for range in split_block_ranges(entries.len(), |i| entries[i].t, |i| {
            entries[i].line.len() + fields(i).iter().map(|(k, v)| k.len() + v.len()).sum::<usize>()
        }) {
            let n = range.len();
            let ts: Vec<_> = entries[range.clone()].iter().map(|e| e.t).collect();
            let messages: Vec<_> = entries[range.clone()].iter().map(|e| e.line.as_bytes()).collect();
            // Rows of a stream mostly repeat one key sequence, so reuse the previous row's column
            // ids when it does instead of looking up every key.
            let mut columns: Vec<(&str, Vec<&[u8]>)> = Vec::new();
            let mut index: HashMap<&str, usize> = HashMap::new();
            let mut prev: Vec<(&str, usize)> = Vec::new();
            for (i, row) in range.map(fields).enumerate() {
                if row.len() != prev.len() || row.iter().zip(&prev).any(|((k, _), (p, _))| k != p) {
                    prev.clear();
                    for &(k, _) in row {
                        let id = *index.entry(k).or_insert_with(|| {
                            columns.push((k, vec![&[]; n]));
                            columns.len() - 1
                        });
                        prev.push((k, id));
                    }
                }
                for (&(_, v), &(_, id)) in row.iter().zip(&prev) { columns[id].1[i] = v; }
            }
            columns.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let names: Vec<_> = columns.iter().map(|(k, _)| k.to_string()).collect();
            let values: Vec<_> = columns.into_iter().map(|(_, v)| v).collect();
            asm.add_identifiers(&messages);
            asm.add_block(encode_raw_block_slices(&labels, &ts, &names, &messages, &values,
                &mut zenc, true, false))?;
            blocks += 1;
        }
    }
    if blocks == 0 { return Ok(None); }
    asm.set_field_names(field_names.into_iter().collect());
    let (data, _, _) = asm.finish(None, &mut zenc)?;
    Ok(Some((RawObject { data, min_t, max_t }, tokens)))
}

fn encode_raw_borrowed<'a>(streams: impl Iterator<Item = &'a StreamData>, summary_fields: &[String], check_fields: bool) -> Result<Option<(RawObject, HashSet<u64>)>, String> {
    use crate::text::ingest_raw::{ObjectAssembler, BlockEncoder, encode_raw_block_slices, split_block_ranges};
    let mut grouped: BTreeMap<String, (Labels, Vec<&LogEntry>)> = BTreeMap::new();
    for s in streams {
        let mut labels = s.labels.clone();
        canonical_labels(&mut labels);
        let key = stream_key(&labels);
        grouped.entry(key).or_insert_with(|| (labels, Vec::new())).1.extend(s.entries.iter());
    }
    let mut asm = ObjectAssembler::new(Vec::with_capacity(4 << 20));
    let mut zenc = BlockEncoder::new(RAW_COMPRESSION_LEVEL);
    let (mut min_t, mut max_t) = (i64::MAX, i64::MIN);
    let mut derived = BTreeMap::new();
    let (mut blocks, mut tokens) = (0, HashSet::new());
    let mut field_names = std::collections::BTreeSet::new();
    for (_, (labels, mut entries)) in grouped {
        if entries.is_empty() { continue; }
        entries.sort_by_key(|e| e.t);
        min_t = min_t.min(entries[0].t);
        max_t = max_t.max(entries.last().unwrap().t);
        // Every row's stored fields back to back; row `i` ends at `ends[i]`.
        let (mut flat, mut ends) = (Vec::new(), Vec::with_capacity(entries.len()));
        for e in &entries {
            for (k, _) in &e.fields { if !field_names.contains(k) { field_names.insert(k.to_owned()); } }
            if check_fields { stored_fields(e, &mut derived, &mut flat); }
            ends.push(flat.len());
        }
        tokens.extend(labels.iter().map(|(k, v)| token_hash(k, v)));
        for (k, v) in flat.iter().filter(|(k, _)| summary_fields.iter().any(|f| f == k)) {
            tokens.insert(token_hash(k, &String::from_utf8_lossy(v)));
        }
        let fields = |i: usize| &flat[if i == 0 { 0 } else { ends[i - 1] }..ends[i]];
        for range in split_block_ranges(entries.len(), |i| entries[i].t, |i| {
            entries[i].line.len() + fields(i).iter().map(|(k, v)| k.len() + v.len()).sum::<usize>()
        }) {
            let n = range.len();
            let ts: Vec<_> = entries[range.clone()].iter().map(|e| e.t).collect();
            let messages: Vec<_> = entries[range.clone()].iter().map(|e| e.line.as_bytes()).collect();
            // Rows of a stream mostly repeat one key sequence, so reuse the previous row's column
            // ids when it does instead of looking up every key.
            let mut columns: Vec<(&str, Vec<&[u8]>)> = Vec::new();
            let mut index: HashMap<&str, usize> = HashMap::new();
            let mut prev: Vec<(&str, usize)> = Vec::new();
            for (i, row) in range.map(fields).enumerate() {
                if row.len() != prev.len() || row.iter().zip(&prev).any(|((k, _), (p, _))| k != p) {
                    prev.clear();
                    for &(k, _) in row {
                        let id = *index.entry(k).or_insert_with(|| {
                            columns.push((k, vec![&[]; n]));
                            columns.len() - 1
                        });
                        prev.push((k, id));
                    }
                }
                for (&(_, v), &(_, id)) in row.iter().zip(&prev) { columns[id].1[i] = v; }
            }
            columns.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let names: Vec<_> = columns.iter().map(|(k, _)| k.to_string()).collect();
            let values: Vec<_> = columns.into_iter().map(|(_, v)| v).collect();
            asm.add_identifiers(&messages);
            asm.add_block(encode_raw_block_slices(&labels, &ts, &names, &messages, &values,
                &mut zenc, true, false))?;
            blocks += 1;
        }
    }
    if blocks == 0 { return Ok(None); }
    asm.set_field_names(field_names.into_iter().collect());
    let (data, _, _) = asm.finish(None, &mut zenc)?;
    Ok(Some((RawObject { data, min_t, max_t }, tokens)))
}

#[cfg(test)]
fn encode_raw_via_spool(streams: &[StreamData]) -> Result<Option<RawObject>, String> {
    let mut w = RawBuilder::default();
    let mut derived = BTreeMap::new();
    for s in streams {
        let mut labels = s.labels.clone();
        canonical_labels(&mut labels);
        for e in &s.entries {
            let mut fields = Vec::new();
            stored_fields(e, &mut derived, &mut fields);
            w.push(&labels, e.t, e.line.as_bytes(), &fields)?;
        }
    }
    w.set_field_names(streams.iter().flat_map(|s| &s.entries).flat_map(|e| e.fields.iter().map(|(k, _)| k.to_owned())).collect());
    w.finish(RAW_COMPRESSION_LEVEL)
}

fn decode_object(data: &[u8]) -> Result<Vec<StreamData>, String> {
    let view = NativeView::whole(data.to_vec())?;
    let all: Vec<usize> = (0..view.blocks.len()).collect();
    let mut out = Vec::with_capacity(all.len());
    view.decode(&all, |b, rows| {
        out.push(StreamData { labels: view.blocks[b].labels.clone(), entries: rows_to_entries(rows, None, None) });
        true
    })?;
    Ok(out)
}

/// What `view` holds over the span of `want` (ascending).
fn held_over(view: &NativeView, want: &[(u64, u64)]) -> Vec<(u64, Piece)> {
    match (want.first(), want.iter().map(|r| r.0 + r.1).max()) {
        (Some(first), Some(end)) => view.held(first.0, end - first.0),
        _ => Vec::new(),
    }
}

/// Where a read may grow to the fetch alignment: all of its object, or none of it.
const ANYWHERE: (u64, u64) = (0, u64::MAX);
const NOWHERE: (u64, u64) = (0, 0);

/// Ascending intervals, touching or overlapping ones joined.
fn merged(spans: impl IntoIterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut spans: Vec<_> = spans.into_iter().filter(|s| s.0 < s.1).collect();
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// The parts of `[start, end)` outside `cover` (from `merged`).
fn uncovered(cover: &[(u64, u64)], start: u64, end: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut pos = start;
    for &(s, e) in &cover[cover.partition_point(|c| c.1 <= start)..] {
        if s >= end { break; }
        if s > pos { out.push((pos, s)); }
        pos = pos.max(e);
    }
    if pos < end { out.push((pos, end)); }
    out
}

/// Opens a native object of `size` bytes from `tail`, its last bytes, fetching the rest of the
/// non-block region if `tail` stops short of it.
fn open_native<B: std::ops::Deref<Target = [u8]>>(
    size: u64,
    tail: &[u8],
    fetch: impl Fn(u64, u64) -> Result<B, String>,
) -> Result<NativeView, String> {
    let n = size as usize;
    let (end, meta) = match store_view::meta_bounds(tail, n)? {
        Some(b) => b,
        None => {
            let f = &tail[tail.len() - store_view::FOOTER_LEN..];
            let idx_len = u64::from_le_bytes(f[..8].try_into().unwrap());
            let want = (idx_len + store_view::FOOTER_LEN as u64).min(size);
            let t = fetch(size - want, want)?;
            store_view::meta_bounds(&t, n)?.ok_or("native section directory out of reach")?
        }
    };
    let tail_off = n - tail.len();
    if meta >= tail_off {
        NativeView::open(n, end, meta, &tail[meta - tail_off..])
    } else {
        NativeView::open(n, end, meta, &fetch(meta as u64, size - meta as u64)?)
    }
}

#[derive(Default)]
pub struct LogsCodec {
    /// Additional field names whose `field=value` pairs should be included in the manifest Bloom summary
    /// (e.g. `trace_id` for the traces signal).
    pub summary_fields: Vec<String>,
    /// Row order within each stream of a compacted object.
    pub row_order: crate::text::object_write::RowOrder,
    pub hints: crate::text::object_write::FieldHints,
    /// Compaction fits under each tenant's profile, for `LogsStore::maintain`'s training checks.
    pub trainer: AutoTrainer,
    /// When set, compaction embeds a term index with row offsets up to this many hits per block.
    pub term_index: Mutex<Option<u32>>,
    pub(crate) ranked_index: std::sync::atomic::AtomicBool,
    pub(crate) ranked_fields: Mutex<Vec<String>>,
    pub(crate) vector_fields: Mutex<Vec<String>>,
    pub(crate) vector_chunk_chars: std::sync::atomic::AtomicU32,
    pub(crate) embedder: Mutex<Option<Arc<crate::text::Model2VecWeights>>>,
    /// Each tenant's current profile as one maintenance pass read it: its merges share one read.
    pub(crate) profiles: Mutex<HashMap<String, Option<Arc<(Current, Vec<u8>)>>>>,
    /// None: profiles are used but never trained.
    pub(crate) train_policy: Mutex<Option<TrainPolicy>>,
    /// The clock of the `maintain` pass running merges, in unix ms.
    pub(crate) pass_ms: std::sync::atomic::AtomicI64,
}

impl LogsCodec {
    fn current_profile(&self, bucket: &dyn ObjectStore, job: &MergeJob) -> Result<Option<Arc<(Current, Vec<u8>)>>, String> {
        if let Some(p) = self.profiles.lock().unwrap().get(job.tenant) {
            return Ok(p.clone());
        }
        let p = ProfileStore::new(bucket, &job.keys.root).load_current(job.tenant)?.map(Arc::new);
        self.profiles.lock().unwrap().insert(job.tenant.to_owned(), p.clone());
        Ok(p)
    }

    /// The next merge reads the tenant's profile afresh.
    fn forget_profile(&self, tenant: &str) {
        self.profiles.lock().unwrap().remove(tenant);
    }

    /// Labels of every block, and summary field values when there are any (needs every block).
    fn native_tokens(&self, view: &NativeView, tokens: &mut HashSet<u64>) -> Result<(), String> {
        for b in &view.blocks {
            for (k, v) in &b.labels {
                tokens.insert(token_hash(k, v));
            }
        }
        if !self.summary_fields.is_empty() {
            let all: Vec<usize> = (0..view.blocks.len()).collect();
            let cols: Vec<&str> = self.summary_fields.iter().map(String::as_str).collect();
            view.columns_each(&all, &cols, |stored| {
                for (sf, col) in self.summary_fields.iter().zip(stored) {
                    for v in col.into_iter().flatten().filter(|v| !v.is_empty()) {
                        tokens.insert(token_hash(sf, &String::from_utf8_lossy(&v)));
                    }
                }
            })?;
        }
        Ok(())
    }

    /// Streams inputs through the compactor under the tenant's message profile.
    fn merge_native(
        &self,
        bucket: &dyn ObjectStore,
        job: &MergeJob,
        inputs: &[ObjMeta],
    ) -> Result<Option<(ObjMeta, Vec<String>)>, String> {
        let sources: Vec<_> = inputs.iter().map(|o| (o.key.as_str(), Some(o.size))).collect();
        if sources.is_empty() { return Ok(None); }
        let mut profile = self.current_profile(bucket, job)?;
        let policy = self.train_policy.lock().unwrap().clone();
        if let (Some(current), Some(policy), false) = (&profile, policy, job.level == LEVEL_DRAFT) {
            let ps = ProfileStore::new(bucket, &job.keys.root);
            let now_ms = self.pass_ms.load(std::sync::atomic::Ordering::Relaxed);
            if let Some(published) = crate::disk_cache::without_fill(|| self.trainer.check_inputs(&ps, job.tenant, inputs, current, &policy, now_ms)) {
                let published = Arc::new(published);
                self.profiles.lock().unwrap().insert(job.tenant.to_owned(), Some(published.clone()));
                profile = Some(published);
            }
        }
        let (term_index, ranked_index) = {
            let words = self.term_index.lock().unwrap();
            (*words, self.ranked_index.load(std::sync::atomic::Ordering::Relaxed))
        };
        let opts = CompactOpts {
            root: job.keys.root.clone(),
            owner: job.owner.to_string(),
            level: job.level.to_string(),
            id: Some(job.id),
            unit: TimeUnit::Nanos,
            spool_dir: job.spool_dir.to_path_buf(),
            resources: job.resources.clone(),
            row_order: self.row_order.clone(),
            hints: self.hints.clone(),
            term_index,
            ranked_index,
            ranked_fields: self.ranked_fields.lock().unwrap().clone(),
            vector_fields: self.vector_fields.lock().unwrap().clone(),
            vector_chunk_chars: match self.vector_chunk_chars.load(std::sync::atomic::Ordering::Relaxed) {
                0 => log_object::vector_index::DEFAULT_CHUNK_CHARS,
                n => n,
            },
            embedder: self.embedder.lock().unwrap().clone(),
            draft: job.level == LEVEL_DRAFT,
            ..CompactOpts::default()
        };
        let target = Target::Bucket(bucket);
        let model = profile.as_ref().map(|p| p.1.as_slice());
        let manifest = crate::text::compaction::ManifestSummary { job, fields: &self.summary_fields };
        let Some(rep) = crate::text::compaction::compact_inputs(job.tenant, &target, &sources, model, &target, &opts, Some(manifest))? else {
            return Ok(None);
        };
        if let Some(cur) = profile.as_ref().map(|p| &p.0) {
            self.trainer.record_fit(job.tenant, &cur.hash, &rep.fit);
            eprintln!(
                "compact: tenant={} level={} rows={} residual={:.1}% of {} _msg rows",
                job.tenant,
                job.level,
                rep.rows,
                rep.fit.residual_rate() * 100.0,
                rep.fit.rows
            );
        }
        let raw_size = inputs.iter().filter(|o| rep.read.contains(&o.key)).map(ObjMeta::raw_or_size).sum();
        let output = rep.meta;
        let meta = ObjMeta {
            key: output.key, level: output.level, min_t: output.min_t, max_t: output.max_t,
            size: output.size, idx_len: output.idx_len as u64, count_tail: rep.count_tail as u64, bloom: output.summary_bloom,
            raw_size,
        };
        Ok(Some((meta, rep.read)))
    }
}

impl SignalCodec for LogsCodec {
    fn summary_tokens(&self, data: &[u8]) -> HashSet<u64> {
        let mut tokens = HashSet::new();
        let res = NativeView::whole(data.to_vec()).and_then(|v| self.native_tokens(&v, &mut tokens));
        if let Err(e) = res {
            eprintln!("logs: summary tokens: {e}");
        }
        tokens
    }

    fn index_len(&self, data: &[u8]) -> u64 { self.index_read_lengths(data).0 }

    fn index_read_lengths(&self, data: &[u8]) -> (u64, u64) {
        if let Ok(Some(plan)) = store_view::open_plan(data, data.len()) {
            return ((data.len() - plan.tail_off) as u64, plan.count_tail as u64);
        }
        match store_view::blocks_end(data, data.len()) {
            Ok(Some(end)) => ((data.len() - end) as u64, 0),
            _ => (0, 0),
        }
    }

    fn generic_merge(&self, raws: &[&[u8]]) -> Result<Option<Vec<u8>>, String> {
        let mut by_stream: BTreeMap<String, StreamData> = BTreeMap::new();
        for &raw in raws {
            for sd in decode_object(raw)? {
                let entry = by_stream
                    .entry(stream_key(&sd.labels))
                    .or_insert_with(|| StreamData { labels: sd.labels.clone(), entries: Vec::new() });
                entry.entries.extend(sd.entries);
            }
        }
        let merged: Vec<StreamData> = by_stream.into_values().collect();
        Ok(encode_raw(merged, &[])?.map(|o| o.0.data))
    }

    fn merge_streaming(
        &self,
        bucket: &Arc<dyn ObjectStore>,
        job: &MergeJob,
        inputs: &[ObjMeta],
    ) -> Option<Result<Option<(ObjMeta, Vec<String>)>, String>> {
        Some(self.merge_native(bucket.as_ref(), job, inputs))
    }

    /// Raw objects are unplanned and drafts lack the dictionary: even a lone one is worth rewriting.
    fn rewrite_singleton(&self, level: &str) -> bool {
        level == LEVEL_RAW || level == LEVEL_DRAFT
    }

    fn drafts(&self) -> bool { true }
}

/// A native object's term index, read by range through the object cache.
struct TermSrc<'a> {
    store: &'a LogsStore,
    om: &'a ObjMeta,
    off: u64,
    len: u64,
    /// What was read, for the view to hold.
    read: std::cell::RefCell<Vec<(u64, Piece)>>,
}

impl term_index::Ranged for TermSrc<'_> {
    fn read(&self, off: u64, len: usize) -> Result<Vec<u8>, String> {
        if off.checked_add(len as u64).is_none_or(|end| end > self.len) {
            return Err("term index read past its end".into());
        }
        let piece = self.store.range(self.om, self.off + off, len as u64)?;
        let bytes = piece.to_vec();
        self.read.borrow_mut().push((self.off + off, piece));
        Ok(bytes)
    }
}

/// A word filter's needle whose matches can't depend on case (`matches_entry` folds case; the
/// term index and leaf scans don't): word bytes with no letter.
fn caseless_word(w: &[u8]) -> bool {
    !w.is_empty() && w.iter().all(|&b| crate::text::is_word_byte(b) && !b.is_ascii_alphabetic())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Backward,
    Forward,
}

/// A block a query keeps, known from its object's index alone.
#[derive(Clone, Debug)]
pub struct BlockRef {
    pub(crate) ts_range: Option<(usize, usize)>,
    obj: usize,
    block: usize,
    pub labels: Labels,
    pub min_t: i64,
    pub max_t: i64,
    pub rows: usize,
}

/// The blocks a query keeps across the objects it opened; `LogsStore::read_block` reads them.
pub struct BlockPlan {
    q: LogQuery,
    objects: Vec<Option<(ObjMeta, Option<NativeView>)>>,
    /// Per object, planned blocks not yet read.
    unread: Vec<usize>,
    pub blocks: Vec<BlockRef>,
    pub stats: ScanStats,
}

/// Most rows `query_ordered` expects one batch of blocks to yield, which bounds the rows
/// held before the caller's predicate has seen them.
const BATCH_ROWS: usize = 8192;

/// Candidate rows for the next batch when `want` more rows are wanted and, of `read`
/// candidates so far, blocks yielded `yielded`: as many as should yield `want`, so sparse
/// matches take few batches, though no more than four times the `last` batch and eight times
/// `BATCH_ROWS`, since the next blocks may match more densely.
fn batch_rows(want: usize, read: usize, yielded: usize, last: usize) -> usize {
    let want = want.min(BATCH_ROWS);
    (want.saturating_mul(read) / yielded.max(1)).clamp(want, (4 * last).clamp(want, 8 * BATCH_ROWS))
}

/// A row `query_ordered` holds; higher `rank` is better. `id` is the row's identity hash, 0
/// when the query projects.
struct Ranked {
    rank: i64,
    labels: usize,
    id: u64,
    e: LogEntry,
}

/// The best `limit` rows offered, held loosely: rows gather unordered and are cut back to the
/// best `limit` once twice that many are held, which costs less than keeping a heap ordered.
struct Best {
    rows: Vec<Ranked>,
    limit: usize,
    /// Identities of the rows held, so a row stored twice is returned once.
    held: crate::text::ingest_raw::HashSet64,
    /// The worst rank kept by the last cut that left `limit` rows; no lower rank can enter.
    floor: Option<i64>,
}

impl Best {
    /// Whether a row of rank `r` can still be among the best.
    fn admits(&self, r: i64) -> bool {
        self.floor.is_none_or(|f| r > f)
    }

    /// Keeps the best `limit` rows, forgetting the others' identities.
    fn cut(&mut self) {
        if self.rows.len() < self.limit {
            return;
        }
        if self.rows.len() > self.limit {
            self.rows.select_nth_unstable_by_key(self.limit - 1, |r| std::cmp::Reverse(r.rank));
            for row in self.rows.drain(self.limit..) {
                self.held.remove(&row.id);
            }
        }
        self.floor = self.rows.iter().map(|r| r.rank).min();
    }
}

fn stream_hash(labels: &Labels) -> u64 {
    std::hash::BuildHasher::hash_one(&std::hash::BuildHasherDefault::<std::hash::DefaultHasher>::default(), labels)
}

/// Hash of what makes two rows the same row: stream (by `stream_hash`), timestamp, line and fields.
fn row_id(stream: u64, e: &LogEntry) -> u64 {
    let mix = |h: u64, v: u64| (((h ^ v) as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u64 ^ h.rotate_left(29);
    let fields = match e.fields.is_empty() {
        true => 0,
        false => std::hash::BuildHasher::hash_one(&std::hash::BuildHasherDefault::<std::hash::DefaultHasher>::default(), &e.fields),
    };
    [e.t as u64, crate::text::xxh64(e.line.as_bytes()), fields].into_iter().fold(stream, mix)
}

/// Drops each of one stream's time-sorted `entries` that repeats an earlier one's timestamp,
/// line and fields: one row stored twice, in objects compaction has not merged yet.
fn drop_repeats(entries: &mut Vec<LogEntry>) {
    let mut dead: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < entries.len() {
        let mut j = i + 1;
        while j < entries.len() && entries[j].t == entries[i].t {
            j += 1;
        }
        let run = &entries[i..j];
        if run.len() > 16 {
            let mut seen = HashSet::with_capacity(run.len());
            dead.extend(run.iter().enumerate().filter(|(_, e)| !seen.insert((e.line.as_str(), &e.fields))).map(|(k, _)| i + k));
        } else {
            dead.extend((1..run.len()).filter(|&b| run[..b].contains(&run[b])).map(|b| i + b));
        }
        i = j;
    }
    if dead.is_empty() {
        return;
    }
    let (mut at, mut next) = (0usize, 0usize);
    entries.retain(|_| {
        let gone = dead.get(next) == Some(&at);
        next += usize::from(gone);
        at += 1;
        !gone
    });
}

/// Which blocks a scan reads: those overlapping `[min_t, max_t]` with labels passing `matchers`
/// and, as far as the indexes tell, holding every `needles` substring and `field_eq`
/// pair. Caseless words can narrow blocks through the term index.
struct Scan<'a> {
    min_t: i64,
    max_t: i64,
    matchers: &'a [LabelMatcher],
    attribute: Option<(&'a str, &'a str)>,
    needles: &'a [String],
    any: &'a [String],
    words: &'a [String],
    literals: &'a [(String, String)],
    field_eq: &'a [(String, String)],
    field_num_cmp: &'a [(String, NumCmpOp, f64)],
    project: &'a [String],
    lines_only: bool,
}

impl Scan<'_> {
    fn keeps_labels(&self, labels: &Labels) -> bool {
        self.matchers.iter().all(|m| m.matches_labels(labels))
            && self.attribute.is_none_or(|(key, value)| {
                labels.iter().find(|(k, _)| k == key).is_none_or(|(_, v)| v == value)
            })
    }

    /// Whether `line` holds every needle, one of `any` if there are some, and every word;
    /// a word folds ASCII case when it does not match as written.
    fn line_passes(&self, line: &str) -> bool {
        self.needles.iter().all(|n| line.contains(n.as_str()))
            && (self.any.is_empty() || self.any.iter().any(|s| line.contains(s.as_str())))
            && self.words.iter().all(|word| {
                crate::text::contains_word_bytes(line.as_bytes(), word.as_bytes())
                    || crate::text::contains_word_bytes(line.to_ascii_lowercase().as_bytes(), word.to_ascii_lowercase().as_bytes())
            })
    }

    /// Fields entries must carry: the projection plus whatever the query tests, or all when
    /// nothing is projected.
    fn wanted(&self) -> Option<Vec<&str>> {
        let tested = self.field_eq.iter().map(|(k, _)| k).chain(self.field_num_cmp.iter().map(|(k, _, _)| k));
        if self.lines_only {
            return Some(tested.map(String::as_str).collect());
        }
        if self.project.is_empty() {
            return None;
        }
        Some(self.project.iter().chain(tested).map(String::as_str).collect())
    }
}

/// Objects opened and blocks seen and read by a scan; the difference was pruned unread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScanStats {
    pub objects: u64,
    pub blocks: u64,
    pub blocks_read: u64,
}

pub(crate) enum ColumnBatch<'a> {
    Cols(&'a [i64], &'a [usize], &'a [store_view::BlockCol]),
    Row(i64, &'a [&'a [u8]]),
}

enum HeadScan { Skip, Borrow, Snapshot }

fn projected_value<'a>(entry: &'a LogEntry, field: &str, lines_only: bool) -> &'a [u8] {
    if field == "_msg" { entry.line.as_bytes() }
    else if lines_only { &[] }
    else { entry.fields.get(field).map_or(&[], |value| value.as_bytes()) }
}

enum ScanSink<'cb> {
    Rows(&'cb mut dyn FnMut(&Labels, i64, &[&[u8]]) -> bool),
    Cols(&'cb mut dyn FnMut(&Labels, ColumnBatch<'_>) -> bool),
}

impl ScanSink<'_> {
    fn emit_entry(&mut self, labels: &Labels, e: &LogEntry, fields: &[&str]) -> bool {
        let vals: Vec<_> = fields.iter().map(|field| projected_value(e, field, false)).collect();
        self.emit_values(labels, e.t, &vals)
    }
    fn emit_values(&mut self, labels: &Labels, t: i64, values: &[&[u8]]) -> bool {
        match self {
            ScanSink::Rows(f) => f(labels, t, values),
            ScanSink::Cols(cf) => cf(labels, ColumnBatch::Row(t, values)),
        }
    }
}

impl ScanStats {
    pub fn add(&mut self, o: ScanStats) {
        self.objects += o.objects;
        self.blocks += o.blocks;
        self.blocks_read += o.blocks_read;
    }
}

impl BlockPlan {
    pub(crate) fn block_has_exact_lines(&self, i: usize) -> bool {
        let b = &self.blocks[i];
        self.objects[b.obj].as_ref().and_then(|(_, v)| v.as_ref()).is_some_and(NativeView::has_lines)
    }

    pub(crate) fn narrowed_len(&self, i: usize) -> usize {
        let b = &self.blocks[i];
        self.objects[b.obj]
            .as_ref()
            .and_then(|(_, v)| v.as_ref())
            .and_then(|v| v.narrowed.get(&b.block))
            .map_or(b.rows, Vec::len)
    }
}

fn eq_matchers(ms: &[LabelMatcher]) -> Vec<(&str, &str)> {
    ms.iter()
        .filter(|m| m.op == crate::metrics::MatchOp::Eq && !m.value.is_empty())
        .map(|m| (m.name.as_str(), m.value.as_str()))
        .collect()
}

/// Picks the fields a reader wants by name.
pub(crate) type FieldPick<'a> = dyn Fn(&str) -> bool + Sync + 'a;

/// Whether two names can denote one field once a query language has rewritten the
/// characters it cannot spell, as LogQL turns `actor.login` into `actor_login`.
fn same_field(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).all(|(x, y)| x == y || !(x.is_ascii_alphanumeric() || y.is_ascii_alphanumeric()))
}

/// A searchable literal in a JSON scalar without escapes. Numeric derivation can reformat the lexeme.
pub(crate) fn derivable_literal(v: &str) -> bool {
    !v.is_empty()
        && v.bytes().all(|c| (0x20..0x7f).contains(&c) && !matches!(c, b'"' | b'\\' | b'/' | b'<' | b'>' | b'&' | b'\'' | b'='))
        && v.parse::<f64>().is_err()
}

// ============================================================================
// LogsStore: Head Buffer + Tiered .tslog Objects + BM25F / Vector / Hybrid RRF
// ============================================================================

#[derive(Default)]
pub(crate) struct TenantHead {
    // A head made entirely from line-derived fields has no explicit columns to separate at flush.
    check_fields: bool,
    streams: BTreeMap<String, StreamData>,
    /// Heap bytes of the rows (entry slots, lines, fields); per-stream labels and keys are not
    /// counted, nor allocator size-class rounding.
    bytes: u64,
}

/// Counts a detached head until `persist` returns.
struct DetachedGauge(i64);
impl Drop for DetachedGauge {
    fn drop(&mut self) {
        mem_gauges::add(&mem_gauges::DETACHED_HEADS, -1);
        mem_gauges::add(&mem_gauges::DETACHED_BYTES, -self.0);
    }
}

pub struct LogsStore {
    engine: Engine<LogsCodec>,
    cache: Arc<ObjectCache>,
    head: Mutex<HashMap<String, TenantHead>>,
    pending: Mutex<HashMap<String, Vec<Arc<TenantHead>>>>,
    head_flush_bytes: u64,
    raw_ingested_bytes: std::sync::atomic::AtomicU64,
    ingested_rows: std::sync::atomic::AtomicU64,
    /// Opens read a native object's whole non-block region rather than codec ranges and identifiers on demand: more bytes for fewer round trips.
    whole_open: std::sync::atomic::AtomicBool,
}

impl LogsStore {
    /// A logs store that trains codec profiles under the default `TrainPolicy`.
    pub fn new(
        bucket: Arc<dyn ObjectStore>,
        cfg: EngineConfig,
        cache_bytes: usize,
    ) -> Self {
        let s = Self::with_codec(bucket, LogsCodec::default(), cfg, cache_bytes);
        s.set_train_policy(Some(TrainPolicy::default()));
        s
    }

    /// `cfg` durations are in its own ticks (milliseconds by default); log entries are
    /// nanoseconds, so the engine runs on nanosecond ticks.
    pub fn with_codec(
        bucket: Arc<dyn ObjectStore>,
        codec: LogsCodec,
        cfg: EngineConfig,
        cache_bytes: usize,
    ) -> Self {
        let head_flush_bytes = cfg.head_flush_bytes;
        let mut cfg = cfg.with_ns_ticks();
        if cfg.root.is_empty() {
            cfg.root = "logs".to_string();
        }
        if cfg.ext.is_empty() {
            cfg.ext = ".tslog".to_string();
        }
        let live = cfg.resources.cache().clone();
        Self {
            engine: Engine::new(bucket, Arc::new(codec), cfg),
            cache: ObjectCache::with_budget(cache_bytes, live),
            head: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            head_flush_bytes,
            raw_ingested_bytes: std::sync::atomic::AtomicU64::new(0),
            ingested_rows: std::sync::atomic::AtomicU64::new(0),
            whole_open: Default::default(),
        }
    }

    /// This store with `cache` in place of its own.
    pub fn with_cache(self, cache: Arc<ObjectCache>) -> Self {
        Self { cache, ..self }
    }

    /// None stops `maintain` from training profiles; a stored profile is still used.
    pub fn set_train_policy(&self, p: Option<TrainPolicy>) {
        *self.engine.codec().train_policy.lock().unwrap() = p;
    }

    /// `CompactOpts::term_index` for every later compaction; None (the default) writes none.
    pub fn set_term_index(&self, k: Option<u32>) {
        self.set_log_index_mode(k.map(log_object::LogIndexMode::Words));
    }

    /// Selects the index for future compactions and the BM25 scorer for this store.
    pub fn set_log_index_mode(&self, mode: Option<log_object::LogIndexMode>) {
        use log_object::LogIndexMode;
        let codec = self.engine.codec();
        let mut words = codec.term_index.lock().unwrap();
        *words = match mode { Some(LogIndexMode::Words(k)) => Some(k), _ => None };
        codec.ranked_index.store(mode == Some(LogIndexMode::Ranked), std::sync::atomic::Ordering::Relaxed);
    }

    /// Extra logical string fields with independently materialized BM25 statistics.
    /// The original line also receives its own postings whenever this list is nonempty.
    pub fn set_ranked_fields(&self, mut names: Vec<String>) {
        names.retain(|name| !name.is_empty());
        names.sort_unstable();
        names.dedup();
        *self.engine.codec().ranked_fields.lock().unwrap() = names;
    }

    pub fn set_embedder(&self, model: Option<Arc<crate::text::Model2VecWeights>>) {
        *self.engine.codec().embedder.lock().unwrap() = model;
    }

    pub fn embedder(&self) -> Option<Arc<crate::text::Model2VecWeights>> {
        self.engine.codec().embedder.lock().unwrap().clone()
    }

    /// Logical string fields (`"_msg"` or `""` for the message) to embed as `VEC1` chunk vectors at compaction.
    pub fn set_vector_fields(&self, mut names: Vec<String>) {
        for name in &mut names {
            if name == "_msg" {
                name.clear();
            }
        }
        names.sort_unstable();
        names.dedup();
        *self.engine.codec().vector_fields.lock().unwrap() = names;
    }

    pub fn set_vector_chunk_chars(&self, chars: u32) -> Result<(), String> {
        use log_object::vector_index::{MAX_CHUNK_CHARS, MIN_CHUNK_CHARS};
        if !(MIN_CHUNK_CHARS..=MAX_CHUNK_CHARS).contains(&chars) {
            return Err(format!(
                "vector chunk chars must be between {MIN_CHUNK_CHARS} and {MAX_CHUNK_CHARS}"
            ));
        }
        self.engine.codec().vector_chunk_chars.store(chars, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    pub fn vector_chunk_chars(&self) -> u32 {
        match self.engine.codec().vector_chunk_chars.load(std::sync::atomic::Ordering::Relaxed) {
            0 => log_object::vector_index::DEFAULT_CHUNK_CHARS,
            n => n,
        }
    }

    pub fn ranked_index_enabled(&self) -> bool {
        self.engine.codec().ranked_index.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// See `whole_open`; off by default.
    pub fn set_whole_open(&self, on: bool) {
        self.whole_open.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn engine(&self) -> &Engine<LogsCodec> {
        &self.engine
    }

    pub fn cache(&self) -> &Arc<ObjectCache> {
        &self.cache
    }

    pub fn raw_ingested_bytes(&self) -> u64 {
        self.raw_ingested_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn ingested_rows(&self) -> u64 {
        self.ingested_rows
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn active_head_tenants(&self) -> Vec<String> {
        let g = self.head.lock().unwrap();
        g.keys().cloned().collect()
    }

    pub fn append(&self, tenant: &str, streams: &[StreamData]) {
        self.append_owned(tenant, streams.to_vec());
    }

    /// Moves `streams` into the tenant head, then flushes it if it holds `head_flush_bytes` or more.
    pub fn append_owned(&self, tenant: &str, streams: Vec<StreamData>) {
        if self.publish(tenant, streams).0 {
            if let Err(e) = self.flush(tenant) {
                eprintln!("logs: size-triggered flush for tenant {} failed: {}", tenant, e);
            }
        }
    }

    /// Moves `streams` into the tenant head. Returns whether the head is due a size-triggered
    /// flush, and the heap bytes it now holds for these rows, new streams included.
    pub(crate) fn publish(&self, tenant: &str, mut streams: Vec<StreamData>) -> (bool, u64) {
        let check_fields = Self::prepare_fields(&mut streams);
        self.publish_prepared(tenant, streams, check_fields)
    }

    pub(crate) fn prepare_fields(streams: &mut [StreamData]) -> bool {
        let mut check_fields = false;
        for entry in streams.iter_mut().flat_map(|s| &mut s.entries) {
            if !entry.fields.byov_bytes().is_empty() {
                check_fields = true;
            }
            if entry.fields.is_empty() {
                check_fields |= !derive_fields(&entry.line, &mut entry.fields);
            } else {
                check_fields = true;
            }
        }
        check_fields
    }

    pub(crate) fn publish_prepared(&self, tenant: &str, streams: Vec<StreamData>, check_fields: bool) -> (bool, u64) {
        {
            let mut g = self.head.lock().unwrap();
            let th = g.entry(tenant.to_string()).or_default();
            th.check_fields |= check_fields;
            let (mut raw_bytes, mut heap_bytes, mut batch_rows, mut new_streams) = (0u64, 0usize, 0u64, 0u64);
            for sd in streams {
                if sd.entries.is_empty() {
                    continue;
                }
                let mut lbls = sd.labels;
                canonical_labels(&mut lbls);
                let key = stream_key(&lbls);
                let entry = th.streams.entry(key).or_insert_with(|| {
                    new_streams += crate::ingestion::stream_bytes(&lbls);
                    StreamData { labels: lbls, entries: Vec::new() }
                });
                let cap = entry.entries.capacity();
                entry.entries.reserve(sd.entries.len());
                heap_bytes += (entry.entries.capacity() - cap) * std::mem::size_of::<LogEntry>();
                for e in sd.entries {
                    raw_bytes += (e.line.len() + 16 + e.fields.text_bytes()) as u64;
                    heap_bytes += e.line.capacity() + e.fields.heap_bytes();
                    batch_rows += 1;
                    entry.entries.push(e);
                }
            }
            th.bytes += heap_bytes as u64;
            mem_gauges::add(&mem_gauges::LIVE_HEAD_BYTES, heap_bytes as i64);
            self.raw_ingested_bytes
                .fetch_add(raw_bytes, std::sync::atomic::Ordering::Relaxed);
            self.ingested_rows
                .fetch_add(batch_rows, std::sync::atomic::Ordering::Relaxed);
            (self.head_flush_bytes > 0 && th.bytes >= self.head_flush_bytes, heap_bytes as u64 + new_streams)
        }
    }

    /// Parses raw NDJSON lines (`{"_time": ..., "_msg": ..., "service": "api", ...}`),
    /// promoting configured or conventional label keys (`service`, `app`, `env`, `host`, `job`, `stream`)
    /// to stream labels and splitting all other fields into typed columnar columns.
    pub fn parse_ndjson_to_streams(ndjson: &[u8]) -> Result<(Vec<StreamData>, usize), String> {
        let text = std::str::from_utf8(ndjson).map_err(|e| e.to_string())?;
        let mut by_stream: BTreeMap<Labels, Vec<LogEntry>> = BTreeMap::new();
        let mut count = 0usize;
        let now_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(1_700_000_000_000_000_000);

        for raw_line in text.lines() {
            // A line naming no time gets its own nanosecond: order survives, and repeated lines
            // stay distinct rows.
            let Some((labels, entry)) = parse_ndjson_line(raw_line, now_ns.saturating_add(count as i64)) else {
                continue;
            };
            by_stream.entry(labels).or_default().push(entry);
            count += 1;
        }

        // Match the established stream order, encoding only the distinct label sets.
        let mut streams: Vec<_> = by_stream.into_iter().map(|(labels, entries)| StreamData { labels, entries }).collect();
        streams.sort_by_cached_key(|sd| stream_key(&sd.labels));
        Ok((streams, count))
    }
}

/// One NDJSON line as `parse_ndjson_to_streams` reads it: canonical stream labels and the entry,
/// stamped `now_ns` when it names no time. None for a blank line.
pub fn parse_ndjson_line(raw_line: &str, now_ns: i64) -> Option<(Labels, LogEntry)> {
    let line_trim = raw_line.trim();
    if line_trim.is_empty() {
        return None;
    }
    parse_structured_fast(line_trim, now_ns).or_else(|| parse_ndjson_general(line_trim, now_ns))
}

fn parse_ndjson_general(line_trim: &str, now_ns: i64) -> Option<(Labels, LogEntry)> {
    let mut pos = 0usize;
    if let Ok(val) = crate::text::parse_json_val(line_trim.as_bytes(), &mut pos) {
        // Structured messages can transfer the parsed strings directly into the head.
        if let Some(obj) = val.as_obj() {
            let key = ["_msg", "message", "msg", "line", "body", "log"].into_iter()
                .find(|key| obj.get(*key).is_some_and(|v| v.as_str().is_some()));
            if let Some(key) = key {
                let crate::text::JsonVal::Obj(obj) = val else { unreachable!() };
                return Some(take_structured_log(obj, key, now_ns));
            }
        }
        if let Some(obj) = val.as_obj() {
            let t = [
                "_time",
                "timestamp",
                "time",
                "ts",
                "t",
                "created_at",
                "@timestamp",
            ]
            .iter()
            .find_map(|tk| obj.get(*tk).and_then(json_ts_ns))
            .unwrap_or(now_ns);

            let mut msg = None;
            for mk in &["_msg", "message", "msg", "line", "body", "log"] {
                if let Some(mv) = obj.get(*mk).and_then(|v| v.as_str()) {
                    msg = Some(mv.to_string());
                    break;
                }
            }
            let whole_line = msg.is_none();
            let line_str = msg.unwrap_or_else(|| line_trim.to_string());

            let mut labels = Vec::new();
            let mut fields = BTreeMap::new();
            let dotted = obj.keys().any(|key| key.contains('.'));
            for (k, v) in log_members(obj.iter(), dotted) {
                if matches!(
                    k.as_str(),
                    "_time"
                        | "timestamp"
                        | "time"
                        | "ts"
                        | "t"
                        | "@timestamp"
                        | "_msg"
                        | "message"
                        | "msg"
                        | "line"
                        | "body"
                        | "log"
                ) {
                    continue;
                }
                if let crate::text::JsonVal::Obj(sub) = v {
                    for (sk, sv) in sub {
                        let dotted = format!("{}.{}", k, sk);
                        if let Some(vs) = json_scalar_text(sv) {
                            fields.entry(dotted).or_insert(vs);
                        }
                    }
                    continue;
                }
                if let Some(vs) = json_scalar_text(v) {
                    if matches!(
                        k.as_str(),
                        "service"
                            | "service.name"
                            | "app"
                            | "env"
                            | "host"
                            | "job"
                            | "stream"
                    ) {
                        labels.push((k.clone(), vs));
                    } else {
                        fields.insert(k.clone(), vs);
                    }
                }
            }
            // What `append` would extract from the line, without parsing it again.
            if whole_line {
                if line_trim.ends_with('}') {
                    extract_json_obj_fields(obj, &Fields::default(), &mut fields, dotted);
                }
            } else {
                auto_extract_json_fields(&line_str, &mut fields);
            }
            if labels.is_empty() {
                labels.push(("service".to_string(), "default".to_string()));
            }
            canonical_labels(&mut labels);
            return Some((labels, LogEntry { t, line: line_str, fields: fields.into_iter().collect() }));
        }
    }

    // Fallback: plain-text line
    let labels = vec![("service".to_string(), "default".to_string())];
    Some((labels, LogEntry { t: now_ns, line: line_trim.to_string(), fields: Fields::default() }))
}

/// A JSON scalar's field text, as structured lines store it.
fn json_scalar(v: crate::text::JsonVal) -> Option<String> {
    match v {
        crate::text::JsonVal::Str(s) => Some(s),
        _ => json_scalar_text(&v),
    }
}

/// `take_structured_log` of `line` without building its object. None, leaving the line to the
/// general path, when it is not an object, has no string message, or repeats a key: the object
/// keeps only a repeated key's last value, which this path would not reproduce.
fn parse_structured_fast(line: &str, now_ns: i64) -> Option<(Labels, LogEntry)> {
    use crate::text::{JsonVal, parse_json_member, skip_ws};
    use std::borrow::Cow;
    // `parse_json_str`, but an unescaped string is borrowed from the already-validated line.
    fn json_string<'a>(line: &'a str, pos: &mut usize) -> Option<Cow<'a, str>> {
        let b = line.as_bytes();
        skip_ws(b, pos);
        if b.get(*pos) == Some(&b'"') {
            let start = *pos + 1;
            if let Some(n) = b[start..].iter().position(|&c| c == b'"' || c == b'\\') && b[start + n] == b'"' {
                *pos = start + n + 1;
                return Some(Cow::Borrowed(&line[start..start + n]));
            }
        }
        crate::text::parse_json_str(b, pos).ok().map(Cow::Owned)
    }
    let b = line.as_bytes();
    if b.first() != Some(&b'{') {
        return None;
    }
    let mut pos = 1;
    // Slots in `take_structured_log`'s preference order; `seen` marks a key's first occurrence.
    let mut times = [None; 7];
    let mut msgs: [Option<String>; 6] = Default::default();
    let mut seen = 0u16;
    let mut fields = FieldsBuilder::with_capacity(line.len(), 48);
    let (mut labels, mut others) = (Vec::new(), Vec::new());
    loop {
        let k = json_string(line, &mut pos)?;
        skip_ws(b, &mut pos);
        if b.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        skip_ws(b, &mut pos);
        let slot = match &*k {
            "_time" => Some(0), "timestamp" => Some(1), "time" => Some(2), "ts" => Some(3), "t" => Some(4),
            "created_at" => Some(5), "@timestamp" => Some(6), "_msg" => Some(7), "message" => Some(8),
            "msg" => Some(9), "line" => Some(10), "body" => Some(11), "log" => Some(12), _ => None,
        };
        if let Some(i) = slot {
            if seen & (1 << i) != 0 {
                return None;
            }
            seen |= 1 << i;
        }
        // A plain integer is its own field text; this skips three number parses and a format.
        let digits = b[pos..].iter().take_while(|c| matches!(c, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')).count();
        let int = &line[pos..pos + digits];
        let mag = int.strip_prefix('-').unwrap_or(int);
        // Text is a field's final text; only other values need a `JsonVal`.
        let v = if b.get(pos) == Some(&b'"') {
            Ok(json_string(line, &mut pos)?)
        } else if slot.is_none() && (1..=15).contains(&mag.len()) && mag.bytes().all(|c| c.is_ascii_digit())
            && (mag == "0" && int.len() == 1 || !mag.starts_with('0'))
        {
            pos += digits;
            Ok(Cow::Borrowed(int))
        } else {
            Err(parse_json_member(b, &mut pos).ok()?)
        };
        match (slot, v) {
            (Some(i @ 7..), v) => if let Ok(m) = v { msgs[i - 7] = Some(m.into_owned()) },
            (Some(i), v) if i != 5 => times[i] = json_ts_ns(&v.map_or_else(|v| v, |s| JsonVal::Str(s.into_owned()))),
            (_, Ok(value)) => {
                // `created_at` is both a time and a field.
                if slot.is_some() {
                    times[5] = json_ts_ns(&JsonVal::Str(value.to_string()));
                }
                if matches!(&*k, "service" | "service.name" | "app" | "env" | "host" | "job" | "stream") {
                    labels.push((k.into_owned(), value.into_owned()));
                } else {
                    fields.push(&k, &value);
                }
            }
            (_, Err(v)) => {
                if slot.is_some() {
                    times[5] = json_ts_ns(&v);
                }
                match v {
                    JsonVal::Obj(sub) => {
                        for (sk, sv) in sub {
                            if let Some(value) = json_scalar(sv) { fields.push(&format!("{k}.{sk}"), &value); }
                        }
                        others.push(k.into_owned());
                    }
                    JsonVal::Null | JsonVal::Arr(_) => others.push(k.into_owned()),
                    v => {
                        let value = json_scalar(v).unwrap();
                        if matches!(&*k, "service" | "service.name" | "app" | "env" | "host" | "job" | "stream") {
                            labels.push((k.into_owned(), value));
                        } else {
                            fields.push(&k, &value);
                        }
                    }
                }
            }
        }
        skip_ws(b, &mut pos);
        match b.get(pos) {
            Some(b',') => pos += 1,
            Some(b'}') => break,
            _ => return None,
        }
    }
    let line = msgs.into_iter().flatten().next()?;
    let (mut fields, repeated_field) = fields.finish();
    let repeated = |k: &String| labels.iter().filter(|(l, _)| l == k).count() + others.iter().filter(|o| *o == k).count() > 1;
    if repeated_field || labels.iter().any(|(k, _)| repeated(k))
        || others.iter().any(|k| repeated(k) || fields.contains_key(k) || labels.iter().any(|(l, _)| l == k))
    {
        return None;
    }
    extract_json_into(&line, &mut fields);
    if labels.is_empty() { labels.push(("service".into(), "default".into())); }
    canonical_labels(&mut labels);
    Some((labels, LogEntry { t: times.into_iter().flatten().next().unwrap_or(now_ns), line, fields }))
}

fn take_structured_log(mut obj: HashMap<String, crate::text::JsonVal>, message_key: &str, now_ns: i64) -> (Labels, LogEntry) {
    use crate::text::JsonVal;
    let t = ["_time", "timestamp", "time", "ts", "t", "created_at", "@timestamp"].iter()
        .find_map(|key| obj.get(*key).and_then(json_ts_ns)).unwrap_or(now_ns);
    let JsonVal::Str(message) = obj.get_mut(message_key).unwrap() else { unreachable!() };
    let line = std::mem::take(message);
    let mut labels = Vec::new();
    let mut fields = BTreeMap::new();
    let dotted = obj.keys().any(|key| key.contains('.'));
    for (k, v) in log_members(obj.into_iter(), dotted) {
        if matches!(k.as_str(), "_time" | "timestamp" | "time" | "ts" | "t" | "@timestamp"
            | "_msg" | "message" | "msg" | "line" | "body" | "log") { continue; }
        if let JsonVal::Obj(sub) = v {
            for (sk, sv) in sub {
                if let Some(value) = json_scalar(sv) { fields.entry(format!("{k}.{sk}")).or_insert(value); }
            }
        } else if let Some(value) = json_scalar(v) {
            if matches!(k.as_str(), "service" | "service.name" | "app" | "env" | "host" | "job" | "stream") {
                labels.push((k, value));
            } else { fields.insert(k, value); }
        }
    }
    auto_extract_json_fields(&line, &mut fields);
    if labels.is_empty() { labels.push(("service".into(), "default".into())); }
    canonical_labels(&mut labels);
    (labels, LogEntry { t, line, fields: fields.into_iter().collect() })
}

impl LogsStore {
    /// Ingests raw NDJSON lines (`{"_time": ..., "_msg": ..., "service": "api", ...}`).
    pub fn ingest_ndjson(&self, tenant: &str, ndjson: &[u8]) -> Result<usize, String> {
        let (streams, count) = Self::parse_ndjson_to_streams(ndjson)?;
        self.append_owned(tenant, streams);
        Ok(count)
    }

    /// Flushes buffered log streams into a Stage-1 (`raw`) `.tslog` object.
    /// On failure the rows go back into the head, ahead of anything appended meanwhile.
    pub fn flush(&self, tenant: &str) -> Result<Option<ObjMeta>, StoreError> {
        self.detach(tenant, false).map_or(Ok(None), |taken| self.persist(tenant, taken))
    }

    /// Removes the tenant head (only once it is due a size flush when `full_only`).
    /// Whether the tenant's head is due a flush that `detach` refuses until the one ahead of it is written.
    pub(crate) fn head_stalled(&self, tenant: &str) -> bool {
        let g = self.head.lock().unwrap();
        let full = self.head_flush_bytes > 0 && g.get(tenant).is_some_and(|th| th.bytes >= self.head_flush_bytes);
        full && self.pending.lock().unwrap().get(tenant).is_some_and(|heads| !heads.is_empty())
    }

    pub(crate) fn detach(&self, tenant: &str, full_only: bool) -> Option<Arc<TenantHead>> {
        let mut g = self.head.lock().unwrap();
        let mut pending = self.pending.lock().unwrap();
        if pending.get(tenant).is_some_and(|heads| !heads.is_empty()) { return None; }
        if full_only && g.get(tenant).is_none_or(|th| self.head_flush_bytes == 0 || th.bytes < self.head_flush_bytes) {
            return None;
        }
        let th = Arc::new(g.remove(tenant)?);
        pending.entry(tenant.to_owned()).or_default().push(th.clone());
        mem_gauges::add(&mem_gauges::LIVE_HEAD_BYTES, -(th.bytes as i64));
        mem_gauges::add(&mem_gauges::DETACHED_HEADS, 1);
        mem_gauges::add(&mem_gauges::DETACHED_BYTES, th.bytes as i64);
        Some(th)
    }

    /// Writes a detached head as one object, or merges it back into the live head on failure.
    pub(crate) fn persist(&self, tenant: &str, taken: Arc<TenantHead>) -> Result<Option<ObjMeta>, StoreError> {
        let _gauge = DetachedGauge(taken.bytes as i64);
        let raw: u64 = taken.streams.values().flat_map(|s| &s.entries).map(|e| e.line.len() as u64).sum();
        let res = (|| {
            let _encoding = mem_gauges::Active::new(&mem_gauges::ENCODING);
            let Some((obj, tokens)) = encode_raw_borrowed(taken.streams.values(), &self.engine.codec().summary_fields, taken.check_fields)
                .map_err(StoreError::Corrupt)? else { return Ok(None); };
            self.engine.stage_object(tenant, LEVEL_RAW, &obj.data, obj.min_t, obj.max_t, raw, &tokens).map(Some)
        })();
        let mut g = self.head.lock().unwrap();
        if let Ok(Some(om)) = &res { self.engine.publish_object(tenant, om.clone()); }
        let mut pending = self.pending.lock().unwrap();
        if let Some(heads) = pending.get_mut(tenant) {
            heads.retain(|h| !Arc::ptr_eq(h, &taken));
            if heads.is_empty() { pending.remove(tenant); }
        }
        if res.is_err() {
            let th = g.entry(tenant.to_owned()).or_default();
            th.check_fields |= taken.check_fields;
            th.bytes += taken.bytes;
            mem_gauges::add(&mem_gauges::LIVE_HEAD_BYTES, taken.bytes as i64);
            for (key, sd) in &taken.streams {
                let entry = th.streams.entry(key.clone()).or_insert_with(|| StreamData { labels: sd.labels.clone(), entries: Vec::new() });
                entry.entries.extend(sd.entries.iter().cloned());
                entry.entries.sort_by_key(|e| e.t);
            }
        }
        drop(pending);
        drop(g);
        if res.is_ok() { self.engine.commit_due(tenant)?; }
        res
    }

    pub(crate) fn owned_snapshot(&self, tenant: &str, known: u64, filter: Option<&LogQuery>, source_refs: Option<&SourceRefs>, trace_ids: &[String], budget: &mut crate::fleet::SnapshotBudget) -> Result<(Vec<StreamData>, u64, Option<Vec<ObjMeta>>), StoreError> {
        self.engine.ensure_loaded(tenant)?;
        let head = self.head.lock().unwrap();
        let pending = self.pending.lock().unwrap();
        let mut rows = Vec::new();
        let mut copied_sources = HashSet::new();
        let mut take = |sd: &StreamData| -> Result<(), StoreError> {
            if let Some(refs) = source_refs {
                rows.extend(source_reads::snapshot_source_stream(tenant, sd, refs, &mut copied_sources, budget)?);
                return Ok(());
            }
            if filter.is_some_and(|q| !q.matchers.iter().all(|m| m.matches_labels(&sd.labels))) { return Ok(()); }
            let keeps = |e: &&LogEntry| filter.is_none_or(|q| q.matches_entry(e))
                && (trace_ids.is_empty() || e.fields.get(crate::traces::F_TRACE_ID).is_some_and(|id| trace_ids.iter().any(|candidate| candidate == id)));
            let bytes: u64 = sd.entries.iter().filter(keeps).map(crate::ingestion::entry_bytes).sum();
            if bytes == 0 { return Ok(()); }
            budget.reserve(bytes + sd.labels.iter().map(|(k,v)| (k.len()+v.len()+64) as u64).sum::<u64>() + 128)?;
            rows.push(StreamData { labels: sd.labels.clone(), entries: sd.entries.iter().filter(keeps).cloned().collect() }); Ok(())
        };
        if let Some(heads) = pending.get(tenant) { for h in heads { for sd in h.streams.values() { take(sd)?; } } }
        if let Some(h) = head.get(tenant) { for sd in h.streams.values() { take(sd)?; } }
        let (revision, objects) = self.engine.manifest_snapshot(tenant, known, budget)?;
        Ok((rows, revision, objects))
    }

    pub(crate) fn query_view(&self, tenant: &str, objects: Vec<ObjMeta>, rows: Vec<StreamData>) -> Self {
        let view = Self { engine: self.engine.snapshot_engine(tenant, objects), cache: self.cache.clone(),
            head: Mutex::new(HashMap::new()), pending: Mutex::new(HashMap::new()), head_flush_bytes: 0,
            raw_ingested_bytes: Default::default(), ingested_rows: Default::default(), whole_open: Default::default() };
        view.publish(tenant, rows);
        let bytes = view.head.lock().unwrap().get(tenant).map_or(0, |h| h.bytes);
        mem_gauges::add(&mem_gauges::LIVE_HEAD_BYTES, -(bytes as i64));
        view
    }

    /// Runs tiering compaction (`raw -> 1h -> 1d` through the zform compactor under the
    /// tenant's codec profile) and retention. `now_t` is nanoseconds. With a train policy, the
    /// profile is trained first once the tenant holds enough data, and retrained after a pass whose
    /// compactions left too many rows outside it; objects already compacted keep their profile.
    pub fn maintain(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        // Another writer may have trained since the last pass.
        self.engine.codec().forget_profile(tenant);
        self.engine.codec().pass_ms.store(now_t / 1_000_000, std::sync::atomic::Ordering::Relaxed);
        self.train_check(tenant, now_t)?;
        self.engine.maintain(tenant, now_t)?;
        self.train_check(tenant, now_t)
    }

    fn train_check(&self, tenant: &str, now_t: i64) -> Result<(), StoreError> {
        let Some(policy) = self.engine.codec().train_policy.lock().unwrap().clone() else {
            return Ok(());
        };
        let ps = ProfileStore::new(self.engine.bucket().as_ref(), &self.engine.keys().root);
        let live = || self.engine.list_objects(tenant).map_err(|e| e.to_string());
        if let Some(published) = crate::disk_cache::without_fill(|| {
            self.engine.codec().trainer.check(&ps, tenant, live, &policy, now_t / 1_000_000)
        }) {
            self.engine.codec().profiles.lock().unwrap().insert(tenant.to_owned(), Some(Arc::new(published)));
        }
        Ok(())
    }

    fn range(&self, om: &ObjMeta, off: u64, len: u64) -> Result<Piece, String> {
        self.range_in(om, off, len, ANYWHERE)
    }

    fn range_in(&self, om: &ObjMeta, off: u64, len: u64, grow: (u64, u64)) -> Result<Piece, String> {
        Ok(self.fetch_bounded(om, &[(off, len)], None, &[], grow)?.pop().expect("one range read"))
    }

    /// `range_in` for an object's tail. When the disk cache would read the object in two of its
    /// blocks or fewer, a tail not in memory first brings the whole object to disk in the round
    /// it costs anyway, so its later reads cost none. Only the tail enters memory: a view
    /// holding more makes the codec expand pages the query never reads.
    fn tail_in(&self, om: &ObjMeta, off: u64, len: u64, grow: (u64, u64)) -> Result<Piece, String> {
        let bucket = self.engine.bucket();
        let unit = bucket.range_read_unit(&om.key, om.size);
        if unit > 1 && om.size <= 2 * unit && off >= unit.min(om.size) {
            let held = merged(self.cache.pieces(&om.key, off, len).into_iter().map(|(o, b)| (o, o + b.len() as u64)));
            if !uncovered(&held, off, off + len).is_empty() {
                bucket.get_range(&om.key, 0, om.size).map_err(|e| e.to_string())?;
            }
        }
        self.range_in(om, off, len, grow)
    }

    fn fetch_ranges(&self, om: &ObjMeta, ranges: &[(u64, u64)]) -> Result<Vec<Piece>, String> {
        self.fetch_bounded(om, ranges, None, &[], ANYWHERE)
    }

    /// The ranges `view` lacks, read with the buffers it already holds.
    fn fetch_missing(&self, om: &ObjMeta, view: &NativeView, want: &[(u64, u64)]) -> Result<Vec<Piece>, String> {
        let unit = self.engine.bucket().range_read_unit(&om.key, crate::storage::FETCH_MAX_BYTES);
        self.fetch_by_unit(om, want, None, &held_over(view, want), ANYWHERE, unit)
    }

    /// `ranges` of `om`, ascending, assembled from buffers the caller `held`, pieces in the
    /// cache and, in one round, the holes between them, each grown to the fetch alignment within
    /// `grow`: the part of the object no read beside this one is fetching, and none of it for a
    /// read that leads to no other near it. Holes within the fetch gap of each other share a
    /// request unless known bytes lie between, requests run in parallel, and each is cached
    /// whole, so a later read finds its bytes however that read is cut.
    fn fetch_bounded(&self, om: &ObjMeta, ranges: &[(u64, u64)], block_end: Option<u64>, held: &[(u64, Piece)], grow: (u64, u64)) -> Result<Vec<Piece>, String> {
        self.fetch_by_unit(om, ranges, block_end, held, grow, 1)
    }

    fn fetch_by_unit(&self, om: &ObjMeta, ranges: &[(u64, u64)], block_end: Option<u64>, held: &[(u64, Piece)], grow: (u64, u64), unit: u64) -> Result<Vec<Piece>, String> {
        let key = om.key.as_str();
        let Some(lo) = ranges.iter().map(|r| r.0).min() else { return Ok(Vec::new()) };
        let hi = ranges.iter().map(|r| r.0 + r.1).max().unwrap();
        let (lo, hi) = block_end.map_or((lo, hi), |end| (0, hi.max(end)));
        let cell = if grow.0 < grow.1 { self.engine.config().fetch_align_bytes } else { 0 };
        // What is cached as far as a hole may grow, so that it grows into none of it.
        let (lo, hi) = if cell > 0 { (lo / cell * cell, hi.div_ceil(cell) * cell) } else { (lo, hi) };
        let mut known: Vec<(u64, Piece)> = held.to_vec();
        known.extend(self.cache.pieces(key, lo, hi - lo).into_iter().map(|(o, b)| (o, b.into())));
        known.sort_by_key(|k| k.0);
        let cover = merged(known.iter().map(|(o, b)| (*o, *o + b.len() as u64)));
        let mut holes = merged(ranges.iter().flat_map(|&(o, l)| uncovered(&cover, o, o + l)));
        // Each hole grows to the fetch alignment, as far as the known bytes on either side. Many
        // scattered holes halve it until the bytes added are a quarter of those asked for, or
        // four of its cells: a scan pays in proportion, a lone small read gets its neighbourhood.
        let (mut align, asked) = (cell, holes.iter().map(|h| h.1 - h.0).sum::<u64>());
        while align > cell / 16 {
            let grown = merged(holes.iter().map(|&(start, end)| {
                let before = cover[..cover.partition_point(|c| c.1 <= start)].last().map_or(0, |c| c.1).max(grow.0);
                let after = cover[cover.partition_point(|c| c.0 < end)..].first().map_or(om.size, |c| c.0).min(grow.1);
                ((start / align * align).max(before).min(start), (end.div_ceil(align) * align).min(after).min(om.size).max(end))
            }));
            if grown.iter().map(|h| h.1 - h.0).sum::<u64>() - asked <= (asked / 4).max(4 * cell) {
                holes = grown;
                break;
            }
            align /= 2;
        }
        let mut policy = self.engine.config().fetch();
        if holes.len() <= policy.parallelism {
            // One round either way; merging across a wide gap would only add bystander bytes.
            policy.gap = policy.gap.min(64 << 10);
        }
        let mut reqs: Vec<(u64, u64)> = Vec::new();
        for (start, end) in holes {
            if let Some(last) = reqs.last_mut() {
                let last_end = last.0 + last.1;
                // Disjoint field streams often share or touch a disk-cache page. Even a
                // resident slice between them costs no extra remote page to read across.
                if unit > 1 && (last_end - 1) / unit + 1 >= start / unit && end - last.0 <= crate::storage::FETCH_MAX_BYTES {
                    last.1 = end - last.0;
                    continue;
                }
                if start - last_end <= policy.gap && uncovered(&cover, last_end, start).first() == Some(&(last_end, start)) {
                    // Past the longest request, the next one takes the bytes between, so no
                    // sliver is left for a later read cut differently to need on its own.
                    if end - last.0 <= crate::storage::FETCH_MAX_BYTES { last.1 = end - last.0; }
                    else { reqs.push((last_end, end - last_end)); }
                    continue;
                }
            }
            reqs.push((start, end - start));
        }
        // A broad first pass often precedes another projection of these blocks. Include short
        // edges in the same windows so the second pass can read the interior in one round.
        if let Some(end) = block_end && reqs.len() > 1 && cover.is_empty() {
            let total: u64 = reqs.iter().map(|r| r.1).sum();
            if total >= end - end / 3 {
                let first = reqs.first_mut().unwrap();
                let room = |len: u64| policy.gap.min(64 << 10).min(len / 4)
                    .min(crate::storage::FETCH_MAX_BYTES.saturating_sub(len));
                if first.0 <= room(first.1) {
                    first.1 += first.0;
                    first.0 = 0;
                }
                let last = reqs.last_mut().unwrap();
                let extra = end.saturating_sub(last.0 + last.1);
                if extra <= room(last.1) { last.1 += extra; }
            }
        }
        let bucket = self.engine.bucket();
        let fetched = policy.each(&reqs, |&(off, len)| {
            let data = bucket.get_range(key, off, len).map_err(|e| e.to_string())?;
            if data.len() as u64 != len {
                return Err(format!("{key}: read {} bytes at {off}, wanted {len}", data.len()));
            }
            self.cache.put_piece(key, off, data)
        })?;
        if !reqs.is_empty() {
            known.extend(reqs.iter().map(|r| r.0).zip(fetched.into_iter().map(Piece::from)));
            known.sort_by_key(|k| k.0);
        }
        ranges.iter().map(|&(off, len)| self.assemble(key, &known, off, len)).collect()
    }

    /// `[off, off + len)` from `known` (ascending by offset): a share of the buffer holding it
    /// all, or else a copy.
    fn assemble(&self, key: &str, known: &[(u64, Piece)], off: u64, len: u64) -> Result<Piece, String> {
        let end = off + len;
        let before = known.partition_point(|k| k.0 <= off);
        if let Some((o, p)) = known[..before].iter().rev().find(|(o, p)| o + p.len() as u64 >= end) {
            let (whole, at) = p.whole();
            return Ok(Piece::new(whole.clone(), at + (off - o) as usize, len as usize));
        }
        let mut out = Vec::with_capacity(len as usize);
        for (o, p) in known {
            let pos = off + out.len() as u64;
            let stop = (o + p.len() as u64).min(end);
            if pos >= end || *o > pos { break; }
            if stop > pos { out.extend_from_slice(&p[(pos - o) as usize..(stop - o) as usize]); }
        }
        if out.len() as u64 != len {
            return Err(format!("{key}: range {off}+{len} not read"));
        }
        Ok(self.cache.hold(out)?.into())
    }

    /// Runs `op` until a run reads nothing `view` lacks, fetching what each run lacked in one
    /// round; a run that lacked bytes is discarded.
    fn with_lazy<T>(&self, om: &ObjMeta, view: &NativeView, mut op: impl FnMut() -> Result<T, String>) -> Result<T, String> {
        loop {
            let r = op();
            let want = view.take_missing();
            if want.is_empty() {
                return r;
            }
            for (&(off, _), bytes) in want.iter().zip(self.fetch_missing(om, view, &want)?) {
                view.put(off, bytes)?;
            }
        }
    }

    /// A view reading codec ranges and identifiers on demand, opened with one
    /// round for `tail` (the object's last bytes) and its plan's ranges; None when the object
    /// does not direct its dictionaries.
    fn open_planned(&self, om: &ObjMeta, read: &Piece) -> Result<Option<NativeView>, String> {
        let (size, tail) = (om.size as usize, &read[..]);
        let Some(plan) = store_view::open_plan(tail, size)? else { return Ok(None) };
        let start = size - tail.len();
        let mut reads: Vec<(u64, u64)> = plan.ranges.iter().map(|&(o, l)| (o as u64, l as u64)).collect();
        if plan.tail_off < start {
            reads.push((plan.tail_off as u64, (start - plan.tail_off) as u64));
        }
        let got = self.fetch_ranges(om, &reads)?;
        let tail = match plan.tail_off < start {
            true => [&got.last().expect("tail read")[..], tail].concat(),
            false => tail[plan.tail_off - start..].to_vec(),
        };
        let pieces: Vec<&[u8]> = got[..plan.ranges.len()].iter().map(|b| &b[..]).collect();
        let open = |lines: Option<&store_view::LineFile>| {
            let (cache, key) = (self.cache.clone(), om.key.clone());
            let cached = Box::new(move |off: usize, len: usize| {
                let (off, len) = (off as u64, len as u64);
                let (o, b) = cache.pieces(&key, off, len).into_iter().find(|(o, b)| *o <= off && o + b.len() as u64 >= off + len)?;
                Some(Piece::new(b, (off - o) as usize, len as usize))
            });
            NativeView::open_planned(size, &plan, &tail, &pieces, cached, lines)
        };
        // The first open of an object parses its zform file, the cache keeps it for the next.
        let mut first = None;
        let (lines, _) = self.cache.load_typed(&format!("lines:{}:{}", om.key, om.size), || {
            let view = open(None)?;
            let lines = view.line_file();
            let bytes = om.key.len() + lines.as_ref().map_or(64, |l| l.mem_bytes());
            first = Some(view);
            Ok((lines, bytes))
        })?;
        let view = match first {
            Some(view) => view,
            None => open(lines.as_ref().as_ref())?,
        };
        // Held for the query, every query's metadata outlasts the bulk reads it leads to.
        view.keep(start as u64, read.clone());
        reads.iter().zip(got).for_each(|(&(off, _), piece)| view.keep(off, piece));
        Ok(Some(view))
    }

    /// Opens metadata from a ranged tail read, with codec ranges fetched lazily.
    fn open_object(&self, om: &ObjMeta) -> Result<NativeView, String> {
        let size = om.size;
        if size < TSLOG_FOOTER_LEN as u64 {
            return Err(format!("{}: object too small", om.key));
        }
        let want = (om.idx_len + TSLOG_FOOTER_LEN as u64).max(4096).min(size);
        let tail_off = size - want;
        let tail = self.tail_in(om, tail_off, want, ANYWHERE)?;
        let planned = !self.whole_open.load(std::sync::atomic::Ordering::Relaxed);
        let view = match planned.then(|| self.open_planned(om, &tail)).transpose()?.flatten() {
            Some(v) => v,
            None => open_native(size, &tail, |o, l| self.range(om, o, l))?,
        };
        if view.sparse_ok {
            return Ok(view);
        }
        let bucket = self.engine.bucket();
        let (data, _) = self.cache.load_sized(&om.key, om.size, || bucket.get(&om.key).map_err(|e| e.to_string()))?;
        NativeView::whole((*data).clone())
    }

    /// Blocks outside `probe` may match by a label or stored column. Replace only the
    /// probed blocks' selections, intersecting any row offsets from earlier predicates.
    fn narrow_derived(&self, om: &ObjMeta, view: &mut NativeView, keep: &mut [bool], probe: &[bool], key: Option<&str>, values: &[&[u8]]) -> Result<(), String> {
        if !probe.contains(&true) { return Ok(()); }
        let hits = self.with_lazy(om, view, || view.match_derived(probe, key, values))?;
        keep.iter_mut().zip(probe).for_each(|(k, p)| *k &= !p);
        for (b, rows) in hits {
            keep[b] = true;
            if let Some(rows) = rows { view.narrowed.insert(b, rows); }
        }
        Ok(())
    }

    /// Blocks of `opened` that `s` keeps, from block metadata and the format's indexes; a native
    /// view also records the rows its term index narrows blocks to.
    fn candidates(&self, om: &ObjMeta, opened: &mut NativeView, s: &Scan) -> Result<Vec<usize>, String> {
        let keeps = |labels: &Labels, min_t: i64, max_t: i64| {
            max_t >= s.min_t && min_t <= s.max_t && s.keeps_labels(labels)
        };
        let view = opened;
        let mut keep: Vec<bool> = view.blocks.iter().map(|b| keeps(&b.labels, b.min_t, b.max_t)).collect();
        let and = |keep: &mut Vec<bool>, pass: Vec<bool>| keep.iter_mut().zip(pass).for_each(|(k, p)| *k &= p);
        if keep.contains(&true) && !s.needles.is_empty() {
            let needles: Vec<&[u8]> = s.needles.iter().map(|n| n.as_bytes()).collect();
            let v = &*view;
            keep = self.with_lazy(om, v, || v.may_contain_all(&keep, &needles, false))?;
            view.narrow_to_matches(&keep, &needles, false)?;
        }
        if keep.contains(&true) && !s.any.is_empty() && !s.any.iter().any(String::is_empty) {
            let v = &*view;
            let hits = self.with_lazy(om, v, || v.match_any(&keep, s.any))?;
            keep.fill(false);
            for (b, rows) in hits {
                keep[b] = true;
                if let Some(rows) = rows {
                    view.narrowed.insert(b, rows);
                }
            }
        }
        let names = if s.literals.is_empty() { None } else { view.logical_field_names()? };
        for (name, value) in s.literals {
            if !derivable_literal(value) { continue; }
            // A label or a stored column can hold the value without the line holding it.
            let named = |k: &str| same_field(k, name);
            let stored = view.stores_field(&|k| named(if k == MSG_FIELD { "_msg" } else { k }))?;
            let probe: Vec<bool> = (0..keep.len())
                .map(|b| keep[b] && !stored[b] && !view.blocks[b].labels.iter().any(|(k, _)| named(k))).collect();
            if !probe.contains(&true) {
                continue;
            }
            let mut aliases = names.iter().flatten().filter(|k| named(k));
            let key = aliases.next();
            if view.fields_stored || (names.is_some() && key.is_none()) {
                keep.iter_mut().zip(&probe).for_each(|(k, p)| *k &= !p);
                continue;
            }
            let key = key.filter(|_| aliases.next().is_none()).map(String::as_str);
            self.narrow_derived(om, view, &mut keep, &probe, key, &[value.as_bytes()])?;
        }
        for (k, v) in s.field_eq {
            if !keep.contains(&true) { break; }
            let stored = view.column_may_hold(stored_name(k), v.as_bytes())?;
            if view.fields_stored {
                and(&mut keep, stored);
            } else if derivable_literal(v) {
                let probe: Vec<_> = keep.iter().zip(stored).map(|(&k, stored)| k && !stored).collect();
                self.narrow_derived(om, view, &mut keep, &probe, Some(k), &[v.as_bytes()])?;
            }
        }
        for (k, op, rhs) in s.field_num_cmp {
            if !keep.contains(&true) {
                break;
            }
            let pass = view.column_may_pass(stored_name(k), &|lo, hi| op.may_pass(lo, hi, *rhs))?;
            and(&mut keep, pass);
        }
        let words: Vec<&[u8]> = s.words.iter().map(|w| w.as_bytes()).filter(|w| caseless_word(w) && term_index::answers(w)).collect();
        let section = if keep.contains(&true) && !words.is_empty() { view.term_section()? } else { None };
        if let Some((off, len)) = section {
            let src = TermSrc { store: self, om, off, len, read: Default::default() };
            for w in words {
                let Some(hits) = term_index::word_blocks_in(&src, w)? else { continue };
                let mut pass = vec![false; keep.len()];
                for h in hits {
                    let n = view.blocks.get(h.block).ok_or("term index names a block past the object's")?.rows;
                    pass[h.block] = true;
                    let Some(rows) = h.rows else { continue };
                    let rows: Vec<usize> = rows.into_iter().map(|r| r as usize).collect();
                    if rows.iter().any(|&r| r >= n) {
                        return Err("term index lists rows past its block's".into());
                    }
                    match view.narrowed.get_mut(&h.block) {
                        Some(prev) => prev.retain(|r| rows.binary_search(r).is_ok()),
                        None => drop(view.narrowed.insert(h.block, rows)),
                    }
                }
                and(&mut keep, pass);
            }
            src.read.take().into_iter().for_each(|(off, piece)| view.keep(off, piece));
        }
        Ok((0..keep.len()).filter(|&b| keep[b]).collect())
    }

    /// Reads `blocks` of `om` by range (one GET each) and decodes them in order, until `f`
    /// returns false; returns false then. Under `edge`, which needs a scan that selects rows
    /// by stored values alone, `f` also gets the rows the edge left in the block.
    fn read_blocks(
        &self,
        om: &ObjMeta,
        opened: &mut NativeView,
        blocks: &[usize],
        s: Option<&Scan>,
        edge: Option<&Edge>,
        f: &mut dyn FnMut(&Labels, Vec<LogEntry>, Option<store_view::Left>) -> bool,
    ) -> Result<bool, String> {
        let view = opened;
        self.load_blocks(om, view, blocks)?;
        let mut more = true;
        let want = s.and_then(Scan::wanted);
        // Stored equalities narrow each block to its rows, and a projection to its
        // columns, before any entry is built. The line stays: it may derive a field.
        let eqs: Vec<(&str, &[u8])> =
            s.map_or(Vec::new(), |s| s.field_eq.iter().map(|(k, v)| (stored_name(k), v.as_bytes())).collect());
        let tests: Vec<(&str, Box<dyn Fn(f64) -> bool>)> = s.map_or(Vec::new(), |s| s.field_num_cmp.iter()
            .map(|(k, op, rhs)| (stored_name(k), Box::new(move |x| op.eval(x, *rhs)) as Box<dyn Fn(f64) -> bool>)).collect());
        let nums: Vec<(&str, &dyn Fn(f64) -> bool)> = tests.iter().map(|(k, t)| (*k, t.as_ref())).collect();
        let cols: Option<Vec<&str>> =
            want.as_ref().map(|w| w.iter().map(|k| stored_name(k)).chain([WHOLE_FIELDS, "_msg"]).collect());
        // Substrings and words select rows by a scan of the line; words fold ASCII case
        // as `matches_entry` does.
        let words: Vec<Vec<u8>> = s.map_or(Vec::new(), |s| s.words.iter().filter(|w| !w.is_empty()).map(|w| w.to_ascii_lowercase().into_bytes()).collect());
        let lines: Vec<store_view::Line> = s.map_or(Vec::new(), |s| {
            let subs = s.needles.iter().filter(|n| !n.is_empty()).map(|n| (n.as_bytes(), false, false));
            subs.chain(words.iter().map(|w| (&w[..], true, w.iter().any(u8::is_ascii_alphabetic)))).collect()
        });
        let span = s.map_or((i64::MIN, i64::MAX), |s| (s.min_t, s.max_t));
        let (view, mut done) = (&*view, 0);
        self.with_lazy(om, view, || {
            view.decode_where(&blocks[done..], &eqs, &nums, &lines, span, cols.as_deref(), edge, |b, rows, left| {
                let keep = s.and_then(|s| row_mask(&rows, &view.blocks[b].labels, s));
                done += 1;
                more = f(&view.blocks[b].labels, rows_to_entries(rows, keep.as_deref(), want.as_deref()), left);
                more
            })
        })?;
        Ok(more)
    }

    /// Whether `load_blocks` would find every range it reads among `blocks` in the cache.
    fn blocks_cached(&self, om: &ObjMeta, view: &NativeView, blocks: &[usize]) -> bool {
        let cached = |off: usize, len: usize| {
            let (off, len) = (off as u64, len as u64);
            let cover = merged(self.cache.pieces(&om.key, off, len).into_iter().map(|(o, b)| (o, o + b.len() as u64)));
            uncovered(&cover, off, off + len).is_empty()
        };
        let todo: Vec<usize> = blocks.iter().copied().filter(|&b| !view.loaded[b]).collect();
        if todo.is_empty() { return true; }
        todo.iter().all(|&b| cached(view.blocks[b].off, view.blocks[b].len))
    }

    /// Fetches the unloaded blocks among `blocks`: neighbours within the fetch gap share one
    /// request, requests run in parallel, and a block already cached on its own is reused.
    fn load_blocks(&self, om: &ObjMeta, view: &mut NativeView, blocks: &[usize]) -> Result<(), String> {
        self.load_blocks_in(om, view, blocks, ANYWHERE)
    }

    /// `load_blocks`, its reads growing within `grow` (see `fetch_bounded`).
    fn load_blocks_in(&self, om: &ObjMeta, view: &mut NativeView, blocks: &[usize], grow: (u64, u64)) -> Result<(), String> {
        let mut missing: Vec<(usize, u64, u64)> = blocks
            .iter()
            .filter(|&&b| !view.loaded[b])
            .map(|&b| (b, view.blocks[b].off as u64, view.blocks[b].len as u64))
            .collect();
        missing.sort_by_key(|m| m.1);
        missing.dedup();
        let ranges: Vec<(u64, u64)> = missing.iter().map(|m| (m.1, m.2)).collect();
        for (m, bytes) in missing.iter().zip(self.fetch_bounded(om, &ranges, Some(view.block_data_end as u64), &[], grow)?) {
            view.fill(m.0, &bytes)?;
        }
        Ok(())
    }

    /// `load_blocks`, with the line ranges a read of every row `s` keeps is known to need
    /// fetched in the same round instead of the next.
    fn load_with_lines(&self, om: &ObjMeta, view: &mut NativeView, blocks: &[usize], s: &Scan) -> Result<(), String> {
        if s.field_eq.is_empty() && s.words.iter().all(|w| w.is_empty()) {
            let needles: Vec<&[u8]> = s.needles.iter().filter(|n| !n.is_empty()).map(|n| n.as_bytes()).collect();
            view.want_lines(blocks, &needles)?;
        }
        let want = view.take_missing();
        if want.is_empty() {
            return self.load_blocks(om, view, blocks);
        }
        let held = held_over(view, &want);
        // Read side by side, each grows on its own side of where the blocks end.
        let end = view.block_data_end as u64;
        let lines = std::thread::scope(|scope| {
            let lines = scope.spawn(|| self.fetch_bounded(om, &want, None, &held, (end, u64::MAX)));
            let loaded = self.load_blocks_in(om, view, blocks, (0, end));
            let lines = lines.join().unwrap_or_else(|_| Err("line fetch panicked".into()));
            loaded.and(lines)
        })?;
        want.iter().zip(lines).try_for_each(|(&(off, _), bytes)| view.put(off, bytes))
    }

    fn project_block(&self, om: &ObjMeta, view: &mut NativeView, b: usize, fields: &[&str]) -> Result<Option<Vec<LogEntry>>, String> {
        self.load_blocks(om, view, &[b])?;
        // Labels shadow fields, so the block need not derive them.
        let labels = &view.blocks[b].labels;
        let cols: Vec<&str> = fields.iter().copied().filter(|f| !labels.iter().any(|(k, _)| k == f)).collect();
        self.with_lazy(om, view, || project_entries(view, b, &cols))
    }

    /// Calls `f` with the rows of each block of `om` that `s` keeps, until it returns false;
    /// returns false then.
    fn scan_object(
        &self,
        om: &ObjMeta,
        mut opened: NativeView,
        s: &Scan,
        stats: &mut ScanStats,
        f: &mut dyn FnMut(&Labels, Vec<LogEntry>) -> bool,
    ) -> Result<bool, String> {
        stats.objects += 1;
        stats.blocks += opened.blocks.len() as u64;
        let cands = self.candidates(om, &mut opened, s)?;
        self.read_blocks(om, &mut opened, &cands, Some(s), None, &mut |labels, rows, _| {
            stats.blocks_read += 1;
            f(labels, rows)
        })
    }

    #[cfg(feature = "sql-datafusion")]
    pub(crate) fn sql_field_names(&self, tenant: &str, catalog: &crate::cache::ObjectCache) -> Result<std::collections::BTreeSet<String>, String> {
        let mut names = std::collections::BTreeSet::new();
        for om in self.engine.list_objects(tenant).map_err(|e| e.to_string())? {
            let key = format!("sql-fields:{}:{}:{}", self.engine.config().root, om.key, om.size);
            let (object_names, _) = catalog.load_typed(&key, || {
                let mut names = std::collections::BTreeSet::new();
                let mut view = self.open_object(&om)?;
                for block in &view.blocks { names.extend(block.labels.iter().map(|(k, _)| k.clone())); }
                if let Some(fields) = view.logical_field_names()? {
                    names.extend(fields);
                } else {
                let blocks: Vec<_> = (0..view.blocks.len()).collect();
                self.read_blocks(&om, &mut view, &blocks, None, None, &mut |labels, rows, _| {
                    names.extend(labels.iter().map(|(k, _)| k.clone()));
                    for e in rows { names.extend(e.fields.iter().map(|(k, _)| k.to_owned())); }
                    true
                })?;
                }
                let bytes = names.iter().map(|s: &String| s.len() + 80).sum();
                Ok((names, bytes))
            })?;
            names.extend(object_names.iter().cloned());
        }
        self.visit_head(tenant, &LogQuery::default(), |labels, e| {
            names.extend(labels.iter().map(|(k, _)| k.clone()));
            names.extend(e.fields.iter().map(|(k, _)| k.to_owned()));
        });
        Ok(names)
    }

    /// Opens every object overlapping `q` and lists the blocks it keeps, without reading any.
    pub fn plan_blocks(&self, tenant: &str, q: &LogQuery) -> Result<BlockPlan, StoreError> {
        self.plan_block_reads(tenant, q, false)
    }

    fn count_index(&self, om: &ObjMeta) -> Result<Option<Vec<(store_view::BlockInfo, (usize, usize))>>, String> {
        let probe = store_view::COUNT_TAIL_PROBE as u64;
        let want = om.size.min(if (TSLOG_FOOTER_LEN as u64..probe).contains(&om.count_tail) { om.count_tail } else { probe });
        let tail_off = om.size - want;
        // Counting reads the index and nothing beside it.
        let exact = |off, len| self.range_in(om, off, len, NOWHERE);
        let tail = exact(tail_off, want)?;
        if tail.len() as u64 != want { return Err("short object tail".into()); }
        let Some(index) = store_view::count_index_range(&tail, om.size as usize)? else { return Ok(None) };
        if let Some(start) = index.off.checked_sub(tail_off as usize) {
            let end = start.checked_add(index.len).ok_or("block index overflow")?;
            return index.decode(tail.get(start..end).ok_or("block index outside tail")?).map(Some);
        }
        index.decode(&exact(index.off as u64, index.len as u64)?).map(Some)
    }

    pub(crate) fn plan_block_reads(&self, tenant: &str, q: &LogQuery, counts: bool) -> Result<BlockPlan, StoreError> {
        let planned = self.engine.plan_objects(tenant, q.min_t, q.max_t, &eq_matchers(&q.matchers))?;
        let scan = q.scan();
        let mut plan = BlockPlan { q: q.clone(), objects: Vec::new(), unread: Vec::new(), blocks: Vec::new(), stats: ScanStats::default() };
        // Objects open side by side: each costs a store round or two of its own.
        let opened = self.engine.config().fetch().each(&planned, |om| {
            let res = match if counts { self.count_index(om) } else { Ok(None) } {
                Ok(Some(index)) => Ok(Ok(index)),
                Ok(None) => self.open_object(om).and_then(|mut o| self.candidates(om, &mut o, &scan).map(|c| Err((o, c)))),
                Err(e) => Err(e),
            };
            res.map_err(|e| {
                if e.contains("resource exhausted:") { StoreError::ResourceExhausted(e) }
                else { StoreError::Corrupt(format!("{}: {e}", om.key)) }
            })
        })?;
        for (om, opened) in planned.into_iter().zip(opened) {
            if let Ok(index) = opened {
                let obj = plan.objects.len();
                plan.stats.objects += 1;
                plan.stats.blocks += index.len() as u64;
                let first = plan.blocks.len();
                for (block, (m, ts_range)) in index.into_iter().enumerate() {
                    if m.max_t >= q.min_t && m.min_t <= q.max_t && q.matchers.iter().all(|p| p.matches_labels(&m.labels)) {
                        plan.blocks.push(BlockRef { obj, block, labels: m.labels, min_t: m.min_t, max_t: m.max_t,
                            rows: m.rows, ts_range: (ts_range.1 != 0).then_some(ts_range) });
                    }
                }
                plan.unread.push(plan.blocks.len() - first);
                plan.objects.push(Some((om, None)));
                continue;
            }
            let Err((opened, cands)) = opened else { unreachable!() };
            plan.stats.objects += 1;
            plan.stats.blocks += opened.blocks.len() as u64;
            let obj = plan.objects.len();
            for &block in &cands {
                let m = &opened.blocks[block];
                let (labels, min_t, max_t, rows) = (&m.labels, m.min_t, m.max_t, m.rows);
                let ts_range = opened.block_ts_range(block);
                plan.blocks.push(BlockRef { obj, block, ts_range, labels: labels.clone(), min_t, max_t, rows });
            }
            plan.unread.push(cands.len());
            plan.objects.push(Some((om, Some(opened))));
        }
        Ok(plan)
    }

    /// Fetch timestamp columns together so neighboring columns share a request. Decoded
    /// timestamps live only through the callback.
    pub(crate) fn read_block_times_filtered(&self, plan: &mut BlockPlan, blocks: &[usize], narrowed_only: bool,
        mut f: impl FnMut(&BlockRef, &[i64])) -> Result<(), String> {
        let fetch = self.engine.config().fetch();
        let mut batches = Vec::new();
        for group in blocks.chunk_by(|&a, &b| plan.blocks[a].obj == plan.blocks[b].obj) {
            let (om, _) = plan.objects[plan.blocks[group[0]].obj].as_ref().ok_or("block read twice")?;
            for batch in group.chunks(fetch.parallelism.max(1)) {
                let mut ranges = Vec::with_capacity(batch.len());
                for &i in batch {
                    let (off, len) = plan.blocks[i].ts_range.ok_or("missing timestamp column")?;
                    ranges.push((off as u64, len as u64));
                }
                // The directory normally follows physical order. Preserve the block mapping
                // when a writer places them differently.
                let mut order: Vec<_> = (0..ranges.len()).collect();
                order.sort_unstable_by_key(|&j| ranges[j].0);
                let sorted: Vec<_> = order.iter().map(|&j| ranges[j]).collect();
                batches.push((om, batch, order, sorted));
            }
        }
        // Each object's columns are a round of their own, so objects are read side by side,
        // as many at a time as keeps the undecoded columns held within `HELD`.
        const HELD: u64 = 8 << 20;
        let mut rest = &batches[..];
        while !rest.is_empty() {
            let mut held = 0;
            let n = rest.iter().take_while(|b| { held += b.3.iter().map(|r| r.1).sum::<u64>(); held <= HELD }).count().max(1);
            let (now, later) = rest.split_at(n);
            rest = later;
            // Counting reads the timestamp column and nothing beside it.
            let read = fetch.each(now, |(om, _, _, sorted)| self.fetch_bounded(om, sorted, None, &[], NOWHERE))?;
            for ((_, batch, order, _), data) in now.iter().zip(read) {
                for (&j, bytes) in order.iter().zip(data) {
                    let idx = batch[j];
                    let block = &plan.blocks[idx];
                    let times = crate::text::decode_timestamps(&bytes, block.rows, &mut crate::text::BlockDecoder::new())?;
                    if narrowed_only
                        && let Some(sel) = plan.objects[block.obj].as_ref().and_then(|(_, v)| v.as_ref()).and_then(|v| v.narrowed.get(&block.block))
                    {
                        let matched: Vec<i64> = sel.iter().map(|&r| times[r]).collect();
                        f(block, &matched);
                    } else {
                        f(block, &times);
                    }
                    plan.stats.blocks_read += 1;
                }
            }
        }
        Ok(())
    }

    /// Reads and decodes block `i` of `plan` with one ranged GET, returning the rows the plan's
    /// query keeps. An object's buffers are released once its last planned block is read.
    pub fn read_block(&self, plan: &mut BlockPlan, i: usize) -> Result<Vec<LogEntry>, String> {
        self.read_block_fields(plan, i, None)
    }

    /// `read_block`, except that given `fields`, rows may come back with an empty line and only
    /// those fields, which spares rebuilding planned messages. Rows are whole when the plan's
    /// query tests the line or fields.
    pub fn read_block_fields(&self, plan: &mut BlockPlan, i: usize, fields: Option<&[&str]>) -> Result<Vec<LogEntry>, String> {
        let BlockRef { obj, block, .. } = plan.blocks[i];
        let (om, opened) = plan.objects[obj].as_mut().ok_or("block read twice")?;
        if opened.is_none() { *opened = Some(self.open_object(om)?); }
        let opened = opened.as_mut().unwrap();
        let q = &plan.q;
        let whole = !(q.line_any.is_empty() && q.line_contains.is_empty() && q.line_words.is_empty() && q.field_eq.is_empty() && q.field_num_cmp.is_empty());
        let projected = match (fields, &mut *opened) {
            (Some(cols), view) if !whole => self.project_block(om, view, block, cols),
            _ => Ok(None),
        };
        let mut out = Vec::new();
        let res = projected.and_then(|p| match p {
            Some(rows) => Ok(out = rows),
            None => self.read_blocks(om, opened, &[block], Some(&q.scan()), None, &mut |_, rows, _| {
                out.extend(rows);
                true
            }).map(drop),
        });
        out.retain(|e| q.matches_entry(e));
        let res = res.map_err(|e| format!("{}: {e}", om.key));
        plan.stats.blocks_read += 1;
        plan.unread[obj] -= 1;
        if plan.unread[obj] == 0 {
            plan.objects[obj] = None;
        }
        res.map(|_| out)
    }

    /// Fast single-field raw JSON lexeme batch projection for grouped range counts; returns the
    /// subset of `ids` that require falling back to `read_blocks_each`.
    pub(crate) fn read_single_field_each(
        &self,
        plan: &mut BlockPlan,
        ids: &[usize],
        pick: &FieldPick,
        mut f: impl FnMut(&BlockRef, &[i64], &[u8], &[(u32, u32)]),
    ) -> Vec<usize> {
        if !plan.q.scan_free() || ids.is_empty() {
            return ids.to_vec();
        }
        if ids.iter().map(|&i| plan.blocks[i].rows).sum::<usize>() > BATCH_ROWS {
            self.preload_blocks(plan, ids);
        }
        let mut fallback = Vec::new();
        let mut at = 0;
        while at < ids.len() {
            let (from, mut rows) = (at, 0);
            while at < ids.len() && (at == from || rows < BATCH_ROWS) {
                rows += plan.blocks[ids[at]].rows;
                at += 1;
            }
            let batch = &ids[from..at];
            let span = (plan.q.min_t, plan.q.max_t);
            let mut by_obj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (pos, &i) in batch.iter().enumerate() {
                by_obj.entry(plan.blocks[i].obj).or_default().push(pos);
            }
            let mut jobs = Vec::with_capacity(by_obj.len());
            for (obj, slot) in plan.objects.iter_mut().enumerate() {
                if let Some(positions) = by_obj.remove(&obj)
                    && let Some(slot_mut) = slot.as_mut()
                {
                    jobs.push(Mutex::new((obj, slot_mut, positions)));
                }
            }
            let batch_refs = &plan.blocks;
            let res = self.engine.config().fetch().each(&jobs, |job| {
                let mut job = job.lock().unwrap();
                let (_, (om, opened), positions) = &mut *job;
                if opened.is_none() {
                    *opened = Some(self.open_object(om)?);
                }
                let view = opened.as_mut().unwrap();
                let Some(names) = view.logical_field_names()? else {
                    return Ok::<_, String>(positions.iter().map(|&pos| (pos, None)).collect::<Vec<_>>());
                };
                let wanted: Vec<usize> = positions.iter().map(|&pos| batch_refs[batch[pos]].block).collect();
                self.load_blocks(om, view, &wanted)?;
                let mut projected: Vec<_> = positions.iter().map(|&pos| (pos, None)).collect();
                let mut pending: Vec<_> = wanted.iter().enumerate().filter_map(|(i, &b)| {
                    let labels = &view.blocks[b].labels;
                    let mut names = names.iter().filter(|n| pick(n) && !labels.iter().any(|(k, _)| k == *n));
                    let col = names.next()?.as_str();
                    names.next().is_none().then_some((i, b, col))
                }).collect();
                // Ask every block what it lacks before fetching. A block that completed on
                // this pass keeps its result while the others wait for their field ranges.
                self.with_lazy(om, view, || {
                    let mut error = None;
                    pending.retain(|&(i, b, col)| {
                        match view.project_single_field_arena(b, span, stored_name(col), WHOLE_FIELDS, col) {
                            Ok(result) => { projected[i].1 = result; false }
                            Err(e) => { error.get_or_insert(e); true }
                        }
                    });
                    error.map_or(Ok(()), Err)
                })?;
                Ok(projected)
            });
            drop(jobs);
            match res {
                Ok(parts) => {
                    let mut ordered: Vec<Option<(Vec<i64>, Vec<u8>, Vec<(u32, u32)>)>> = batch.iter().map(|_| None).collect();
                    for part in parts {
                        for (pos, proj) in part {
                            ordered[pos] = proj;
                        }
                    }
                    for (&i, proj) in batch.iter().zip(ordered) {
                        match proj {
                            Some((ts, arena, spans)) => {
                                f(&plan.blocks[i], &ts, &arena, &spans);
                                let obj = plan.blocks[i].obj;
                                plan.stats.blocks_read += 1;
                                plan.unread[obj] -= 1;
                                if plan.unread[obj] == 0 {
                                    plan.objects[obj] = None;
                                }
                            }
                            None => fallback.push(i),
                        }
                    }
                }
                Err(_) => fallback.extend_from_slice(batch),
            }
        }
        fallback
    }

    /// Calls `f` with the rows `read_block_fields` gives for each of `ids` in order, reading
    /// them a batch at a time. A batch that fails is read again block by block, so one
    /// unreadable block does not hide the others.
    pub(crate) fn read_blocks_each(&self, plan: &mut BlockPlan, ids: &[usize], fields: Option<&FieldPick>,
        mut f: impl FnMut(&BlockRef, Result<Vec<LogEntry>, String>)) {
        if fields.is_some() && plan.q.scan_free() && ids.iter().map(|&i| plan.blocks[i].rows).sum::<usize>() > BATCH_ROWS {
            self.preload_blocks(plan, ids);
        }
        let mut at = 0;
        while at < ids.len() {
            let (from, mut rows) = (at, 0);
            while at < ids.len() && (at == from || rows < BATCH_ROWS) {
                let b = &plan.blocks[ids[at]];
                let view = plan.objects[b.obj].as_ref().and_then(|(_, view)| view.as_ref());
                rows += view.and_then(|v| v.narrowed.get(&b.block)).map_or(b.rows, Vec::len);
                at += 1;
            }
            let batch = &ids[from..at];
            match self.read_block_batch(plan, batch, fields) {
                Ok(rows) => batch.iter().zip(rows).for_each(|(&i, rows)| f(&plan.blocks[i], Ok(rows))),
                Err(_) => for &i in batch {
                    let rows = self.read_block_batch(plan, &[i], fields).map(|mut rows| rows.pop().unwrap_or_default());
                    f(&plan.blocks[i], rows);
                },
            }
        }
    }

    /// Loads the blocks of `ids` that fit within `HELD` bytes, objects side by side, so that
    /// batches whose projections need only their blocks share this round instead of one each.
    /// A failure is left for the batch reading that block to report.
    fn preload_blocks(&self, plan: &mut BlockPlan, ids: &[usize]) {
        const HELD: u64 = 8 << 20;
        let room = Mutex::new(HELD);
        let mut at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        ids.iter().for_each(|&i| at.entry(plan.blocks[i].obj).or_default().push(plan.blocks[i].block));
        let jobs: Vec<_> = plan.objects.iter_mut().enumerate()
            .filter_map(|(obj, slot)| Some(Mutex::new((slot.as_mut()?, at.remove(&obj)?)))).collect();
        let _ = self.engine.config().fetch().each(&jobs, |job| -> Result<(), String> {
            let mut job = job.lock().unwrap();
            let ((om, opened), blocks) = &mut *job;
            if opened.is_none() { *opened = Some(self.open_object(om)?); }
            let view = opened.as_mut().unwrap();
            let need: u64 = blocks.iter().filter(|&&b| !view.loaded[b]).map(|&b| view.blocks[b].len as u64).sum();
            let mut left = room.lock().unwrap();
            if let Some(rest) = left.checked_sub(need) {
                *left = rest;
                drop(left);
                self.load_blocks(om, view, blocks)?;
            }
            Ok(())
        });
    }

    /// `read_block` for each of `ids`, in the order given. An object's blocks share fetch
    /// rounds and objects are read side by side, so rounds do not grow with the blocks read.
    /// Given `fields`, rows may come back as `read_block_fields` projects them, with the fields
    /// of each object whose names pass it.
    fn read_block_batch(&self, plan: &mut BlockPlan, ids: &[usize], fields: Option<&FieldPick>) -> Result<Vec<Vec<LogEntry>>, String> {
        self.read_block_edges(plan, ids, fields, None).map(|rows| rows.into_iter().map(|r| r.0).collect())
    }

    /// `read_block_batch`, reading under `edge` only the rows of each block a read ordered by
    /// time can still use. A block left with rows comes back
    /// with the time of the first of them and stays planned: reading it again takes the next.
    fn read_block_edges(&self, plan: &mut BlockPlan, ids: &[usize], fields: Option<&FieldPick>, edge: Option<&Edge>) -> Result<Vec<(Vec<LogEntry>, Option<i64>)>, String> {
        let BlockPlan { q, objects, unread, blocks, stats } = plan;
        let (q, blocks, scan) = (&*q, &*blocks, q.scan());
        let fields = fields.filter(|_| q.scan_free());
        // Per object, the positions in `ids` of its blocks.
        let mut at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (pos, &i) in ids.iter().enumerate() {
            at.entry(blocks[i].obj).or_default().push(pos);
        }
        let mut jobs = Vec::with_capacity(at.len());
        for (obj, slot) in objects.iter_mut().enumerate() {
            if let Some(at) = at.remove(&obj) {
                jobs.push(Mutex::new((slot.as_mut().ok_or("block read twice")?, at)));
            }
        }
        let parts = self.engine.config().fetch().each(&jobs, |job| {
            let mut job = job.lock().unwrap();
            let ((om, opened), at) = &mut *job;
            let mut out: Vec<(usize, Vec<LogEntry>, Option<i64>)> = Vec::with_capacity(at.len());
            let res = (|| -> Result<(), String> {
                if opened.is_none() { *opened = Some(self.open_object(om)?); }
                let view = opened.as_mut().unwrap();
                let wanted: Vec<usize> = at.iter().map(|&pos| blocks[ids[pos]].block).collect();
                let names = if fields.is_some() { view.logical_field_names()? } else { None };
                let mut rows: Vec<Option<Vec<LogEntry>>> = wanted.iter().map(|_| None).collect();
                if let (Some(names), Some(pick)) = (&names, fields) {
                    self.load_blocks(om, view, &wanted)?;
                    let view = &*view;
                    // Every block runs before any fetch, so what they lack shares a round.
                    rows = self.with_lazy(om, view, || wanted.iter().map(|&b| {
                        // Labels shadow fields, so the block need not derive them.
                        let labels = &view.blocks[b].labels;
                        let cols: Vec<&str> = names.iter().map(String::as_str)
                            .filter(|f| pick(f) && !labels.iter().any(|(k, _)| k == f)).collect();
                        project_entries(view, b, &cols)
                    }).collect::<Vec<_>>().into_iter().collect())?;
                }
                let rest: Vec<usize> = (0..wanted.len()).filter(|&j| rows[j].is_none()).collect();
                let whole: Vec<usize> = rest.iter().map(|&j| wanted[j]).collect();
                let mut next = rest.iter();
                self.load_with_lines(om, view, &whole, &scan)?;
                let mut left: Vec<Option<store_view::Left>> = wanted.iter().map(|_| None).collect();
                self.read_blocks(om, view, &whole, Some(&scan), edge, &mut |_, r, l| {
                    let j = *next.next().expect("a block asked for");
                    (rows[j], left[j]) = (Some(r), l);
                    true
                })?;
                for ((&pos, rows), (&b, left)) in at.iter().zip(rows).zip(wanted.iter().zip(left)) {
                    let mut rows = rows.unwrap_or_default();
                    rows.retain(|e| q.matches_entry(e));
                    out.push((pos, rows, left.map(|(t, rows)| {
                        view.narrowed.insert(b, rows);
                        t
                    })));
                }
                Ok(())
            })();
            res.map(|_| out).map_err(|e| format!("{}: {e}", om.key))
        })?;
        drop(jobs);
        let mut out: Vec<(Vec<LogEntry>, Option<i64>)> = ids.iter().map(|_| Default::default()).collect();
        for (pos, rows, left) in parts.into_iter().flatten() {
            out[pos] = (rows, left);
        }
        for (&i, (_, left)) in ids.iter().zip(&out) {
            let obj = blocks[i].obj;
            stats.blocks_read += 1;
            if left.is_some() {
                continue;
            }
            unread[obj] -= 1;
            if unread[obj] == 0 {
                objects[obj] = None;
            }
        }
        Ok(out)
    }

    /// Visits buffered matches without copying the head; the callback must not re-enter this store.
    pub fn visit_head(&self, tenant: &str, q: &LogQuery, mut visit: impl FnMut(&Labels, &LogEntry)) {
        let guard = self.head.lock().unwrap();
        let pending = self.pending.lock().unwrap();
        for head in guard.get(tenant).into_iter().chain(pending.get(tenant).into_iter().flatten().map(Arc::as_ref)) {
            for stream in head.streams.values() {
                if q.matchers.iter().all(|m| m.matches_labels(&stream.labels)) {
                    for entry in &stream.entries { if q.matches_entry(entry) { visit(&stream.labels, entry); } }
                }
            }
        }
    }

    /// The head buffer's rows matching `q`, per stream.
    pub fn head_streams(&self, tenant: &str, q: &LogQuery) -> Vec<StreamData> {
        self.head_streams_where(tenant, q, &|_| true)
    }

    /// `head_streams` narrowed to the entries `pred` accepts, tested before they are copied.
    fn head_streams_where(&self, tenant: &str, q: &LogQuery, pred: &dyn Fn(&LogEntry) -> bool) -> Vec<StreamData> {
        let head = self.head.lock().unwrap();
        let pending = self.pending.lock().unwrap();
        let mut out = BTreeMap::<&str, StreamData>::new();
        for h in head.get(tenant).into_iter().chain(pending.get(tenant).into_iter().flatten().map(Arc::as_ref)) {
            for (key, sd) in &h.streams {
                if !q.matchers.iter().all(|m| m.matches_labels(&sd.labels)) { continue; }
                let mut matches = sd.entries.iter().filter(|e| q.matches_entry(e) && pred(e)).map(|e| {
                    if q.lines_only { LogEntry { t: e.t, line: e.line.clone(), fields: Fields::default() } }
                    else { e.clone() }
                });
                if let Some(first) = matches.next() {
                    let group = out.entry(key).or_insert_with(|| StreamData { labels: sd.labels.clone(), entries: Vec::new() });
                    group.entries.push(first);
                    group.entries.extend(matches);
                }
            }
        }
        out.into_values().collect()
    }

    /// The `limit` rows newest (`Backward`) or oldest (`Forward`) by time that match `q` and that
    /// `keep` accepts, best first; `limit` 0 is unbounded and `q.limit` is ignored. Blocks are
    /// read one at a time in order of their time bound nearest the wanted end, stopping once
    /// `limit` rows are held and no unread block can hold a better one.
    pub fn query_ordered(
        &self,
        tenant: &str,
        q: &LogQuery,
        dir: Direction,
        limit: usize,
        keep: &mut dyn FnMut(&Labels, &LogEntry) -> bool,
    ) -> Result<(Vec<(Labels, LogEntry)>, ScanStats), StoreError> {
        let (labels, rows, stats) = self.query_ordered_where(tenant, q, dir, limit, None, &mut |_| true, false, keep)?;
        Ok((rows.into_iter().map(|(l, e)| (labels[l].clone(), e)).collect(), stats))
    }

    /// `query_ordered` with rows naming their stream's labels by index into the first list.
    /// `stream` tests a stream's labels once, before any of its rows. When the predicate needs
    /// only fields, test their projected values before rebuilding messages. The predicate still
    /// runs on each full row returned by a competing format. `every` says `keep` accepts every row.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn query_ordered_where(
        &self, tenant: &str, q: &LogQuery, dir: Direction, limit: usize,
        predicate_field: Option<&dyn Fn(&str) -> bool>,
        stream: &mut dyn FnMut(&Labels) -> bool,
        every: bool,
        keep: &mut dyn FnMut(&Labels, &LogEntry) -> bool,
    ) -> Result<(Vec<Labels>, Vec<(usize, LogEntry)>, ScanStats), StoreError> {
        let limit = if limit == 0 { usize::MAX } else { limit };
        // Higher rank is better; `!t` reverses order without overflow.
        let rank = |t: i64| if dir == Direction::Backward { t } else { !t };
        let (mut labels, mut stream_ids): (Vec<Labels>, Vec<u64>) = (Vec::new(), Vec::new());
        let mut best = Best { rows: Vec::new(), limit, held: Default::default(), floor: None };
        // Projected rows are partial and cannot be told apart by identity.
        let whole = q.project.is_empty();
        let offer = |best: &mut Best, lid: usize, l: &Labels, sid: u64, e: LogEntry, keep: &mut dyn FnMut(&Labels, &LogEntry) -> bool| {
            let r = rank(e.t);
            if !best.admits(r) || !keep(l, &e) {
                return;
            }
            let id = if whole { row_id(sid, &e) } else { 0 };
            if whole && !best.held.insert(id) {
                return;
            }
            best.rows.push(Ranked { rank: r, labels: lid, id, e });
            if best.rows.len() >= best.limit.saturating_mul(2) {
                best.cut();
            }
        };
        for sd in self.head_streams(tenant, q) {
            if !stream(&sd.labels) {
                continue;
            }
            stream_ids.push(stream_hash(&sd.labels));
            labels.push(sd.labels);
            let lid = labels.len() - 1;
            for e in sd.entries {
                offer(&mut best, lid, &labels[lid], stream_ids[lid], e, keep);
            }
        }
        let mut plan = self.plan_blocks(tenant, q)?;
        let bound = |b: &BlockRef| match dir {
            Direction::Backward => rank(b.max_t.min(q.max_t)),
            Direction::Forward => rank(b.min_t.max(q.min_t)),
        };
        let mut order: Vec<(i64, usize)> = plan.blocks.iter().enumerate().map(|(i, b)| (bound(b), i)).collect();
        order.sort_by_key(|&(b, _)| std::cmp::Reverse(b));
        let read_error = |e: String| if e.contains("resource exhausted:") { StoreError::ResourceExhausted(e) } else { StoreError::Corrupt(e) };
        // Where time and the line tests a block read applies decide the rows, a block is read
        // only for those that can still be among the best, which spares rebuilding the rest.
        let by_time = limit != usize::MAX && every && q.line_any.is_empty() && q.field_eq.is_empty() && q.field_num_cmp.is_empty();
        let mut at = 0;
        // Candidate rows read so far, those of them the blocks yielded, and the last batch's.
        let (mut read, mut yielded, mut last) = (0usize, 0usize, 0usize);
        while at < order.len() {
            best.cut();
            if !best.admits(order[at].0) {
                break;
            }
            let need = batch_rows(limit.saturating_sub(best.rows.len()), read, yielded, last);
            let (mut batch, mut rows) = (Vec::new(), 0);
            while at < order.len() && (batch.is_empty() || rows < need) {
                let i = order[at].1;
                at += 1;
                let b = &plan.blocks[i];
                if !stream(&b.labels) {
                    continue;
                }
                let (om, view) = plan.objects[b.obj].as_mut().unwrap();
                if let (Some(field), Some(view)) = (predicate_field, view.as_mut())
                    && let Some(names) = view.logical_field_names().map_err(StoreError::Corrupt)? {
                    let fields: Vec<_> = names.iter().map(String::as_str).filter(|n| field(n)).collect();
                    if let Some(projected) = self.project_block(om, view, b.block, &fields).map_err(StoreError::Corrupt)? {
                        let matches: Vec<_> = projected.iter().enumerate()
                            .filter(|(_, e)| keep(&b.labels, e)).map(|(idx, _)| idx).collect();
                        if matches.is_empty() {
                            plan.unread[b.obj] -= 1;
                            if plan.unread[b.obj] == 0 { plan.objects[b.obj] = None; }
                            continue;
                        }
                        match view.narrowed.get_mut(&b.block) {
                            Some(prev) => prev.retain(|r| matches.binary_search(r).is_ok()),
                            None => drop(view.narrowed.insert(b.block, matches)),
                        }
                    }
                }
                let held = view.as_ref().and_then(|v| v.narrowed.get(&b.block)).map_or(b.rows, Vec::len);
                rows += if by_time { held.min(limit) } else { held };
                batch.push(i);
            }
            if batch.is_empty() {
                continue;
            }
            (read, last) = (read + rows, rows);
            let floor = best.floor;
            let admits = move |t: i64| floor.is_none_or(|f| rank(t) > f);
            let edge = by_time.then_some(Edge { newest: dir == Direction::Backward, rows: limit, admits: &admits });
            for (&i, (rows, left)) in batch.iter().zip(self.read_block_edges(&mut plan, &batch, None, edge.as_ref()).map_err(read_error)?) {
                if let Some(t) = left {
                    let at_bound = rank(t);
                    let to = at + order[at..].partition_point(|&(bound, _)| bound > at_bound);
                    order.insert(to, (at_bound, i));
                }
                yielded += rows.len();
                stream_ids.push(stream_hash(&plan.blocks[i].labels));
                labels.push(plan.blocks[i].labels.clone());
                let lid = labels.len() - 1;
                for e in rows {
                    offer(&mut best, lid, &labels[lid], stream_ids[lid], e, keep);
                }
            }
        }
        best.cut();
        best.rows.sort_by_key(|r| std::cmp::Reverse(r.rank));
        let rows = best.rows.into_iter().map(|r| (r.labels, r.e)).collect();
        Ok((labels, rows, plan.stats))
    }

    /// Queries log streams across Bloom-pruned tiered objects (blocks pruned by time, labels,
    /// and the indexes each format carries, then read by range) and the unflushed head buffer.
    pub fn query(&self, tenant: &str, q: &LogQuery) -> Result<Vec<StreamData>, StoreError> {
        self.query_with_prune(tenant, q, &[])
    }

    pub fn query_with_prune(
        &self,
        tenant: &str,
        q: &LogQuery,
        extra_prune: &[(&str, &str)],
    ) -> Result<Vec<StreamData>, StoreError> {
        self.query_scan(tenant, q, extra_prune).map(|(streams, _)| streams)
    }

    /// `query_with_prune`, plus how many objects and blocks it looked at and read.
    pub fn query_scan(
        &self,
        tenant: &str,
        q: &LogQuery,
        extra_prune: &[(&str, &str)],
    ) -> Result<(Vec<StreamData>, ScanStats), StoreError> {
        let mut eq_pairs = eq_matchers(&q.matchers);
        eq_pairs.extend_from_slice(extra_prune);
        let planned = self.engine.plan_objects(tenant, q.min_t, q.max_t, &eq_pairs)?;
        let mut by_stream: BTreeMap<String, StreamData> = BTreeMap::new();
        let mut matched_count = 0usize;
        let mut stats = ScanStats::default();
        let full = |n: usize| q.limit > 0 && n >= q.limit;
        let scan = q.scan();
        // A stored copy of a row already taken does not use up the limit.
        let once = q.limit > 0 && q.project.is_empty();
        let mut seen = HashSet::new();

        let fail_scan = |om: &ObjMeta, e: String| match e.contains("resource exhausted:") {
            true => StoreError::ResourceExhausted(e),
            false => StoreError::Corrupt(format!("{}: {e}", om.key)),
        };
        let mut consume_block = |labels: &Labels, block: Vec<LogEntry>| {
            let mut entries = Vec::new();
            for e in block {
                if q.matches_entry(&e) && (!once || seen.insert(row_id(stream_hash(labels), &e))) {
                    entries.push(e);
                    matched_count += 1;
                    if full(matched_count) {
                        break;
                    }
                }
            }
            if !entries.is_empty() {
                by_stream
                    .entry(stream_key(labels))
                    .or_insert_with(|| StreamData { labels: labels.clone(), entries: Vec::new() })
                    .entries
                    .extend(entries);
            }
            !full(matched_count)
        };

        if q.limit == 0 && planned.len() > 1 {
            let fetch = self.engine.config().fetch();
            let fan = |n: usize| if n > 1 { fetch } else { FetchPolicy { parallelism: 1, ..fetch } };
            let tail_cached = |om: &ObjMeta| {
                let want = (om.idx_len + TSLOG_FOOTER_LEN as u64).max(4096).min(om.size);
                let start = om.size - want;
                let pieces = self.cache.pieces(&om.key, start, want);
                let mut at = start;
                for (poff, pbuf) in pieces {
                    if poff > at { return false; }
                    at = at.max(poff + pbuf.len() as u64);
                }
                at >= om.size
            };
            const HELD: usize = 8 << 20;
            for objects in planned.chunks(fetch.parallelism.max(1)) {
                let objects: Vec<&ObjMeta> = objects.iter().collect();
                let opened = fan(objects.iter().filter(|om| !tail_cached(om)).count()).each(&objects, |&om| {
                    let mut view = self.open_object(om).map_err(|e| fail_scan(om, e))?;
                    let cands = self.candidates(om, &mut view, &scan).map_err(|e| fail_scan(om, e))?;
                    Ok::<_, StoreError>(Mutex::new((om, view, cands)))
                })?;
                let mut stopped = false;
                let mut next = 0;
                while next < opened.len() {
                    let (mut held, mut end) = (0, next);
                    while end < opened.len() {
                        let (_, view, cands) = &*opened[end].lock().unwrap();
                        held += cands.iter().filter(|&&b| !view.loaded[b]).map(|&b| view.blocks[b].len).sum::<usize>();
                        if end > next && held > HELD { break; }
                        end += 1;
                    }
                    let window = &opened[next..end];
                    let reads = window.iter().filter(|job| {
                        let (om, view, cands) = &*job.lock().unwrap();
                        !cands.is_empty() && (!self.blocks_cached(om, view, cands) || view.has_lines())
                    }).count();
                    fan(reads).each(window, |job| {
                        let (om, view, cands) = &mut *job.lock().unwrap();
                        if cands.is_empty() { return Ok(()); }
                        self.load_with_lines(om, view, cands, &scan).map_err(|e| fail_scan(om, e))
                    })?;
                    for job in window {
                        let (om, view, cands) = &mut *job.lock().unwrap();
                        stats.objects += 1;
                        stats.blocks += view.blocks.len() as u64;
                        let more = self.read_blocks(om, view, cands, Some(&scan), None, &mut |labels, rows, _| {
                            stats.blocks_read += 1;
                            consume_block(labels, rows)
                        }).map_err(|e| fail_scan(om, e))?;
                        if !more { stopped = true; break; }
                    }
                    if stopped { break; }
                    next = end;
                }
                if stopped { break; }
            }
        } else {
            for om in &planned {
                let more = self.open_object(om).and_then(|o| self.scan_object(om, o, &scan, &mut stats, &mut consume_block));
                match more {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => return Err(fail_scan(om, e)),
                }
            }
        }

        if !full(matched_count) {
            for mut sd in self.head_streams(tenant, q) {
                if once {
                    let sid = stream_hash(&sd.labels);
                    sd.entries.retain(|e| seen.insert(row_id(sid, e)));
                }
                if q.limit > 0 {
                    sd.entries.truncate(q.limit - matched_count);
                }
                matched_count += sd.entries.len();
                by_stream
                    .entry(stream_key(&sd.labels))
                    .or_insert_with(|| StreamData { labels: sd.labels.clone(), entries: Vec::new() })
                    .entries
                    .extend(sd.entries);
                if full(matched_count) {
                    break;
                }
            }
        }

        let mut out: Vec<StreamData> = by_stream.into_values().collect();
        for sd in &mut out {
            sd.entries.sort_by_key(|e| e.t);
            if q.project.is_empty() {
                drop_repeats(&mut sd.entries);
            }
        }
        Ok((out, stats))
    }

    /// `scan_fields` for one field.
    pub fn scan_field(
        &self,
        tenant: &str,
        q: &LogQuery,
        field: &str,
        f: &mut dyn FnMut(&Labels, i64, &[u8]) -> bool,
    ) -> Result<ScanStats, StoreError> {
        self.scan_fields(tenant, q, &[field], &[], &mut |l, t, v| f(l, t, v[0]))
    }

    fn scan_head_projection(&self, tenant: &str, q: &LogQuery, fields: &[&str],
        pred: &dyn Fn(&LogEntry) -> bool, sink: &mut ScanSink<'_>) {
        let head = self.head.lock().unwrap();
        let pending = self.pending.lock().unwrap();
        // Match snapshot order: stream key, then active rows ahead of detached rows.
        let mut streams: Vec<_> = head.get(tenant).into_iter()
            .chain(pending.get(tenant).into_iter().flatten().map(Arc::as_ref))
            .flat_map(|h| &h.streams).collect();
        streams.sort_by(|(a,_), (b,_)| a.cmp(b));
        let mut values = Vec::with_capacity(fields.len());
        for (_, sd) in streams {
            if !q.matchers.iter().all(|m| m.matches_labels(&sd.labels)) { continue; }
            for e in sd.entries.iter().filter(|e| q.matches_entry(e) && pred(e)) {
                values.clear();
                values.extend(fields.iter().map(|field| projected_value(e, field, q.lines_only)));
                if !sink.emit_values(&sd.labels, e.t, &values) { return; }
            }
        }
    }

    /// `scan_fields` additionally constrained to entries whose exact `_msg` line equals `line_eq`
    /// and, given `set`, whose field holds one of its values. Head values are borrowed;
    /// the callback must not re-enter this store.
    pub(crate) fn scan_fields_line_eq(
        &self,
        tenant: &str,
        q: &LogQuery,
        line_eq: Option<&str>,
        fields: &[&str],
        set: Option<(&str, &[&str])>,
        f: &mut dyn FnMut(&Labels, i64, &[&[u8]]) -> bool,
    ) -> Result<ScanStats, StoreError> {
        let eq_pairs = eq_matchers(&q.matchers);
        let mut planned = self.engine.plan_objects(tenant, q.min_t, q.max_t, &eq_pairs)?;
        // The manifest Bloom only covers configured summary fields and stream labels.
        if let Some((field, values)) = set
            && self.engine.codec().summary_fields.iter().any(|s| s == field)
        {
            planned.retain(|o| values.iter().any(|v| !o.pruned_by(&[(field, v)])));
        }
        let vals: Vec<&[u8]> = set.iter().flat_map(|(_, vs)| vs.iter().map(|v| v.as_bytes())).collect();
        self.scan_planned_with(tenant, q, line_eq, fields, planned, set.map(|(k, _)| (k, &vals[..])), ScanSink::Rows(f), HeadScan::Borrow)
    }

    /// Streams `(labels, t, values)` of `fields` for the entries `q` matches, the line as `_msg`
    /// and a missing field empty, without building entries where the values are stored; `prune`
    /// narrows the objects as in `query_with_prune`. Stops when `f` returns false.
    pub fn scan_fields(
        &self,
        tenant: &str,
        q: &LogQuery,
        fields: &[&str],
        prune: &[(&str, &str)],
        f: &mut dyn FnMut(&Labels, i64, &[&[u8]]) -> bool,
    ) -> Result<ScanStats, StoreError> {
        let mut eq_pairs = eq_matchers(&q.matchers);
        eq_pairs.extend_from_slice(prune);
        let planned = self.engine.plan_objects(tenant, q.min_t, q.max_t, &eq_pairs)?;
        self.scan_planned(tenant, q, fields, planned, None, f)
    }

    /// Batch field scan over `planned` objects and, with `head`, the head buffer,
    /// passing compressed `BlockCol` columns per block where `fields_stored` holds and falling back
    /// to `ColumnBatch::Row` for head or derived-field blocks. No `set` reads every row.
    /// The callback must not re-enter this store when borrowing head values.
    pub(crate) fn scan_columns_in(
        &self,
        tenant: &str,
        fields: &[&str],
        mut planned: Vec<ObjMeta>,
        set: Option<(&str, &[&str])>,
        head: bool,
        f: &mut dyn FnMut(&Labels, ColumnBatch<'_>) -> bool,
    ) -> Result<ScanStats, StoreError> {
        let whole = LogQuery { min_t: i64::MIN, max_t: i64::MAX, ..Default::default() };
        planned.sort_by(|a, b| a.min_t.cmp(&b.min_t).then_with(|| a.key.cmp(&b.key)));
        let vals: Vec<&[u8]> = set.iter().flat_map(|(_, vs)| vs.iter().map(|v| v.as_bytes())).collect();
        let head = if head { HeadScan::Borrow } else { HeadScan::Skip };
        self.scan_planned_with(tenant, &whole, None, fields, planned, set.map(|(k, _)| (k, &vals[..])), ScanSink::Cols(f), head)
    }

    /// Per object: how many of its blocks may hold one of `values` in stored `field`, and how
    /// many blocks and rows it has.
    pub(crate) fn blocks_holding(&self, objects: &[&ObjMeta], field: &str, values: &[&str]) -> Result<Vec<(usize, usize, usize)>, StoreError> {
        let vals: Vec<&[u8]> = values.iter().map(|v| v.as_bytes()).collect();
        self.engine.config().fetch().each(objects, |om| {
            let counts = self.open_object(om).and_then(|view| {
                let pass = view.column_may_hold_any(stored_name(field), &vals)?;
                Ok((pass.iter().filter(|&&p| p).count(), pass.len(), view.blocks.iter().map(|b| b.rows as usize).sum()))
            });
            counts.map_err(|e| match e.contains("resource exhausted:") {
                true => StoreError::ResourceExhausted(e),
                false => StoreError::Corrupt(format!("{}: {e}", om.key)),
            })
        })
    }

    fn scan_planned(
        &self,
        tenant: &str,
        q: &LogQuery,
        fields: &[&str],
        planned: Vec<ObjMeta>,
        set: Option<(&str, &[&[u8]])>,
        f: &mut dyn FnMut(&Labels, i64, &[&[u8]]) -> bool,
    ) -> Result<ScanStats, StoreError> {
        self.scan_planned_with(tenant, q, None, fields, planned, set, ScanSink::Rows(f), HeadScan::Snapshot)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_planned_with(
        &self,
        tenant: &str,
        q: &LogQuery,
        line_eq: Option<&str>,
        fields: &[&str],
        planned: Vec<ObjMeta>,
        set: Option<(&str, &[&[u8]])>,
        mut sink: ScanSink<'_>,
        head: HeadScan,
    ) -> Result<ScanStats, StoreError> {
        let mut q = LogQuery { project: fields.iter().copied().chain(set.map(|(k, _)| k)).map(str::to_string).collect(), ..q.clone() };
        if let Some(target) = line_eq && !target.is_empty() {
            q.line_contains.push(target.to_string());
        }
        let s = q.scan();
        let eqs: Vec<(&str, &[u8])> = q.field_eq.iter().map(|(k, v)| (stored_name(k), v.as_bytes())).collect();
        let ins: Vec<(&str, &[&[u8]])> = set.map(|(k, vs)| (stored_name(k), vs)).into_iter().collect();
        let tests: Vec<Box<dyn Fn(f64) -> bool>> = q.field_num_cmp.iter().map(|(_, op, rhs)| {
            let (op, rhs) = (*op, *rhs);
            Box::new(move |x| op.eval(x, rhs)) as Box<dyn Fn(f64) -> bool>
        }).collect();
        let nums: Vec<(&str, &dyn Fn(f64) -> bool)> =
            q.field_num_cmp.iter().zip(&tests).map(|((k, _, _), t)| (stored_name(k), t.as_ref())).collect();
        // When `line_eq` is the only line predicate, stored `_msg` columns evaluate it directly.
        let non_eq_needles = q.line_contains.len() > usize::from(line_eq.is_some_and(|t| !t.is_empty()));
        let via_line = !(s.any.is_empty() && !non_eq_needles && s.words.is_empty());
        let members: HashSet<&[u8]> = set.map_or_else(HashSet::new, |(_, vs)| vs.iter().copied().collect());
        let in_set = |e: &LogEntry| {
            line_eq.is_none_or(|target| e.line == target)
                && set.is_none_or(|(k, _)| e.fields.get(k).is_some_and(|v| members.contains(v.as_bytes())))
        };
        let mut stats = ScanStats::default();
        let fail = |om: &ObjMeta, e: String| match e.contains("resource exhausted:") {
            true => StoreError::ResourceExhausted(e),
            false => StoreError::Corrupt(format!("{}: {e}", om.key)),
        };
        let fetch = self.engine.config().fetch();
        let tail_cached = |om: &ObjMeta| {
            let want = (om.idx_len + TSLOG_FOOTER_LEN as u64).max(4096).min(om.size);
            let start = om.size - want;
            let pieces = self.cache.pieces(&om.key, start, want);
            let mut at = start;
            for (poff, pbuf) in pieces {
                if poff > at { return false; }
                at = at.max(poff + pbuf.len() as u64);
            }
            at >= om.size
        };
        let fan = |n: usize| if n > 1 { fetch } else { FetchPolicy { parallelism: 1, ..fetch } };
        let line_eq_bytes = line_eq.map(str::as_bytes);
        // Objects open side by side, as many at a time as the store is asked to serve, and their
        // blocks load side by side within `HELD`; rows are then visited in object order. Each
        // side-by-side step runs on one thread when at most one object reads from the store,
        // sparing the threads. A caller that stops early has still opened the objects at hand.
        const HELD: usize = 8 << 20;
        for objects in planned.chunks(fetch.parallelism.max(1)) {
            let objects: Vec<&ObjMeta> = objects.iter().collect();
            let opened = fan(objects.iter().filter(|om| !tail_cached(om)).count()).each(&objects, |&om| {
                let mut view = self.open_object(om).map_err(|e| fail(om, e))?;
                let mut cands = self.candidates(om, &mut view, &s).map_err(|e| fail(om, e))?;
                if let Some((k, vs)) = set {
                    // As `candidates` prunes by one field value, for any of the set's.
                    let stored = view.column_may_hold_any(stored_name(k), vs).map_err(|e| fail(om, e))?;
                    if view.fields_stored {
                        cands.retain(|&b| stored[b]);
                    } else if vs.iter().all(|v| std::str::from_utf8(v).is_ok_and(derivable_literal)) {
                        let mut kept = vec![false; view.blocks.len()];
                        cands.iter().for_each(|&b| kept[b] = true);
                        let probe: Vec<_> = kept.iter().zip(stored).map(|(&k, stored)| k && !stored).collect();
                        self.narrow_derived(om, &mut view, &mut kept, &probe, Some(k), vs).map_err(|e| fail(om, e))?;
                        cands.retain(|&b| kept[b]);
                    }
                }
                Ok::<_, StoreError>(Mutex::new((om, view, cands)))
            })?;
            let mut next = 0;
            while next < opened.len() {
                let (mut held, mut end) = (0, next);
                while end < opened.len() {
                    let (_, view, cands) = &*opened[end].lock().unwrap();
                    held += cands.iter().filter(|&&b| !view.loaded[b]).map(|&b| view.blocks[b].len).sum::<usize>();
                    if end > next && held > HELD { break; }
                    end += 1;
                }
                let window = &opened[next..end];
                if !via_line {
                    let reads = window.iter().filter(|job| {
                        let (om, view, cands) = &*job.lock().unwrap();
                        !self.blocks_cached(om, view, cands)
                    }).count();
                    fan(reads).each(window, |job| {
                        let (om, view, cands) = &mut *job.lock().unwrap();
                        self.load_blocks(om, view, cands).map_err(|e| fail(om, e))
                    })?;
                }
                for job in window {
                    let (om, view, cands) = &mut *job.lock().unwrap();
                    stats.objects += 1;
                    stats.blocks += view.blocks.len() as u64;
                    stats.blocks_read += cands.len() as u64;
                    let step_res: Result<bool, String> = (|| {
                        let (rows_path, more) = match &mut *view {
                            v if !via_line => {
                                let (v, mut rows_path, mut more, mut at) = (&*v, Vec::new(), true, 0);
                                match &mut sink {
                                    ScanSink::Cols(cf) => {
                                        self.with_lazy(om, v, || {
                                            let (rp, m, done) = v.visit_columns(&cands[at..], fields, line_eq_bytes, &eqs, &ins, &nums, (s.min_t, s.max_t), |b, ts, sel, bcols| cf(&v.blocks[b].labels, ColumnBatch::Cols(ts, sel, bcols)))?;
                                            (rows_path.extend(rp), more = m, at += done);
                                            Ok(())
                                        })?;
                                    }
                                    ScanSink::Rows(f) => {
                                        self.with_lazy(om, v, || {
                                            let (rp, m, done) = v.visit_fields_with_line_eq(&cands[at..], fields, line_eq_bytes, &eqs, &ins, &nums, (s.min_t, s.max_t), |b, t, vals| f(&v.blocks[b].labels, t, vals))?;
                                            (rows_path.extend(rp), more = m, at += done);
                                            Ok(())
                                        })?;
                                    }
                                }
                                (rows_path, more)
                            }
                            _ => (cands.to_vec(), true),
                        };
                        if !more || rows_path.is_empty() {
                            return Ok(more);
                        }
                        let mut rows_path = rows_path;
                        if !via_line && line_eq.is_none() && !fields.contains(&"_msg") {
                            let v = &*view;
                            let mut needed: Vec<&str> = fields.iter().copied()
                                .chain(q.field_eq.iter().map(|(k, _)| k.as_str()))
                                .chain(q.field_num_cmp.iter().map(|(k, _, _)| k.as_str()))
                                .chain(set.map(|(k, _)| k)).collect();
                            needed.sort_unstable();
                            needed.dedup();
                            if needed.iter().all(|c| c.split('.').count() <= 2 && c.split('.').all(|p| !p.is_empty())) {
                                let mut stored: Vec<&str> = needed.iter().map(|k| stored_name(k)).collect();
                                stored.push(WHOLE_FIELDS);
                                let (mut fallback, mut at, mut more) = (Vec::new(), 0, true);
                                self.with_lazy(om, v, || {
                                    let (m, done) = v.project_each(&rows_path[at..], &stored, &needed, |b, projected| {
                                        let Some(p) = projected else { fallback.push(b); return true };
                                        projected_entries(p, &needed).iter()
                                            .filter(|e| q.matches_entry(e) && in_set(e))
                                            .all(|e| sink.emit_entry(&v.blocks[b].labels, e, fields))
                                    })?;
                                    (more, at) = (m, at + done);
                                    Ok(())
                                })?;
                                if !more { return Ok(false); }
                                rows_path = fallback;
                            }
                        }
                        self.read_blocks(om, view, &rows_path, Some(&s), None, &mut |labels, rows, _| {
                            rows.iter().filter(|e| q.matches_entry(e) && in_set(e)).all(|e| sink.emit_entry(labels, e, fields))
                        })
                    })();
                    match step_res {
                        Ok(true) => {}
                        Ok(false) => return Ok(stats),
                        Err(e) => return Err(fail(om, e)),
                    }
                }
                next = end;
            }
        }
        match head {
            HeadScan::Skip => (),
            HeadScan::Borrow => self.scan_head_projection(tenant, &q, fields, &in_set, &mut sink),
            HeadScan::Snapshot => {
                for sd in self.head_streams_where(tenant, &q, &in_set) {
                    if !sd.entries.iter().all(|e| sink.emit_entry(&sd.labels, e, fields)) { break; }
                }
            }
        }
        Ok(stats)
    }

    /// Per-stream label sets and counts overlapping `[min_t, max_t]`, read from block metadata
    /// and the head buffer without decoding any block; counts are block-granular.
    pub fn stream_stats(
        &self,
        tenant: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
    ) -> Result<Vec<StreamStat>, StoreError> {
        let mut by_stream: BTreeMap<String, StreamStat> = BTreeMap::new();
        let mut add = |labels: &Labels, rows: u64, bytes: u64| {
            let st = by_stream.entry(stream_key(labels)).or_insert_with(|| StreamStat {
                labels: labels.clone(),
                ..Default::default()
            });
            st.chunks += 1;
            st.entries += rows;
            st.bytes += bytes;
        };
        let keeps = |labels: &Labels, b_min: i64, b_max: i64| {
            b_max >= min_t && b_min <= max_t && matchers.iter().all(|m| m.matches_labels(labels))
        };
        for om in &self.engine.plan_objects(tenant, min_t, max_t, &eq_matchers(matchers))? {
            match self.open_object(om) {
                Ok(view) => {
                    for b in view.blocks.iter().filter(|b| keeps(&b.labels, b.min_t, b.max_t)) {
                        add(&b.labels, b.rows as u64, b.len as u64);
                    }
                }
                Err(e) if e.contains("resource exhausted:") => return Err(StoreError::ResourceExhausted(e)),
                Err(e) => return Err(StoreError::Corrupt(format!("{}: {e}", om.key))),
            }
        }
        let g = self.head.lock().unwrap();
        for sd in g.get(tenant).into_iter().flat_map(|h| h.streams.values()) {
            if !matchers.iter().all(|m| m.matches_labels(&sd.labels)) {
                continue;
            }
            let (mut n, mut bytes) = (0u64, 0u64);
            for e in sd.entries.iter().filter(|e| e.t >= min_t && e.t <= max_t) {
                n += 1;
                bytes += e.line.len() as u64;
            }
            if n > 0 {
                add(&sd.labels, n, bytes);
            }
        }
        Ok(by_stream.into_values().collect())
    }

    /// Scores rows in time- and label-pruned blocks and in the head.
    fn scan_scores<const N: usize>(
        &self,
        tenant: &str,
        filter: &RankedLogFilter<'_>,
        top_k: usize,
        prefer_complete: [bool; N],
        mut score: impl FnMut(&LogEntry) -> (bool, [f32; N]),
    ) -> Result<[Vec<(bool, ScoredLogHit)>; N], StoreError> {
        use std::borrow::Cow;
        let RankedLogFilter { time: (min_t, max_t), matchers, attribute } = *filter;
        let scan = Scan { min_t, max_t, matchers, attribute, needles: &[], any: &[], words: &[], literals: &[], field_eq: &[], field_num_cmp: &[], project: &[], lines_only: false };

        let mut consider = |ranks: &mut [RankedLogHits; N], labels: &Labels, entry: Cow<'_, LogEntry>| {
            if entry.t < min_t || entry.t > max_t { return; }
            if attribute.is_some_and(|(key, value)| log_attribute(labels, &entry.fields, key) != Some(value)) { return; }
            let (complete, scores) = score(&entry);
            // Move the decoded row into the last ranking. Earlier rankings copy only admitted rows.
            let (last, earlier) = ranks.split_last_mut().unwrap();
            for (rank, &s) in earlier.iter_mut().zip(&scores) {
                rank.offer(complete, s, labels, Cow::Borrowed(&entry), top_k);
            }
            last.offer(complete, scores[N - 1], labels, entry, top_k);
        };

        let eq = eq_matchers(matchers);
        let plan = || self.engine.plan_read_objects(tenant, min_t, max_t, &eq);
        let revision = self.engine.revision(tenant);
        let mut planned = plan()?;
        let mut buffered = prefer_complete.map(RankedLogHits::new);
        {
            let head = self.head.lock().unwrap();
            // A flush publishes its object and removes its pending head under this lock.
            // Re-plan if it published while we were loading the manifest.
            if self.engine.revision(tenant) != revision { planned = plan()?; }
            let pending = self.pending.lock().unwrap();
            let heads = pending.get(tenant).into_iter().flatten().map(Arc::as_ref).chain(head.get(tenant));
            for sd in heads.flat_map(|h| h.streams.values()) {
                if scan.keeps_labels(&sd.labels) {
                    for e in &sd.entries { consider(&mut buffered, &sd.labels, Cow::Borrowed(e)); }
                }
            }
        }
        for rank in &mut buffered { rank.cut(top_k); }
        let mut stats = ScanStats::default();
        let mut stored = prefer_complete.map(RankedLogHits::new);
        for om in planned {
            let opened = self.open_object(&om).map_err(|e| {
                if e.contains("resource exhausted:") { StoreError::ResourceExhausted(e) }
                else { StoreError::Corrupt(format!("{}: {e}", om.key)) }
            })?;
            self.scan_object(&om, opened, &scan, &mut stats, &mut |labels, block| {
                for e in block { consider(&mut stored, labels, Cow::Owned(e)); }
                true
            }).map_err(|e| StoreError::Corrupt(format!("{}: {e}", om.key)))?;
        }
        for (rank, head) in stored.iter_mut().zip(buffered) {
            rank.hits.extend(head.hits);
            rank.cut(top_k);
        }
        Ok(stored.map(|rank| rank.hits))
    }

    /// Scores messages and stored fields in time- and label-pruned blocks.
    pub fn bm25_search(
        &self,
        tenant: &str,
        query_text: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        let filter = RankedLogFilter { time: (min_t, max_t), matchers, attribute: None };
        self.ranked_search(tenant, query_text, LogRank::Bm25, &filter, top_k)
    }

    /// Embeds time- and label-pruned rows on demand for semantic search.
    pub fn vector_search(
        &self,
        tenant: &str,
        query_text: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        let filter = RankedLogFilter { time: (min_t, max_t), matchers, attribute: None };
        self.ranked_search(tenant, query_text, LogRank::Vector, &filter, top_k)
    }

    /// Ranks only the selected projection, with corpus statistics for that projection.
    /// Missing indexes on earlier objects are reconstructed from the original rows.
    pub fn bm25_field_search(
        &self, tenant: &str, query: &str, field: Bm25Field<'_>, min_t: i64, max_t: i64,
        matchers: &[LabelMatcher], top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        if top_k == 0 || min_t > max_t { return Ok(Vec::new()); }
        let filter = RankedLogFilter { time: (min_t, max_t), matchers, attribute: None };
        self.indexed_bm25(tenant, query, Some(field), &filter, top_k)
    }

    /// Combines lexical and vector ranks with reciprocal rank fusion (k = 60).
    pub fn hybrid_search(
        &self,
        tenant: &str,
        query_text: &str,
        min_t: i64,
        max_t: i64,
        matchers: &[LabelMatcher],
        top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        let filter = RankedLogFilter { time: (min_t, max_t), matchers, attribute: None };
        self.ranked_search(tenant, query_text, LogRank::Hybrid, &filter, top_k)
    }

    pub(crate) fn ranked_search(
        &self, tenant: &str, query: &str, rank: LogRank, filter: &RankedLogFilter<'_>, top_k: usize,
    ) -> Result<Vec<ScoredLogHit>, StoreError> {
        if top_k == 0 || filter.time.0 > filter.time.1 { return Ok(Vec::new()); }
        if matches!(rank, LogRank::Bm25) && self.ranked_index_enabled() {
            return self.indexed_bm25(tenant, query, None, filter, top_k);
        }
        let terms = tokenize_terms(query);
        if terms.is_empty() { return Ok(Vec::new()); }
        let mut counts = vec![0; terms.len()];
        match rank {
            LogRank::Bm25 => {
                let [hits] = self.scan_scores(tenant, filter, top_k, [false], |e| {
                    (false, [score_log_entry::<false>(e, &terms, &mut counts).0])
                })?;
                Ok(hits.into_iter().map(|(_, hit)| hit).collect())
            }
            LogRank::Vector => {
                let vector = embed_query_vec64(query);
                let [hits] = self.scan_scores(tenant, filter, top_k, [false], |e| {
                    (false, [dot_i8_64(&vector, &embed_entry_vec64(e))])
                })?;
                Ok(hits.into_iter().map(|(_, hit)| hit).collect())
            }
            LogRank::Hybrid => {
                let vector = embed_query_vec64(query);
                let candidates = top_k.saturating_mul(4).max(32);
                // Keep conjunctive matches in the lexical shortlist even when document length
                // lowers their lexical score. Vector candidates still compete on similarity.
                let ranks = self.scan_scores(tenant, filter, candidates, [true, false], |e| {
                    let (lexical, embedding) = score_log_entry::<true>(e, &terms, &mut counts);
                    (counts.iter().all(|&n| n > 0), [lexical, dot_i8_64(&vector, &embedding)])
                })?;
                let mut scores = HashMap::new();
                for hits in ranks {
                    for (i, (complete, h)) in hits.into_iter().enumerate() {
                        // Two RRF votes sum to at most 2/61. One whole point makes every
                        // complete lexical match sort above a partial or vector-only match.
                        let fused = scores.entry((h.labels, h.entry)).or_insert((complete, 0.0f32));
                        fused.1 += 1.0 / (60.0 + i as f32 + 1.0);
                    }
                }
                let mut hits: Vec<_> = scores.into_iter().map(|((labels, entry), (complete, rrf))| {
                    (stream_key(&labels), ScoredLogHit { labels, entry, score: f32::from(complete) + rrf })
                }).collect();
                hits.sort_by(|(ak, a), (bk, b)| b.score.total_cmp(&a.score)
                    .then_with(|| ak.cmp(bk))
                    .then_with(|| a.entry.t.cmp(&b.entry.t))
                    .then_with(|| a.entry.line.cmp(&b.entry.line))
                    .then_with(|| a.entry.fields.iter().cmp(b.entry.fields.iter()))
                    .then_with(|| a.labels.cmp(&b.labels)));
                Ok(hits.into_iter().take(top_k).map(|(_, hit)| hit).collect())
            }
        }
    }
}

struct RankedLogHits {
    hits: Vec<(bool, ScoredLogHit)>,
    floor: (bool, f32),
    prefer_complete: bool,
}

impl RankedLogHits {
    fn new(prefer_complete: bool) -> Self {
        Self { hits: Vec::new(), floor: (false, 0.0), prefer_complete }
    }

    fn offer(&mut self, complete: bool, score: f32, labels: &Labels, entry: std::borrow::Cow<'_, LogEntry>, k: usize) {
        if score > 0.0 && (self.prefer_complete && complete, score) > self.floor {
            self.hits.push((complete, ScoredLogHit { score, labels: labels.clone(), entry: entry.into_owned() }));
            if self.hits.len() == k.saturating_mul(2) { self.cut(k); }
        }
    }

    fn cut(&mut self, k: usize) {
        // Stable sorting retains earlier hits at a tied cutoff across objects and head rows.
        self.hits.sort_by(|(ac, a), (bc, b)| (self.prefer_complete && *bc).cmp(&(self.prefer_complete && *ac))
            .then_with(|| b.score.total_cmp(&a.score)));
        // Duplicate writes may still span objects and the head until compaction.
        let mut seen = HashSet::new();
        let keep: Vec<_> = self.hits.iter().map(|(_, h)| seen.len() < k && seen.insert((&h.labels, &h.entry))).collect();
        let mut keep = keep.into_iter();
        self.hits.retain(|_| keep.next().unwrap());
        if self.hits.len() == k {
            let (complete, h) = &self.hits[k - 1];
            self.floor = (self.prefer_complete && *complete, h.score);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{LEVEL_1D, MemBucket};

    #[test]
    fn literal_dotted_fields_survive_derivation_and_storage() {
        for pairs in [r#""a.b":"literal","a":{"b":"nested","c":"sibling"}"#, r#""a":{"b":"nested","c":"sibling"},"a.b":"literal""#] {
            let line = format!("{{{pairs}}}");
            let mut fields = BTreeMap::new();
            auto_extract_json_fields(&line, &mut fields);
            assert_eq!(fields["a.b"], "literal");
            assert_eq!(fields["a.c"], "sibling");
            let (_, parsed) = parse_ndjson_line(&line, 1).unwrap();
            assert_eq!(parsed.fields.get("a.b"), Some("literal"));
            let (_, structured) = parse_ndjson_line(&format!(r#"{{"_msg":"record",{pairs}}}"#), 1).unwrap();
            assert_eq!(structured.fields.get("a.b"), Some("literal"));

            let mut overridden = parsed;
            overridden.fields.insert("a.b", "override");
            let mut stored = Vec::new();
            stored_fields(&overridden, &mut BTreeMap::new(), &mut stored);
            let restored = logical_fields(&line, stored.iter().copied(), None);
            assert_eq!(restored["a.b"], "override");
            assert_eq!(restored["a.c"], "sibling");
        }
        for pairs in [r#""a":{"b.c":"short"},"a.b":{"c":"long"}"#, r#""a.b":{"c":"long"},"a":{"b.c":"short"}"#] {
            let mut derived = BTreeMap::new();
            auto_extract_json_fields(&format!("{{{pairs}}}"), &mut derived);
            assert_eq!(derived["a.b.c"], "long");
            for line in [format!("{{{pairs}}}"), format!(r#"{{"_msg":"record",{pairs}}}"#)] {
                let (_, parsed) = parse_ndjson_line(&line, 0).unwrap();
                assert_eq!(parsed.fields.get("a.b.c"), Some("long"));
            }
        }
    }

    #[test]
    fn ranked_cutoff_keeps_ties_across_objects_and_flushing_heads() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let append = |start| store.append("t", &[StreamData {
            labels: vec![],
            entries: (start..start + 5).map(|t| LogEntry {
                t, line: if t == 12 { "timeout timeout" } else { "timeout" }.into(),
                fields: Fields::default(),
            }).collect(),
        }]);
        append(0);
        store.flush("t").unwrap();
        append(5);
        let pending = store.detach("t", false).unwrap();
        append(10);
        let times = |k| store.bm25_search("t", "timeout", 0, 15, &[], k).unwrap()
            .into_iter().map(|h| h.entry.t).collect::<Vec<_>>();
        let before = times(usize::MAX);
        assert_eq!(before.len(), 15);
        assert_eq!(before[0], 12);
        assert!(before[1..5].iter().all(|t| *t < 5), "{before:?}");
        for k in [1, 2, 4, 5, 8] { assert_eq!(times(k), before[..k]); }
        store.persist("t", pending).unwrap();
        assert_eq!(times(usize::MAX), before);
    }

    #[test]
    fn ranked_limits_count_distinct_rows_across_objects_and_head() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let row = |worker: &str| LogEntry { t: 1, line: "connection timeout".into(), fields: [("worker", worker)].into() };
        let append = |entries| store.append("t", &[StreamData { labels: vec![], entries }]);
        append(vec![row("one"); 40]);
        store.flush("t").unwrap();
        append(vec![row("one"), row("two")]);
        let filter = RankedLogFilter { time: (0, 2), matchers: &[], attribute: None };
        for flush in [false, true] {
            if flush { store.flush("t").unwrap(); }
            for rank in [LogRank::Bm25, LogRank::Vector, LogRank::Hybrid] {
                let hits = store.ranked_search("t", "connection timeout", rank, &filter, 2).unwrap();
                let mut workers: Vec<_> = hits.iter().map(|h| h.entry.fields.get("worker").unwrap()).collect();
                workers.sort_unstable();
                assert_eq!(workers, ["one", "two"]);
            }
        }
    }

    #[test]
    fn hybrid_prioritizes_complete_words_and_keeps_vector_only_hits() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let entries = vec![
            LogEntry { t: 1, line: "database".into(), fields: [("worker", "writer retry")].into() },
            LogEntry { t: 2, line: "writer".into(), fields: Fields::default() },
            LogEntry { t: 3, line: "network delay".into(), fields: Fields::default() },
        ];
        store.append("t", &[StreamData { labels: vec![], entries }]);
        let query = "writer retry";
        let lexical = store.bm25_search("t", query, 1, 3, &[], 3).unwrap();
        assert_eq!(lexical.iter().map(|h| h.entry.t).collect::<Vec<_>>(), [1, 2]);
        let vector = store.vector_search("t", query, 1, 3, &[], 3).unwrap();
        assert_eq!(vector.iter().map(|h| h.entry.t).collect::<Vec<_>>(), [2, 3]);
        let hybrid = store.hybrid_search("t", query, 1, 3, &[], 3).unwrap();
        assert_eq!(hybrid.iter().map(|h| h.entry.t).collect::<Vec<_>>(), [1, 2, 3]);
        assert!(hybrid.windows(2).all(|pair| pair[0].score > pair[1].score));
        assert_eq!(store.hybrid_search("t", query, 3, 3, &[], 1).unwrap()[0].entry.t, 3);
    }

    #[test]
    fn ranked_search_reads_compacted_logs() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        for (t, line) in [(1, "replica timeout"), (2, "compaction complete")] {
            store.append("t", &[StreamData {
                labels: vec![],
                entries: vec![LogEntry { t, line: line.into(), fields: Fields::default() }],
            }]);
            store.flush("t").unwrap();
        }
        store.maintain("t", 25 * 3_600 * SEC).unwrap();
        let objects = store.engine().list_objects("t").unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].level, LEVEL_1D);
        let bm25 = store.bm25_search("t", "replica timeout", 0, 2, &[], 1).unwrap();
        let hybrid = store.hybrid_search("t", "replica timeout", 0, 2, &[], 1).unwrap();
        assert_eq!((bm25[0].entry.t, hybrid[0].entry.t), (1, 1));
    }

    #[test]
    fn streamed_json_fields_match_the_parsed_tree() {
        use crate::text::JsonVal;
        // Derivation from a whole parsed tree, as a map keeps repeated keys.
        fn reference(line: &str, existing: &BTreeMap<String, String>) -> (BTreeMap<String, String>, bool) {
            let mut out = BTreeMap::new();
            let t = line.trim();
            if !t.starts_with('{') || !t.ends_with('}') { return (out, true); }
            let Ok(JsonVal::Obj(obj)) = crate::text::parse_json_val(t.as_bytes(), &mut 0) else { return (out, true) };
            let dotted = obj.keys().any(|k| k.contains('.'));
            let mut keys: Vec<&String> = obj.keys().collect();
            keys.sort_by_key(|k| std::cmp::Reverse(k.len()));
            let has = |out: &BTreeMap<String, String>, k: &str| out.contains_key(k) || existing.contains_key(k);
            for k in keys {
                if k.is_empty() || has(&out, k) { continue; }
                match &obj[k] {
                    JsonVal::Obj(sub) => for (sk, sv) in sub {
                        let path = format!("{k}.{sk}");
                        if let (false, Some(t)) = (has(&out, &path), json_field_text(sv)) { out.insert(path, t); }
                    },
                    v => if let Some(t) = json_field_text(v) { out.insert(k.clone(), t); },
                }
            }
            (out, !dotted)
        }
        let long = "x".repeat(257);
        let lines = [
            r#"{"a":"x","b":1,"c":{"d":2,"e":"y","f":[1,{"g":3}],"h":{"i":4},"j":null,"k":true},"l":false,"m":null,"n":[{"o":1}]}"#.to_string(),
            r#" {"a":1,"a":{"b":2},"c":{"d":1,"d":"two"},"e":{"f":1},"e":"flat"} "#.into(),
            r#"{"n":[-0, 1e3, 007, 1.5, -12, 12345678901234567890, 1234567890123456789, 0, 2.50, -1e400, 1e400]}"#.into(),
            r#"{"a":-0,"b":1e3,"c":007,"d":1.5,"e":-12,"f":12345678901234567890,"g":1234567890123456789,"h":0,"i":2.50,"j":-1e400,"k":"","l":}"#.into(),
            r#"{"esc\"k":"vé\n","u":"😀","raw":"é","s":"a\/b"}"#.into(),
            format!(r#"{{"long":"{long}","ok":"{}","sub":{{"long":"{long}"}}}}"#, &long[..256]),
            r#"{"a.b":1,"a":{"b":2,"c":3},"x":{"y.z":4},"x.y":{"z":5}}"#.into(),
            r#"{"":1,"e":{"":2}}"#.into(),
            r#"{"a":1} {"b":2}"#.into(), r#"{"a":1,}"#.into(), r#"{"a" 1}"#.into(), r#"{"a":tru,"b":1}"#.into(),
            r#"{"a":{"b":{"c":"\uZZZZ"}}}"#.into(), r#"{"a":"\u12"}"#.into(), r#"{}"#.into(), r#"{"a":{}}"#.into(),
            format!(r#"{{"deep":{}1{}}}"#, "[".repeat(70), "]".repeat(70)), "not json".into(), r#"{"a":"x"#.into(),
            format!("{{{}}}", (0..40).map(|i| format!(r#""k{}":{i}"#, i % 23)).collect::<Vec<_>>().join(",")),
        ];
        for line in &lines {
            for existing in [BTreeMap::new(), BTreeMap::from([("a".to_string(), "e".to_string()), ("c.d".into(), "e".into())])] {
                let (want, repro) = reference(line, &existing);
                let mut got = BTreeMap::new();
                let got_repro = extract_json_beside(line, &existing.clone().into(), &mut got);
                assert_eq!((&got, got_repro), (&want, repro), "{line}");
                let mut fields: Fields = existing.clone().into();
                assert_eq!(derive_fields(line, &mut fields), repro, "{line}");
                let mut all = existing.clone();
                all.extend(want.clone());
                assert!(fields.iter().eq(all.iter().map(|(k, v)| (k.as_str(), v.as_str()))), "{line}");
            }
        }
    }

    #[test]
    fn json_fields_are_derived_on_read_and_explicit_ones_stored() {
        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);

        let mut ndjson = String::new();
        for i in 0..32 {
            ndjson.push_str(&format!(
                "{{\"_time\":{},\"service\":\"checkout\",\"region\":\"eu\",\"_msg\":\"{{\\\"status\\\":\\\"ok\\\",\\\"req_id\\\":{},\\\"client_ip\\\":\\\"10.0.1.{}\\\",\\\"trace_id\\\":\\\"4bf92f3577b34da6a3ce929d0e0e47{:02x}\\\",\\\"nested\\\":{{\\\"region\\\":\\\"us-east-1\\\"}}}}\"}}\n",
                1_700_000_000_000i64 + i * 100,
                10000 + i,
                (i % 200) + 1,
                i,
            ));
        }
        assert_eq!(store.ingest_ndjson("t1", ndjson.as_bytes()).unwrap(), 32);
        // Explicit fields that a JSON line contradicts or lacks.
        let mut odd = BTreeMap::new();
        odd.insert("status".to_string(), "overridden".to_string());
        odd.insert("_msg".to_string(), "field named _msg".to_string());
        let mut partial = BTreeMap::new();
        partial.insert("level".to_string(), "warn".to_string());
        let labels = vec![("service".to_string(), "checkout".to_string())];
        let line = r#"{"status":"ok","code":7}"#.to_string();
        let mut all = BTreeMap::new();
        auto_extract_json_fields(&line, &mut all);
        all.extend(odd);
        store.append("t1", &[StreamData {
            labels: labels.clone(),
            entries: vec![
                LogEntry { t: 1_700_000_000_000_000_001, line: line.clone(), fields: all.clone().into() },
                LogEntry { t: 1_700_000_000_000_000_002, line: line.clone(), fields: partial.clone().into() },
            ],
        }]);
        store.flush("t1").unwrap();

        let objs = store.engine().list_objects("t1").unwrap();
        assert_eq!(objs.len(), 1);
        let ins = crate::text::store_view::inspect(&bucket.get(&objs[0].key).unwrap()).unwrap();
        let cols: Vec<&str> = ins.columns.iter().map(|c| c.0.as_str()).collect();
        // Derivable fields are not stored; the explicit `region` field and the oddities are.
        assert!(!cols.contains(&"client_ip") && !cols.contains(&"trace_id"), "{cols:?}");
        assert!(cols.contains(&"region") && cols.contains(&WHOLE_FIELDS), "{cols:?}");

        let res = store
            .query(
                "t1",
                &LogQuery {
                    min_t: 0,
                    max_t: i64::MAX,
                    field_eq: vec![
                        ("client_ip".into(), "10.0.1.5".into()),
                        ("nested.region".into(), "us-east-1".into()),
                    ],
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(res.len(), 1);
        let e = &res[0].entries[0];
        assert_eq!(e.fields.get("trace_id"), Some("4bf92f3577b34da6a3ce929d0e0e4704"));
        assert_eq!(e.fields.get("region"), Some("eu"));

        let got = store
            .query("t1", &LogQuery { min_t: 1_700_000_000_000_000_001, max_t: 1_700_000_000_000_000_002, ..Default::default() })
            .unwrap();
        let entries = &got[0].entries;
        assert_eq!((entries[0].fields.clone(), entries[1].fields.clone()), (all.into(), partial.into()));
    }

    #[test]
    fn compacted_native_objects_prune_blocks_by_substring() {
        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);
        let stream = |svc: &str, t: i64, line: &str| StreamData {
            labels: vec![("service".into(), svc.into())],
            entries: vec![LogEntry { t, line: line.into(), fields: Fields::default() }],
        };
        store.append(
            "t1",
            &[
                stream("alpha", 1_000, "alpha service healthy and responsive"),
                stream("beta", 2_000, "beta clickhouse query slow on replica"),
                stream("gamma", 3_000, "gamma worker idle waiting for jobs"),
            ],
        );
        store.flush("t1").unwrap();
        store.maintain("t1", 25 * 3_600 * 1_000_000_000).unwrap();
        let objs = store.engine().list_objects("t1").unwrap();
        assert_eq!(objs.len(), 1);
        assert_eq!(objs[0].level, LEVEL_1D);

        let q = LogQuery { min_t: 0, max_t: 10_000, line_contains: vec!["clickhouse".into()], limit: 10, ..Default::default() };
        let (res, stats) = store.query_scan("t1", &q, &[]).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].entries[0].line, "beta clickhouse query slow on replica");
        assert_eq!(stats, ScanStats { objects: 1, blocks: 3, blocks_read: 1 });
        let loads = store.cache().stats().loads;
        let (again, warm_stats) = store.query_scan("t1", &q, &[]).unwrap();
        assert_eq!(again[0].entries, res[0].entries);
        assert_eq!(warm_stats, stats);
        assert_eq!(store.cache().stats().loads, loads);

    }

    #[test]
    fn stored_equalities_narrow_blocks_to_their_rows() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        let row = |t: i64, line: &str, level: Option<&str>| LogEntry {
            t,
            line: line.into(),
            fields: level.map(|l| ("level".to_string(), l.to_string())).into_iter().collect(),
        };
        // Block 0: stored levels; block 1: one derived from the line, one stored differently.
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "a".into())],
            entries: vec![row(1000, "a stored error", Some("error")), row(2000, "a stored info", Some("info"))],
        }]);
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "b".into())],
            entries: vec![row(3000, r#"{"level":"error","msg":"derived"}"#, None), row(4000, r#"{"level":"error"}"#, Some("warn"))],
        }]);
        store.flush("t").unwrap();
        for compacted in [false, true] {
            if compacted { store.maintain("t", 25 * 3_600 * 1_000_000_000).unwrap(); }
            let q = LogQuery { min_t: 0, max_t: 5000, field_eq: vec![("level".into(), "error".into())], ..Default::default() };
            let (rows, stats) = store.query_scan("t", &q, &[]).unwrap();
            let mut lines: Vec<String> = rows.into_iter().flat_map(|sd| sd.entries).map(|e| e.line).collect();
            lines.sort();
            assert_eq!(lines, ["a stored error", r#"{"level":"error","msg":"derived"}"#], "compacted={compacted}");
            assert_eq!(stats.blocks_read, 2);
            let q = LogQuery { min_t: 0, max_t: 5000, field_eq: vec![("level".into(), "fatal".into())], ..Default::default() };
            assert!(store.query_scan("t", &q, &[]).unwrap().0.is_empty());
        }
    }

    #[test]
    fn scan_field_streams_stored_rows_and_falls_back_for_derived_ones() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        let row = |t: i64, line: &str, fields: &[(&str, &str)]| LogEntry {
            t,
            line: line.into(),
            fields: fields.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        };
        // Stored columns only; one stream derives its fields from JSON lines; one stores a status.
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "a".into())],
            entries: (0..40).map(|i| row(1000 + i, "span", &[("trace_id", &format!("{:032x}", i / 4)), ("dur", &(i * 10).to_string())])).collect(),
        }]);
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "b".into())],
            entries: vec![row(2000, r#"{"trace_id":"ffff","dur":"5"}"#, &[]), row(2001, r#"{"trace_id":"eeee","dur":"500"}"#, &[("status", "error"), ("trace_id", "eeee"), ("dur", "500")])],
        }]);
        store.append("t", &[StreamData { labels: vec![("service".into(), "c".into())], entries: vec![row(3000, "head only", &[("trace_id", "cccc")])] }]);
        // A column that is stored on some rows, derived from the line on one and absent on another.
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "d".into())],
            entries: vec![row(4000, "plain", &[("trace_id", "aaaa")]), row(4001, r#"{"trace_id":"bbbb"}"#, &[]), row(4002, "no id", &[])],
        }]);
        // Distinct ids so the column is stored as hex, with the id also in the line.
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "e".into())],
            entries: (0..400).map(|i| row(5000 + i, &format!("id {:032X}", 10_000 + i), &[("trace_id", &format!("{:032x}", 10_000 + i)), ("dur", "20")])).collect(),
        }]);
        store.flush("t").unwrap();
        store.append("t", &[StreamData { labels: vec![("service".into(), "c".into())], entries: vec![row(3001, "head only", &[("trace_id", "dddd")])] }]);
        let queries = [
            LogQuery { min_t: 0, max_t: 6000, ..Default::default() },
            LogQuery { min_t: 1010, max_t: 2000, ..Default::default() },
            LogQuery { min_t: 0, max_t: 6000, field_num_cmp: vec![("dur".into(), NumCmpOp::Gte, 300.0)], ..Default::default() },
            LogQuery { min_t: 0, max_t: 6000, field_eq: vec![("status".into(), "error".into())], ..Default::default() },
            LogQuery { min_t: 0, max_t: 6000, matchers: vec![LabelMatcher::eq("service", "a")], field_eq: vec![("trace_id".into(), format!("{:032x}", 3))], ..Default::default() },
            LogQuery { min_t: 0, max_t: 6000, line_contains: vec!["head".into()], ..Default::default() },
            LogQuery { min_t: 0, max_t: 6000, field_eq: vec![("trace_id".into(), format!("{:032x}", 10_010))], ..Default::default() },
            LogQuery { min_t: 0, max_t: 6000, field_eq: vec![("trace_id".into(), format!("{:032X}", 10_010))], ..Default::default() },
        ];
        for compacted in [false, true] {
            if compacted { store.maintain("t", 25 * 3_600 * 1_000_000_000).unwrap(); }
            for (i, q) in queries.iter().enumerate() {
                let mut got: Vec<(i64, String)> = Vec::new();
                store.scan_field("t", q, "trace_id", &mut |_, t, v| { got.push((t, String::from_utf8_lossy(v).into_owned())); true }).unwrap();
                got.sort();
                let p = LogQuery { project: vec!["trace_id".into()], ..q.clone() };
                let mut want: Vec<(i64, String)> = store.query("t", &p).unwrap().into_iter().flat_map(|sd| sd.entries)
                    .map(|e| (e.t, e.fields.get("trace_id").unwrap_or_default().to_string())).collect();
                want.sort();
                assert_eq!(got, want, "compacted={compacted} {q:?}");
                assert_eq!(got.is_empty(), i == queries.len() - 1, "compacted={compacted} {q:?}");
            }
            let mut seen = 0;
            store.scan_field("t", &queries[0], "trace_id", &mut |_, _, _| { seen += 1; seen < 3 }).unwrap();
            assert_eq!(seen, 3);
        }
    }

    #[test]
    fn numeric_bounds_keep_a_block_whose_edge_equals_the_literal() {
        // 1e-9 is below half an ulp at these magnitudes, so widening the bounds by it does nothing.
        assert!(NumCmpOp::Eq.may_pass(1e8, 1e8, 1e8));
        assert!(NumCmpOp::Eq.may_pass(1e17, 2e17, 2e17));
        assert!(!NumCmpOp::Eq.may_pass(1e8, 2e8, 3e8));
        assert!(!NumCmpOp::NotEq.may_pass(1e8, 1e8, 1e8));
    }

    #[test]
    fn numeric_ranges_skip_blocks_whose_span_cannot_pass() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        let row = |t: i64, line: &str, fields: &[(&str, &str)]| LogEntry {
            t,
            line: line.into(),
            fields: fields.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        };
        let nums = |svc: &str, base: i64| StreamData {
            labels: vec![("service".into(), svc.into())],
            entries: (0..20).map(|i| row(1000 + i, "span", &[("dur", &(base + i * 10).to_string())])).collect(),
        };
        store.append("t", &[nums("a", 0), nums("b", 1000)]);
        // One stored value and one derived from the line: the span is unknown, so the block stays.
        store.append("t", &[StreamData {
            labels: vec![("service".into(), "c".into())],
            entries: vec![row(1000, "plain", &[("dur", "5")]), row(1001, r#"{"dur":"5000"}"#, &[])],
        }]);
        store.flush("t").unwrap();
        for compacted in [false, true] {
            if compacted { store.maintain("t", 25 * 3_600 * 1_000_000_000).unwrap(); }
            for (op, rhs, want_rows, want_blocks) in [
                (NumCmpOp::Gte, 500.0, 21, 2),
                (NumCmpOp::Lt, 100.0, 11, 2),
                (NumCmpOp::Eq, 1000.0, 1, 2),
                (NumCmpOp::Gt, 190.0, 21, 2),
                (NumCmpOp::Lte, 5.0, 2, 2),
                (NumCmpOp::NotEq, 5.0, 41, 3),
            ] {
                let q = LogQuery { min_t: 0, max_t: 2000, field_num_cmp: vec![("dur".into(), op, rhs)], ..Default::default() };
                let (rows, stats) = store.query_scan("t", &q, &[]).unwrap();
                let n: usize = rows.iter().map(|sd| sd.entries.len()).sum();
                assert_eq!((n, stats.blocks_read), (want_rows, want_blocks), "{op:?} {rhs} compacted={compacted}");
            }
        }
    }

    #[test]
    fn derived_equality_and_membership_keep_unicode_escapes() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        let line = r#"{"id":"\u0061\u0062\u0063"}"#;
        store.append("t", &[StreamData {
            labels: vec![],
            entries: vec![
                LogEntry { t: 1, line: line.into(), fields: Fields::default() },
                LogEntry { t: 2, line: r#"{"id":"different"}"#.into(), fields: Fields::default() },
            ],
        }]);
        let check = || {
            let q = LogQuery { field_eq: vec![("id".into(), "abc".into())], ..Default::default() };
            let rows = store.query("t", &q).unwrap();
            assert_eq!(rows.iter().flat_map(|s| &s.entries).map(|e| e.line.as_str()).collect::<Vec<_>>(), [line]);
            for (field, expected) in [("_msg", line.as_bytes()), ("id", b"abc".as_slice())] {
                let mut found = Vec::new();
                store.scan_fields_line_eq("t", &LogQuery::default(), None, &[field],
                    Some(("id", &["absent", "abc"])), &mut |_, _, vals| { found.push(vals[0].to_vec()); true }).unwrap();
                assert_eq!(found, [expected]);
            }
        };
        check();
        store.flush("t").unwrap();
        check();
        store.maintain("t", 25 * 3_600 * 1_000_000_000).unwrap();
        check();
    }

    #[test]
    fn borrowed_head_projections_preserve_snapshot_order_and_early_stop() {
        let store = LogsStore::new(MemBucket::new(),EngineConfig::default(),0);
        let stream = |group: &str, t: i64| StreamData {
            labels: vec![("group".into(),group.into())],
            entries: vec![LogEntry { t, line:t.to_string(), fields: Fields::from([("k","v")]) }],
        };
        store.append("t",&[stream("b",1),stream("a",2)]);
        let pending = store.detach("t",false).unwrap();
        store.append("t",&[stream("b",3),stream("c",4)]);
        let q = LogQuery::default();
        let fields = ["_msg", "k", "absent"];
        let mut expected = Vec::new();
        store.scan_fields("t",&q,&fields,&[],&mut |labels,t,values| {
            assert!(store.head.try_lock().is_ok());
            expected.push((labels[0].1.clone(),t,values.iter().map(|v|v.to_vec()).collect::<Vec<_>>()));
            true
        }).unwrap();
        assert_eq!(expected.iter().map(|(_,t,_)|*t).collect::<Vec<_>>(),[2,3,1,4]);
        let mut got = Vec::new();
        store.scan_fields_line_eq("t",&q,None,&fields,None,&mut |labels,t,values| {
            got.push((labels[0].1.clone(),t,values.iter().map(|v|v.to_vec()).collect::<Vec<_>>()));
            got.len() < 3
        }).unwrap();
        assert_eq!(got,expected[..3]);
        store.persist("t",pending).unwrap();
    }

    #[test]
    fn a_field_literal_prunes_blocks_that_hold_it_only_inside_a_longer_word() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        let lines = [r#"{"user":"abc"}"#, r#"{"user":"abcd"}"#, r#"{"user":"xyz","note":"abc"}"#, r#"{"user":"zabc"}"#];
        for (i, line) in lines.iter().enumerate() {
            store.append("t", &[StreamData {
                labels: vec![("service".into(), i.to_string())],
                entries: vec![LogEntry { t: 1000, line: (*line).into(), fields: Fields::default() }],
            }]);
        }
        store.flush("t").unwrap();
        for compacted in [false, true] {
            if compacted { store.maintain("t", 25 * 3_600 * 1_000_000_000).unwrap(); }
            let q = LogQuery { min_t: 0, max_t: 2000, field_literals: vec![("user".into(), "abc".into())], ..Default::default() };
            let (rows, stats) = store.query_scan("t", &q, &[]).unwrap();
            let mut got: Vec<&str> = rows.iter().flat_map(|s| &s.entries).map(|e| e.line.as_str()).collect();
            got.sort();
            // A flushed object's lines are searched as substrings.
            let want = if compacted { (vec![lines[0]], 1) } else { (lines.to_vec(), 4) };
            assert_eq!((got, stats.blocks_read), want, "compacted={compacted}");
        }
    }

    #[test]
    fn raw_and_compacted_identifiers_prune_without_losing_substrings() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        let lines = [
            "sha=817d0a7d01234567 ip=192.168.123.123 n=12345678 timeout",
            "sha=ffffffffffffffff ip=192.168.123.124 n=87654321 healthy",
            "sha=eeeeeeeeeeeeeeee ip=192.168.123.125 n=87654322 healthy",
        ];
        for (i, line) in lines.iter().enumerate() {
            store.append("t", &[StreamData {
                labels: vec![("service".into(), i.to_string())],
                entries: vec![LogEntry { t: 1000, line: (*line).into(), fields: Fields::default() }],
            }]);
        }
        store.flush("t").unwrap();
        for compacted in [false, true] {
            if compacted { store.maintain("t", 25 * 3_600 * 1_000_000_000).unwrap(); }
            for needle in ["817d0a7d01234567", "192.168.123.123", "timeout"] {
                if compacted && needle == "timeout" { continue; }
                let q = LogQuery { min_t: 0, max_t: 2000, line_contains: vec![needle.into()], ..Default::default() };
                let (rows, stats) = store.query_scan("t", &q, &[]).unwrap();
                assert_eq!(rows.len(), 1, "{needle}");
                assert_eq!(stats.blocks_read, if needle == "timeout" { 3 } else { 1 }, "{needle}, compacted={compacted}");
            }
            for needle in ["0a7d012345", "168.123", "12345678"] {
                let q = LogQuery { min_t: 0, max_t: 2000, line_contains: vec![needle.into()], ..Default::default() };
                let (rows, _) = store.query_scan("t", &q, &[]).unwrap();
                assert!(!rows.is_empty(), "{needle}");
            }
        }
    }

    #[test]
    fn raw_text_scan_prunes_only_blocks_outside_the_time_range() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        for (i, t, line) in [(0, 0, "timeout"), (1, 600 * SEC, "timeout"), (2, 900 * SEC, "healthy"), (3, 1201 * SEC, "timeout")] {
            store.append("t", &[StreamData {
                labels: vec![("service".into(), i.to_string())],
                entries: vec![LogEntry { t, line: line.into(), fields: Fields::default() }],
            }]);
        }
        store.flush("t").unwrap();
        let q = LogQuery { min_t: 600 * SEC, max_t: 1200 * SEC, line_contains: vec!["timeout".into()], ..Default::default() };
        let (rows, stats) = store.query_scan("t", &q, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(stats.blocks, 4);
        assert_eq!(stats.blocks_read, 2);
    }

    const SEC: i64 = 1_000_000_000;

    fn api_rows(name: &str, secs: impl IntoIterator<Item = i64>) -> StreamData {
        StreamData {
            labels: vec![("service".into(), "api".into())],
            entries: secs.into_iter().map(|s| LogEntry { t: T_NS + s * SEC, line: format!("{name} {s}"), fields: Fields::default() }).collect(),
        }
    }

    /// Objects a: 100..200 s, b: 150..250 s, c: 200..300 s, then a late one holding `late`.
    fn ordered_store(late: &[i64]) -> LogsStore {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        for rows in [api_rows("a", 100..200), api_rows("b", 150..250), api_rows("c", 200..300), api_rows("late", late.to_vec())] {
            store.append("t1", &[rows]);
            store.flush("t1").unwrap();
        }
        store
    }

    #[test]
    fn a_row_stored_twice_reads_once_and_compacts_to_one_copy() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        // The same rows land in two flushes and the head, as a retried write or a replayed WAL
        // leaves them. Row 105 also has a near repeat that differs only by a field.
        let mut near = api_rows("a", [105]);
        near.entries[0].fields = [("attempt", "2")].into_iter().collect();
        for _ in 0..2 {
            store.append("t1", &[api_rows("a", 100..110), near.clone()]);
            store.flush("t1").unwrap();
        }
        store.append("t1", &[api_rows("a", 100..111)]);
        let q = LogQuery { min_t: T_NS, max_t: T_NS + 1000 * SEC, ..Default::default() };
        let stored = |s: &LogsStore| {
            let mut n = 0;
            s.scan_field("t1", &q, "_msg", &mut |_, _, _| { n += 1; true }).unwrap();
            n
        };
        let check = |s: &LogsStore| {
            let rows = s.query("t1", &q).unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].entries.len(), 12);
            assert_eq!(rows[0].entries.iter().filter(|e| e.line == "a 105").count(), 2);
            // A row held once leaves room under the limit for the next one.
            let limited = s.query("t1", &LogQuery { limit: 12, min_t: q.min_t, max_t: q.max_t, ..Default::default() }).unwrap();
            assert_eq!(limited[0].entries.len(), 12);
            let (newest, _) = s.query_ordered("t1", &q, Direction::Backward, 3, &mut |_, _| true).unwrap();
            assert_eq!(newest.iter().map(|(_, e)| (e.t - T_NS) / SEC).collect::<Vec<_>>(), [110, 109, 108]);
            // Read for its lines alone, the near repeat is the same row.
            let lines = LogQuery { lines_only: true, ..q.clone() };
            let (rows, _) = s.query_ordered("t1", &lines, Direction::Forward, 0, &mut |_, _| true).unwrap();
            assert_eq!(rows.len(), 11);
            assert!(rows.iter().all(|(_, e)| e.fields.is_empty()));
        };
        check(&store);
        // Scans count stored copies until compaction merges the objects that hold them.
        assert_eq!(stored(&store), 33);
        store.flush("t1").unwrap();
        store.maintain("t1", T_NS + 86_400 * SEC).unwrap();
        assert_eq!(store.engine().list_objects("t1").unwrap().len(), 1);
        assert_eq!(stored(&store), 12);
        check(&store);
    }

    #[test]
    fn ordered_reads_take_from_a_block_only_the_rows_that_can_enter() {
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        // Rows 115..120 are stored twice, differing by a field: one row each when read for lines.
        let mut near = api_rows("a", 115..120);
        near.entries.iter_mut().for_each(|e| e.fields = [("attempt", "2")].into_iter().collect());
        store.append("t1", &[api_rows("a", 100..120), near]);
        store.flush("t1").unwrap();
        store.append("t1", &[api_rows("a", 90..110)]);
        store.flush("t1").unwrap();
        let q = LogQuery { min_t: T_NS + 95 * SEC, max_t: T_NS + 1000 * SEC, lines_only: true, ..Default::default() };
        let run = |dir: Direction, limit: usize, every: bool| {
            let (_, rows, stats) = store.query_ordered_where("t1", &q, dir, limit, None, &mut |_| true, every, &mut |_, _| true).unwrap();
            (rows.iter().map(|(_, e)| (e.t - T_NS) / SEC).collect::<Vec<i64>>(), stats.blocks_read)
        };
        for (dir, limit, want) in [
            (Direction::Backward, 8, (112..120).rev().collect::<Vec<i64>>()),
            (Direction::Backward, 3, vec![119, 118, 117]),
            (Direction::Backward, 25, (95..120).rev().collect()),
            (Direction::Forward, 3, vec![95, 96, 97]),
            (Direction::Forward, 18, (95..113).collect()),
        ] {
            assert_eq!(run(dir, limit, false).0, want, "{dir:?} {limit}");
            assert_eq!(run(dir, limit, true).0, want, "{dir:?} {limit} by time");
        }
        // The eight newest stored rows are four rows twice, so the block is read again for the
        // rows it has left; the older object is never needed.
        assert_eq!(run(Direction::Backward, 8, true).1, 2);
        assert_eq!(run(Direction::Forward, 3, true).1, 1);
        // A line test the read applies leaves time to decide among the rows it keeps.
        let q = LogQuery { line_contains: vec!["a 10".into()], ..q };
        for (dir, want) in [(Direction::Backward, [109, 108, 107]), (Direction::Forward, [100, 101, 102])] {
            for every in [false, true] {
                let (_, rows, _) = store.query_ordered_where("t1", &q, dir, 3, None, &mut |_| true, every, &mut |_, _| true).unwrap();
                assert_eq!(rows.iter().map(|(_, e)| (e.t - T_NS) / SEC).collect::<Vec<i64>>(), want, "{dir:?} {every}");
            }
        }
    }

    #[test]
    fn sparse_matches_are_read_in_growing_batches() {
        // Before anything is read, and while every candidate matches, a batch is what is wanted.
        assert_eq!(batch_rows(100, 0, 0, 0), 100);
        assert_eq!(batch_rows(100, 2000, 2000, 2000), 100);
        assert_eq!(batch_rows(usize::MAX, 8192, 8192, 8192), BATCH_ROWS);
        // One row in a thousand matched: a thousand times as many, within four times the last.
        assert_eq!(batch_rows(10, 5000, 5, 5000), 10_000);
        assert_eq!(batch_rows(100, 5000, 5, 5000), 20_000);
        assert_eq!(batch_rows(100, 100_000, 0, 60_000), 8 * BATCH_ROWS);
        // A full heap wants no more: one block at a time, as each may end the read.
        assert_eq!(batch_rows(0, 100_000, 3, 60_000), 0);

        // Three matches among sixty flushed blocks, found whole in either direction.
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        for b in 0..60i64 {
            let mut rows = api_rows("a", b * 10..b * 10 + 10);
            if b % 25 == 7 {
                rows.entries[3].line.push_str(" needle");
            }
            store.append("t1", &[rows]);
            store.flush("t1").unwrap();
        }
        let q = LogQuery { min_t: T_NS, max_t: T_NS + 1000 * SEC, line_contains: vec!["needle".into()], ..Default::default() };
        for (dir, want) in [(Direction::Backward, [573, 323]), (Direction::Forward, [73, 323])] {
            let (rows, stats) = store.query_ordered("t1", &q, dir, 2, &mut |_, _| true).unwrap();
            assert_eq!(rows.iter().map(|(_, e)| (e.t - T_NS) / SEC).collect::<Vec<_>>(), want);
            assert!(rows.iter().all(|(_, e)| e.line.ends_with("needle")), "{rows:?}");
            assert!((28..=60).contains(&stats.blocks_read), "{stats:?}");
        }
    }

    #[test]
    fn ordered_queries_read_only_blocks_that_can_hold_a_result() {
        let q = LogQuery { min_t: T_NS, max_t: T_NS + 1000 * SEC, ..Default::default() };
        let run = |s: &LogsStore, dir: Direction, limit: usize, keep: &mut dyn FnMut(&Labels, &LogEntry) -> bool| {
            let (rows, stats) = s.query_ordered("t1", &q, dir, limit, keep).unwrap();
            (rows.iter().map(|(_, e)| (e.t - T_NS) / SEC).collect::<Vec<i64>>(), stats.blocks_read, rows)
        };
        let all = &mut |_: &Labels, _: &LogEntry| true;

        // The late object holds only old rows: skipped going backward, read alone going forward.
        let store = ordered_store(&(0..50).collect::<Vec<_>>());
        let (_, stats) = store.query_ordered("t1", &q, Direction::Backward, 10, all).unwrap();
        assert_eq!(stats, ScanStats { objects: 4, blocks: 4, blocks_read: 1 });
        let (secs, read, _) = run(&store, Direction::Backward, 10, all);
        assert_eq!((secs, read), ((290..300).rev().collect(), 1));
        let (secs, read, _) = run(&store, Direction::Forward, 10, all);
        assert_eq!((secs, read), ((0..10).collect(), 1));

        // Its newest row beats the tenth newest of c, so it is read; b and a are not.
        let store = ordered_store(&[10, 20, 295]);
        let (secs, read, rows) = run(&store, Direction::Backward, 10, all);
        assert_eq!(secs, [299, 298, 297, 296, 295, 295, 294, 293, 292, 291]);
        assert!(rows.iter().any(|(_, e)| e.line == "late 295"));
        assert_eq!(read, 2);
        let (secs, read, _) = run(&store, Direction::Forward, 10, all);
        assert_eq!(secs, [10, 20, 100, 101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(read, 2);

        // Rejected rows do not count toward the limit, and head rows take part.
        store.append("t1", &[api_rows("head", [500])]);
        let (secs, read, _) = run(&store, Direction::Backward, 3, &mut |_, e| !e.line.starts_with("c "));
        assert_eq!((secs, read), (vec![500, 295, 249], 3));
        // Unbounded returns every row, newest first.
        let (secs, read, _) = run(&store, Direction::Backward, 0, all);
        assert_eq!((secs.len(), secs.windows(2).all(|w| w[0] >= w[1]), read), (304, true, 4));
    }

    #[test]
    fn borrowed_raw_flush_matches_spooled_encoding() {
        let mut streams = Vec::new();
        for stream in 0..3 {
            let mut entries = Vec::new();
            for i in (0..40).rev() {
                let line = if i % 2 == 0 { r#"{"derived":"x","nested":{"v":2}}"#.to_string() } else { format!("row {i} λ") };
                let mut fields = BTreeMap::from([("derived".into(), "x".into()), ("number".into(), i.to_string())]);
                if i % 3 == 0 { fields.insert("_msg".into(), "explicit message field".into()); }
                if i % 4 == 0 { fields.insert("empty".into(), "".into()); }
                entries.push(LogEntry { t: i % 7, line, fields: fields.into() });
            }
            entries.push(entries[0].clone());
            streams.push(StreamData { labels: vec![("host".into(), format!("h{stream}")), ("app".into(), "a".into())], entries });
        }
        streams.push(streams[0].clone());
        let summary: Vec<String> = ["derived", "number", "empty"].map(String::from).into();
        let (borrowed, tokens) = encode_raw(streams.clone(), &summary).unwrap().unwrap();
        let (pending, pending_tokens) = encode_raw_borrowed(streams.iter(), &summary, true).unwrap().unwrap();
        assert_eq!(pending.data, borrowed.data);
        assert_eq!(pending_tokens, tokens);
        let spooled = encode_raw_via_spool(&streams).unwrap().unwrap();
        assert_eq!((borrowed.min_t, borrowed.max_t), (spooled.min_t, spooled.max_t));
        assert_eq!(borrowed.data, spooled.data);
        assert_eq!(NativeView::whole(borrowed.data.clone()).unwrap().logical_field_names().unwrap().unwrap(),
            ["_msg", "derived", "empty", "number"]);
        let codec = LogsCodec { summary_fields: summary, ..LogsCodec::default() };
        assert!(tokens.len() > 40, "{}", tokens.len());
        assert_eq!(tokens, codec.summary_tokens(&borrowed.data));
    }

    #[test]
    fn failed_put_returns_the_encoded_rows_to_the_head() {
        struct NoPut(Arc<MemBucket>);
        impl ObjectStore for NoPut {
            fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.0.get(k) }
            fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> { self.0.get_range(k, o, n) }
            fn put(&self, _: &str, _: &[u8]) -> Result<(), StoreError> { Err(StoreError::Io("injected".into())) }
            fn list(&self, p: &str) -> Result<Vec<crate::storage::ObjectInfo>, StoreError> { self.0.list(p) }
            fn delete(&self, k: &str) -> Result<(), StoreError> { self.0.delete(k) }
            fn stat(&self, k: &str) -> Result<crate::storage::ObjectInfo, StoreError> { self.0.stat(k) }
        }
        let _small = crate::text::ingest_raw::test_block_bytes(64);
        let store = LogsStore::new(Arc::new(NoPut(MemBucket::new())), EngineConfig::default(), 1 << 20);
        let mut streams = Vec::new();
        for host in ["a", "b"] {
            let entries = (0..9).rev().map(|i| LogEntry {
                t: 1_700_000_000_000_000_000 + i % 4,
                line: if i % 2 == 0 { format!(r#"{{"derived":"{i}"}}"#) } else { format!("row {i}") },
                fields: if i % 3 == 0 { Fields::from([("derived", "other"), ("n", "1")]) } else { Fields::from([("derived", &*i.to_string())]) },
            }).collect();
            streams.push(StreamData { labels: vec![("host".into(), host.into())], entries });
        }
        store.append_owned("t", streams);
        let head = |s: &LogsStore| s.head.lock().unwrap().get("t").map(|th| th.streams.clone()).unwrap_or_default();
        let mut want = head(&store);
        for sd in want.values_mut() { sd.entries.sort_by_key(|e| e.t); }
        assert!(store.flush("t").is_err());
        assert_eq!(head(&store), want, "rows come back in object order, the stream's time order");
    }

    #[test]
    fn multi_block_streams_read_the_same_either_way() {
        // One row per block. The borrowed encoder gives each block only its own fields; the
        // spool gives every block the stream's columns, empty where a block lacks the field.
        let _small = crate::text::ingest_raw::test_block_bytes(1);
        let entries = (0..6).map(|i| {
            let k = if i < 3 { "a" } else { "b" };
            LogEntry { t: i, line: format!("row {i}"), fields: Fields::from([(k, i.to_string())]) }
        }).collect();
        let streams = [StreamData { labels: vec![("host".into(), "h".into())], entries }];
        let objects = [encode_raw(streams.to_vec(), &[]).unwrap().unwrap().0, encode_raw_via_spool(&streams).unwrap().unwrap()];
        assert_ne!(objects[0].data, objects[1].data);
        let queries = [
            LogQuery::default(),
            LogQuery { field_eq: vec![("a".into(), "1".into())], ..Default::default() },
            LogQuery { field_eq: vec![("b".into(), "".into())], ..Default::default() },
            LogQuery { field_num_cmp: vec![("a".into(), NumCmpOp::Lt, 5.0)], ..Default::default() },
            LogQuery { field_num_cmp: vec![("b".into(), NumCmpOp::NotEq, 4.0)], ..Default::default() },
            LogQuery { project: vec!["a".into()], ..Default::default() },
        ];
        let extra = [StreamData { labels: vec![("host".into(), "h".into())],
            entries: vec![LogEntry { t: 9, line: "row 9".into(), fields: Fields::from([("a", "9")]) }] }];
        let extra = encode_raw(extra.to_vec(), &[]).unwrap().unwrap().0;
        let results: Vec<(Vec<_>, Vec<_>)> = objects.iter().map(|o| {
            let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
            store.engine().write_object_raw("t", LEVEL_RAW, &o.data, o.min_t, o.max_t, 0).unwrap();
            let raw = queries.iter().map(|q| store.query("t", q).unwrap()).collect();
            // A second object makes compaction decode and merge instead of skipping a singleton.
            store.engine().write_object_raw("t", LEVEL_RAW, &extra.data, extra.min_t, extra.max_t, 0).unwrap();
            store.maintain("t", 10 * 86_400 * 1_000_000_000).unwrap();
            assert!(store.engine().list_objects("t").unwrap().iter().all(|m| m.level != LEVEL_RAW));
            for object in store.engine().list_objects("t").unwrap() {
                assert_eq!(store.open_object(&object).unwrap().logical_field_names().unwrap().unwrap(), ["a", "b"]);
            }
            (raw, queries.iter().map(|q| store.query("t", q).unwrap()).collect())
        }).collect();
        assert_eq!(results[0], results[1]);
        let rows = |r: &Vec<Vec<StreamData>>| r.iter().map(|r| r.iter().map(|s| s.entries.len()).sum()).collect::<Vec<usize>>();
        assert_eq!(rows(&results[0].0), [6, 1, 0, 3, 2, 6]);
        assert_eq!(rows(&results[0].1), [7, 1, 0, 3, 2, 7]);
    }

    #[test]
    fn structured_ndjson_moves_fields_without_changing_aliases_or_values() {
        let (labels, row) = parse_ndjson_line(r#"{"_time":"2023-11-14T22:13:20.000000001Z","timestamp":0,"_msg":"{\"inside\":7}","message":"ignored","host":"h","env":"prod","x":1.25,"yes":true,"empty":"","nested":{"s":"λ"},"absent":null}"#, 0).unwrap();
        assert_eq!(row.t, 1_700_000_000_000_000_001);
        assert_eq!(row.line, r#"{"inside":7}"#);
        assert_eq!(labels, vec![("env".into(), "prod".into()), ("host".into(), "h".into())]);
        assert_eq!(row.fields, Fields::from([
            ("inside", "7"), ("x", "1.25"), ("yes", "true"),
            ("empty", ""), ("nested.s", "λ"),
        ]));
    }

    #[test]
    fn fast_structured_parse_matches_general_or_declines() {
        // The deepest nesting the general parser accepts, then one level past it.
        let deep = |n| format!(r#"{{"msg":"m","d":{}1{}}}"#, "[".repeat(n), "]".repeat(n));
        let (ok, too_deep) = (deep(62), deep(63));
        let fast = [
            r#"{"_time":"2023-11-14T22:13:20.000000001Z","timestamp":0,"_msg":"{\"inside\":7}","message":"ignored","host":"h","env":"prod","x":1.25,"yes":true,"empty":"","nested":{"s":"λ"},"absent":null}"#,
            r#"{"msg":"m","a":-0,"b":05,"c":1e3,"d":1.0,"e":123456789012345678,"f":-17,"g":0,"h":1.5,"i":-,"j":1234567890123456}"#,
            r#"{"log":"m","created_at":1700000000,"x":true,"y":false}"#,
            r#"{"message":7,"body":"b","line":{"x":1}}"#,
            r#"{ "message" : "m" , "k" : 1 }"#,
            r#"{"message":"m","k\"q":"v"} trailing"#,
            r#"{"msg":"m","service.name":"s","app":"a","stream":{"x":1},"host":[1]}"#,
            r#"{"msg":"m","_time":"bad","t":1.5}"#,
            &ok, &too_deep,
        ];
        for line in fast {
            assert_eq!(parse_structured_fast(line, 0).is_none(), line == too_deep, "{line}");
            assert_eq!(parse_ndjson_line(line, 0), parse_ndjson_general(line, 0), "{line}");
        }
        // The general path keeps a repeated key's last value; the fast path leaves those lines to it.
        for line in [
            r#"{"message":"m","a":1,"a":2}"#, r#"{"message":"m","a":{"b":1},"a":3}"#,
            r#"{"message":"m","a.b":1,"a":{"b":2}}"#, r#"{"message":"m","host":"x","host":"y"}"#,
            r#"{"message":"m","n":[1,2],"n":null}"#, r#"{"message":"m","message":"n"}"#,
            r#"{"message":"m","host":{"a":1},"host":"y"}"#, r#"{"a":1}"#, "{}", "[1]",
        ] {
            assert_eq!(parse_structured_fast(line, 0), None, "{line}");
            assert!(parse_ndjson_line(line, 0).is_some());
        }
    }

    // Planned JSON objects of `day`'s rows in three streams sharing timestamps, so ties span blocks.
    fn word_rows(day: i64) -> Vec<StreamData> {
        const H: i64 = 3_600 * 1_000_000_000;
        let msgs = ["ClickHouse rocks", "clickhouse rocks", "CLICKHOUSE", "clickhousex", "code #_04 deadbeefdeadbeef01", "the end",
            "xClickHouse ClickHouse_x", "éClickHouseé naïve", "Straße cLiCkHoUsE", "STRAßE clickhouse1"];
        ["a", "b", "c"].iter().enumerate().map(|(s, svc)| StreamData {
            labels: vec![("service".into(), svc.to_string())],
            entries: (0..60i64).map(|i| {
                let line = format!(r#"{{"id":"{i}","actor":{{"login":"u{}"}},"msg":"{}"}}"#, i % 17, msgs[(i as usize + s) % msgs.len()].replace('#', &s.to_string()));
                LogEntry { t: T_NS + day * 24 * H + (i / 3) * SEC, line, fields: Fields::default() }
            }).collect(),
        }).collect()
    }

    fn rows_of(streams: Vec<StreamData>) -> Vec<(Labels, i64, String)> {
        streams.into_iter().flat_map(|sd| sd.entries.into_iter().map(move |e| (sd.labels.clone(), e.t, e.line))).collect()
    }

    // Day 0 compacted without a term index, day 1 with, day 2 still raw.
    fn term_index_store() -> (LogsStore, Arc<MemBucket>) {
        const H: i64 = 3_600 * 1_000_000_000;
        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);
        store.set_train_policy(Some(TrainPolicy { min_live_bytes: 1, ..Default::default() }));
        for day in 0..2 {
            store.set_term_index((day == 1).then_some(term_index::OFFSETS_K));
            store.append("t1", &word_rows(day));
            store.flush("t1").unwrap();
            store.maintain("t1", T_NS + day * 24 * H + 4 * H).unwrap();
        }
        store.append("t1", &word_rows(2)[..1]);
        store.flush("t1").unwrap();
        (store, bucket)
    }

    #[test]
    fn word_and_substring_filters_match_a_scan_across_index_kinds() {
        let (store, bucket) = term_index_store();
        let objs = store.engine().list_objects("t1").unwrap();
        let with_terms = |o: &ObjMeta| {
            let data = bucket.get(&o.key).unwrap();
            store_view::inspect(&data).unwrap().sections.iter().any(|s| s.0 == "terms")
        };
        assert_eq!(objs.len(), 3, "{objs:?}");
        assert_eq!(objs.iter().filter(|o| with_terms(o)).count(), 1);
        // The open's tail read starts after the term section and the sections read on demand.
        for o in objs.iter().filter(|o| with_terms(o)) {
            let data = bucket.get(&o.key).unwrap();
            let plan = store_view::open_plan(&data, data.len()).unwrap().unwrap();
            let (_, meta) = store_view::meta_bounds(&data, data.len()).unwrap().unwrap();
            assert!(plan.tail_off > meta);
            assert_eq!(o.idx_len, o.size - plan.tail_off as u64);
            let index = store_view::count_index_range(&data, data.len()).unwrap().unwrap();
            let count_tail = data.len() - index.off;
            assert!(count_tail < store_view::COUNT_TAIL_PROBE);
            assert_eq!(o.count_tail, count_tail as u64);
            let dir_len_at = data.len() - TSLOG_FOOTER_LEN - 4;
            let dir_len = u32::from_le_bytes(data[dir_len_at..dir_len_at + 4].try_into().unwrap()) as usize;
            assert_eq!(index.off + index.len, dir_len_at - dir_len);
        }
        let all = rows_of(store.query("t1", &LogQuery { limit: 0, ..Default::default() }).unwrap());
        assert_eq!(all.len(), 2 * 3 * 60 + 60);
        let scan = |q: &LogQuery| {
            let e = |t: i64, line: &str| LogEntry { t, line: line.into(), fields: Fields::default() };
            let mut want: Vec<_> = all.iter().filter(|r| q.matches_entry(&e(r.1, &r.2))).cloned().collect();
            want.sort();
            want
        };
        let words = ["clickhouse", "CLICKHOUSE", "ClickHouse", "cLiCkHoUsE", "clickhouse_x", "CLICKHOUSE1", "straße", "naïve",
            "0_04", "deadbeefdeadbeef01", "rocks", "absent"];
        for w in words {
            let q = LogQuery { line_words: vec![w.into()], limit: 0, ..Default::default() };
            let (got, stats) = store.query_scan("t1", &q, &[]).unwrap();
            let mut got = rows_of(got);
            got.sort();
            assert_eq!(got, scan(&q), "{w}");
            // Mixed-case rows are among the hits: the case-sensitive index must not have narrowed.
            if w.eq_ignore_ascii_case("clickhouse") {
                assert!(got.iter().any(|r| r.2.contains("ClickHouse")) && got.iter().any(|r| r.2.contains("CLICKHOUSE")));
            }
            // Only `0_04` can be narrowed by the index: day 1 reads only the block holding it.
            if w == "0_04" {
                let q1 = LogQuery { min_t: T_NS + 24 * 3_600 * SEC, max_t: T_NS + 25 * 3_600 * SEC, ..q.clone() };
                let (_, s1) = store.query_scan("t1", &q1, &[]).unwrap();
                assert_eq!((s1.blocks_read, s1.blocks), (1, 3), "{stats:?}");
            }
        }
        // Newest/oldest rows by substrings and caseless words with ties across blocks, with and
        // without leaf scans; several needles share dictionaries.
        let sub = |n: &str| LogQuery { line_contains: vec![n.into()], limit: 0, ..Default::default() };
        let word = |w: &[&str], n: &[&str]| LogQuery { line_words: w.iter().map(|w| w.to_string()).collect(),
            line_contains: n.iter().map(|n| n.to_string()).collect(), limit: 0, ..Default::default() };
        let mut queries: Vec<LogQuery> = ["ickhou", r#""msg":"click"#, "1_04", "the", "u1\"", "absent"].map(sub).into();
        queries.extend(["cLiCkHoUsE", "CLICKHOUSE1"].map(|w| word(&[w], &[])));
        queries.extend([word(&["clickhouse", "rocks"], &[]), word(&["ROCKS"], &["Click"]), word(&["CLICKHOUSE", "ClickHouse_X"], &[])]);
        for q in &queries {
            let needle = format!("{:?} {:?}", q.line_words, q.line_contains);
            let dirs: &[_] = if q.line_words.is_empty() { &[(Direction::Backward, 7), (Direction::Forward, 7), (Direction::Backward, 0)] } else { &[(Direction::Backward, 7), (Direction::Backward, 0)] };
            for &(dir, limit) in dirs {
                let run = |leaf: bool| {
                    store_view::LEAF_SCAN.with(|c| c.set(leaf));
                    let r = store.query_ordered("t1", &q, dir, limit, &mut |_, _| true).unwrap();
                    store_view::LEAF_SCAN.with(|c| c.set(true));
                    r
                };
                let (got, stats) = run(true);
                let (want, want_stats) = run(false);
                assert_eq!(got, want, "{needle} {dir:?} {limit}");
                assert_eq!(stats, want_stats);
                if limit == 0 {
                    let mut got: Vec<_> = got.into_iter().map(|(l, e)| (l, e.t, e.line)).collect();
                    got.sort();
                    assert_eq!(got, scan(&q), "{needle}");
                }
            }
        }
    }

    // Repeated short values and long bodies exercise selective reads across streams.
    fn paged_rows() -> Vec<StreamData> {
        let mix = |x: u64| { let x = (x ^ (x >> 31)).wrapping_mul(0x9e3779b97f4a7c15); x ^ (x >> 29) };
        let user = |k: u64| (0..7).map(|j| format!("{:016x}", mix(k * 31 + j))).collect::<Vec<_>>().join("-") + &format!("-{k}");
        (0..4u64).map(|s| StreamData {
            labels: vec![("service".into(), format!("s{s}"))],
            entries: (0..360u64).map(|i| {
                // Repeated words let compressed predicates reject blocks.
                const WORDS: [&str; 8] = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"];
                let body = match s % 2 == 0 && i < 160 {
                    true => (0..90).map(|j| WORDS[(mix(i * 977 + j) % 8) as usize]).collect::<Vec<_>>().join("-") + &format!("-{i}"),
                    false => String::new(),
                };
                let line = format!(r#"{{"user":"{}","body":"{body}","n":"{}"}}"#, user(s / 2 * 360 + i), i % 7);
                LogEntry { t: T_NS + i as i64 * SEC, line, fields: Fields::default() }
            }).collect(),
        }).collect()
    }

    // Counts ranged reads and their bytes; with `short_from` set, reads from that offset on come
    // back one byte short.
    #[derive(Default)]
    struct Probe { inner: Arc<MemBucket>, reads: std::sync::atomic::AtomicU64, bytes: std::sync::atomic::AtomicU64, short_from: std::sync::atomic::AtomicU64 }
    impl ObjectStore for Probe {
        fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(k) }
        fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> {
            use std::sync::atomic::Ordering::Relaxed;
            let mut b = self.inner.get_range(k, o, n)?;

            if o >= self.short_from.load(Relaxed) { b.pop(); }
            self.reads.fetch_add(1, Relaxed);
            self.bytes.fetch_add(b.len() as u64, Relaxed);
            Ok(b)
        }
        fn put(&self, k: &str, v: &[u8]) -> Result<(), StoreError> { self.inner.put(k, v) }
        fn list(&self, p: &str) -> Result<Vec<crate::storage::ObjectInfo>, StoreError> { self.inner.list(p) }
        fn delete(&self, k: &str) -> Result<(), StoreError> { self.inner.delete(k) }
        fn stat(&self, k: &str) -> Result<crate::storage::ObjectInfo, StoreError> { self.inner.stat(k) }
    }

    fn object(data: &[u8]) -> ObjMeta {
        ObjMeta { key: "object".into(), level: String::new(), min_t: 0, max_t: 0, size: data.len() as u64, idx_len: 0, count_tail: 0,
            bloom: Vec::new(), raw_size: 0 }
    }
    fn exact() -> EngineConfig { EngineConfig { fetch_align_bytes: 0, ..Default::default() } }

    #[test]
    fn a_read_grows_to_the_fetch_alignment_within_the_object_and_the_bytes_not_held() {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
        let data: Vec<_> = (0..200u8).collect();
        probe.put("object", &data).unwrap();
        let om = object(&data);
        let store = LogsStore::new(probe.clone(), EngineConfig { fetch_align_bytes: 64, ..Default::default() }, 1024);
        let read = |off: u64, len: u64| {
            assert_eq!(&store.range(&om, off, len).unwrap()[..], &data[off as usize..(off + len) as usize]);
            (probe.bytes.load(Relaxed), probe.reads.load(Relaxed))
        };
        assert_eq!(read(70, 4), (64, 1), "bytes 64..128");
        assert_eq!(read(100, 28), (64, 1), "held");
        assert_eq!(read(120, 16), (128, 2), "only 128..192: what came before is held");
        assert_eq!(read(196, 2), (136, 3), "192..200: the object ends there");
        store.range_in(&om, 10, 4, NOWHERE).unwrap();
        assert_eq!((probe.bytes.load(Relaxed), probe.reads.load(Relaxed)), (140, 4), "as asked");
        store.range_in(&om, 40, 4, (32, 48)).unwrap();
        assert_eq!((probe.bytes.load(Relaxed), probe.reads.load(Relaxed)), (156, 5), "32..48: no further than allowed");
    }

    #[test]
    fn a_coalesced_read_serves_later_ranges_however_cut_from_the_cache_or_its_holder() {
        use std::sync::atomic::Ordering::Relaxed;
        for capacity in [128, 1] {
            let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
            let data: Vec<_> = (0..32u8).collect();
            probe.put("object", &data).unwrap();
            let om = object(&data);
            let store = LogsStore::new(probe.clone(), exact(), capacity);
            let first = store.fetch_ranges(&om, &[(8, 4), (16, 4)]).unwrap();
            // A caller holding the read (as a view does) needs no room in the cache.
            let (whole, at) = first[0].whole();
            let held = [(8 - at as u64, Piece::from(whole.clone()))];
            let got = store.fetch_bounded(&om, &[(10, 9)], None, &held, ANYWHERE).unwrap();
            assert_eq!((&got[0][..], probe.reads.load(Relaxed)), (&data[10..19], 1));
            let again = store.range(&om, 10, 9).unwrap();
            assert_eq!((&again[..], probe.reads.load(Relaxed)), (&data[10..19], if capacity == 1 { 2 } else { 1 }));
        }
    }

    #[test]
    fn range_reads_fetch_only_the_gap_between_cached_edges() {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
        let data: Vec<_> = (0..64u8).collect();
        probe.put("object", &data).unwrap();
        let om = object(&data);
        let store = LogsStore::new(probe.clone(), exact(), 1024);
        store.fetch_ranges(&om, &[(0, 4), (12, 4)]).unwrap();
        store.fetch_ranges(&om, &[(32, 4), (44, 4)]).unwrap();
        let got = store.fetch_ranges(&om, &[(8, 32)]).unwrap();
        assert_eq!(&got[0][..], &data[8..40]);
        assert_eq!((probe.bytes.load(Relaxed), probe.reads.load(Relaxed)), (16 + 16 + 16, 3));
    }

    #[test]
    fn field_ranges_join_adjacent_cache_pages_and_skip_unrequested_pages() {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
        let data: Vec<_> = (0..128u8).collect();
        probe.put("object", &data).unwrap();
        let om = object(&data);
        let store = LogsStore::new(probe.clone(), EngineConfig { fetch_gap_bytes: 0, ..exact() }, 1024);
        let ranges = [(3, 2), (29, 2), (64, 2)];
        let pieces = store.fetch_by_unit(&om, &ranges, None, &[], NOWHERE, 16).unwrap();
        for (&(off, len), piece) in ranges.iter().zip(pieces) {
            assert_eq!(&piece[..], &data[off as usize..(off + len) as usize]);
        }
        assert_eq!(probe.reads.load(Relaxed), 2);
        assert_eq!(probe.bytes.load(Relaxed), 30);
    }

    #[test]
    fn a_window_split_at_the_longest_request_leaves_no_sliver_between() {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
        let max = crate::storage::FETCH_MAX_BYTES;
        let data: Vec<_> = (0..max + 4096).map(|i| i as u8).collect();
        probe.put("object", &data).unwrap();
        let om = object(&data);
        let store = LogsStore::new(probe.clone(), exact(), 8 << 20);
        store.fetch_ranges(&om, &[(0, max - 100), (max, 4096)]).unwrap();
        let got = store.range(&om, max - 200, 400).unwrap();
        assert_eq!(&got[..], &data[(max - 200) as usize..(max + 200) as usize]);
        assert_eq!((probe.bytes.load(Relaxed), probe.reads.load(Relaxed)), (max + 4096, 2));
    }

    #[test]
    fn projected_batches_load_their_blocks_in_one_read() {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
        let store = LogsStore::new(probe.clone(), EngineConfig::default(), 64 << 20);
        let rows = |s: u64| StreamData {
            labels: vec![("service".into(), format!("s{s}"))],
            entries: (0..3 * BATCH_ROWS as u64).map(|i| LogEntry { t: T_NS + (i * 4 + s) as i64 * SEC, line: format!("row {i} of {s}"), fields: Fields::default() }).collect(),
        };
        store.append("t1", &[rows(0), rows(1)]);
        store.flush("t1").unwrap();
        store.maintain("t1", T_NS + 24 * 3_600 * SEC).unwrap();
        let mut plan = store.plan_block_reads("t1", &LogQuery { limit: 0, ..Default::default() }, false).unwrap();
        let ids: Vec<usize> = (0..plan.blocks.len()).collect();
        assert!(ids.len() > 1);
        let (before, mut got) = (probe.reads.load(Relaxed), 0);
        store.read_blocks_each(&mut plan, &ids, Some(&|_: &str| false), |_, rows| got += rows.unwrap().len());
        assert_eq!(got, 6 * BATCH_ROWS);
        assert_eq!(probe.reads.load(Relaxed) - before, 1, "every batch's blocks in one read");
    }

    fn check_line_prefetch(probe: &Arc<Probe>, om: &ObjMeta) {
        use std::sync::atomic::Ordering::Relaxed;
        // Each run starts cold: the bytes a decode of two blocks reads, asked ahead or not.
        let read = |ahead: bool| {
            let store = LogsStore::new(probe.clone(), exact(), 64 << 20);
            let mut view = store.open_object(om).unwrap();
            let (blocks, start) = ([0, view.blocks.len() - 1], probe.bytes.load(Relaxed));
            let mut asked = 0;
            while ahead {
                view.want_lines(&blocks, &[]).unwrap();
                let want = view.take_missing();
                if want.is_empty() { break; }
                asked += 1;
                for (&(off, _), bytes) in want.iter().zip(store.fetch_ranges(om, &want).unwrap()) {
                    view.put(off, bytes).unwrap();
                }
            }
            store.load_blocks(om, &mut view, &blocks).unwrap();
            let mut rows = 0;
            let view = &view;
            store.with_lazy(om, view, || view.decode(&blocks, |_, r| { rows += r.0.len(); true })).unwrap();
            (rows, probe.bytes.load(Relaxed) - start, asked, view.missed())
        };
        let (rows, bytes, _, _) = read(false);
        // The open brought the directory pages, so one ask is the data they point to; after
        // that a decode lacks nothing.
        assert_eq!(read(true), (rows, bytes, 1, false));
        assert!(rows > 0 && bytes > 0);
    }

    #[test]
    fn zform_pages_read_on_demand_match_whole_reads() {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
        let store = LogsStore::new(probe.clone(), EngineConfig::default(), 64 << 20);
        store.set_train_policy(Some(TrainPolicy { min_live_bytes: 32 << 10, ..Default::default() }));
        let rows = paged_rows();
        let one_body = rows[0].entries[7].line.split("\"body\":\"").nth(1).unwrap()[..32].to_owned();
        store.append("t1", &rows);
        store.flush("t1").unwrap();
        store.maintain("t1", T_NS + 24 * 3_600 * SEC).unwrap();
        let objs = store.engine().list_objects("t1").unwrap();
        assert_eq!(objs.len(), 1);
        let (om, data) = (&objs[0], probe.inner.get(&objs[0].key).unwrap());
        check_line_prefetch(&probe, om);
        let plan = store_view::open_plan(&data, data.len()).unwrap().unwrap();
        let message_bytes = crate::text::TslogObject::open(&data, &mut crate::text::BlockDecoder::new()).unwrap()
            .lines.as_ref().unwrap().file.data_len();

        // Whole and on-demand reads give the same rows, from needles hitting many pages, one, or none.
        let sub = |n: &str| LogQuery { line_contains: vec![n.into()], limit: 0, ..Default::default() };
        let mut queries: Vec<LogQuery> = ["-ab", &one_body, "zzqqxxjjvvkk"].map(sub).into();
        queries.push(LogQuery { field_eq: vec![("n".into(), "3".into())], limit: 0, ..Default::default() });
        // Each on-demand run starts cold, so every page it reads is fetched.
        let opened = |planned: bool, f: &dyn Fn(&LogsStore) -> Result<Vec<(Labels, LogEntry)>, StoreError>| {
            let store = LogsStore::new(probe.clone(), EngineConfig::default(), 64 << 20);
            store.set_whole_open(!planned);
            f(&store).unwrap()
        };
        for (i, q) in queries.iter().enumerate() {
            for limit in [0, 5].into_iter().take(1 + (i == 0) as usize) {
                let run = |st: &LogsStore| st.query_ordered("t1", q, Direction::Backward, limit, &mut |_, _| true).map(|r| r.0);
                let got = opened(true, &run);
                assert_eq!(got, opened(false, &run), "{q:?} {limit}");
                assert!(q.line_contains.first().is_some_and(|n| n == "zzqqxxjjvvkk") || !got.is_empty(), "{q:?}");
            }
            if q.field_eq.is_empty() {
                continue;
            }
            let scan = |st: &LogsStore| {
                let mut out = Vec::new();
                st.scan_fields("t1", q, &["user", "n"], &[], &mut |l, t, v| {
                    out.push((l.clone(), LogEntry { t, line: String::from_utf8_lossy(&v.concat()).into(), fields: Fields::default() }));
                    true
                })?;
                Ok(out)
            };
            assert_eq!(opened(true, &scan), opened(false, &scan), "{q:?}");
        }

        // Codec ranges are fetched in batches before emitting matching rows.
        let cold = LogsStore::new(probe.clone(), exact(), 64 << 20);
        let mut view = cold.open_object(om).unwrap();
        let all: Vec<usize> = (0..view.blocks.len()).collect();
        cold.load_blocks(om, &mut view, &all).unwrap();
        let (mut runs, mut rows) = (0, 0);
        cold.with_lazy(om, &view, || {
            (runs, rows) = (runs + 1, 0);
            view.decode_where(&all, &[], &[], &[(b"ab1", false, false)], (i64::MIN, i64::MAX), None, None, |_, r, _| { rows += r.1.len(); true })
        }).unwrap();
        assert!(runs > 1 && runs <= 5 && rows > 0, "{runs} {rows}");

        // An absent needle skips message payloads; a whole open fetches them all.
        let cold_bytes = |planned: bool| {
            // No bystander bytes: requests merge only adjacent ranges.
            let store = LogsStore::new(probe.clone(), EngineConfig { fetch_gap_bytes: 0, ..exact() }, 64 << 20);
            store.set_whole_open(!planned);
            let before = probe.bytes.load(Relaxed);
            assert!(store.query_ordered("t1", &sub("zzqqxxjjvvkk"), Direction::Backward, 0, &mut |_, _| true).unwrap().0.is_empty());
            probe.bytes.load(Relaxed) - before
        };
        let (lazy, eager) = (cold_bytes(true), cold_bytes(false));
        assert!(eager - lazy > message_bytes / 2, "lazy={lazy} eager={eager} message_bytes={message_bytes}");

        // A short read of a page surfaces as an error.
        let store = LogsStore::new(probe.clone(), EngineConfig { fetch_gap_bytes: 0, ..exact() }, 64 << 20);
        let mut bp = store.plan_blocks("t1", &LogQuery { limit: 0, ..Default::default() }).unwrap();
        probe.short_from.store(plan.blocks_end as u64, Relaxed);
        let err = store.read_block(&mut bp, 0).err().expect("expected a truncated codec page");
        assert!(err.contains("bytes"), "{err}");
    }

    const T_NS: i64 = 1_700_000_000_000_000_000; // 2023-11-14T22:13:20Z

    #[test]
    fn normalize_ts_ns_infers_unit_by_magnitude() {
        assert_eq!(normalize_ts_ns(1_700_000_000), T_NS);
        assert_eq!(normalize_ts_ns(1_700_000_000_123), T_NS + 123_000_000);
        assert_eq!(normalize_ts_ns(1_700_000_000_123_456), T_NS + 123_456_000);
        assert_eq!(normalize_ts_ns(T_NS + 7), T_NS + 7);
        assert_eq!(normalize_ts_ns(0), 0);
        assert_eq!(normalize_ts_ns(-1), -1_000_000_000);
        assert_eq!(normalize_ts_ns(i64::MAX), i64::MAX);
        assert_eq!(normalize_ts_ns_f64(1_700_000_000.25), T_NS + 250_000_000);
        assert_eq!(normalize_ts_ns_f64(1.7e12), T_NS);
        assert_eq!(parse_ts_ns("1700000000"), Some(T_NS));
        assert_eq!(parse_ts_ns("1700000000.5"), Some(T_NS + 500_000_000));
        assert_eq!(parse_ts_ns("2023-11-14T22:13:20.123456789Z"), Some(T_NS + 123_456_789));
        assert_eq!(parse_ts_ns("2023-11-14T23:13:20.5+01:00"), Some(T_NS + 500_000_000));
        assert_eq!(parse_ts_ns("yesterday"), None);
        assert_eq!(format_rfc3339_ns(T_NS + 123_456_789), "2023-11-14T22:13:20.123456789Z");
        assert_eq!(format_rfc3339_ns(-1), "1969-12-31T23:59:59.999999999Z");
        assert_eq!(format_rfc3339_ns(951_782_400 * 1_000_000_000), "2000-02-29T00:00:00.000000000Z");
    }

    #[test]
    fn ndjson_ingest_stores_ns_for_every_unit() {
        let nd = br#"{"_time":1700000000,"_msg":"s"}
{"timestamp":1700000000000,"_msg":"ms"}
{"ts":1700000000000000,"_msg":"us"}
{"t":"1700000000000000000","_msg":"ns"}
{"created_at":"2023-11-14T22:13:20Z","_msg":"rfc"}
{"time":1700000000.0,"_msg":"float"}
"#;
        let (streams, n) = LogsStore::parse_ndjson_to_streams(nd).unwrap();
        assert_eq!(n, 6);
        assert!(streams[0].entries.iter().all(|e| e.t == T_NS), "{:?}", streams[0].entries);
    }

    #[test]
    fn append_past_head_flush_bytes_flushes() {
        let row = |i: i64| StreamData {
            labels: vec![("service".into(), "api".into())],
            entries: vec![LogEntry { t: T_NS + i, line: format!("request {} served in 12ms ok", i), fields: Fields::default() }],
        };
        // A row counts its line's capacity; the stream's entry vector takes four slots on the
        // first row and four more on the fifth, so only the fifth append crosses the threshold.
        let line = row(0).entries[0].line.capacity() as u64;
        let head_flush_bytes = 4 * std::mem::size_of::<LogEntry>() as u64 + 4 * line + 1;
        let store = LogsStore::new(MemBucket::new(), EngineConfig { head_flush_bytes, ..Default::default() }, 8 << 20);
        let objects = |s: &LogsStore| {
            s.engine().commit_manifests().unwrap();
            s.engine().list_objects("t").unwrap().len()
        };
        for i in 0..4 {
            store.append_owned("t", vec![row(i)]);
        }
        assert_eq!(objects(&store), 0);
        store.append_owned("t", vec![row(4)]);
        assert_eq!(objects(&store), 1);
        assert!(store.active_head_tenants().is_empty());
        let got = store.query("t", &LogQuery::default()).unwrap();
        assert_eq!(got.iter().map(|s| s.entries.len()).sum::<usize>(), 5);
    }

    #[test]
    fn ndjson_parse_extracts_what_append_would() {
        // A line without a message key is kept whole, so label and time keys also become fields.
        let nd = br#"{"time":1700000000,"service":"api","a":{"b":2},"c":"x"}"#;
        let (streams, _) = LogsStore::parse_ndjson_to_streams(nd).unwrap();
        let e = &streams[0].entries[0];
        let mut want = BTreeMap::new();
        auto_extract_json_fields(&e.line, &mut want);
        assert_eq!(e.fields, want.into());
        assert_eq!(e.fields.get("service"), Some("api"));
    }

    #[test]
    fn maintain_trains_profile_then_retrains_on_drift() {
        const H: i64 = 3_600 * 1_000_000_000;
        let base = 1_700_000_000 * 1_000_000_000 / H * H;
        let rows = |t0: i64, extra: &str| -> Vec<StreamData> {
            let entries = (0..128)
                .map(|i| LogEntry {
                    t: t0 + i as i64 * 1_000_000,
                    line: format!(
                        r#"{{"id":"{i}","type":"{}","actor":{{"id":{},"login":"a{}","url":"https://api/users/a{}"}},"ok":{}{extra}}}"#,
                        ["Push", "Watch", "Fork"][i % 3],
                        i * 31,
                        i % 17,
                        i % 17,
                        i % 2 == 0
                    ),
                    fields: Fields::default(),
                })
                .collect();
            vec![StreamData { labels: vec![("app".into(), "gh".into())], entries }]
        };
        let policy = TrainPolicy { min_live_bytes: 1, ..TrainPolicy::default() };
        let run = |train: bool| {
            let bucket = MemBucket::new();
            let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);
            store.set_train_policy(train.then(|| policy.clone()));
            let all = rows(base, "").remove(0);
            for es in all.entries.chunks(64) {
                store.append("t1", &[StreamData { labels: all.labels.clone(), entries: es.to_vec() }]);
                store.flush("t1").unwrap();
            }
            store.maintain("t1", base + 4 * H).unwrap();
            let objs = store.engine().list_objects("t1").unwrap();
            assert_eq!(objs.len(), 1);
            (bucket, store)
        };
        let (_, automatic) = run(false);
        let (bucket, store) = run(true);
        let q = LogQuery { limit: 0, ..Default::default() };
        let read = |s: &LogsStore| s.query_ordered("t1", &q, Direction::Forward, 0, &mut |_, _| true).unwrap().0;
        assert_eq!(read(&automatic), read(&store));
        let ps = ProfileStore::new(bucket.as_ref(), &store.engine().keys().root);
        let first = ps.load_current("t1").unwrap().expect("trained profile").0;

        // The next hour has a different record grammar, forcing residuals under the JSON model.
        let mut drift = rows(base + H, "");
        for (i, entry) in drift[0].entries.iter_mut().enumerate() {
            entry.line = format!("connection failed peer=host{} retries={i}", i % 17);
        }
        store.append("t1", &drift);
        store.flush("t1").unwrap();
        store.maintain("t1", base + 5 * H).unwrap();
        let second = ps.load_current("t1").unwrap().unwrap().0;
        assert_ne!(second.hash, first.hash);
        assert_eq!(second.at_ms, (base + 5 * H) / 1_000_000);
    }

    #[test]
    fn recent_flushes_merge_into_a_draft_that_reads_alike_until_it_is_idle() {
        const H: i64 = 3_600 * 1_000_000_000;
        let base = T_NS / H * H;
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        store.set_train_policy(Some(TrainPolicy { min_live_bytes: 1, ..TrainPolicy::default() }));
        let entries: Vec<_> = (0..80).map(|i| LogEntry {
            t: base + i,
            line: format!(r#"{{"id":{i},"user":"user{}","path":"/api/v1/items/{}"}}"#, i % 7, i % 13),
            fields: Fields::default(),
        }).collect();
        for rows in entries.chunks(20) {
            store.append("t1", &[StreamData { labels: vec![("app".into(), "web".into())], entries: rows.to_vec() }]);
            store.flush("t1").unwrap();
        }
        let q = LogQuery { limit: 0, ..Default::default() };
        let read = || store.query_ordered("t1", &q, Direction::Forward, 0, &mut |_, _| true).unwrap().0;
        let levels = || store.engine().list_objects("t1").unwrap().into_iter().map(|o| o.level).collect::<Vec<_>>();
        let flushed = read();
        assert_eq!(flushed.len(), entries.len());

        store.maintain("t1", base + H / 6).unwrap();
        assert_eq!(levels(), [LEVEL_DRAFT]);
        assert_eq!(read(), flushed);
        store.maintain("t1", base + 4 * H).unwrap();
        assert_eq!(levels(), [LEVEL_1D]);
        assert_eq!(read(), flushed);
    }

    #[test]
    fn published_zform_profile_drives_server_compaction_and_survives_restart() {
        use crate::text::profile_store::{live_objects, train_and_publish};
        const H: i64 = 3_600 * 1_000_000_000;
        let base = T_NS / H * H;
        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket.clone(), EngineConfig::default(), 8 << 20);
        let entries: Vec<_> = (0..300).map(|i| LogEntry {
            t: base + i,
            line: format!("{{\n\"id\":{i},\"user\":\"user{}\",\"ok\":true\n}}", i % 7),
            fields: Fields::default(),
        }).collect();
        for rows in entries.chunks(150) {
            store.append("t1", &[StreamData { labels: vec![("service".into(), "api".into())], entries: rows.to_vec() }]);
            store.flush("t1").unwrap();
        }
        store.engine().commit_manifests().unwrap();
        let ps = ProfileStore::new(bucket.as_ref(), &store.engine().keys().root);
        let live = live_objects(bucket.as_ref(), &store.engine().keys().root, "t1").unwrap();
        assert_eq!(live.len(), 2);
        let profile = train_and_publish(&ps, "t1", &live, None, 64 << 20, 300, base / 1_000_000).unwrap().unwrap();
        assert_eq!(profile.rows, 300);
        assert!(ps.load_current("t1").unwrap().unwrap().1.starts_with(b"ZFP1"));
        store.maintain("t1", base + 4 * H).unwrap();
        store.engine().commit_manifests().unwrap();
        let objects = store.engine().list_objects("t1").unwrap();
        assert_eq!(objects.len(), 1);
        let data = bucket.get(&objects[0].key).unwrap();
        let mut decoder = crate::text::BlockDecoder::new();
        assert!(crate::text::TslogObject::open(&data, &mut decoder).unwrap().lines.is_some());
        assert_eq!(ps.load_current("t1").unwrap().unwrap().0.hash, profile.hash);

        let restarted = LogsStore::new(bucket, EngineConfig::default(), 8 << 20);
        let query = LogQuery { limit: 0, ..Default::default() };
        let actual = restarted.query_ordered("t1", &query, Direction::Forward, 0, &mut |_, _| true).unwrap().0;
        assert_eq!(actual.iter().map(|(_, e)| (e.t, &e.line)).collect::<Vec<_>>(), entries.iter().map(|e| (e.t, &e.line)).collect::<Vec<_>>());
        let mut projected = Vec::new();
        restarted.scan_fields("t1", &query, &["id", "user"], &[], &mut |_, t, fields| {
            projected.push((t, fields[0].to_vec(), fields[1].to_vec())); true
        }).unwrap();
        projected.sort();
        assert_eq!(projected, (0..300).map(|i| (base + i, i.to_string().into_bytes(), format!("user{}", i % 7).into_bytes())).collect::<Vec<_>>());
    }

    #[test]
    fn zform_aggregate_scans_project_fields_and_preserve_row_semantics() {
        use crate::text::{lines::LineOpts, object_write::*, spool::{RowSpool, Spool}};
        use std::sync::atomic::Ordering::Relaxed;
        let _blocks = crate::text::ingest_raw::test_block_bytes(128 << 10);
        let mut spool = RowSpool::new(Spool::memory());
        let mut expected = Vec::new();
        let mut state = 37u64;
        for i in 0..192 {
            let body: String = (0..4096).map(|_| {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                (b'a' + (state % 26) as u8) as char
            }).collect();
            let optional = ["null", "\"\"", "false", "1.5", "\"a\\\"b\"", "[]"][i % 6];
            let mut line = format!(r#"{{"id":{i},"actor":{{"name":"user{}"}},"optional":{optional},"_msg":"field-msg","body":"{body}"}}"#, i % 7);
            if i == 191 { line = format!(" {line} "); } // One mixed block must keep the row fallback.
            let mut fields = BTreeMap::new();
            auto_extract_json_fields(&line, &mut fields);
            if i % 11 == 0 { fields.insert("actor.name".into(), "override".into()); }
            if i % 17 == 0 { fields.remove("actor.name"); }
            if i % 19 == 0 { fields.insert("_msg".into(), "overridden-msg".into()); }
            let entry = LogEntry { t: T_NS + i as i64, line, fields: fields.into_iter().collect() };
            let mut stored = Vec::new();
            stored_fields(&entry, &mut BTreeMap::new(), &mut stored);
            spool.push(&[("service", "api")], entry.t, entry.line.as_bytes(), &stored).unwrap();
            expected.push(entry);
        }
        let (bytes, _, _, lo, hi, _, _) = encode_spooled_object(spool, Vec::new(), "", true,
            None, RowOrder::Time, &FieldHints::default(), 1, &LineOpts::default()).unwrap();
        let open = || {
            let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
            let store = LogsStore::new(probe.clone(), EngineConfig { fetch_gap_bytes: 0, ..exact() }, 8 << 20);
            let object = store.engine.stage_object("t1", LEVEL_RAW, &bytes, lo, hi, 0, &HashSet::new()).unwrap();
            let plan = store_view::open_plan(&bytes, bytes.len()).unwrap().unwrap();
            assert_eq!(object.idx_len, (bytes.len() - plan.tail_off) as u64);
            store.engine.publish_object("t1", object);
            (store, probe)
        };
        let all = LogQuery { limit: 0, ..Default::default() };
        let fields = ["actor.name", "id", "optional"];
        let values = |e: &LogEntry| (e.t, fields.iter().map(|k| e.fields.get(k).unwrap_or_default().as_bytes().to_vec()).collect::<Vec<_>>());
        let (baseline, full_probe) = open();
        let full = baseline.query_ordered("t1", &all, Direction::Forward, 0, &mut |_, _| true).unwrap().0;
        assert_eq!(full.iter().map(|(_, e)| values(e)).collect::<Vec<_>>(), expected.iter().map(values).collect::<Vec<_>>());
        let full_bytes = full_probe.bytes.load(Relaxed);
        let expected: Vec<_> = full.into_iter().map(|(_, e)| e).collect();

        let (store, probe) = open();
        let queries = [
            all.clone(),
            LogQuery { min_t: T_NS + 31, max_t: T_NS + 77, ..all.clone() },
            LogQuery { field_eq: vec![("actor.name".into(), "user3".into())], ..all.clone() },
            LogQuery { field_num_cmp: vec![("id".into(), NumCmpOp::Gte, 140.)], ..all.clone() },
            LogQuery { field_eq: vec![("optional".into(), "".into())], ..all.clone() },
            LogQuery { field_eq: vec![("optional".into(), "false".into())], ..all.clone() },
            LogQuery { field_eq: vec![("_msg".into(), "overridden-msg".into())], ..all.clone() },
        ];
        let mut projected_bytes = 0;
        for (i, q) in queries.iter().enumerate() {
            let mut got = Vec::new();
            store.scan_fields("t1", q, &fields, &[], &mut |_, t, v| {
                got.push((t, v.iter().map(|v| v.to_vec()).collect::<Vec<_>>())); true
            }).unwrap();
            got.sort();
            assert_eq!(got, expected.iter().filter(|e| q.matches_entry(e)).map(values).collect::<Vec<_>>(), "{q:?}");
            if i == 0 { projected_bytes = probe.bytes.load(Relaxed); }
        }
        eprintln!("aggregate range bytes: projection={projected_bytes}, full_rows={full_bytes}, object={}", bytes.len());
        assert!(projected_bytes * 2 < full_bytes, "projection {projected_bytes}, full rows {full_bytes}");

        // The IN field is not an output field; it still participates in projection and filtering.
        for q in [all.clone(), LogQuery { line_contains: vec!["field-msg".into()], ..all.clone() }] {
            let mut got = Vec::new();
            store.scan_fields_line_eq("t1", &q, None, &["id"], Some(("actor.name", &["user3", "override"])), &mut |_, t, v| {
                got.push((t, v[0].to_vec())); true
            }).unwrap();
            got.sort();
            assert_eq!(got, expected.iter().filter(|e| q.matches_entry(e) && matches!(e.fields.get("actor.name"), Some("user3" | "override")))
                .map(|e| (e.t, e.fields.get("id").unwrap().as_bytes().to_vec())).collect::<Vec<_>>());
        }

        let before = probe.bytes.load(Relaxed);
        let mut count = 0;
        store.scan_fields("t1", &all, &fields, &[], &mut |_, _, _| { count += 1; count < 3 }).unwrap();
        assert_eq!(count, 3);
        assert_eq!(probe.bytes.load(Relaxed), before);
    }

    #[test]
    fn zform_objects_support_server_queries_and_projected_fields() {
        use crate::text::{lines::LineOpts, object_write::*, spool::{RowSpool, Spool}};
        let _blocks = crate::text::ingest_raw::test_block_bytes(8 << 10);
        let mut rows = RowSpool::new(Spool::memory());
        rows.field_names = Some(vec!["actor.name".into(), "id".into(), "body".into()]);
        let mut expected = Vec::new();
        for i in 0..96 {
            let body: String = (0..32u64).map(|j| {
                let n = ((i as u64 + 1) * 977 + j).wrapping_mul(0x9e3779b97f4a7c15);
                format!("{:016x}", n ^ (n >> 29))
            }).collect();
            let line = format!(r#"{{"id":{i},"actor":{{"name":"user{}"}},"body":"{body}"}}"#, i % 7);
            rows.push(&[("service", "api")], T_NS + i, line.as_bytes(), &[]).unwrap();
            expected.push((T_NS + i, line));
        }
        let (bytes, _, _, lo, hi, _, _) = encode_spooled_object(rows, Vec::new(), "", true,
            None, RowOrder::Time, &FieldHints::default(), 1, &LineOpts::default()).unwrap();
        // Separate cold readers see the same rows. Combining the blocks lets the
        // store fetch adjacent field ranges together before publishing any group.
        let group = |batch: bool| {
            use std::sync::atomic::Ordering::Relaxed;
            let probe = Arc::new(Probe { inner: MemBucket::new(), short_from: u64::MAX.into(), ..Default::default() });
            let store = LogsStore::new(probe.clone(), exact(), 8 << 20);
            let object = store.engine.stage_object("t1", LEVEL_RAW, &bytes, lo, hi, 0, &HashSet::new()).unwrap();
            store.engine.publish_object("t1", object);
            let mut plan = store.plan_blocks("t1", &LogQuery::default()).unwrap();
            let ids: Vec<_> = (0..plan.blocks.len()).collect();
            assert!(ids.len() > 2);
            let (om, view) = plan.objects[0].as_mut().unwrap();
            store.load_blocks(om, view.as_mut().unwrap(), &ids).unwrap();
            let before = probe.reads.load(Relaxed);
            let mut values = Vec::new();
            for chunk in ids.chunks(if batch { ids.len() } else { 1 }) {
                let rest = store.read_single_field_each(&mut plan, chunk, &|k| k == "actor.name", |_, ts, arena, spans| {
                    values.extend(ts.iter().zip(spans).map(|(&t, &(a, b))| (t, arena[a as usize..b as usize].to_vec())));
                });
                assert!(rest.is_empty());
            }
            assert_eq!(values, (0..96).map(|i| (T_NS + i, format!(r#""user{}""#, i % 7).into_bytes())).collect::<Vec<_>>());
            probe.reads.load(Relaxed) - before
        };
        let (batched, individual) = (group(true), group(false));
        assert!(batched < individual, "{batched} ranged reads in a batch, {individual} individually");

        let bucket = MemBucket::new();
        let store = LogsStore::new(bucket, EngineConfig { fetch_gap_bytes: 0, ..Default::default() }, 8 << 20);
        let object = store.engine.stage_object("t1", LEVEL_RAW, &bytes, lo, hi, 0, &HashSet::new()).unwrap();
        store.engine.publish_object("t1", object);

        let query = LogQuery { line_contains: vec!["user3".into()], limit: 0, ..Default::default() };
        let (got, _) = store.query_ordered("t1", &query, Direction::Forward, 0, &mut |_, _| true).unwrap();
        assert_eq!(got.into_iter().map(|(_, e)| (e.t, e.line)).collect::<Vec<_>>(),
            expected.iter().enumerate().filter(|(i, _)| i % 7 == 3).map(|(_, e)| e.clone()).collect::<Vec<_>>());

        let mut plan = store.plan_blocks("t1", &LogQuery { limit: 0, ..Default::default() }).unwrap();
        let mut projected = Vec::new();
        for block in 0..plan.blocks.len() {
            projected.extend(store.read_block_fields(&mut plan, block, Some(&["actor.name", "id"])).unwrap());
        }
        assert_eq!(projected.len(), expected.len());
        for (i, row) in projected.iter().enumerate() {
            assert!(row.line.is_empty());
            assert_eq!(row.t, expected[i].0);
            assert_eq!(row.fields.get("actor.name"), Some(format!("user{}", i % 7).as_str()));
            assert_eq!(row.fields.get("id"), Some(i.to_string().as_str()));
        }
    }

    #[test]
    fn projected_fields_match_whole_rows() {
        const H: i64 = 3_600 * 1_000_000_000;
        let base = 1_700_000_000 * 1_000_000_000 / H * H;
        let long = "x".repeat(300);
        let entries: Vec<LogEntry> = (0..1500)
            .map(|i| {
                let line = format!(
                    r#"{{"id":"{i}","type":"{}","n":{},"f":{}.5,"ok":{},"nul":null,"actor":{{"login":"a\"{}","id":{i}}},"text":"{}","u":"\u00e9{}","const":"k","cf":2.5}}"#,
                    ["Push", "Watch", "Fork"][i % 3],
                    i * 31,
                    i % 7,
                    i % 2 == 0,
                    i % 17,
                    if i % 5 == 0 { long.as_str() } else { "short" },
                    i % 3,
                );
                let mut fields = BTreeMap::new();
                match i % 100 {
                    7 => {
                        auto_extract_json_fields(&line, &mut fields);
                        fields.insert("type".into(), "override".into());
                    }
                    13 => drop(fields.insert("level".into(), "warn".into())),
                    _ => {}
                }
                LogEntry { t: base + i as i64 * 1_000_000, line, fields: fields.into() }
            })
            .collect();
        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 8 << 20);
        store.set_train_policy(Some(TrainPolicy { min_live_bytes: 64 << 10, ..TrainPolicy::default() }));
        for es in entries.chunks(750) {
            store.append("t1", &[StreamData { labels: vec![("app".into(), "gh".into())], entries: es.to_vec() }]);
            store.flush("t1").unwrap();
        }
        store.maintain("t1", base + 4 * H).unwrap();

        let q = LogQuery { limit: 0, ..Default::default() };
        let read = |cols: Option<&[&str]>| {
            let mut plan = store.plan_blocks("t1", &q).unwrap();
            (0..plan.blocks.len()).flat_map(|i| store.read_block_fields(&mut plan, i, cols).unwrap()).collect::<Vec<_>>()
        };
        let whole = read(None);
        assert_eq!(whole.len(), 1500);
        let varying = ["actor.id", "actor.login", "f", "n", "ok", "text", "type", "u"];
        // Constants, absent paths, nulls and stored overrides also project without full messages.
        let constants = ["cf", "const", "level", "nope", "nul", "type"];
        for cols in [&varying[..], &constants[..]] {
            let got = read(Some(cols));
            assert_eq!(got.len(), whole.len());
            assert!(got.iter().all(|e| e.line.is_empty()));
            for (g, w) in got.iter().zip(&whole) {
                let want: BTreeMap<_, _> = w.fields.iter().filter(|(k, _)| cols.contains(k)).collect();
                assert_eq!(g.fields.iter().filter(|(k, _)| cols.contains(k)).collect::<BTreeMap<_, _>>(), want);
                assert_eq!(g.t, w.t);
            }
        }
    }
}
