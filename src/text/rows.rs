//! Generic log rows through the native object format: stage-1 raw objects (`RawWriter`,
//! `ingest_rows`), planned compaction (`compact`), and a whole-object reader (`read_rows`).
//!
//! A row is a nanosecond timestamp, stream labels, a message and flat fields. In an object the
//! labels are the block's stream labels, the message is column `_msg`, and each field key is a
//! column of that name, as in `LogsStore`. An empty field value reads back as absent.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::ingest_raw::{
    encode_raw_object, install_tslog_object, ObjectPlacement, WrittenObjMeta, BlockEncoder,
};
use super::spool::{RowSpool, Spool};
use super::{base64_decode, decode_block_rows, parse_json_val, JsonVal, TslogObject, BlockDecoder};
use crate::storage::ObjectStore;

pub use super::ingest_raw::write_manifest_v3 as write_manifest;
pub use super::object_write::{compact, CompactOpts, CompactReport, RowOrder};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub ts_ns: i64,
    pub labels: Vec<(String, String)>,
    pub msg: String,
    pub fields: Vec<(String, String)>,
}

impl Row {
    /// A JSON object's members as fields: nested objects flatten to dotted keys, arrays keep their
    /// JSON text, nulls are dropped. Sorted by key.
    pub fn json_fields(obj: &HashMap<String, JsonVal>) -> Vec<(String, String)> {
        fn walk(prefix: &str, obj: &HashMap<String, JsonVal>, out: &mut Vec<(String, String)>) {
            for (k, v) in obj {
                let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                match v {
                    JsonVal::Null => {}
                    JsonVal::Obj(sub) => walk(&key, sub, out),
                    JsonVal::Str(s) => out.push((key, s.clone())),
                    v => {
                        let mut s = String::new();
                        write_json(v, &mut s);
                        out.push((key, s));
                    }
                }
            }
        }
        let mut out = Vec::new();
        walk("", obj, &mut out);
        out.sort();
        out
    }
}

fn write_json(v: &JsonVal, out: &mut String) {
    match v {
        JsonVal::Null => out.push_str("null"),
        JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonVal::Num(i, _, f) if f.fract() == 0.0 && f.abs() < 9.0e15 => out.push_str(&i.to_string()),
        JsonVal::Num(_, _, f) => out.push_str(&f.to_string()),
        JsonVal::Str(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        JsonVal::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(x, out);
            }
            out.push(']');
        }
        JsonVal::Obj(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(&JsonVal::Str(k.clone()), out);
                out.push(':');
                write_json(&o[k], out);
            }
            out.push('}');
        }
    }
}

/// The unit an object's timestamps are stored in. GH Archive stores keep milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeUnit {
    Millis,
    Nanos,
}

impl TimeUnit {
    fn ns_per(self) -> i64 {
        match self {
            TimeUnit::Millis => 1_000_000,
            TimeUnit::Nanos => 1,
        }
    }

    pub fn from_ns(self, t: i64) -> i64 {
        t.div_euclid(self.ns_per())
    }

    pub fn to_ns(self, t: i64) -> i64 {
        t.saturating_mul(self.ns_per())
    }

    pub fn to_ms(self, t: i64) -> i64 {
        match self {
            TimeUnit::Millis => t,
            TimeUnit::Nanos => t.div_euclid(1_000_000),
        }
    }
}

pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    publish_file(path, bytes, false)
}

pub(super) fn write_atomic_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    publish_file(path, bytes, true)
}

fn publish_file(path: &Path, bytes: &[u8], durable: bool) -> std::io::Result<()> {
    use std::{io::Write, sync::atomic::{AtomicU64, Ordering}};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (tmp, mut file) = loop {
        let mut name = path.as_os_str().to_os_string();
        name.push(format!(".{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let tmp = PathBuf::from(name);
        match fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = (|| {
        file.write_all(bytes)?;
        if durable { file.sync_all()?; }
        // Existing readers may still hold a mapping of the old inode.
        fs::rename(&tmp, path)?;
        if durable {
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
            fs::File::open(parent)?.sync_all()?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Where objects are read and written: a local directory, keys as relative paths, or a bucket.
#[derive(Clone, Copy)]
pub enum Target<'a> {
    Dir(&'a Path),
    Bucket(&'a dyn ObjectStore),
}

impl Target<'_> {
    pub fn get(&self, key: &str) -> Result<Vec<u8>, String> {
        match self {
            Target::Dir(d) => fs::read(d.join(key)).map_err(|e| format!("read {key}: {e}")),
            Target::Bucket(b) => b.get(key).map_err(|e| e.to_string()),
        }
    }

    pub(crate) fn get_bounded(&self, key: &str, memory: &std::sync::Arc<crate::resources::Budget>) -> Result<(Vec<u8>, crate::resources::Reservation), String> {
        let size = match self {
            Target::Dir(dir) => fs::metadata(dir.join(key)).map_err(|e| e.to_string())?.len(),
            Target::Bucket(bucket) => bucket.stat(key).map_err(|e| e.to_string())?.size,
        };
        self.read_bounded(key, size, memory)
    }

    pub(crate) fn read_bounded(&self, key: &str, size: u64, memory: &std::sync::Arc<crate::resources::Budget>) -> Result<(Vec<u8>, crate::resources::Reservation), String> {
        let charge = memory.reserve_reclaiming(size).map_err(|e| format!("resource exhausted: compaction input: {e}"))?;
        self.read_sized(key, size)?.map(|bytes| (bytes, charge)).ok_or_else(|| format!("{key} not found"))
    }

    /// The `size` bytes of `key`, or None when it does not exist.
    pub(crate) fn read_sized(&self, key: &str, size: u64) -> Result<Option<Vec<u8>>, String> {
        use std::io::Read;
        let bytes = match self {
            Target::Dir(dir) => {
                let len = usize::try_from(size).map_err(|_| "compaction input size overflow")?;
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(len).map_err(|e| format!("resource exhausted: compaction input: {e}"))?;
                bytes.resize(len, 0);
                match fs::File::open(dir.join(key)).and_then(|mut file| file.read_exact(&mut bytes)) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    r => r.map_err(|e| e.to_string())?,
                }
                bytes
            }
            Target::Bucket(bucket) => match bucket.get_range(key, 0, size) {
                Err(crate::storage::StoreError::NotFound(_)) => return Ok(None),
                r => r.map_err(|e| e.to_string())?,
            },
        };
        if bytes.len() as u64 != size { return Err("compaction input size mismatch".into()); }
        Ok(Some(bytes))
    }

    pub fn put(&self, key: &str, data: &[u8]) -> Result<(), String> {
        match self {
            Target::Dir(d) => {
                let p = d.join(key);
                if let Some(parent) = p.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                write_atomic(&p, data).map_err(|e| format!("write {key}: {e}"))
            }
            Target::Bucket(b) => b.put(key, data).map_err(|e| e.to_string()),
        }
    }

    /// Moves a finished temp file (from `temp_path`) to `key`; returns its length.
    pub fn put_file(&self, key: &str, tmp: &Path) -> Result<u64, String> {
        let len = fs::metadata(tmp).map_err(|e| e.to_string())?.len();
        match self {
            Target::Dir(d) => {
                let p = d.join(key);
                if let Some(parent) = p.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                fs::rename(tmp, &p).map_err(|e| format!("rename to {key}: {e}"))?;
            }
            Target::Bucket(b) => {
                let data = fs::read(tmp).map_err(|e| e.to_string())?;
                b.put(key, &data).map_err(|e| e.to_string())?;
                fs::remove_file(tmp).map_err(|e| e.to_string())?;
            }
        }
        Ok(len)
    }

    pub(crate) fn put_file_bounded(&self, key: &str, tmp: &Path, memory: &std::sync::Arc<crate::resources::Budget>) -> Result<u64, String> {
        match self {
            Target::Dir(_) => self.put_file(key, tmp),
            Target::Bucket(bucket) => {
                let len = fs::metadata(tmp).map_err(|e| e.to_string())?.len();
                bucket.put_file(key, tmp, memory).map_err(|e| e.to_string())?;
                fs::remove_file(tmp).map_err(|e| e.to_string())?;
                Ok(len)
            }
        }
    }

    /// A temp file for an object being written: inside the directory, so `put_file` renames.
    pub fn temp_path(&self, prefix: &str, spool_dir: &Path) -> Result<PathBuf, String> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = match self {
            Target::Dir(d) => d.join(prefix),
            Target::Bucket(_) => spool_dir.to_path_buf(),
        };
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Ok(dir.join(format!(".tslog-out-{}-{n}", std::process::id())))
    }
}

/// `{root}/{tenant}`, or just `tenant` under an empty root.
pub fn tenant_prefix(root: &str, tenant: &str) -> String {
    if root.is_empty() { tenant.to_string() } else { format!("{root}/{tenant}") }
}

#[derive(Clone, Debug)]
pub struct IngestOpts {
    /// Key root above the tenant: objects land under `{root}/{tenant}/raw/{owner}/`.
    pub root: String,
    pub owner: String,
    pub unit: TimeUnit,
    /// Estimated buffered memory that triggers writing an object.
    pub flush_bytes: usize,
    pub zstd_level: i32,
    pub no_text_blooms: bool,
    pub word_bloom: bool,
    /// Seed of the object id sequence.
    pub first_id: u64,
}

impl Default for IngestOpts {
    fn default() -> Self {
        IngestOpts {
            root: "logs".into(),
            owner: "w0".into(),
            unit: TimeUnit::Nanos,
            flush_bytes: 64 << 20,
            zstd_level: 3,
            no_text_blooms: true,
            word_bloom: false,
            first_id: 0x517c_c1b7_2722_0a95,
        }
    }
}

/// Buffers rows by stream and writes a raw object whenever the buffer's estimated memory passes
/// `flush_bytes`. Checked every 4 MiB of rows and at each `commit`.
pub struct RawWriter<'a> {
    target: Target<'a>,
    prefix: String,
    opts: IngestOpts,
    rows: RowSpool,
    zenc: BlockEncoder,
    buffered: usize,
    batch: usize,
    next_id: u64,
    written: Vec<WrittenObjMeta>,
}

impl<'a> RawWriter<'a> {
    pub fn new(target: &Target<'a>, tenant: &str, opts: IngestOpts) -> Result<Self, String> {
        if tenant.is_empty() {
            return Err("empty tenant".into());
        }
        Ok(RawWriter {
            target: *target,
            prefix: tenant_prefix(&opts.root, tenant),
            rows: RowSpool::new(Spool::memory()),
            zenc: BlockEncoder::new(opts.zstd_level),
            buffered: 0,
            batch: 0,
            next_id: opts.first_id,
            written: Vec::new(),
            opts,
        })
    }

    /// Field keys must be unique within the row, non-empty and not `_msg`.
    pub fn push(
        &mut self,
        ts_ns: i64,
        labels: &[(&str, &str)],
        msg: &[u8],
        fields: &[(&str, &[u8])],
    ) -> Result<(), String> {
        if let Some((k, _)) = fields.iter().find(|(k, _)| k.is_empty() || *k == "_msg") {
            return Err(format!("invalid field key {k:?}"));
        }
        let sorted;
        let labels = if labels.windows(2).all(|w| w[0].0 < w[1].0) {
            labels
        } else {
            let mut l = labels.to_vec();
            l.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(b.1)));
            l.dedup_by(|a, b| a.0 == b.0);
            sorted = l;
            &sorted[..]
        };
        let new = self.rows.push(labels, self.opts.unit.from_ns(ts_ns), msg, fields)?;

        // Charge serialized records and Rust row indexes, with slack for Vec growth.
        let record_bytes = 10 + msg.len()
            + fields.iter().map(|(k, v)| 20 + k.len() + v.len()).sum::<usize>();
        let mut admission = 2 * (std::mem::size_of::<super::spool::SpoolRow>() + record_bytes);
        if new {
            admission += std::mem::size_of::<super::spool::SpoolStream>()
                + labels.iter().map(|(k, v)| {
                    std::mem::size_of::<(String, String)>() + 2 * (k.len() + v.len() + 2)
                }).sum::<usize>();
        }
        self.buffered += admission;
        self.batch += admission;
        if self.batch >= (4 << 20) {
            self.commit()?;
        }
        Ok(())
    }

    pub fn push_row(&mut self, row: &Row) -> Result<(), String> {
        let labels: Vec<(&str, &str)> = row.labels.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let fields: Vec<(&str, &[u8])> =
            row.fields.iter().map(|(k, v)| (k.as_str(), v.as_bytes())).collect();
        self.push(row.ts_ns, &labels, row.msg.as_bytes(), &fields)
    }

    /// Ends a batch: writes an object if the buffer is over its limit.
    pub fn commit(&mut self) -> Result<(), String> {
        self.batch = 0;
        if self.buffered >= self.opts.flush_bytes {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        self.buffered = 0;
        let o = &self.opts;
        let Some(obj) = encode_raw_object(&mut self.rows, &mut self.zenc, o.no_text_blooms, o.word_bloom)? else {
            return Ok(());
        };
        self.next_id = self.next_id.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let at = ObjectPlacement { prefix: &self.prefix, level: "raw", owner: &o.owner, unit: o.unit, id: self.next_id };
        let target = self.target;
        let data = &obj.data;
        self.written.push(install_tslog_object(
            &at,
            obj.min_t,
            obj.max_t,
            |key| target.put(key, data).map(|_| data.len() as u64),
            obj.idx_len,
            obj.summary_bloom,
            obj.routing_summary,
            "",
        )?);
        Ok(())
    }

    /// Writes what is buffered; returns every object written. The manifest is the caller's.
    pub fn finish(mut self) -> Result<Vec<WrittenObjMeta>, String> {
        self.flush()?;
        Ok(self.written)
    }
}

/// Stage 1: `rows` into raw objects for `tenant`. Returns the objects; see `write_manifest`.
pub fn ingest_rows(
    tenant: &str,
    rows: impl IntoIterator<Item = Row>,
    target: &Target,
    opts: IngestOpts,
) -> Result<Vec<WrittenObjMeta>, String> {
    let mut w = RawWriter::new(target, tenant, opts)?;
    for r in rows {
        w.push_row(&r)?;
    }
    w.finish()
}

/// Every row of the objects at `keys`, in object, block and row order.
pub fn read_rows(target: &Target, keys: &[String], unit: TimeUnit) -> Result<Vec<Row>, String> {
    let mut out = Vec::new();
    let mut zdec = BlockDecoder::new();
    for key in keys {
        let data = target.get(key)?;
        let mut obj = TslogObject::open(&data, &mut zdec)?;
        for b in 0..obj.entries.len() {
            let (ts, msgs, cols) = decode_block_rows(&mut obj, b, None, None, &mut zdec)?;
            let labels = &obj.entries[b].labels;
            for (i, (t, m)) in ts.into_iter().zip(msgs).enumerate() {
                let fields = cols
                    .iter()
                    .filter(|(_, v)| !v[i].is_empty())
                    .map(|(n, v)| (n.clone(), String::from_utf8_lossy(&v[i]).into_owned()))
                    .collect();
                out.push(Row {
                    ts_ns: unit.to_ns(t),
                    labels: labels.clone(),
                    msg: String::from_utf8(m).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
                    fields,
                });
            }
        }
    }
    Ok(out)
}

/// Every `(prefix, owner)` with a manifest at `{prefix}/_manifest/{owner}.json` under `dir`, up
/// to three prefix components deep, sorted.
pub fn discover_manifests(dir: &Path) -> Result<Vec<(String, String)>, String> {
    fn walk(dir: &Path, rel: &str, depth: usize, out: &mut Vec<(String, String)>) -> Result<(), String> {
        let Ok(rd) = fs::read_dir(dir) else { return Ok(()) };
        for ent in rd {
            let ent = ent.map_err(|e| e.to_string())?;
            if !ent.file_type().map_err(|e| e.to_string())?.is_dir() {
                continue;
            }
            let name = ent.file_name().to_string_lossy().into_owned();
            if name == "_manifest" && !rel.is_empty() {
                for f in fs::read_dir(ent.path()).map_err(|e| e.to_string())? {
                    let f = f.map_err(|e| e.to_string())?.file_name().to_string_lossy().into_owned();
                    if let Some(owner) = f.strip_suffix(".json") {
                        out.push((rel.to_string(), owner.to_string()));
                    }
                }
            } else if depth < 3 && !name.starts_with('.') {
                let sub = if rel.is_empty() { name } else { format!("{rel}/{name}") };
                walk(&ent.path(), &sub, depth + 1, out)?;
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(dir, "", 0, &mut out)?;
    out.sort();
    Ok(out)
}

/// The objects `{prefix}/_manifest/{owner}.json` lists, and their timestamp unit.
pub fn read_manifest(target: &Target, prefix: &str, owner: &str) -> Result<(Vec<WrittenObjMeta>, TimeUnit), String> {
    parse_manifest(&target.get(&format!("{prefix}/_manifest/{owner}.json"))?)
}

pub(crate) fn parse_manifest(data: &[u8]) -> Result<(Vec<WrittenObjMeta>, TimeUnit), String> {
    let mut pos = 0;
    let root = parse_json_val(data, &mut pos)?;
    let doc = root.as_obj().ok_or("manifest is not an object")?;
    let ext = doc.get("ext").and_then(|v| v.as_str()).unwrap_or(".tslog");
    let unit = match doc.get("tu").and_then(|v| v.as_str()) {
        None | Some("ms") => TimeUnit::Millis,
        Some("ns") => TimeUnit::Nanos,
        Some(u) => return Err(format!("unknown manifest time unit {u:?}")),
    };
    let strs = |name: &str| -> Vec<&str> {
        doc.get(name)
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default()
    };
    let (pfx, blooms, profs) = (strs("pfx"), strs("blooms"), strs("profs"));
    let objs = doc.get("objs").and_then(|v| v.as_arr()).ok_or("missing objs")?;
    let mut out = Vec::with_capacity(objs.len());
    for o in objs {
        let m = o.as_obj().ok_or("obj entry not object")?;
        let num = |a: &str, b: &str| m.get(a).or_else(|| m.get(b));
        let level = num("l", "level").and_then(|v| v.as_str()).unwrap_or("raw").to_string();
        let min_t = num("t0", "minT").and_then(|v| v.as_i64()).unwrap_or(0);
        let max_t = num("t1", "maxT").and_then(|v| v.as_i64()).unwrap_or(0);
        let size = num("s", "size").and_then(|v| v.as_u64()).unwrap_or(0);
        let id = m.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let p_idx = m.get("p").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let prefix = pfx.get(p_idx).copied();
        let key = match num("k", "key").and_then(|v| v.as_str()) {
            Some(k) => k.to_string(),
            None => {
                let prefix = prefix.ok_or("pfx index out of bounds")?;
                let day = super::day_of_ms(unit.to_ms(min_t));
                format!("{}/{}/{}-{}-{}{}", prefix, day, min_t, max_t, id, ext)
            }
        };
        let owner = prefix.and_then(|p| p.rsplit('/').next()).unwrap_or("").to_string();
        let idx = |name: &str| m.get(name).and_then(|v| v.as_u64()).map(|i| i as usize);
        out.push(WrittenObjMeta {
            key,
            level,
            owner,
            min_t,
            max_t,
            id,
            size,
            idx_len: idx("x").unwrap_or(0),
            summary_bloom: idx("b").and_then(|i| blooms.get(i)).map(|b| base64_decode(b)).unwrap_or_default(),
            routing_summary: m.get("r").and_then(|v| v.as_str()).map(base64_decode).unwrap_or_default(),
            profile_hash: idx("c")
                .filter(|&c| c > 0)
                .and_then(|c| profs.get(c - 1))
                .map(|s| s.to_string())
                .unwrap_or_default(),
        });
    }
    Ok((out, unit))
}

/// One NDJSON line as `LogsStore` parses it; blank lines are skipped.
fn push_ndjson_line(w: &mut RawWriter, line: &[u8], now_ns: i64) -> Result<bool, String> {
    let line = std::str::from_utf8(line).map_err(|e| e.to_string())?;
    let Some((labels, e)) = crate::logs::parse_ndjson_line(line, now_ns) else {
        return Ok(false);
    };
    let labels: Vec<(&str, &str)> = labels.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let fields: Vec<(&str, &[u8])> = e.fields.iter().map(|(k, v)| (k, v.as_bytes())).collect();
    w.push(e.t, &labels, e.line.as_bytes(), &fields)?;
    Ok(true)
}

/// NDJSON (a file, or every file in a directory; `.gz` inflated) into raw objects, one commit per
/// file. Returns rows, line bytes and the objects; the manifest is the caller's.
pub fn ingest_ndjson_path(
    input: &Path,
    target: &Target,
    tenant: &str,
    opts: IngestOpts,
) -> Result<(u64, u64, Vec<WrittenObjMeta>), String> {
    use std::io::BufRead;
    let files: Vec<PathBuf> = if input.is_dir() {
        let mut v: Vec<PathBuf> = fs::read_dir(input)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .collect();
        v.sort();
        v
    } else {
        vec![input.to_path_buf()]
    };
    let now_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0);
    let mut w = RawWriter::new(target, tenant, opts)?;
    let (mut rows, mut bytes) = (0u64, 0u64);
    for f in &files {
        let mut on_line = |line: &[u8]| -> Result<(), String> {
            // As `parse_ndjson_to_streams`: untimed lines get distinct, ordered nanoseconds.
            rows += push_ndjson_line(&mut w, line, now_ns.saturating_add(rows as i64))? as u64;
            bytes += line.len() as u64;
            Ok(())
        };
        if f.extension().is_some_and(|x| x == "gz") {
            super::ingest_raw::stream_gzip_lines(f, on_line)?;
        } else {
            let file = fs::File::open(f).map_err(|e| format!("{f:?}: {e}"))?;
            let mut r = std::io::BufReader::with_capacity(1 << 20, file);
            let mut buf = Vec::new();
            while r.read_until(b'\n', &mut buf).map_err(|e| e.to_string())? > 0 {
                while matches!(buf.last(), Some(b'\n' | b'\r')) {
                    buf.pop();
                }
                on_line(&buf)?;
                buf.clear();
            }
        }
        w.commit()?;
    }
    Ok((rows, bytes, w.finish()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemBucket;

    const T0: i64 = 1_592_409_600_000_000_000; // 2020-06-17T16:00:00Z

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tslog-rows-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    /// 1k rows over three streams: HDFS-style text lines and JSON lines with nested fields, at
    /// sub-millisecond times, one exact duplicate.
    fn synthetic_rows() -> Vec<Row> {
        let mut rows: Vec<Row> = (0..1000i64)
            .map(|i| {
                let mut labels = vec![("service".to_string(), ["api", "db"][i as usize % 2].to_string())];
                if i % 3 == 0 {
                    labels.insert(0, ("env".to_string(), "prod".to_string()));
                }
                let ts_ns = T0 + i * 1_234_567;
                if i % 2 == 0 {
                    let msg = format!(
                        "081109 2035{:02} {} INFO dfs.DataNode$DataXceiver: Receiving block blk_-{} src: /10.250.19.{}:54106",
                        i % 60, 143 + i % 7, 1608999687919862906i64 - i, i % 250
                    );
                    let fields = vec![("level".to_string(), "INFO".to_string())];
                    Row { ts_ns, labels, msg, fields }
                } else {
                    let msg = format!(
                        r#"{{"http":{{"status":{},"path":"/v1/{}"}},"user":"u{}","tags":["a","b{}"],"ok":{}}}"#,
                        [200, 404, 500][i as usize % 3], i % 13, i % 17, i % 5, i % 4 == 1
                    );
                    let mut pos = 0;
                    let v = parse_json_val(msg.as_bytes(), &mut pos).unwrap();
                    let fields = Row::json_fields(v.as_obj().unwrap());
                    Row { ts_ns, labels, msg, fields }
                }
            })
            .collect();
        rows.push(rows[1].clone());
        rows
    }

    fn sorted(mut rows: Vec<Row>) -> Vec<Row> {
        rows.sort_by(|a, b| (&a.labels, a.ts_ns, &a.msg).cmp(&(&b.labels, b.ts_ns, &b.msg)));
        rows
    }

    fn small_objects() -> IngestOpts {
        IngestOpts { flush_bytes: 64 << 10, zstd_level: 1, ..IngestOpts::default() }
    }

    #[test]
    fn compaction_inputs_share_admission_until_last_reader_releases() {
        let bucket = MemBucket::new();
        let target = Target::Bucket(bucket.as_ref());
        target.put("one", &[1; 100]).unwrap();
        target.put("two", &[2; 100]).unwrap();
        let memory = crate::resources::Budget::new(100);
        let first = target.get_bounded("one", &memory).unwrap();
        assert_eq!(first.0, [1; 100]);
        assert!(target.get_bounded("two", &memory).err().unwrap().starts_with("resource exhausted:"));
        assert_eq!(memory.used(), 100);
        drop(first);
        let second = target.get_bounded("two", &memory).unwrap();
        assert_eq!(second.0, [2; 100]);
        drop(second);
        assert_eq!(memory.used(), 0);
        assert!(target.get_bounded("missing", &memory).is_err());
        assert_eq!(memory.used(), 0);
    }

    #[test]
    fn json_fields_flatten_nested_objects_and_keep_arrays_as_json() {
        let mut pos = 0;
        let v = parse_json_val(br#"{"a":{"b":{"c":1.5}},"t":[1,"x"],"n":null,"s":"q","ok":false}"#, &mut pos).unwrap();
        let got = Row::json_fields(v.as_obj().unwrap());
        let want = [("a.b.c", "1.5"), ("ok", "false"), ("s", "q"), ("t", r#"[1,"x"]"#)];
        assert_eq!(got, want.map(|(k, v)| (k.to_string(), v.to_string())));
    }

    #[test]
    fn generic_rows_round_trip_through_raw_and_compacted_objects() {
        let dir = scratch("roundtrip");
        let (raw, out) = (dir.join("raw"), dir.join("out"));
        let want = sorted(synthetic_rows());
        assert!(want.iter().any(|r| r.fields.iter().any(|(k, _)| k == "http.status")));

        let src = Target::Dir(&raw);
        let mut w = RawWriter::new(&src, "hdfs", small_objects()).unwrap();
        for (i, r) in synthetic_rows().iter().enumerate() {
            w.push_row(r).unwrap();
            if i % 100 == 99 {
                w.commit().unwrap();
            }
        }
        let objs = w.finish().unwrap();
        assert!(objs.len() > 1, "want several raw objects, got {}", objs.len());
        assert!(objs.iter().all(|o| o.key.starts_with("logs/hdfs/raw/w0/20200617/")), "{:?}", objs[0].key);
        write_manifest(&src, "logs/hdfs", "w0", &objs, TimeUnit::Nanos).unwrap();
        let (listed, unit) = read_manifest(&src, "logs/hdfs", "w0").unwrap();
        assert_eq!((listed, unit), (objs.clone(), TimeUnit::Nanos));
        let keys: Vec<String> = objs.iter().map(|o| o.key.clone()).collect();
        assert_eq!(sorted(read_rows(&src, &keys, unit).unwrap()), want);

        // Offline readers discover the same objects through the tenant manifest.
        let metas = super::super::catalog::load_store_objects(&raw, false).unwrap();
        assert_eq!(metas.iter().map(|m| m.key.clone()).collect::<Vec<_>>(), keys);

        let dst = Target::Dir(&out);
        let opts = CompactOpts { unit, spool_dir: dir.clone(), zstd_level: 1, ..CompactOpts::default() };
        let no_input = CompactOpts { resources: crate::resources::RuntimeResources::new(crate::resources::ResourceLimits { compaction_memory_bytes: 1, ..opts.resources.limits() }), ..opts.clone() };
        assert!(compact("hdfs", &src, &keys, None, &dst, &no_input).err().unwrap().starts_with("resource exhausted: compaction input"));
        assert_eq!(no_input.resources.compaction().used(), 0);
        let denied = CompactOpts { resources: crate::resources::RuntimeResources::new(crate::resources::ResourceLimits { scratch_memory_bytes: 0, scratch_disk_bytes: 1, ..opts.resources.limits() }), ..opts.clone() };
        let error = compact("hdfs", &src, &keys, None, &dst, &denied).err().unwrap();
        assert!(error.starts_with("resource exhausted:"), "{error}");
        assert_eq!(denied.resources.scratch().disk.used(), 0);
        // Rows fit in memory, but encoded output must still acquire disk space.
        let no_output = CompactOpts { resources: crate::resources::RuntimeResources::new(crate::resources::ResourceLimits { scratch_memory_bytes: 4 << 20, scratch_disk_bytes: 0, ..opts.resources.limits() }), ..opts.clone() };
        let error = compact("hdfs", &src, &keys, None, &dst, &no_output).err().unwrap();
        assert!(error.starts_with("resource exhausted: staging file"), "{error}");
        assert_eq!(no_output.resources.scratch().disk.used(), 0);
        assert_eq!(no_output.resources.scratch().memory.used(), 0);
        assert_eq!(fs::read_dir(out.join("logs/hdfs")).unwrap().count(), 0);
        let opts = CompactOpts { resources: crate::resources::RuntimeResources::new(crate::resources::ResourceLimits { scratch_memory_bytes: 0, scratch_disk_bytes: 4 << 20, ..opts.resources.limits() }), ..opts };
        let rep = compact("hdfs", &src, &keys, None, &dst, &opts).unwrap();
        assert_eq!(opts.resources.scratch().disk.used(), 0);
        assert_eq!(opts.resources.scratch().memory.used(), 0);
        assert_eq!(rep.rows, want.len());
        assert!(rep.meta.key.starts_with("logs/hdfs/1d/w0/20200617/"), "{}", rep.meta.key);
        // The fixture stores one row twice: raw objects keep both, compaction keeps one.
        let mut once = want.clone();
        once.dedup();
        assert_eq!(once.len() + 1, want.len());
        assert_eq!(sorted(read_rows(&dst, &[rep.meta.key.clone()], unit).unwrap()), once);
        // The compaction's temp files are gone.
        let left: Vec<_> = fs::read_dir(out.join("logs/hdfs")).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, ["1d"]);

        // Inputs of known size are read ahead; one already gone is skipped and left unreported.
        let mut sized: Vec<(&str, Option<u64>)> = keys.iter().map(|k| (k.as_str(), Some(fs::metadata(raw.join(k)).unwrap().len()))).collect();
        let gone = "logs/hdfs/raw/w0/20200617/gone.tslog";
        sized.insert(1, (gone, Some(100)));
        let rep = super::super::compaction::compact_inputs("hdfs", &src, &sized, None, &dst, &opts, None).unwrap().unwrap();
        assert_eq!((rep.rows, &rep.read), (want.len(), &keys));
        assert_eq!(opts.resources.compaction().used(), 0);
        assert!(super::super::compaction::compact_inputs("hdfs", &src, &[(gone, Some(100))], None, &dst, &opts, None).unwrap().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn bucket_targets_and_millisecond_gh_rows_round_trip() {
        let bucket = MemBucket::new();
        let t = Target::Bucket(bucket.as_ref());
        let line = |i: i64, org: &str| {
            format!(
                r#"{{"id":"{i}","type":"{}","actor":{{"id":1,"login":"a{}"}},"repo":{{"id":2,"name":"o/r{}"}},{}"payload":{{}},"created_at":"2020-06-17T16:00:{:02}Z"}}"#,
                ["PushEvent", "WatchEvent"][i as usize % 2], i % 3, i % 4,
                if org.is_empty() { String::new() } else { format!(r#""org":{{"login":"{org}"}},"#) },
                i % 60
            )
        };
        let opts = IngestOpts { unit: TimeUnit::Millis, zstd_level: 1, ..IngestOpts::default() };
        let mut w = RawWriter::new(&t, "gh", opts).unwrap();
        let lines: Vec<String> = (0..50).map(|i| line(i, if i % 5 == 0 { "acme" } else { "" })).collect();
        for l in &lines {
            super::super::ingest_raw::push_gh_event(&mut w, l.as_bytes()).unwrap();
        }
        let objs = w.finish().unwrap();
        assert_eq!(objs.len(), 1);
        assert_eq!(objs[0].min_t, 1_592_409_600_000, "milliseconds stored");

        let opts = CompactOpts { unit: TimeUnit::Millis, zstd_level: 1, ..CompactOpts::default() };
        let keys = [objs[0].key.clone()];
        let rep = compact("gh", &t, &keys, None, &t, &opts).unwrap();
        let got = read_rows(&t, &[rep.meta.key.clone()], TimeUnit::Millis).unwrap();
        assert_eq!(got.len(), 50);
        for r in &got {
            let i: usize = r.msg[7..r.msg.find("\",").unwrap()].parse().unwrap();
            assert_eq!(r.msg, lines[i]);
            assert_eq!(r.labels, [("type".to_string(), ["PushEvent", "WatchEvent"][i % 2].to_string())]);
            assert_eq!(r.ts_ns, T0 + (i as i64 % 60) * 1_000_000_000);
            let mut want = vec![("actor", format!("a{}", i % 3)), ("repo", format!("o/r{}", i % 4))];
            if i % 5 == 0 {
                want.insert(1, ("org", "acme".to_string()));
            }
            let want: Vec<(String, String)> = want.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            assert_eq!(r.fields, want);
        }
    }

    #[test]
    fn writer_rejects_message_named_fields_and_sorts_labels() {
        let bucket = MemBucket::new();
        let t = Target::Bucket(bucket.as_ref());
        let mut w = RawWriter::new(&t, "x", IngestOpts::default()).unwrap();
        assert!(w.push(T0, &[], b"m", &[("_msg", b"v")]).is_err());
        assert!(w.push(T0, &[], b"m", &[("", b"v")]).is_err());
        assert!(w.finish().unwrap().is_empty());
        let s = |v: &str| v.to_string();
        let row = Row { ts_ns: T0, labels: vec![(s("b"), s("2")), (s("a"), s("1")), (s("b"), s("3"))], msg: s("m"), fields: vec![] };
        let objs = ingest_rows("x", [row], &t, IngestOpts::default()).unwrap();
        let rows = read_rows(&t, &[objs[0].key.clone()], TimeUnit::Nanos).unwrap();
        assert_eq!(rows[0].labels, [(s("a"), s("1")), (s("b"), s("2"))]);
    }
}
