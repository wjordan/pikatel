//! Engine publication and ingestion adapters for raw text objects.
pub use log_object::ingest_raw::*;
use super::rows::{IngestOpts, RawWriter, Target, TimeUnit};
use log_object::json::day_of_ms;
use std::{collections::HashMap, fs, path::Path, time::Instant};

#[derive(Clone, Debug, PartialEq)]
pub struct WrittenObjMeta {
    /// The object's key in its store.
    pub key: String,
    pub level: String,
    pub owner: String,
    pub min_t: i64,
    pub max_t: i64,
    pub id: u64,
    pub size: u64,
    pub idx_len: usize,
    pub summary_bloom: Vec<u8>,
    pub routing_summary: Vec<u8>,
    pub profile_hash: String,
}

/// `{prefix}/{level}/{owner}/{day}/{min_t}-{max_t}-{id}.tslog`, the key the manifest implies.
pub fn object_key(prefix: &str, level: &str, owner: &str, min_t: i64, max_t: i64, id: u64, unit: TimeUnit) -> String {
    format!("{}/{}/{}/{}/{}-{}-{}.tslog", prefix, level, owner, day_of_ms(unit.to_ms(min_t)), min_t, max_t, id)
}

/// Writes `{prefix}/_manifest/{owner}.json` listing `objs`. Nanosecond stores carry `"tu":"ns"`.
pub fn write_manifest_v3(
    target: &Target,
    prefix: &str,
    owner: &str,
    objs: &[WrittenObjMeta],
    unit: TimeUnit,
) -> Result<(), String> {
    let mut pfx_list: Vec<String> = Vec::new();
    let mut pfx_map: HashMap<String, usize> = HashMap::new();
    let mut blooms_list: Vec<String> = Vec::new();
    let mut blooms_map: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut profs_list: Vec<String> = Vec::new();
    let mut profs_map: HashMap<String, usize> = HashMap::new();

    struct ObjRec {
        p: usize,
        l: String,
        t0: i64,
        t1: i64,
        id: u64,
        s: u64,
        x: usize,
        b: Option<usize>,
        r: String,
        c: usize,
    }
    let mut recs = Vec::with_capacity(objs.len());
    for o in objs {
        let prefix = format!("{}/{}/{}", prefix, o.level, o.owner);
        let p = if let Some(&idx) = pfx_map.get(&prefix) {
            idx
        } else {
            let idx = pfx_list.len();
            pfx_list.push(prefix.clone());
            pfx_map.insert(prefix, idx);
            idx
        };
        let b = if o.summary_bloom.is_empty() {
            None
        } else if let Some(&idx) = blooms_map.get(&o.summary_bloom) {
            Some(idx)
        } else {
            let idx = blooms_list.len();
            blooms_list.push(base64_encode(&o.summary_bloom));
            blooms_map.insert(o.summary_bloom.clone(), idx);
            Some(idx)
        };
        let c = if o.profile_hash.is_empty() {
            0
        } else if let Some(&idx) = profs_map.get(&o.profile_hash) {
            idx
        } else {
            profs_list.push(o.profile_hash.clone());
            let idx = profs_list.len();
            profs_map.insert(o.profile_hash.clone(), idx);
            idx
        };
        let r = if o.routing_summary.is_empty() {
            String::new()
        } else {
            base64_encode(&o.routing_summary)
        };
        recs.push(ObjRec {
            p,
            l: o.level.clone(),
            t0: o.min_t,
            t1: o.max_t,
            id: o.id,
            s: o.size,
            x: o.idx_len,
            b,
            r,
            c,
        });
    }

    let mut json = String::with_capacity(4096);
    json.push_str("{\"v\":3,\"ext\":\".tslog\",");
    if unit == TimeUnit::Nanos {
        json.push_str("\"tu\":\"ns\",");
    }
    json.push_str("\"pfx\":[");
    for (i, p) in pfx_list.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json_quote(&mut json, p);
    }
    json.push_str("],\"blooms\":[");
    for (i, b) in blooms_list.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push('"');
        json.push_str(b);
        json.push('"');
    }
    json.push(']');
    if !profs_list.is_empty() {
        json.push_str(",\"profs\":[");
        for (i, p) in profs_list.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json_quote(&mut json, p);
        }
        json.push(']');
    }
    json.push_str(",\"objs\":[");
    for (i, r) in recs.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push('{');
        let mut first = true;
        let mut comma = |s: &mut String| {
            if !first {
                s.push(',');
            }
            first = false;
        };
        if r.p != 0 {
            comma(&mut json);
            json.push_str(&format!("\"p\":{}", r.p));
        }
        comma(&mut json);
        json.push_str("\"l\":");
        json_quote(&mut json, &r.l);
        comma(&mut json);
        json.push_str(&format!("\"t0\":{},\"t1\":{}", r.t0, r.t1));
        if r.id != 0 {
            comma(&mut json);
            json.push_str(&format!("\"id\":{}", r.id));
        }
        comma(&mut json);
        json.push_str(&format!("\"s\":{}", r.s));
        if r.x != 0 {
            comma(&mut json);
            json.push_str(&format!("\"x\":{}", r.x));
        }
        if let Some(b_idx) = r.b {
            comma(&mut json);
            json.push_str(&format!("\"b\":{}", b_idx));
        }
        if !r.r.is_empty() {
            comma(&mut json);
            json.push_str(&format!("\"r\":\"{}\"", r.r));
        }
        if r.c != 0 {
            comma(&mut json);
            json.push_str(&format!("\"c\":{}", r.c));
        }
        json.push('}');
    }
    json.push_str("]}");

    target.put(&format!("{}/_manifest/{}.json", prefix, owner), json.as_bytes())
}

/// Tenant prefixes and levels are caller-chosen, so quote what `"` or `\` would break.
fn json_quote(out: &mut String, s: &str) {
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

/// Where an object goes and what the manifest says about it.
pub struct ObjectPlacement<'a> {
    pub prefix: &'a str,
    pub level: &'a str,
    pub owner: &'a str,
    pub unit: TimeUnit,
    pub id: u64,
}

/// `install` puts the object's bytes under the key it's given and returns their length.
pub fn install_tslog_object(
    at: &ObjectPlacement,
    min_t: i64,
    max_t: i64,
    install: impl FnOnce(&str) -> Result<u64, String>,
    idx_len: usize,
    summary_bloom: Vec<u8>,
    routing_summary: Vec<u8>,
    profile_hash: &str,
) -> Result<WrittenObjMeta, String> {
    let key = object_key(at.prefix, at.level, at.owner, min_t, max_t, at.id, at.unit);
    install_object(at, key, min_t, max_t, install, idx_len, summary_bloom, routing_summary, profile_hash)
}

pub(crate) fn install_object(
    at: &ObjectPlacement, key: String, min_t: i64, max_t: i64,
    install: impl FnOnce(&str) -> Result<u64, String>,
    idx_len: usize, summary_bloom: Vec<u8>, routing_summary: Vec<u8>, profile_hash: &str,
) -> Result<WrittenObjMeta, String> {
    let size = install(&key).map_err(|e| format!("failed to write {key}: {e}"))?;
    Ok(WrittenObjMeta {
        key,
        level: at.level.to_string(),
        owner: at.owner.to_string(),
        min_t,
        max_t,
        id: at.id,
        size,
        idx_len,
        summary_bloom,
        routing_summary,
        profile_hash: profile_hash.to_string(),
    })
}

// ---- GH Archive adapter -----------------------------------------------------

#[derive(Clone, Debug)]
pub struct IngestReport {
    pub files: usize,
    pub events: u64,
    pub raw_bytes: u64,
    pub gz_bytes: u64,
    pub objects: usize,
    pub store_bytes: u64,
    pub wall_s: f64,
    pub cpu_s: f64,
    pub peak_rss_bytes: u64,
}

/// A GH Archive event as a row: the raw line is the message, `type` the one label, and
/// `actor`/`repo` (always) and `org` (when set) the fields.
pub fn push_gh_event(w: &mut RawWriter, line: &[u8]) -> Result<(), String> {
    let ev = extract_gh_event(line).ok_or("failed to parse GH event")?;
    let type_str = std::str::from_utf8(ev.event_type).map_err(|e| e.to_string())?;
    let fields: [(&str, &[u8]); 3] = [("actor", ev.actor), ("repo", ev.repo), ("org", ev.org)];
    let n = if ev.org.is_empty() { 2 } else { 3 };
    w.push(ev.ts_ms * 1_000_000, &[("type", type_str)], line, &fields[..n])
}

/// GH Archive `*.json.gz` files to raw objects for an explicit tenant, millisecond timestamps, owner `w0`.
pub fn run_stage1_ingest(
    data_dir: &Path,
    tenant: &str,
    store_dir: &Path,
    flush_bytes_limit: usize,
    zstd_level: i32,
    no_text_blooms: bool,
    word_bloom: bool,
) -> Result<IngestReport, String> {
    let files = collect_gz_files(data_dir)?;
    let mut gz_bytes = 0u64;
    for f in &files {
        gz_bytes += fs::metadata(f).map_err(|e| e.to_string())?.len();
    }
    if store_dir.exists() {
        fs::remove_dir_all(store_dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(store_dir).map_err(|e| e.to_string())?;

    let w0 = Instant::now();
    let c0 = super::cpu_time_sec();
    let opts = IngestOpts {
        unit: TimeUnit::Millis,
        flush_bytes: flush_bytes_limit,
        zstd_level,
        no_text_blooms,
        word_bloom,
        ..IngestOpts::default()
    };
    let target = Target::Dir(store_dir);
    let mut w = RawWriter::new(&target, tenant, opts)?;
    let mut events = 0u64;
    let mut raw_bytes = 0u64;
    for f in &files {
        stream_gzip_lines(f, |line| {
            push_gh_event(&mut w, line).map_err(|e| format!("{e} in {}", f.display()))?;
            events += 1;
            raw_bytes += line.len() as u64;
            Ok(())
        })?;
        w.commit()?;
    }
    let written_objs = w.finish()?;
    write_manifest_v3(&target, &format!("logs/{tenant}"), "w0", &written_objs, TimeUnit::Millis)?;

    let wall_s = w0.elapsed().as_secs_f64();
    let cpu_s = super::cpu_time_sec() - c0;
    let store_bytes: u64 = written_objs.iter().map(|o| o.size).sum();
    Ok(IngestReport {
        files: files.len(),
        events,
        raw_bytes,
        gz_bytes,
        objects: written_objs.len(),
        store_bytes,
        wall_s,
        cpu_s,
        peak_rss_bytes: super::peak_rss_bytes(),
    })
}
