//! Store discovery, compaction and publication around the byte encoder.
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::ingest_raw::{
    collect_gz_files,
    extract_gh_event, install_tslog_object,
    stream_gzip_lines,
    write_manifest_v3,
    ObjectPlacement, WrittenObjMeta,
};
use super::rows::{discover_manifests, read_manifest, tenant_prefix, Target, TimeUnit};
use super::spool::{RowSpool, Spool};
use log_object::lines::LineOpts;
use super::{
    cpu_time_sec, decode_block_rows, peak_rss_bytes,
    TslogObject, BlockDecoder, xxh64,
};

use super::object_write::*;

#[derive(Clone, Debug)]
pub struct CompactOpts {
    /// Key root above the tenant: objects land under `{root}/{tenant}/{level}/{owner}/`.
    pub root: String,
    pub owner: String,
    pub level: String,
    /// The output object's id; by default a hash of the input keys.
    pub id: Option<u64>,
    /// The inputs' timestamp unit, which the output keeps.
    pub unit: TimeUnit,
    pub zstd_level: i32,
    /// The output is one a later merge replaces: it keeps the lasting format's model and
    /// indexes but spends less on its bytes (no dictionary, `DRAFT_ZSTD_LEVEL`).
    pub draft: bool,
    pub no_text: bool,
    /// Also write a term index of the rows: exact word counts and block lists, plus row offsets
    /// for blocks holding at most K of a word's rows (Some(0): none).
    pub term_index: Option<u32>,
    /// Embed message BM25 postings, including the logical row's field values.
    pub ranked_index: bool,
    pub ranked_fields: Vec<String>,
    pub row_order: RowOrder,
    pub hints: FieldHints,
    /// Where the row spool's (unlinked) temp file goes; keep it off tmpfs for large inputs.
    pub spool_dir: PathBuf,
    pub resources: std::sync::Arc<crate::resources::RuntimeResources>,
}

impl Default for CompactOpts {
    fn default() -> Self {
        CompactOpts {
            root: "logs".into(),
            owner: "w0".into(),
            level: "1d".into(),
            id: None,
            unit: TimeUnit::Nanos,
            zstd_level: 9,
            draft: false,
            no_text: true,
            term_index: None,
            ranked_index: false,
            ranked_fields: Vec::new(),
            row_order: RowOrder::Time,
            hints: FieldHints::default(),
            spool_dir: std::env::temp_dir(),
            resources: crate::resources::RuntimeResources::new(Default::default()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompactReport {
    pub meta: WrittenObjMeta,
    pub count_tail: usize,
    pub rows: usize,
    /// `_msg` rows the profile's plan was tried on and those it left residual.
    pub fit: PlanFit,
    /// The inputs that existed, in order.
    pub read: Vec<String>,
}

/// Merges objects into one object under the supplied profile's codec. Rows spool to a temp
/// file. The optional ranked index accumulates postings under the compaction budget. Stores the profile under
/// `_codec/v1/` but leaves manifest publication to the caller.
pub fn compact(
    tenant: &str,
    src: &Target,
    inputs: &[String],
    profile: Option<&[u8]>,
    dst: &Target,
    opts: &CompactOpts,
) -> Result<CompactReport, String> {
    let inputs: Vec<_> = inputs.iter().map(|key| (key.as_str(), None)).collect();
    compact_inputs(tenant, src, &inputs, profile, dst, opts, None)?.ok_or_else(|| "no compaction input found".into())
}

pub(crate) struct ManifestSummary<'a> {
    pub job: &'a crate::storage::MergeJob<'a>,
    pub fields: &'a [String],
}

/// Inputs fetched ahead of the one being decoded, while the compaction budget has room: a
/// fetch mostly waits on the store, and decoding hides that wait.
const READ_AHEAD: usize = 4;
/// What the lasting level prices column choices at: a draft stops there.
const DRAFT_ZSTD_LEVEL: i32 = 3;

/// Merges `inputs` like [`compact`]. An input of known size that no longer exists is skipped;
/// None when none exists.
pub(crate) fn compact_inputs(
    tenant: &str, src: &Target, inputs: &[(&str, Option<u64>)], profile: Option<&[u8]>,
    dst: &Target, opts: &CompactOpts, manifest: Option<ManifestSummary<'_>>,
) -> Result<Option<CompactReport>, String> {
    let mut tokens = std::collections::HashSet::new();
    let lines = LineOpts { profile: profile.map(<[u8]>::to_vec), draft: opts.draft };
    let profile_hash = profile.map_or_else(String::new, |p| crate::digest::sha256_hex(p));
    let mut zdec = BlockDecoder::new();
    let mut rows_out = RowSpool::new(Spool::bounded(&opts.spool_dir, opts.resources.scratch().clone(), 1 << 20));
    let mut total_rows = 0usize;
    let mut field_names = std::collections::BTreeSet::new();
    let mut read = Vec::with_capacity(inputs.len());
    let budget = opts.resources.compaction();
    let src = *src;
    std::thread::scope(|s| -> Result<(), String> {
        // Later inputs fetched while one decodes, in order, each holding its charge.
        let (mut ahead, mut next) = (std::collections::VecDeque::new(), 1);
        for (i, &(key, size)) in inputs.iter().enumerate() {
            next = next.max(i + 1);
            while next < inputs.len() && next <= i + READ_AHEAD {
                let (key, Some(size)) = inputs[next] else { break };
                let Ok(charge) = budget.reserve(size) else { break };
                ahead.push_back((next, s.spawn(move || src.read_sized(key, size).map(|b| b.map(|b| (b, charge))))));
                next += 1;
            }
            let fetched = match ahead.front() {
                Some((at, _)) if *at == i => ahead.pop_front().unwrap().1.join().map_err(|_| "compaction input read panicked")??,
                _ => match size {
                    Some(size) => {
                        let charge = budget.reserve_reclaiming(size).map_err(|e| format!("resource exhausted: compaction input: {e}"))?;
                        src.read_sized(key, size)?.map(|b| (b, charge))
                    }
                    None => Some(src.get_bounded(key, budget)?),
                },
            };
            // An input already gone was replaced elsewhere; the caller keeps it out of the swap.
            let Some((file_bytes, _input_charge)) = fetched else { continue };
            read.push(key.to_owned());
            let schema = log_object::logical_field_names(&file_bytes)?;
            let legacy_schema = schema.is_none();
            if let Some(names) = schema { field_names.extend(names); }
            let mut obj = TslogObject::open(&file_bytes, &mut zdec)?;
            for b in 0..obj.entries.len() {
                let (ts, msgs, cols) = decode_block_rows(&mut obj, b, None, None, &mut zdec)?;
                let labels = &obj.entries[b].labels;
                if let Some(manifest) = &manifest {
                    tokens.extend(labels.iter().map(|(k, v)| crate::bloom::token_hash(k, v)));
                    for field in manifest.fields {
                        let values = if field == "_msg" { Some(&msgs) } else {
                            cols.iter().find(|(k, _)| k == field).map(|(_, values)| values)
                        };
                        if let Some(values) = values {
                            for v in values.iter().filter(|v| !v.is_empty()) {
                                tokens.insert(crate::bloom::token_hash(field, &String::from_utf8_lossy(v)));
                            }
                        }
                    }
                }
                let mut fields: Vec<(&str, &[u8])> = Vec::with_capacity(cols.len());
                for i in 0..ts.len() {
                    if legacy_schema {
                        let entry = crate::logs::entry_from_row(ts[i], msgs[i].clone(), &cols, i, None);
                        field_names.extend(entry.fields.iter().map(|(k, _)| k.to_owned()));
                    }
                    fields.clear();
                    fields.extend(cols.iter().map(|(n, v)| (n.as_str(), v[i].as_slice())));
                    rows_out.push(labels, ts[i], &msgs[i], &fields)?;
                }
                total_rows += ts.len();
            }
        }
        Ok(())
    })?;
    if read.is_empty() { return Ok(None); }

    rows_out.field_names = Some(field_names.into_iter().collect());
    let prefix = tenant_prefix(&opts.root, tenant);
    let tmp = dst.temp_path(&prefix, &opts.spool_dir)?;
    let sink = crate::resources::StagingFile::create(&tmp, opts.resources.scratch())
        .map_err(|e| super::spool::io_msg(&format!("{tmp:?}"), e))?;
    let indexes = ObjectIndexes {
        terms: opts.term_index.map(|k| (opts.spool_dir.as_path(), Some(opts.resources.scratch().disk.clone()), Some(budget.clone()), k)),
        ranked: opts.ranked_index.then_some(RankedRows { budget, tenant, fields: &opts.ranked_fields, add: crate::logs::index_ranked_log_row }),
    };
    let encoded = encode_spooled_object_with_indexes(
        rows_out,
        sink,
        &profile_hash,
        opts.no_text,
        indexes,
        opts.row_order.clone(),
        &opts.hints,
        if opts.draft { DRAFT_ZSTD_LEVEL } else { opts.zstd_level },
        &lines,
    )
    .and_then(|(mut sink, _, idx_len, min_t, max_t, summary_bloom, routing_summary, fit)| {
        sink.seal().map_err(|e| super::spool::io_msg("object write", e))?;
        if let Some(p) = profile.filter(|_| manifest.is_none()) {
            write_codec_profile(dst, &prefix, p, &profile_hash)?;
        }
        let id = opts.id.unwrap_or_else(|| xxh64(inputs.iter().map(|(key, _)| *key).collect::<Vec<_>>().join("\n").as_bytes()));
        let at = ObjectPlacement { prefix: &prefix, level: &opts.level, owner: &opts.owner, unit: opts.unit, id };
        let install = |key: &str| dst.put_file_bounded(key, &tmp, &opts.resources.scratch().memory);
        if let Some(manifest) = manifest {
            let job = manifest.job;
            let key = job.keys.object_key(tenant, job.level, job.owner, min_t, max_t, job.id);
            let (open_len, count_tail) = staged_open_lengths(&tmp, idx_len)?;
            super::ingest_raw::install_object(&at, key, min_t, max_t, install, open_len,
                crate::bloom::build_bloom(&tokens, job.bloom_floor_bits), routing_summary, &profile_hash)
                .map(|meta| (meta, fit, count_tail))
        } else {
            install_tslog_object(&at, min_t, max_t, install, idx_len, summary_bloom, routing_summary, &profile_hash)
                .map(|meta| (meta, fit, 0))
        }
    });
    if encoded.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    let (meta, fit, count_tail) = encoded?;
    Ok(Some(CompactReport { meta, count_tail, rows: total_rows, fit, read }))
}

/// The manifest records the initial read range, which can differ from the footer's index length.
fn staged_open_lengths(path: &Path, idx_len: usize) -> Result<(usize, usize), String> {
    use std::io::{Read, Seek, SeekFrom};
    use log_object::store_view::{FOOTER_LEN, open_plan};
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let size = usize::try_from(file.metadata().map_err(|e| e.to_string())?.len()).map_err(|e| e.to_string())?;
    let read_tail = |file: &mut fs::File, len: usize| -> Result<Vec<u8>, String> {
        let mut buf = vec![0; len];
        file.seek(SeekFrom::End(-(len as i64))).and_then(|_| file.read_exact(&mut buf)).map_err(|e| e.to_string())?;
        Ok(buf)
    };
    let len = (idx_len + FOOTER_LEN).min(size);
    let tail = read_tail(&mut file, len.min(4096))?;
    let plan = match open_plan(&tail, size)? {
        Some(plan) => plan,
        None => open_plan(&read_tail(&mut file, len)?, size)?.ok_or("missing staged object directory")?,
    };
    Ok((size - plan.tail_off, plan.count_tail))
}

/// The profile under `{prefix}/_codec/v1/{hash}`, and `current` naming it.
/// Stores the profile the compaction used. The `current` pointer belongs to the profile store
/// (`profile_store`), so it is only seeded when the destination has none, as for a fresh CLI store.
fn write_codec_profile(dst: &Target, prefix: &str, profile: &[u8], hash: &str) -> Result<(), String> {
    dst.put(&format!("{prefix}/_codec/v1/{hash}"), profile)?;
    let current_key = format!("{prefix}/_codec/v1/current");
    if dst.get(&current_key).is_ok() {
        return Ok(());
    }
    let current = format!(
        "{{\"hash\":\"{}\",\"at\":{}}}",
        hash,
        super::profile_store::now_ms()
    );
    dst.put(&current_key, current.as_bytes())
}

/// The one tenant prefix and timestamp unit of a store directory, and every object its manifests list.
fn store_inputs(store_dir: &Path) -> Result<(String, TimeUnit, Vec<String>), String> {
    let src = Target::Dir(store_dir);
    let mut found: Option<(String, TimeUnit)> = None;
    let mut keys = Vec::new();
    for (prefix, owner) in discover_manifests(store_dir)? {
        let (objs, unit) = read_manifest(&src, &prefix, &owner)?;
        match &found {
            Some((p, u)) if *p != prefix || *u != unit => {
                return Err(format!("{store_dir:?} mixes {p} and {prefix}, or time units"));
            }
            _ => found = Some((prefix, unit)),
        }
        keys.extend(objs.into_iter().map(|o| o.key));
    }
    let (prefix, unit) = found.ok_or_else(|| format!("no manifests found in {store_dir:?}"))?;
    if keys.is_empty() {
        return Err(format!("no objects found in {:?}", store_dir));
    }
    Ok((prefix, unit, keys))
}

/// `{root}/{tenant}` split at the first `/`.
fn split_prefix(prefix: &str) -> (&str, &str) {
    prefix.split_once('/').unwrap_or(("", prefix))
}

/// CLI compaction: every object in `raw_store_dir` into one `1d` object in a fresh `out_store_dir`.
pub fn compact_store_dir(
    raw_store_dir: &Path,
    out_store_dir: &Path,
    codec_profile_path: Option<&Path>,
    no_text: bool,
    term_index: Option<u32>,
    row_order: RowOrder,
    zstd_level: i32,
    limits: crate::resources::ResourceLimits,
) -> Result<(usize, usize, f64, f64), String> {
    compact_store_dir_with_index(raw_store_dir, out_store_dir, codec_profile_path, no_text,
        term_index.map(log_object::LogIndexMode::Words), row_order, zstd_level, limits)
}

pub fn compact_store_dir_with_index(
    raw_store_dir: &Path,
    out_store_dir: &Path,
    codec_profile_path: Option<&Path>,
    no_text: bool,
    index: Option<log_object::LogIndexMode>,
    row_order: RowOrder,
    zstd_level: i32,
    limits: crate::resources::ResourceLimits,
) -> Result<(usize, usize, f64, f64), String> {
    let t0 = Instant::now();
    let cpu0 = cpu_time_sec();

    let profile = codec_profile_path.map(load_codec_profile).transpose()?;
    let (prefix, unit, inputs) = store_inputs(raw_store_dir)?;
    if out_store_dir.exists() {
        fs::remove_dir_all(out_store_dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(out_store_dir).map_err(|e| e.to_string())?;

    let (root, tenant) = split_prefix(&prefix);
    let opts = CompactOpts {
        root: root.to_string(),
        unit,
        zstd_level,
        no_text,
        term_index: match index { Some(log_object::LogIndexMode::Words(k)) => Some(k), _ => None },
        ranked_index: index == Some(log_object::LogIndexMode::Ranked),
        row_order,
        spool_dir: out_store_dir.to_path_buf(),
        resources: crate::resources::RuntimeResources::new(limits),
        ..CompactOpts::default()
    };
    let dst = Target::Dir(out_store_dir);
    let rep = compact(
        tenant,
        &Target::Dir(raw_store_dir),
        &inputs,
        profile.as_ref().map(|p| p.0.as_slice()),
        &dst,
        &opts,
    )?;
    write_manifest_v3(&dst, &prefix, &opts.owner, std::slice::from_ref(&rep.meta), unit)?;
    let obj_len = rep.meta.size as usize;

    let wall_s = t0.elapsed().as_secs_f64();
    let cpu_s = cpu_time_sec() - cpu0;
    println!(
        "compact: {} input objects ({} events) -> 1 compacted object ({:.2} MB, {} B) | wall {:.3}s cpu {:.3}s | peak RSS {:.1} MiB",
        inputs.len(),
        rep.rows,
        obj_len as f64 / 1e6,
        obj_len,
        wall_s,
        cpu_s,
        peak_rss_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok((rep.rows, obj_len, wall_s, cpu_s))
}

/// GH Archive `*.json.gz` straight to one compacted object, without stage-1 objects.
pub fn ingest_compacted_dir(
    input_dir: &Path,
    tenant: &str,
    out_store_dir: &Path,
    codec_profile_path: &Path,
    no_text: bool,
    zstd_level: i32,
) -> Result<(usize, usize, usize, f64, f64), String> {
    let t0 = Instant::now();
    let cpu0 = cpu_time_sec();

    let (profile, profile_hash) = load_codec_profile(codec_profile_path)?;
    let gz_files = collect_gz_files(input_dir)?;

    let mut rows = RowSpool::new(Spool::memory());
    let mut total_events = 0usize;
    let mut total_raw_bytes = 0usize;

    for gz_path in &gz_files {
        stream_gzip_lines(gz_path, |line| {
            let ev = extract_gh_event(line)
                .ok_or_else(|| format!("failed to parse GH event in {}", gz_path.display()))?;
            let type_str = std::str::from_utf8(ev.event_type).map_err(|e| e.to_string())?;
            let fields: [(&str, &[u8]); 3] = [("actor", ev.actor), ("repo", ev.repo), ("org", ev.org)];
            let n = if ev.org.is_empty() { 2 } else { 3 };
            rows.push(&[("type", type_str)], ev.ts_ms, line, &fields[..n])?;
            total_events += 1;
            total_raw_bytes += line.len();
            Ok(())
        })?;
    }

    let (obj_bytes, idx_len, min_t, max_t, summary_bloom, routing_summary) = encode_object(
        rows, &LineOpts { profile: Some(profile.clone()), ..LineOpts::default() }, &profile_hash, no_text, RowOrder::Time, zstd_level,
    )?;

    if out_store_dir.exists() {
        fs::remove_dir_all(out_store_dir).map_err(|e| e.to_string())?;
    }
    let dst = Target::Dir(out_store_dir);
    let prefix = tenant_prefix("logs", tenant);
    write_codec_profile(&dst, &prefix, &profile, &profile_hash)?;
    let at = ObjectPlacement { prefix: &prefix, level: "1d", owner: "w0", unit: TimeUnit::Millis, id: xxh64(&obj_bytes) };
    let meta = install_tslog_object(
        &at,
        min_t,
        max_t,
        |key| dst.put(key, &obj_bytes).map(|_| obj_bytes.len() as u64),
        idx_len,
        summary_bloom,
        routing_summary,
        &profile_hash,
    )?;
    write_manifest_v3(&dst, &prefix, "w0", &[meta], TimeUnit::Millis)?;

    let wall_s = t0.elapsed().as_secs_f64();
    let cpu_s = cpu_time_sec() - cpu0;
    println!(
        "ingest-planned: {} events ({:.2} GB raw) -> 1 compacted object ({:.2} MB, {} B) | wall {:.3}s cpu {:.3}s ({:.1} MB/s) | peak RSS {:.1} MiB",
        total_events,
        total_raw_bytes as f64 / 1e9,
        obj_bytes.len() as f64 / 1e6,
        obj_bytes.len(),
        wall_s,
        cpu_s,
        (total_raw_bytes as f64 / 1e6) / wall_s,
        peak_rss_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok((total_events, total_raw_bytes, obj_bytes.len(), wall_s, cpu_s))
}

/// Validate profile bytes before encoding; storage names always use their content hash.
pub fn load_codec_profile(path: &Path) -> Result<(Vec<u8>, String), String> {
    let bytes = fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
    zform::Profile::from_bytes(&bytes, &zform::DecodeBudget::default()).map_err(|e| e.to_string())?;
    let hash = crate::digest::sha256_hex(&bytes);
    Ok((bytes, hash))
}
