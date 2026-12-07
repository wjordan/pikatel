//! Store discovery, compaction and publication around the byte encoder.
use std::fs;
use std::path::{Path, PathBuf};

use super::ingest_raw::{
    install_tslog_object,
    ObjectPlacement, WrittenObjMeta,
};
use super::rows::{tenant_prefix, Target, TimeUnit};
use super::spool::{RowSpool, Spool};
use log_object::lines::LineOpts;
use super::{
    decode_block_rows,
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
    /// Logical fields (use `"_msg"` or `""` for the message) to embed as `VEC1` chunk vectors.
    pub vector_fields: Vec<String>,
    pub vector_chunk_chars: u32,
    pub embedder: Option<std::sync::Arc<crate::text::Model2VecWeights>>,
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
            vector_fields: Vec::new(),
            vector_chunk_chars: log_object::vector_index::DEFAULT_CHUNK_CHARS,
            embedder: None,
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
    let mut byov_dim: Option<u16> = None;
    let budget = opts.resources.compaction();
    let src = *src;
    std::thread::scope(|s| -> Result<(), String> {
        let mut record_byov_dim = |dim: u16| -> Result<(), String> {
            if let Some(prev) = byov_dim {
                if prev != dim {
                    return Err(format!(
                        "conflicting BYOV vector dimensions across compaction inputs ({prev} vs {dim})"
                    ));
                }
            } else {
                byov_dim = Some(dim);
            }
            Ok(())
        };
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
            let vec_dir = log_object::store_view::vector_directory_from_bytes(&file_bytes)?;
            let mut carried_indexes: Vec<(String, log_object::vector_index::VectorIndex<'_>)> = Vec::new();
            if !vec_dir.fields.is_empty() {
                let carry_all = vec_dir.model_fingerprint == 0;
                let same_model = opts
                    .embedder
                    .as_ref()
                    .is_some_and(|m| m.fingerprint == vec_dir.model_fingerprint);
                for (fname, range) in &vec_dir.fields {
                    let reembed = same_model
                        && opts.vector_fields.iter().any(|f| {
                            let key = if f == "_msg" { "" } else { f.as_str() };
                            key == fname.as_str()
                        });
                    if carry_all || (same_model && !reembed) {
                        let slice = file_bytes
                            .get(range.offset..range.offset + range.len)
                            .ok_or("vector index slice out of bounds")?;
                        carried_indexes.push((
                            fname.clone(),
                            log_object::vector_index::VectorIndex::open(slice)?,
                        ));
                    }
                }
                if !carried_indexes.is_empty() {
                    record_byov_dim(vec_dir.dim)?;
                }
            }
            let mut vec_chunks_by_row: std::collections::HashMap<usize, Vec<log_object::vector_index::ByovChunk<'_>>> =
                std::collections::HashMap::new();
            for (fname, idx) in &carried_indexes {
                for (row_id, chunk) in idx.iter_chunks(fname.as_str()) {
                    vec_chunks_by_row.entry(row_id).or_default().push(chunk);
                }
            }
            let mut obj = TslogObject::open(&file_bytes, &mut zdec)?;
            let mut obj_row = 0usize;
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
                let byov_col = cols
                    .iter()
                    .position(|(n, _)| n == log_object::vector_index::BYOV_COLUMN);
                let mut fields: Vec<(&str, &[u8])> = Vec::with_capacity(cols.len());
                for i in 0..ts.len() {
                    if legacy_schema {
                        let entry = crate::logs::entry_from_row(ts[i], msgs[i].clone(), &cols, i, None);
                        field_names.extend(entry.fields.iter().map(|(k, _)| k.to_owned()));
                    }
                    let carried_blob = if let Some(ci) = byov_col {
                        if !cols[ci].1[i].is_empty() {
                            record_byov_dim(log_object::vector_index::peek_row_byov_dim(&cols[ci].1[i])?)?;
                        }
                        None
                    } else if let Some(chunks) = vec_chunks_by_row.get(&(obj_row + i)) {
                        Some(log_object::vector_index::encode_row_byov_quantized(
                            vec_dir.dim,
                            chunks,
                        )?)
                    } else {
                        None
                    };
                    if let Some(blob) = &carried_blob {
                        let mut with_byov: Vec<(&str, &[u8])> = Vec::with_capacity(cols.len() + 1);
                        with_byov.extend(cols.iter().map(|(n, v)| (n.as_str(), v[i].as_slice())));
                        with_byov.push((log_object::vector_index::BYOV_COLUMN, blob.as_slice()));
                        rows_out.push(labels, ts[i], &msgs[i], &with_byov)?;
                    } else {
                        fields.clear();
                        fields.extend(cols.iter().map(|(n, v)| (n.as_str(), v[i].as_slice())));
                        rows_out.push(labels, ts[i], &msgs[i], &fields)?;
                    }
                }
                obj_row += ts.len();
                total_rows += ts.len();
            }
        }
        Ok(())
    })?;
    if read.is_empty() { return Ok(None); }

    field_names.remove(log_object::vector_index::BYOV_COLUMN);
    rows_out.field_names = Some(field_names.into_iter().collect());
    let prefix = tenant_prefix(&opts.root, tenant);
    let tmp = dst.temp_path(&prefix, &opts.spool_dir)?;
    let sink = crate::resources::StagingFile::create(&tmp, opts.resources.scratch())
        .map_err(|e| super::spool::io_msg(&format!("{tmp:?}"), e))?;
    let static_active = opts.embedder.is_some() && !opts.vector_fields.is_empty();
    let vector_plan: Option<(u16, &[String], u64, Option<std::sync::Arc<crate::text::Model2VecWeights>>)> =
        if static_active {
            let model = opts.embedder.as_ref().unwrap();
            let dim = u16::try_from(model.dim).map_err(|_| "embedder dimension exceeds u16")?;
            if let Some(bdim) = byov_dim {
                if bdim != dim {
                    return Err(format!(
                        "BYOV vector dimension {bdim} does not match embedder dimension {dim}"
                    ));
                }
            }
            Some((dim, &opts.vector_fields, model.fingerprint, Some(model.clone())))
        } else {
            byov_dim.map(|dim| (dim, &[][..], 0u64, None))
        };
    let vector_add = vector_plan.as_ref().map(|(_, _, _, model_opt)| {
        let model_opt = model_opt.clone();
        move |builder: &mut log_object::vector_index::VectorFieldBuilders,
              rows: &log_object::spool::BlockRows,
              i: usize| {
            crate::logs::index_vector_log_row(builder, model_opt.as_deref(), rows, i)
        }
    });
    let vectors = match (vector_plan, vector_add.as_ref()) {
        (Some((dim, fields, model_fingerprint, _)), Some(add)) => Some(VectorRows {
            budget,
            fields,
            dim,
            chunk_chars: opts.vector_chunk_chars,
            model_fingerprint,
            add,
        }),
        _ => None,
    };
    let indexes = ObjectIndexes {
        terms: opts.term_index.map(|k| (opts.spool_dir.as_path(), Some(opts.resources.scratch().disk.clone()), Some(budget.clone()), k)),
        ranked: opts.ranked_index.then_some(RankedRows { budget, tenant, fields: &opts.ranked_fields, add: crate::logs::index_ranked_log_row }),
        vectors,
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
    .and_then(|(mut sink, _, idx_len, min_t, max_t, summary_bloom, fit)| {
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
                crate::bloom::build_bloom(&tokens, job.bloom_floor_bits), &profile_hash)
                .map(|meta| (meta, fit, count_tail))
        } else {
            install_tslog_object(&at, min_t, max_t, install, idx_len, summary_bloom, &profile_hash)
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
