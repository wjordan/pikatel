use super::platform::{cpu_time_sec, peak_rss_bytes};
use super::rows::{IngestOpts, Target, write_manifest};
use super::{ingest_raw, object_write, profile_store, rows, search_ext, term_index, vector_namespace};
use std::{fs, path::Path, time::Instant};

/// `ingest --ndjson`: NDJSON into a fresh store under `logs/{tenant}`, nanosecond timestamps.
pub(super) fn ingest_ndjson_cli(
    input: &Path,
    store_dir: &Path,
    tenant: &str,
    flush_bytes: usize,
    zstd_level: i32,
    word_bloom: bool,
) -> Result<(), String> {
    let (w0, c0) = (Instant::now(), cpu_time_sec());
    if store_dir.exists() {
        fs::remove_dir_all(store_dir).map_err(|e| e.to_string())?;
    }
    let target = Target::Dir(store_dir);
    let opts = IngestOpts { flush_bytes, zstd_level, word_bloom, ..IngestOpts::default() };
    let (owner, unit, prefix) = (opts.owner.clone(), opts.unit, rows::tenant_prefix(&opts.root, tenant));
    let (n, bytes, objs) = rows::ingest_ndjson_path(input, &target, tenant, opts)?;
    write_manifest(&target, &prefix, &owner, &objs, unit)?;
    let stored: u64 = objs.iter().map(|o| o.size).sum();
    println!(
        "ingest {}: {} rows, {} line bytes -> {} raw objects, {} B under {} | wall {:.3}s cpu {:.3}s | peak RSS {:.1} MiB",
        input.display(),
        n,
        bytes,
        objs.len(),
        stored,
        prefix,
        w0.elapsed().as_secs_f64(),
        cpu_time_sec() - c0,
        peak_rss_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

pub fn run_native_cli(args: &[String]) {
    let handled = profile_store::try_run_cli(args)
        .or_else(|| term_index::try_run_cli(args))
        .or_else(|| search_ext::try_run_search_ext_cli(args))
        .or_else(|| vector_namespace::try_run_vector_cli(args));
    if let Some(result) = handled {
        if let Err(e) = result {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
        return;
    }
    let cmd = args.get(1).map(String::as_str).unwrap_or_default();
    if cmd == "ingest" {
        if args.len() < 4 {
            eprintln!(
                "Usage: {} ingest <data_dir> <store_dir> [--flush-mb=N] [--level=N] [--word-bloom] [--tenant=T] [--gharchive]",
                args[0]
            );
            std::process::exit(1);
        }
        let data_dir = Path::new(&args[2]);
        let store_dir = Path::new(&args[3]);
        let mut flush_mb = 64usize;
        let mut zlevel = 3i32;
        let mut word_bloom = false;
        let mut ndjson = true;
        let mut tenant = "default".to_string();
        for arg in &args[4..] {
            if let Some(v) = arg.strip_prefix("--flush-mb=") {
                flush_mb = v.parse().unwrap_or(64);
            } else if let Some(v) = arg.strip_prefix("--level=") {
                zlevel = v.parse().unwrap_or(3);
            } else if arg == "--word-bloom" {
                word_bloom = true;
            } else if arg == "--gharchive" {
                ndjson = false;
            } else if arg == "--ndjson" {
                ndjson = true;
            } else if let Some(v) = arg.strip_prefix("--tenant=") {
                tenant = v.to_string();
            }
        }
        if ndjson {
            if let Err(e) = ingest_ndjson_cli(data_dir, store_dir, &tenant, flush_mb << 20, zlevel, word_bloom) {
                eprintln!("Ingest error: {}", e);
                std::process::exit(1);
            }
            return;
        }
        match ingest_raw::run_stage1_ingest(
            data_dir,
            &tenant,
            store_dir,
            flush_mb << 20,
            zlevel,
            true,
            word_bloom,
        ) {
            Ok(rep) => {
                let raw_gb = (rep.raw_bytes as f64) / 1e9;
                let gz_gb = (rep.gz_bytes as f64) / 1e9;
                let store_mb = (rep.store_bytes as f64) / 1e6;
                let wall_mbs = (rep.raw_bytes as f64 / 1e6) / rep.wall_s;
                let cpu_mbs = (rep.raw_bytes as f64 / 1e6) / rep.cpu_s.max(1e-9);
                let rss_mib = (rep.peak_rss_bytes as f64) / (1024.0 * 1024.0);
                println!(
                    "ingest {}: {} files, {} events, raw {:.2} GB, gzip {:.2} GB",
                    data_dir.display(),
                    rep.files,
                    rep.events,
                    raw_gb,
                    gz_gb
                );
                println!(
                    "ingest: wall {:.3}s cpu {:.3}s: {:.1} MB/s, {:.1} MB per cpu-second | stored raw {} objects {:.2} MB ({} B) | peak RSS {:.1} MiB",
                    rep.wall_s,
                    rep.cpu_s,
                    wall_mbs,
                    cpu_mbs,
                    rep.objects,
                    store_mb,
                    rep.store_bytes,
                    rss_mib
                );
            }
            Err(e) => {
                eprintln!("Ingest error: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }

    if cmd == "compact" {
        if args.len() < 5 {
            eprintln!(
                "Usage: {} compact <raw_store_dir> <out_store_dir> <codec_profile_path|--no-profile> [zstd_level=6] [--term-index[=counts|ranked]] [--cluster=field:NAME[:BUCKET_TICKS]] [--scratch-disk-bytes=N] [--temporary-disk-bytes=N] [--memory-bytes=N] [--compaction-memory-bytes=N] [--scratch-memory-bytes=N]\n  \
                 --term-index          word counts, block lists and row offsets\n  \
                 --term-index=counts   word counts and block lists only, less than half the size\n                 --term-index=ranked   term frequencies and row lengths for BM25 retrieval",
                args[0]
            );
            std::process::exit(1);
        }
        let raw_dir = Path::new(&args[2]);
        let out_dir = Path::new(&args[3]);
        let prof_path = (args[4] != "--no-profile").then(|| Path::new(&args[4]));
        let zlevel: i32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(6);
        let row_order = match args[5..].iter().find_map(|a| a.strip_prefix("--cluster=")) {
            None => object_write::RowOrder::Time,
            Some(v) => object_write::RowOrder::parse(v).unwrap_or_else(|| {
                eprintln!("Unknown --cluster value {:?}", v);
                std::process::exit(1);
            }),
        };
        let mut limits = crate::resources::ResourceLimits::from_flags(|flag| args[5..].iter().find_map(|a| a.strip_prefix(flag)).map(String::from))
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
        // The row spool holds every input row, which outgrows the server's disk defaults.
        let given = |f: &str| args[5..].iter().any(|a| a.starts_with(f));
        if !given("--scratch-disk-bytes") {
            limits.scratch_disk_bytes = u64::MAX;
        }
        if !given("--temporary-disk-bytes") {
            limits.temporary_disk_bytes = u64::MAX;
        }
        let term_index = args[5..].iter().find(|a| a.starts_with("--term-index")).map(|a| {
            if a == "--term-index" { log_object::LogIndexMode::from_flag(None) }
            else if let Some(v) = a.strip_prefix("--term-index=") { log_object::LogIndexMode::from_flag(Some(v)) }
            else { Err(format!("unknown option {a}")) }
        }).transpose().unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        if let Err(e) = super::compaction::compact_store_dir_with_index(raw_dir, out_dir, prof_path, true, term_index, row_order, zlevel, limits) {
            eprintln!("Compact error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if cmd == "ingest-gh-compacted" {
        if args.len() < 5 {
            eprintln!(
                "Usage: {} ingest-gh-compacted <input_gz_dir> <out_store_dir> <codec_profile_path> [zstd_level=6]",
                args[0]
            );
            std::process::exit(1);
        }
        let in_dir = Path::new(&args[2]);
        let out_dir = Path::new(&args[3]);
        let prof_path = Path::new(&args[4]);
        let zlevel: i32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(6);
        if let Err(e) = object_write::ingest_compacted_dir(in_dir, args.iter().find_map(|a| a.strip_prefix("--tenant=")).unwrap_or("default"), out_dir, prof_path, true, zlevel) {
            eprintln!("Compacted ingest error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    eprintln!("Usage: {} <ingest|ingest-gh-compacted|compact|profile|ti-build|ti-count|build-postings|build-vectors|bm25|vector-search|hybrid-search|init-model2vec> [args]", args.first().map_or("pikatel", String::as_str));
    std::process::exit(1);
}
