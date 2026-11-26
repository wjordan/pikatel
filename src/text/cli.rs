use super::sidecars::postings_sidecar_path;
use log_object::access::QUERY_THREADS;
use super::platform::{cpu_seconds, cpu_time_sec, peak_rss_bytes};
use super::text_search::xxh64;
use super::catalog::{ObjMeta, load_store_objects};
use super::queries::{Q8M_WINDOW, Q8_WINDOW, run_full_decode, run_q1_hourly_bytes, run_q1_term, run_q2_volume, run_q3_watch_repos, run_q4_q5_scan, run_q4n_newest, run_q6_repo_fetch, run_q7_pr_languages, run_q8_time_range};
use super::search_ext::{build_postings_from_existing_object, try_run_search_ext_cli};
use super::rag_sql_server::{try_run_rag_sql_server_cli};
use super::rows::{IngestOpts, Target, write_manifest};
use super::{ingest_raw, object_write, profile_store, rows, term_index};
use std::path::{Path};
use std::time::{Instant};
use std::fs;
use std::sync::atomic::Ordering::Relaxed;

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

// ---- CLI & Benchmark Harness ------------------------------------------------

#[derive(Clone, Debug)]
pub(super) struct RunTiming {
    pub(super) wall_ms: f64,
    pub(super) cpu_s: f64,
    pub(super) answer: String,
    pub(super) rows: u64,
    pub(super) bytes: u64,
}

pub(super) fn measure_run<F>(mut f: F) -> Result<RunTiming, String>
where
    F: FnMut() -> Result<(String, u64, u64), String>,
{
    let c0 = cpu_seconds();
    let t0 = Instant::now();
    let (answer, rows, bytes) = f()?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cpu_s = (cpu_seconds() - c0).max(0.0);
    Ok(RunTiming {
        wall_ms,
        cpu_s,
        answer,
        rows,
        bytes,
    })
}

pub(super) fn run_single_query(
    cmd: &str,
    objs: &[ObjMeta],
    mode: &str,
    needle: Option<&[u8]>,
    limit: usize,
) -> Result<(String, u64, u64), String> {
    let text_needle = needle.unwrap_or(b"clickhouse");
    let text_label = String::from_utf8_lossy(text_needle);
    match cmd {
        "q1" => {
            let n = run_q1_term(objs, "actor", b"Cyan4973")?;
            Ok((format!("{} events for Cyan4973", n), n, 0))
        }
        "q1b" => {
            let n = run_q1_term(objs, "actor", b"dependabot-preview[bot]")?;
            Ok((format!("{} events for dependabot-preview[bot]", n), n, 0))
        }
        "q2" => {
            let (total, buckets) = run_q2_volume(objs)?;
            let b_str: Vec<String> = buckets.iter().map(|x| x.to_string()).collect();
            Ok((
                format!(
                    "{} events in 24 hourly buckets: {}",
                    total,
                    b_str.join(",")
                ),
                total,
                0,
            ))
        }
        "q1-hourly-bytes" => {
            let hrs = run_q1_hourly_bytes(objs)?;
            let tot_r: u64 = hrs.iter().map(|x| x.1).sum();
            let tot_b: u64 = hrs.iter().map(|x| x.2).sum();
            let parts: Vec<String> = hrs
                .iter()
                .map(|(h, c, b)| format!("h{:02}:{}:{}", h, c, b))
                .collect();
            Ok((
                format!("{} rows, {} bytes ({})", tot_r, tot_b, parts.join(" ")),
                tot_r,
                tot_b,
            ))
        }
        "q3" => {
            let (matched, n_objs, top) = run_q3_watch_repos(objs)?;
            let first = top
                .first()
                .map(|(k, v)| format!("{} ({})", k, v))
                .unwrap_or_default();
            Ok((
                format!(
                    "matched {}, objects {}/{} top repo={} of {}",
                    matched,
                    n_objs,
                    n_objs,
                    first,
                    top.len()
                ),
                matched,
                0,
            ))
        }
        "q4" => {
            let selective = mode != "full";
            let paths = objs.iter().map(|o| o.path.as_path());
            let indexed = if selective { term_index::count_word(paths, text_needle)? } else { None };
            let (n, blk, mode) = match indexed {
                Some((n, blk)) => (n, blk, "terms"),
                None => {
                    let (n, blk) = run_q4_q5_scan(objs, text_needle, true, selective)?;
                    (n, blk, mode)
                }
            };
            Ok((
                format!(
                    "{} events contain word \"{}\" (mode={}, blocks={})",
                    n, text_label, mode, blk
                ),
                n,
                0,
            ))
        }
        "q4n" => {
            let (rows, scanned, cands) = run_q4n_newest(objs, text_needle, limit, mode == "full")?;
            let bytes: u64 = rows.iter().map(|r| r.len() as u64).sum();
            let digest = xxh64(&rows.join(&b'\n'));
            Ok((
                format!(
                    "{} events, {} bytes newest rows containing word \"{}\" (blocks scanned={} of {} candidates) digest={:016x}",
                    rows.len(), bytes, text_label, scanned, cands, digest
                ),
                rows.len() as u64,
                bytes,
            ))
        }
        "q5" => {
            let selective = mode != "full";
            let (n, blk) = run_q4_q5_scan(objs, text_needle, false, selective)?;
            Ok((
                format!(
                    "{} events contain \"{}\" (mode={}, blocks={})",
                    n, text_label, mode, blk
                ),
                n,
                0,
            ))
        }
        "q6" => {
            let (ev, by) = run_q6_repo_fetch(objs, b"flutter/flutter")?;
            Ok((
                format!("{} events, {} bytes for repo flutter/flutter", ev, by),
                ev,
                by,
            ))
        }
        "q7" => {
            let path = "$.payload.pull_request.base.repo.language";
            let (matched, n_objs, top) = run_q7_pr_languages(objs, path)?;
            let first = top
                .first()
                .map(|(k, v)| format!("{} ({})", k, v))
                .unwrap_or_default();
            Ok((
                format!(
                    "matched {}, objects {}/{} top {}={} of {}",
                    matched,
                    n_objs,
                    n_objs,
                    path,
                    first,
                    top.len()
                ),
                matched,
                0,
            ))
        }
        "q8" | "q8m" | "q8c" => {
            // Fixed windows in the 2020-06-17 hours 16-17 benchmark, off 10-minute boundaries on purpose.
            let (lo, hi) = if cmd == "q8m" { Q8M_WINDOW } else { Q8_WINDOW };
            let r = run_q8_time_range(objs, lo, hi, cmd != "q8c")?;
            Ok((
                format!(
                    "{} rows, {} bytes in [{},{}) ts_blocks={} inside={} of {}",
                    r.rows, r.bytes, lo, hi, r.ts_blocks, r.inside_blocks, r.total_blocks
                ),
                r.rows,
                r.bytes,
            ))
        }
        "full-decode" => {
            let (rows, bytes, blocks, digest) = run_full_decode(objs)?;
            Ok((
                format!("{rows} rows, {bytes} bytes across {blocks} blocks digest={digest:016x}"),
                rows,
                bytes,
            ))
        }
        _ => Err(format!("unknown command: {}", cmd)),
    }
}

pub fn run_native_cli(args: &[String]) {
    if let Some(res) = profile_store::try_run_cli(args) {
        if let Err(e) = res {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some(res) = term_index::try_run_cli(args) {
        if let Err(e) = res {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(res) = try_run_search_ext_cli(&args) {
        if let Err(e) = res {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(res) = try_run_rag_sql_server_cli(&args) {
        if let Err(e) = res {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <q1|q1b|q2|q1-hourly-bytes|q3|q4|q4n|q5|q6|q7|q8|q8m|q8c|full-decode|bench> <store_or_tslog_path> [--mode=leaf|full] [--needle=TEXT] [--limit=N] [--1d-only] [--runs=N] [--out=results.json]",
            args[0]
        );
        std::process::exit(1);
    }
    let cmd = &args[1];
    if (cmd.starts_with('q') || cmd == "bench") && !args.iter().any(|a| a == "--fixture=gharchive") {
        eprintln!("q1–q8 and bench are the GH Archive fixture harness; pass --fixture=gharchive. Use sql for arbitrary telemetry.");
        std::process::exit(1);
    }
    let path = Path::new(&args[2]);
    let mut mode = "leaf";
    let mut only_1d = false;
    let mut runs = 3usize;
    let mut out_path: Option<String> = None;
    let mut needle: Option<&[u8]> = None;
    let mut limit = 20usize;
    let learn = args[3..].iter().any(|a| a == "--learn");

    for arg in &args[3..] {
        if let Some(m) = arg.strip_prefix("--mode=") {
            mode = m;
        } else if let Some(n) = arg.strip_prefix("--needle=") {
            needle = Some(n.as_bytes());
        } else if arg == "--1d-only" {
            only_1d = true;
        } else if let Some(r) = arg.strip_prefix("--runs=") {
            runs = r.parse().unwrap_or(3);
        } else if let Some(o) = arg.strip_prefix("--out=") {
            out_path = Some(o.to_string());
        } else if let Some(t) = arg.strip_prefix("--threads=") {
            QUERY_THREADS.store(t.parse().unwrap_or(8).max(1), Relaxed);
        } else if let Some(l) = arg.strip_prefix("--limit=") {
            limit = l.parse().unwrap_or(20);
        }
    }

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
                "Usage: {} compact <raw_store_dir> <out_store_dir> <codec_profile_path|--no-profile> [zstd_level=6] [--term-index[=counts]] [--cluster=field:NAME[:BUCKET_TICKS]] [--scratch-disk-bytes=N] [--temporary-disk-bytes=N] [--memory-bytes=N] [--compaction-memory-bytes=N] [--scratch-memory-bytes=N]\n  \
                 --term-index          word counts, block lists and row offsets (q4, fast q4n)\n  \
                 --term-index=counts   word counts and block lists only, less than half the size",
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
        let term_index = match args[5..].iter().find(|a| a.starts_with("--term-index")).map(|a| a.as_str()) {
            None => None,
            Some("--term-index") => Some(term_index::OFFSETS_K),
            Some("--term-index=counts") => Some(0),
            Some(v) => {
                eprintln!("Unknown term index option {v:?}: use --term-index or --term-index=counts");
                std::process::exit(1);
            }
        };
        if let Err(e) = object_write::compact_store_dir(raw_dir, out_dir, prof_path, true, term_index, row_order, zlevel, limits) {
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

    if cmd == "bench" {
        if let Err(e) = run_full_benchmark_suite(out_path.as_deref(), runs) {
            eprintln!("Benchmark error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let objs = match load_store_objects(path, only_1d) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("Error loading store: {}", e);
            std::process::exit(1);
        }
    };

    let mut timings = Vec::with_capacity(runs);
    for _ in 0..runs {
        match measure_run(|| {
            if learn && matches!(cmd.as_str(), "q4" | "q5") {
                learn_postings(&objs)?;
            }
            run_single_query(cmd, &objs, mode, needle, limit)
        }) {
            Ok(t) => timings.push(t),
            Err(e) => {
                eprintln!("Error running {}: {}", cmd, e);
                std::process::exit(1);
            }
        }
    }

    timings.sort_by(|a, b| a.wall_ms.partial_cmp(&b.wall_ms).unwrap());
    let med = &timings[timings.len() / 2];
    let gbs = if med.bytes > 0 {
        (med.bytes as f64 / 1e9) / (med.wall_ms / 1000.0)
    } else {
        0.0
    };
    println!(
        "{}: {} | median wall={:.3}ms cpu={:.4}s{}",
        cmd,
        med.answer,
        med.wall_ms,
        med.cpu_s,
        if gbs > 0.0 {
            format!(" throughput={:.3} GB/s", gbs)
        } else {
            String::new()
        }
    );
}

/// Lazy materialization: the first text search builds whichever postings sidecars are missing.
pub(super) fn learn_postings(objs: &[ObjMeta]) -> Result<(), String> {
    for meta in objs {
        if !postings_sidecar_path(&meta.path).exists() {
            build_postings_from_existing_object(&meta.path, None)?;
        }
    }
    Ok(())
}

pub(super) fn run_full_benchmark_suite(out_file: Option<&str>, runs: usize) -> Result<(), String> {
    let stores = [
        ("12-13", "/tmp/exp2-12-13/store"),
        ("16-17", "/tmp/exp2-16-17/store"),
    ];
    let queries = [
        ("q1", "leaf"),
        ("q1b", "leaf"),
        ("q2", "leaf"),
        ("q1-hourly-bytes", "leaf"),
        ("q3", "leaf"),
        ("q4_leaf", "leaf"),
        ("q4_full", "full"),
        ("q5_leaf", "leaf"),
        ("q5_full", "full"),
        ("q6", "leaf"),
        ("q7", "leaf"),
        ("full-decode", "leaf"),
    ];

    let mut json_entries = Vec::new();

    for (label, store_dir) in stores {
        for &only_1d in &[false, true] {
            let scope = if only_1d { "1d_only" } else { "full_store" };
            let objs = load_store_objects(Path::new(store_dir), only_1d)?;
            println!("=== Store {} ({}) [{} objects] ===", label, scope, objs.len());

            for &(qname, qmode) in &queries {
                let base_q = match qname {
                    "q4_leaf" | "q4_full" => "q4",
                    "q5_leaf" | "q5_full" => "q5",
                    other => other,
                };
                // Warmup run
                let _ = measure_run(|| run_single_query(base_q, &objs, qmode, None, 20))?;

                let mut timings = Vec::with_capacity(runs);
                for _ in 0..runs {
                    timings.push(measure_run(|| run_single_query(base_q, &objs, qmode, None, 20))?);
                }
                let mut walls: Vec<f64> = timings.iter().map(|t| t.wall_ms).collect();
                let mut cpus: Vec<f64> = timings.iter().map(|t| t.cpu_s).collect();
                walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
                cpus.sort_by(|a, b| a.partial_cmp(b).unwrap());

                let med_wall = walls[walls.len() / 2];
                let min_wall = walls[0];
                let med_cpu = cpus[cpus.len() / 2];
                let ans = &timings[0].answer;
                let rows = timings[0].rows;
                let bytes = timings[0].bytes;
                let gbs = if bytes > 0 {
                    (bytes as f64 / 1e9) / (med_wall / 1000.0)
                } else {
                    0.0
                };

                println!(
                    "  {:16} | med={:8.3}ms min={:8.3}ms cpu={:7.4}s | {}",
                    qname, med_wall, min_wall, med_cpu, ans
                );

                let walls_json: Vec<String> = walls.iter().map(|x| format!("{:.4}", x)).collect();
                let cpus_json: Vec<String> = cpus.iter().map(|x| format!("{:.6}", x)).collect();
                json_entries.push(format!(
                    "    {{\n      \"store\": \"{}\",\n      \"scope\": \"{}\",\n      \"query\": \"{}\",\n      \"mode\": \"{}\",\n      \"median_wall_ms\": {:.4},\n      \"min_wall_ms\": {:.4},\n      \"median_cpu_s\": {:.6},\n      \"rows\": {},\n      \"bytes\": {},\n      \"throughput_gbs\": {:.4},\n      \"answer\": {:?},\n      \"wall_ms_runs\": [{}],\n      \"cpu_s_runs\": [{}]\n    }}",
                    label,
                    scope,
                    qname,
                    qmode,
                    med_wall,
                    min_wall,
                    med_cpu,
                    rows,
                    bytes,
                    gbs,
                    ans,
                    walls_json.join(", "),
                    cpus_json.join(", ")
                ));
            }
        }
    }

    if let Some(out) = out_file {
        let doc = format!("{{\n  \"experiment\": \"exp4-pure-rust-zero-cgo\",\n  \"results\": [\n{}\n  ]\n}}\n", json_entries.join(",\n"));
        fs::write(out, doc).map_err(|e| e.to_string())?;
        println!("Saved results to {}", out);
    }
    Ok(())
}
