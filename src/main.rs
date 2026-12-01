use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use pikatel::text::ingest_raw::stream_gzip_bytes_lines;
use pikatel::server::HttpServer;
use pikatel::db::UnifiedDb;
use pikatel::storage::{EngineConfig, FsBucket, ObjectStore, S3Bucket, S3Config};

#[cfg(all(feature = "jemalloc", target_os = "linux"))]
#[global_allocator]
static ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// Read by jemalloc before `main`; `_RJEM_MALLOC_CONF` overrides it. The background thread
/// purges dirty pages that ingest threads would otherwise purge inline; 100 ms decay returns
/// freed head pages quickly enough that the ingest benchmark held ~110 MiB less on average than 1 s.
/// Big queries re-fault their buffers after each purge (~10% of a 219 MB PromQL response's wall
/// time), but >=5 s decay raised that query's peak RSS 1.7-2x and THP added compaction stalls (+40% p90).
#[cfg(all(feature = "jemalloc", target_os = "linux"))]
#[used]
#[unsafe(export_name = "_rjem_malloc_conf")]
static MALLOC_CONF: &u8 = &b"background_thread:true,dirty_decay_ms:100\0"[0];

fn parse_flag_val(args: &[String], prefix: &str) -> Option<String> {
    for i in 0..args.len() {
        if let Some(v) = args[i].strip_prefix(prefix) {
            return Some(v.to_string());
        }
        let key = prefix.trim_end_matches('=');
        if args[i] == key {
            if let Some(next) = args.get(i + 1) {
                return Some(next.clone());
            }
        }
    }
    None
}

fn retention_ms(value: &str) -> Result<i64, String> {
    let units = [("ms", 1i64), ("s", 1000), ("m", 60_000), ("h", 3_600_000), ("d", 86_400_000)];
    for (suffix, factor) in units {
        if let Some(n) = value.strip_suffix(suffix) {
            return n.parse::<i64>().ok().filter(|n| *n >= 0)
                .and_then(|n| n.checked_mul(factor))
                .ok_or_else(|| format!("invalid retention: {value}"));
        }
    }
    Err(format!("invalid retention: {value}; use ms, s, m, h or d"))
}

/// `--wal-sync=<n>ms|<n>s`: a nonzero periodic sync interval.
fn parse_sync_interval(s: &str) -> Option<std::time::Duration> {
    let d = match s.strip_suffix("ms") {
        Some(ms) => std::time::Duration::from_millis(ms.parse().ok()?),
        None => std::time::Duration::from_secs(s.strip_suffix('s')?.parse().ok()?),
    };
    (!d.is_zero()).then_some(d)
}

/// Blocks SIGTERM/SIGINT in this thread and every thread spawned after it, so one
/// thread can sync the WAL before exiting on them.
fn block_exit_signals() -> libc::sigset_t {
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    }
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn print_help() {
    println!("pikatel — Single-Binary Multi-Signal Observability Engine");
    println!();
    println!("USAGE:");
    println!("  pikatel [SUBCOMMAND] [OPTIONS]");
    println!();
    println!("SUBCOMMANDS:");
    println!("  serve, up [dir]         Start the unified HTTP server + background compactor & WAL");
    println!("                          Flags: --listen=0.0.0.0 --port=8080 --flush-ms=600000 --no-wal --wal-sync=1s|batch|off --dir=/tmp/pikatel-data");
    println!("                                 --owner=owner-1 --manifest-interval-ms=5000 --retire-delay-ms=5000 --head-flush-bytes=134217728");
    println!("                                 --compaction=adaptive|fixed");
    println!("                                 --s3-bucket=tsdb [--s3-region=us-east-1] [--s3-endpoint=http://localhost:9000]");
    println!("                                 --s3-access-key=... --s3-secret-key=...");
    println!("                                 --auth-token=TOKEN (or PIKATEL_TOKEN); terminate TLS at a reverse proxy");
    println!("                                 --retention=30d --logs-retention=7d --metrics-retention=90d --traces-retention=7d");
    println!("                                 --metrics-cache-series=4096 --metrics-no-histogram-groups");
    println!("                                 --cache-dir=/path/to/cache --cache-disk-bytes=68719476736 (node-local disk cache; off unless --cache-dir is set)");
    println!("                                 --cache-live-memory-bytes=268435456 --cache-memory-bytes=67108864 --request-memory-bytes=134217728 --max-connections=0 --temporary-disk-bytes=4294967296 --memory-bytes=536870912 --compaction-memory-bytes=268435456 --scratch-memory-bytes=33554432 --scratch-disk-bytes=4294967296");
    println!("                                 --fetch-gap-bytes=524288 --fetch-parallelism=64 --peer-refresh-ms=2000 (object reads: coalescing gap, concurrent requests, manifest listing reuse)");
    println!("  Fleet: serve DIR --fleet=CONFIG.json [--bucket-dir=SHARED_DIR | --s3-bucket=...]");
    println!("         --flush-ms=120000 --maintain-ms=60000 --ingest-memory-bytes=536870912 --tenant-ingest-bytes=536870912 --wal-max-bytes=4294967296");
    println!("  ingest <file|->         Ingest an NDJSON or .gz log file into storage and print compression stats");
    println!("                          Flags: --dir=/tmp/pikatel-data --tenant=default --head-flush-bytes=134217728 --s3-bucket=... [--s3-endpoint=...]");
    println!("  profile BUCKET TENANT train            Train and publish a zform profile for future compactions");
    println!("  maintain [dir]          Run compaction and retention until settled (as POST /v1/maintain) and print logs object sizes");
    println!("                          Flags: --dir=/tmp/pikatel-data --tenant=default --now-ms=<now> --retire-delay-ms=5000 --recompact --owner=<id>");
    println!("                          serve and maintain train codec profiles: --train-min-bytes=268435456 --train-sample-bytes=67108864 --no-auto-train");
    println!("                          and embed a word index in compacted logs with --log-term-index[=counts] (=counts: no row offsets)");
    println!("                          --log-whole-open reads a log object's dictionaries whole at open: more bytes, fewer round trips");
    println!("  sql \"<query>\"           Execute SQL (requires --features sql-datafusion)");
    println!("                          Flags: --dir=/tmp/pikatel-data --tenant=default --json --s3-bucket=... [--s3-endpoint=...]");
    println!("  inspect <path> [--term WORD]  Inspect native object sections and columns in a file or directory");
    println!("                          --term looks up a case-sensitive word in the embedded fingerprint index");
    println!("  help, --help, -h        Print this help message");
}

/// Raw NDJSON handed to one parse; the store's size-triggered flush bounds the head.
const INGEST_CHUNK: usize = 64 << 20;

/// Streams plain or gzip NDJSON from `target` (`-` = stdin) into the logs head in
/// `INGEST_CHUNK` pieces. Returns (rows, uncompressed bytes).
fn ingest_lines(db: &UnifiedDb, tenant: &str, target: &str) -> Result<(usize, u64), String> {
    let mut input: Box<dyn BufRead> = if target == "-" {
        Box::new(BufReader::with_capacity(1 << 20, std::io::stdin().lock()))
    } else {
        let f = fs::File::open(target).map_err(|e| format!("{}: {}", target, e))?;
        Box::new(BufReader::with_capacity(1 << 20, f))
    };
    let is_gz = target.ends_with(".gz")
        || input.fill_buf().map_err(|e| e.to_string())?.starts_with(&[0x1f, 0x8b]);

    // Size-triggered flushes never block a writer: a server answers 503 and its client retries.
    // Here the reader outpaces them, so on exhaustion wait for every flush and retry once.
    let ingest = |chunk: &[u8]| match db.ingest_ndjson(tenant, chunk) {
        Err(e) if e.starts_with("resource exhausted:") => {
            db.flush_all(tenant).map_err(|e| e.to_string())?;
            db.ingest_ndjson(tenant, chunk)
        }
        result => result,
    };
    let mut chunk: Vec<u8> = Vec::new();
    let (mut rows, mut raw_bytes) = (0usize, 0u64);
    let mut on_line = |line: &[u8]| -> Result<(), String> {
        raw_bytes += line.len() as u64 + 1;
        chunk.extend_from_slice(line);
        chunk.push(b'\n');
        if chunk.len() >= INGEST_CHUNK {
            rows += ingest(&chunk)?;
            chunk.clear();
        }
        Ok(())
    };
    if is_gz {
        // The compressed input is held whole; only its inflated lines are streamed.
        let mut compressed = Vec::new();
        input.read_to_end(&mut compressed).map_err(|e| e.to_string())?;
        stream_gzip_bytes_lines(&compressed, &mut on_line)?;
    } else {
        let mut line = Vec::new();
        loop {
            line.clear();
            if input.read_until(b'\n', &mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            on_line(&line)?;
        }
    }
    if !chunk.is_empty() {
        rows += ingest(&chunk)?;
    }
    Ok((rows, raw_bytes))
}

fn s3_config(args: &[String], env: impl Fn(&str) -> Option<String>) -> Option<S3Config> {
    let setting = |flag: &str, vars: &[&str]| {
        parse_flag_val(args, flag).or_else(|| vars.iter().find_map(|name| env(name)))
    };
    let bucket = setting("--s3-bucket=", &["TSDB_S3_BUCKET"]).filter(|s| !s.is_empty())?;
    let region = setting("--s3-region=", &["TSDB_S3_REGION", "AWS_REGION"])
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "us-east-1".into());
    let endpoint = parse_flag_val(args, "--s3-endpoint=").filter(|s| !s.is_empty())
        .or_else(|| {
            ["TSDB_S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"]
                .iter().filter_map(|name| env(name)).find(|s| !s.is_empty())
        })
        .unwrap_or_else(|| {
            let domain = if region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
            format!("https://s3.{region}.{domain}")
        });
    let access_key = setting("--s3-access-key=", &["TSDB_S3_ACCESS_KEY", "AWS_ACCESS_KEY_ID"])
        .unwrap_or_else(|| "minioadmin".into());
    let secret_key = setting("--s3-secret-key=", &["TSDB_S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY"])
        .unwrap_or_else(|| "minioadmin".into());
    Some(S3Config { bucket, region, endpoint, access_key, secret_key })
}

fn open_configured_db(dir: &Path, args: &[String], use_wal: bool) -> Arc<UnifiedDb> {
    let bucket: Arc<dyn ObjectStore> = if let Some(cfg) = s3_config(args, |key| std::env::var(key).ok()) {
        S3Bucket::new(cfg).unwrap_or_else(|e| {
            eprintln!("error: {}", e);
            std::process::exit(2);
        })
    } else {
        let bucket_dir = parse_flag_val(args, "--bucket-dir=").map(PathBuf::from).unwrap_or_else(|| dir.join("bucket"));
        FsBucket::open(bucket_dir).expect("failed to open FsBucket")
    };

    let owner = parse_flag_val(args, "--owner=")
        .or_else(|| std::env::var("TSDB_OWNER").ok())
        .unwrap_or_else(|| "owner-1".to_string());
    let manifest_interval = parse_flag_val(args, "--manifest-interval-ms=")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(5_000);
    let retire_delay = parse_flag_val(args, "--retire-delay-ms=")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(5_000);

    let bucket: Arc<dyn ObjectStore> = pikatel::storage::MeteredStore::new(bucket);
    let mut base_cfg = EngineConfig {
        owner,
        read_peers: parse_flag_val(args, "--fleet=").is_none(),
        manifest_interval,
        retire_delay,
        spool_dir: dir.join("spool"),
        ..Default::default()
    };
    if let Some(n) = parse_flag_val(args, "--head-flush-bytes=").and_then(|s| s.parse().ok()) {
        base_cfg.head_flush_bytes = n;
    }
    match parse_flag_val(args, "--compaction=").as_deref() {
        None | Some("adaptive") => {}
        Some("fixed") => base_cfg.adaptive.fixed_windows = true,
        Some(other) => {
            eprintln!("error: --compaction={other}: expected adaptive or fixed");
            std::process::exit(2);
        }
    }
    if let Some(n) = parse_flag_val(args, "--fetch-gap-bytes=").and_then(|s| s.parse().ok()) {
        base_cfg.fetch_gap_bytes = n;
    }
    if let Some(n) = parse_flag_val(args, "--fetch-align-bytes=").and_then(|s| s.parse().ok()) {
        base_cfg.fetch_align_bytes = n;
    }
    if let Some(n) = parse_flag_val(args, "--fetch-parallelism=").and_then(|s| s.parse().ok()) {
        base_cfg.fetch_parallelism = n;
    }
    if let Some(ms) = parse_flag_val(args, "--peer-refresh-ms=").and_then(|s| s.parse().ok()) {
        base_cfg.peer_refresh = std::time::Duration::from_millis(ms);
    }

    let scratch_limit = |flag: &str, default: u64| {
        parse_flag_val(args, flag).map(|s| s.parse::<u64>().unwrap_or_else(|_| {
            eprintln!("error: {flag} requires a nonnegative byte count");
            std::process::exit(2);
        })).unwrap_or(default)
    };
    base_cfg.ingest_limits.memory_bytes = scratch_limit("--ingest-memory-bytes=", 512 << 20);
    base_cfg.ingest_limits.tenant_bytes = scratch_limit("--tenant-ingest-bytes=", 512 << 20);
    base_cfg.ingest_limits.wal_bytes = scratch_limit("--wal-max-bytes=", 4 << 30);
    let limits = pikatel::resources::ResourceLimits::from_flags(|flag| parse_flag_val(args, flag)).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    base_cfg = base_cfg.with_resource_limits(limits);

    for signal in ["", "logs", "metrics", "traces"] {
        let flag = if signal.is_empty() { "--retention=".to_string() } else { format!("--{signal}-retention=") };
        if let Some(value) = parse_flag_val(args, &flag) {
            let duration = retention_ms(&value).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(2);
            });
            if signal.is_empty() {
                for level in ["raw", "1h", "1d"] { base_cfg.retention.insert(level.into(), duration); }
            } else {
                base_cfg.signal_retention.insert(signal.into(), duration);
            }
        }
    }

    let bucket: Arc<dyn ObjectStore> = if let Some(cache_dir) = parse_flag_val(args, "--cache-dir=") {
        let cache_disk_bytes = scratch_limit("--cache-disk-bytes=", pikatel::disk_cache::DEFAULT_DISK_CACHE_BYTES);
        pikatel::disk_cache::DiskCache::open(bucket, PathBuf::from(cache_dir), cache_disk_bytes).unwrap_or_else(|e| {
            eprintln!("error: {}", e);
            std::process::exit(2);
        })
    } else {
        bucket
    };
    let vec_dir = dir.join("vectors");
    let cache_bytes = usize::try_from(scratch_limit("--cache-memory-bytes=", 64 << 20)).unwrap_or_else(|_| {
        eprintln!("error: --cache-memory-bytes exceeds address space"); std::process::exit(2);
    });
    let db = open_db(bucket, vec_dir, dir, base_cfg, use_wal, cache_bytes);
    let mut metrics_options = pikatel::metrics::MetricsWriteOptions::default();
    if let Some(n) = parse_flag_val(args, "--metrics-cache-series=") {
        metrics_options.cached_series = n.parse().unwrap_or_else(|_| {
            eprintln!("error: --metrics-cache-series must be a nonnegative integer"); std::process::exit(2);
        });
    }
    metrics_options.histogram_groups = !has_flag(args, "--metrics-no-histogram-groups");
    db.metrics.set_write_options(metrics_options).unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(2); });
    let mut policy = pikatel::text::profile_store::TrainPolicy::default();
    if let Some(n) = parse_flag_val(args, "--train-min-bytes=").and_then(|s| s.parse().ok()) {
        policy.min_live_bytes = n;
    }
    if let Some(n) = parse_flag_val(args, "--train-sample-bytes=").and_then(|s| s.parse().ok()) {
        policy.sample_bytes = n;
    }
    let term_index = match args.iter().find(|a| a.starts_with("--log-term-index")).map(String::as_str) {
        None => None,
        Some("--log-term-index") => Some(pikatel::text::term_index::OFFSETS_K),
        Some("--log-term-index=counts") => Some(0),
        Some(a) => { eprintln!("error: unknown {a}; use --log-term-index or --log-term-index=counts"); std::process::exit(2); }
    };
    db.logs.set_term_index(term_index);
    db.logs.set_whole_open(has_flag(args, "--log-whole-open"));
    db.traces.logs_store().set_train_policy((!has_flag(args, "--no-auto-train")).then_some(policy.clone()));
    db.logs.set_train_policy((!has_flag(args, "--no-auto-train")).then_some(policy));
    db
}

fn open_db(bucket: Arc<dyn ObjectStore>, vec_dir: PathBuf, dir: &Path, base_cfg: EngineConfig, use_wal: bool, cache_bytes: usize) -> Arc<UnifiedDb> {
    if use_wal {
        let wal_dir = dir.join("wal");
        let (db, replayed) =
            UnifiedDb::new_with_wal_and_config(bucket, vec_dir, wal_dir, base_cfg, cache_bytes)
                .expect("failed to init UnifiedDb with WAL");
        if replayed > 0 {
            println!("Replayed {} records from WAL", replayed);
        }
        Arc::new(db)
    } else {
        Arc::new(
            UnifiedDb::new_with_base_config(bucket, vec_dir, base_cfg, cache_bytes)
                .expect("failed to init UnifiedDb"),
        )
    }
}

fn collect_tslog_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    if let Ok(rd) = fs::read_dir(path) {
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|d| d.path())).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_tslog_files(&p, out);
            } else if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.ends_with(".tslog") || name.ends_with(".tspan") {
                    out.push(p);
                }
            }
        }
    }
}

fn inspect_args(args: &[String]) -> Result<(PathBuf, Option<&str>), String> {
    let (mut path, mut term) = (None, None);
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        if arg == "--term" || arg.starts_with("--term=") {
            let word = arg.strip_prefix("--term=").or_else(|| args.next()).ok_or("--term requires a word")?;
            if word.is_empty() || !word.bytes().all(pikatel::text::is_word_byte) {
                return Err("--term requires one word of ASCII letters, digits or underscores".into());
            }
            if term.replace(word).is_some() { return Err("supply --term only once".into()); }
        } else if arg.starts_with('-') || path.replace(PathBuf::from(arg)).is_some() {
            return Err("usage: pikatel inspect <path> [--term WORD]".into());
        }
    }
    Ok((path.unwrap_or_else(|| PathBuf::from("/tmp/pikatel-data")), term))
}

fn print_term_inspection(word: &str, result: pikatel::text::store_view::TermInspection) {
    use pikatel::text::store_view::TermInspection;
    print!("  term {word:?} ");
    match result {
        TermInspection::NoIndex => println!("index=absent"),
        TermInspection::UnsupportedVersion(v) => println!("index=present unsupported_version={v}"),
        TermInspection::IdentifierSkipped => println!("index=present fingerprint=unavailable (identifier excluded by this index)"),
        TermInspection::Miss => println!("index=present fingerprint=miss rows=0 blocks=0"),
        TermInspection::Hit { rows, blocks, merged } => {
            let caveat = if merged { "merged fingerprint; counts include multiple terms" } else { "fingerprint collisions are possible" };
            println!("index=present fingerprint=hit rows={rows} blocks={} block_ids={blocks:?} ({caveat})", blocks.len());
        }
    }
}

fn print_native_inspection(f: &Path, size: usize, ins: &pikatel::text::store_view::Inspection) {
    println!("=== {} ({} bytes, native, {} blocks, {} rows) ===", f.display(), size, ins.blocks, ins.rows);
    for (name, bytes) in &ins.sections {
        println!("  section {:<10} {:>12} B", name, bytes);
    }
    for (name, bytes, blocks, modes) in &ins.columns {
        println!("    - {:<32} {:>12} B in {:>4} blocks  {}", name.escape_debug(), bytes, blocks, modes.join(","));
    }
}

fn lock_directory(dir: &Path) -> Result<fs::File, String> {
    use std::os::fd::AsRawFd;
    let lock = fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(dir.join("LOCK")).map_err(|e| e.to_string())?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err("another server owns this data directory".into());
    }
    Ok(lock)
}

fn main() {
    pikatel::configure_allocator();
    #[cfg(all(feature = "jemalloc-stats", target_os = "linux"))]
    pikatel::jemalloc_stats::spawn_reporter_from_env();
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 {
        print_help();
        return;
    }
    let cmd = args[1].as_str();

    match cmd {
        "--help" | "-h" | "help" => {
            print_help();
            return;
        }
        "serve" | "up" | "serve-unified" => {
            let dir = parse_flag_val(&args[2..], "--dir=")
                .or_else(|| {
                    args.get(2)
                        .filter(|s| !s.starts_with('-'))
                        .cloned()
                })
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/pikatel-data"));
            let port = parse_flag_val(&args[2..], "--port=")
                .or_else(|| {
                    args.get(3)
                        .filter(|s| !s.starts_with('-'))
                        .cloned()
                })
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(8080);
            let listen: std::net::IpAddr = parse_flag_val(&args[2..], "--listen=")
                .unwrap_or_else(|| "0.0.0.0".into()).parse().unwrap_or_else(|_| {
                    eprintln!("--listen requires an IPv4 or IPv6 address"); std::process::exit(2);
                });
            let addr = std::net::SocketAddr::new(listen, port).to_string();
            let fleet = parse_flag_val(&args[2..], "--fleet=").map(|path| {
                fs::read(path).map_err(|e| e.to_string()).and_then(|bytes| pikatel::fleet::Fleet::from_json(&bytes))
                    .unwrap_or_else(|e| { eprintln!("fleet: {e}"); std::process::exit(2); })
            });
            let mut db_args = args[2..].to_vec();
            if let Some(fleet) = &fleet {
                if parse_flag_val(&db_args, "--owner=").is_some_and(|o| o != fleet.node) {
                    eprintln!("--owner must match fleet node"); std::process::exit(2);
                }
                db_args.push(format!("--owner={}", fleet.node));
                if parse_flag_val(&db_args, "--retire-delay-ms=").is_none() { db_args.push("--retire-delay-ms=600000".into()); }
            }
            fs::create_dir_all(&dir).unwrap_or_else(|e| { eprintln!("data directory: {e}"); std::process::exit(2); });
            let _directory_lock = lock_directory(&dir).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2); });
            let flush_ms = parse_flag_val(&args[2..], "--flush-ms=")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(600_000);
            let use_wal = !has_flag(&args[2..], "--no-wal") && !fleet.as_ref().is_some_and(|f| f.gateway);
            let wal_sync = parse_flag_val(&args[2..], "--wal-sync=").unwrap_or_else(|| "1s".into());
            let sync_every = match wal_sync.as_str() {
                "batch" | "off" => None,
                s => Some(parse_sync_interval(s).unwrap_or_else(|| {
                    eprintln!("error: --wal-sync must be batch, off, or an interval such as 100ms or 1s");
                    std::process::exit(2);
                })),
            };
            // Before any thread starts, so they all inherit the mask.
            let exit_signals = use_wal.then(block_exit_signals);

            let db = open_configured_db(&dir, &db_args, use_wal);
            if let Some(fleet) = &fleet {
                if !fleet.gateway {
                    fleet.register_local_tenants(&db).unwrap_or_else(|e| { eprintln!("fleet startup: {e}"); std::process::exit(2); });
                }
            }
            let _syncer = db.wal().and_then(|wal| {
                wal.set_sync_enabled(wal_sync == "batch");
                sync_every.map(|every| wal.start_periodic_sync(every))
            });
            if let Some(set) = exit_signals {
                let db = db.clone();
                std::thread::spawn(move || {
                    let mut sig = 0;
                    unsafe { libc::sigwait(&set, &mut sig) };
                    if let Err(e) = db.close_wal() { eprintln!("wal: sync at exit failed: {e}"); std::process::exit(1); }
                    std::process::exit(0);
                });
            }
            let maintain_ms = parse_flag_val(&args[2..], "--maintain-ms=").and_then(|s| s.parse().ok()).unwrap_or(300_000);
            let _worker = if (flush_ms > 0 || maintain_ms > 0) && !fleet.as_ref().is_some_and(|f| f.gateway) {
                Some(db.start_background_workers(flush_ms, maintain_ms))
            } else {
                None
            };
            println!(
                "pikatel unified server listening on http://{} (dir={}, wal={}, wal_sync={}, flush_ms={})",
                addr,
                dir.display(),
                use_wal,
                wal_sync,
                flush_ms
            );
            let token = parse_flag_val(&args[2..], "--auth-token=")
                .or_else(|| std::env::var("PIKATEL_TOKEN").ok());
            let max_connections = parse_flag_val(&args[2..], "--max-connections=")
                .map(|s| s.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("error: --max-connections must be a nonnegative integer (0 = unlimited)");
                    std::process::exit(2);
                })).unwrap_or(if fleet.is_some() { 256 } else { 0 });
            let mut srv = HttpServer::new(db).with_max_connections(max_connections)
                .with_auth_token(token).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(2);
            });
            if let Some(fleet) = fleet { srv = srv.with_fleet(fleet).unwrap_or_else(|e| { eprintln!("fleet: {e}"); std::process::exit(2); }); }
            if let Err(e) = srv.serve(&addr, None) {
                eprintln!("server error: {}", e);
                std::process::exit(1);
            }
            return;
        }
        // `ingest <data_dir> <store_dir>` is the native planned-encoder CLI; fall through to it.
        "ingest" if args.get(2).is_some_and(|a| Path::new(a).is_dir()) => {}
        "ingest" => {
            let target = args
                .get(2)
                .filter(|s| !s.starts_with('-'))
                .cloned()
                .unwrap_or_else(|| "-".to_string());
            let dir = parse_flag_val(&args[2..], "--dir=")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/pikatel-data"));
            let tenant = parse_flag_val(&args[2..], "--tenant=")
                .unwrap_or_else(|| "default".to_string());

            let start = Instant::now();
            let db = open_configured_db(&dir, &args[2..], false);
            let (rows, raw_bytes) = ingest_lines(&db, &tenant, &target).unwrap_or_else(|e| {
                eprintln!("error: ingest stopped, earlier rows may be partly stored: {e}");
                std::process::exit(1);
            });
            if let Err(e) = db.flush_all(&tenant) {
                eprintln!("error: flush failed; unflushed rows were not stored: {e}");
                std::process::exit(1);
            }
            let _ = db.logs.engine().commit_manifests();

            let objs = db
                .logs
                .engine()
                .list_objects(&tenant)
                .unwrap_or_default();
            let stored_bytes: u64 = objs.iter().map(|m| m.size).sum();
            let ratio = if stored_bytes > 0 {
                (raw_bytes as f64) / (stored_bytes as f64)
            } else {
                0.0
            };
            let elapsed = start.elapsed().as_secs_f64().max(1e-6);
            println!(
                "Ingested {} rows in {:.2}s ({:.0} rows/sec)",
                rows,
                elapsed,
                (rows as f64) / elapsed
            );
            println!(
                "Raw NDJSON: {} bytes -> Stored .tslog: {} bytes ({:.2}x compression across {} objects)",
                raw_bytes,
                stored_bytes,
                ratio,
                objs.len()
            );
            return;
        }
        "maintain" => {
            let dir = parse_flag_val(&args[2..], "--dir=")
                .or_else(|| args.get(2).filter(|s| !s.starts_with('-')).cloned())
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/pikatel-data"));
            let tenant = parse_flag_val(&args[2..], "--tenant=").unwrap_or_else(|| "default".to_string());
            let now_ms = parse_flag_val(&args[2..], "--now-ms=")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis() as i64)
                        .unwrap_or(0)
                });
            let db = open_configured_db(&dir, &args[2..], false);
            let start = Instant::now();
            if let Err(e) = db.maintain_settled_ns(&tenant, now_ms.saturating_mul(1_000_000)) {
                eprintln!("maintain failed: {}", e);
                std::process::exit(1);
            }
            if has_flag(&args[2..], "--recompact") {
                db.logs.engine().recompact(&tenant).expect("logs recompact failed");
                db.traces.logs_store().engine().recompact(&tenant).expect("traces recompact failed");
            }
            let objs = db.logs.engine().list_objects(&tenant).unwrap_or_default();
            let mut by_level: std::collections::BTreeMap<String, (usize, u64)> = Default::default();
            for o in &objs {
                let e = by_level.entry(o.level.clone()).or_default();
                e.0 += 1;
                e.1 += o.size;
            }
            println!("Maintained tenant {} in {:.2}s", tenant, start.elapsed().as_secs_f64());
            for (level, (n, bytes)) in by_level {
                println!("logs {level}: {n} objects, {bytes} bytes");
            }
            return;
        }
        "sql" => {
            if !pikatel::sql_addon::AVAILABLE { eprintln!("{}", pikatel::sql_addon::DISABLED); std::process::exit(2); }
            let sql_query = args
                .get(2)
                .expect("usage: pikatel sql \"<SELECT ...>\" [--dir=...] [--tenant=...] [--json]");
            let dir = parse_flag_val(&args[2..], "--dir=")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/pikatel-data"));
            let tenant = parse_flag_val(&args[2..], "--tenant=")
                .unwrap_or_else(|| "default".to_string());
            let as_json = has_flag(&args[2..], "--json");

            let db = open_configured_db(&dir, &args[2..], false);
            match db.query_sql(&tenant, sql_query) {
                Ok(tbl) => {
                    if as_json {
                        println!("{}", tbl.to_json());
                    } else {
                        print!("{}", tbl.format_ascii_table());
                    }
                }
                Err(e) => {
                    eprintln!("SQL error: {}", e.message);
                    std::process::exit(1);
                }
            }
            return;
        }
        "inspect" => {
            let (target, term) = inspect_args(&args[2..]).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            });
            let mut files = Vec::new();
            collect_tslog_files(&target, &mut files);
            if files.is_empty() {
                eprintln!("No .tslog or .tspan files found under {}", target.display());
                std::process::exit(1);
            }
            let mut failed = false;
            for f in files {
                let bytes = match fs::read(&f) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("Failed to read {}: {}", f.display(), e);
                        failed = true;
                        continue;
                    }
                };
                match pikatel::text::store_view::inspect(&bytes) {
                    Ok(ins) => {
                        print_native_inspection(&f, bytes.len(), &ins);
                        if let Some(word) = term {
                            match pikatel::text::store_view::inspect_term(&bytes, word.as_bytes()) {
                                Ok(result) => print_term_inspection(word, result),
                                Err(e) => { eprintln!("Failed to inspect term in {}: {e}", f.display()); failed = true; }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("Failed to inspect {}: {}", f.display(), e);
                        failed = true;
                    }
                }
            }
            if failed { std::process::exit(1); }
            return;
        }
        _ => {}
    }

    match pikatel::text::profile_store::try_run_cli(&args) {
        Some(Ok(())) => {}
        Some(Err(error)) => {
            eprintln!("Error: {error}");
            std::process::exit(1);
        }
        None => {
            eprintln!("unknown command: {cmd}; use --help");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_accepts_one_word_and_a_path_in_either_order() {
        for args in [vec!["--term", "Error_1", "file.tslog"], vec!["file.tslog", "--term=Error_1"]] {
            let args: Vec<String> = args.into_iter().map(String::from).collect();
            assert_eq!(inspect_args(&args).unwrap(), (PathBuf::from("file.tslog"), Some("Error_1")));
        }
        for args in [vec!["file.tslog", "--term"], vec!["--term=a-b"], vec!["--term=a", "--term=b"]] {
            assert!(inspect_args(&args.into_iter().map(String::from).collect::<Vec<_>>()).is_err());
        }
    }

    #[test]
    fn s3_bucket_uses_the_regional_aws_endpoint() {
        let args = ["--s3-bucket=telemetry".into()];
        let config = s3_config(&args, |_| None).unwrap();
        assert_eq!(config.bucket, "telemetry");
        assert_eq!(config.region, "us-east-1");
        assert_eq!(config.endpoint, "https://s3.us-east-1.amazonaws.com");

        for (region, endpoint) in [
            ("eu-west-1", "https://s3.eu-west-1.amazonaws.com"),
            ("cn-north-1", "https://s3.cn-north-1.amazonaws.com.cn"),
        ] {
            let config = s3_config(&args, |key| (key == "AWS_REGION").then(|| region.into())).unwrap();
            assert_eq!(config.region, region);
            assert_eq!(config.endpoint, endpoint);
        }
    }

    #[test]
    fn s3_endpoint_overrides_require_a_bucket() {
        let env = |key: &str| (key == "AWS_ENDPOINT_URL_S3").then(|| "http://localhost:9000".into());
        assert!(s3_config(&[], env).is_none());
        let mut args = vec!["--s3-bucket=telemetry".into()];
        assert_eq!(s3_config(&args, env).unwrap().endpoint, "http://localhost:9000");
        args.push("--s3-endpoint=http://localhost:9001".into());
        assert_eq!(s3_config(&args, env).unwrap().endpoint, "http://localhost:9001");
    }

    #[test]
    fn wal_sync_interval_parses_ms_and_s() {
        use std::time::Duration;
        assert_eq!(parse_sync_interval("100ms"), Some(Duration::from_millis(100)));
        assert_eq!(parse_sync_interval("2s"), Some(Duration::from_secs(2)));
        for bad in ["0ms", "1m", "ms", "1.5s", "-1s"] { assert_eq!(parse_sync_interval(bad), None, "{bad}"); }
    }

}
