use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pikatel::db::UnifiedDb;
use pikatel::resources::{ResourceLimits, parse_byte_size};
use pikatel::server::HttpServer;
use pikatel::storage::{EngineConfig, FsBucket, ObjectStore, S3Bucket, S3Config};
use pikatel::text::ingest_raw::stream_gzip_bytes_lines;
use pikatel::text::profile_store::{ProfileAction, TRAIN_MAX_ROWS, TrainPolicy, run_profile_action};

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

const DEFAULT_DIR: &str = "/tmp/pikatel-data";

fn die(msg: impl std::fmt::Display, hint: Option<&str>) -> ! {
    eprintln!("error: {msg}");
    if let Some(h) = hint { eprintln!("{h}"); }
    std::process::exit(2);
}

// ---- Compact option parser --------------------------------------------------

struct Opts<'a> {
    args: &'a [String],
    used: Vec<bool>,
    end_flags: usize,
}

impl<'a> Opts<'a> {
    fn new(args: &'a [String]) -> Self {
        let end_flags = args.iter().position(|a| a == "--").unwrap_or(args.len());
        Self { args, used: vec![false; args.len()], end_flags }
    }

    fn help_mode(&self) -> Option<bool> {
        let mut help = None;
        for a in &self.args[..self.end_flags] {
            match a.as_str() {
                "-h" | "--help" => help = help.or(Some(false)),
                "--help-all" => return Some(true),
                _ => {}
            }
        }
        help
    }

    fn val(&mut self, names: &[&str]) -> Result<Option<String>, String> {
        let mut out = None;
        let mut i = 0;
        while i < self.end_flags {
            if self.used[i] { i += 1; continue; }
            let a = self.args[i].as_str();
            if names.contains(&a) {
                self.used[i] = true;
                if i + 1 >= self.end_flags { return Err(format!("option '{a}' requires a value")); }
                self.used[i + 1] = true;
                out = Some(self.args[i + 1].clone());
                i += 2;
                continue;
            }
            if let Some(v) = names.iter().find_map(|n| a.strip_prefix(n)?.strip_prefix('=')) {
                self.used[i] = true;
                out = Some(v.to_string());
            }
            i += 1;
        }
        Ok(out)
    }

    fn flag(&mut self, name: &str) -> Result<bool, String> {
        let mut set = false;
        for i in 0..self.end_flags {
            if self.used[i] { continue; }
            let a = self.args[i].as_str();
            if a == name {
                self.used[i] = true;
                set = true;
            } else if a.strip_prefix(name).is_some_and(|r| r.starts_with('=')) {
                return Err(format!("option '{name}' does not take a value"));
            }
        }
        Ok(set)
    }

    fn opt_val(&mut self, name: &str) -> Option<Option<String>> {
        let mut out = None;
        for i in 0..self.end_flags {
            if self.used[i] { continue; }
            let a = self.args[i].as_str();
            if a == name {
                self.used[i] = true;
                out = Some(None);
            } else if let Some(v) = a.strip_prefix(name).and_then(|r| r.strip_prefix('=')) {
                self.used[i] = true;
                out = Some(Some(v.to_string()));
            }
        }
        out
    }

    fn parse<T: std::str::FromStr>(&mut self, names: &[&str], kind: &str) -> Result<Option<T>, String> {
        let Some(v) = self.val(names)? else { return Ok(None) };
        v.parse::<T>().map(Some).map_err(|_| format!("invalid value '{v}' for '{}': expected {kind}", names[names.len() - 1]))
    }

    fn size(&mut self, name: &str) -> Result<Option<u64>, String> {
        let Some(v) = self.val(&[name])? else { return Ok(None) };
        parse_byte_size(&v).map(Some).map_err(|e| format!("invalid value '{v}' for '{name}': {e}"))
    }

    fn finish(&self) -> Result<Vec<&'a str>, String> {
        let mut pos = Vec::new();
        for i in 0..self.end_flags {
            if self.used[i] { continue; }
            let a = self.args[i].as_str();
            if a.starts_with('-') && a != "-" { return Err(format!("unknown option '{a}'")); }
            pos.push(a);
        }
        if self.end_flags < self.args.len() {
            pos.extend(self.args[self.end_flags + 1..].iter().map(String::as_str));
        }
        Ok(pos)
    }
}

fn retention_ms(value: &str) -> Result<i64, String> {
    for (suffix, factor) in [("ms", 1i64), ("s", 1000), ("m", 60_000), ("h", 3_600_000), ("d", 86_400_000)] {
        if let Some(n) = value.strip_suffix(suffix) {
            return n.parse::<i64>().ok().filter(|n| *n >= 0)
                .and_then(|n| n.checked_mul(factor))
                .ok_or_else(|| format!("invalid duration '{value}'"));
        }
    }
    Err(format!("invalid duration '{value}'; use ms, s, m, h, or d"))
}

/// `--wal-sync=<n>ms|<n>s`: a nonzero periodic sync interval.
fn parse_sync_interval(s: &str) -> Option<Duration> {
    let d = match s.strip_suffix("ms") {
        Some(ms) => Duration::from_millis(ms.parse().ok()?),
        None => Duration::from_secs(s.strip_suffix('s')?.parse().ok()?),
    };
    (!d.is_zero()).then_some(d)
}

fn resolve_dir(flag_dir: Option<String>, pos_dir: Option<&str>) -> Result<PathBuf, String> {
    match (flag_dir, pos_dir) {
        (Some(_), Some(_)) => Err("cannot specify both positional <dir> and --dir".into()),
        (Some(d), None) => Ok(PathBuf::from(d)),
        (None, Some(d)) => Ok(PathBuf::from(d)),
        (None, None) => Ok(PathBuf::from(DEFAULT_DIR)),
    }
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

// ---- Help text --------------------------------------------------------------

const STORAGE_HELP: &str = "\
Storage:
  -d, --dir <path>              Local data directory [default: /tmp/pikatel-data]
      --bucket-dir <path>       Local bucket path, ignored with S3 [default: <dir>/bucket]
      --owner <id>              Writer ownership ID [env: PIKA_OWNER, default: owner-1]
      --s3-bucket <bucket>      S3 bucket or bucket/prefix [env: PIKA_S3_BUCKET]
      --s3-region <region>      S3 region [env: PIKA_S3_REGION, AWS_REGION, default: us-east-1]
      --s3-endpoint <url>       Custom S3 endpoint [env: PIKA_S3_ENDPOINT, AWS_ENDPOINT_URL_S3]
      --s3-access-key <key>     S3 access key [env: PIKA_S3_ACCESS_KEY, AWS_ACCESS_KEY_ID]
      --s3-secret-key <key>     S3 secret key [env: PIKA_S3_SECRET_KEY, AWS_SECRET_ACCESS_KEY]";

const TUNING_HELP: &str = "\
Resource Budgets:
      --memory-bytes <size>            Total runtime memory [default: 512MiB]
      --request-memory-bytes <size>    Query request memory [default: 128MiB]
      --compaction-memory-bytes <size> Compaction memory [default: 256MiB]
      --cache-live-memory-bytes <size> Live cache memory [default: 256MiB]
      --scratch-memory-bytes <size>    Scratch memory pool [default: 32MiB]
      --temporary-disk-bytes <size>    Total temporary disk [default: 4GiB]
      --scratch-disk-bytes <size>      Scratch disk spill [default: 4GiB]
      --ingest-memory-bytes <size>     Admitted ingest heads [default: 512MiB]
      --tenant-ingest-bytes <size>     Per-tenant admitted ingest [default: 512MiB]
      --wal-max-bytes <size>           Retained WAL backlog [default: 4GiB]

Compaction & Object Reads:
      --compaction <mode>              Planner: adaptive or fixed [default: adaptive]
      --manifest-interval-ms <ms>      Manifest publish interval [default: 5000]
      --retire-delay-ms <ms>           Replaced object delete delay [default: 5000, fleet: 600000]
      --fetch-gap-bytes <size>         Range-read coalescing gap [default: 512KiB]
      --fetch-align-bytes <size>       Range-read alignment [default: 64KiB]
      --fetch-parallelism <n>          Concurrent object reads [default: 64]
      --peer-refresh-ms <ms>           Peer manifest listing TTL [default: 2000]

Signal & Codec Tuning:
      --metrics-cache-series <n>       Cached series hints per worker, 0 = off [default: 4096]
      --metrics-no-histogram-groups    Disable batched histogram groups
      --log-term-index[=counts|ranked] Index compacted logs: words, counts, or corpus-ranked BM25
      --log-ranked-fields <names>       Comma-separated log fields to index separately in ranked mode
      --embed-model-dir <dir>          Static safetensors + tokenizer.json model for semantic search
      --embed-dim <n>                  Optional Matryoshka truncation width for --embed-model-dir
      --log-vector-fields <names>      Comma-separated fields (use _msg for line) to index as VEC1 chunks
      --log-vector-chunk-chars <n>     Chunk window in Unicode characters for VEC1 [default: 1024]
      --log-whole-open                 Read log object dictionaries whole at open
      --no-auto-train                  Disable automatic zform profile training
      --train-min-bytes <size>         Min live log bytes before auto-training [default: 256MiB]
      --train-sample-bytes <size>      Sample size for auto-training [default: 64MiB]";

fn print_help(cmd: Option<&str>, all: bool) {
    match cmd {
        None => {
            let sql_note = if pikatel::sql_addon::AVAILABLE { "" } else { " (requires --features sql-datafusion)" };
            println!("\
pikatel — Single-binary observability engine for logs, metrics, and traces

Usage:
  pikatel <command> [options]

Commands:
  serve [dir]       Start the HTTP server, WAL, and background compactor
  ingest [file]     Load NDJSON or .gz logs into a store (default: stdin)
  maintain [dir]    Run compaction and retention until settled
  sql <query>       Run a DataFusion SQL query{sql_note}
  inspect [path]    Inspect .tslog/.tspan files, codecs, and word index
  profile <cmd>     Manage zform compression profiles (show, train, set)
  help [command]    Show help for a command

Options:
  -h, --help        Show this help message
  -V, --version     Show version

Examples:
  pikatel serve /var/lib/pikatel --port 8080
  pikatel serve /var/lib/pikatel --s3-bucket my-telemetry --cache-dir /var/cache/pikatel
  pikatel ingest app.ndjson.gz --dir /var/lib/pikatel
  pikatel maintain /var/lib/pikatel

Run 'pikatel <command> --help' for command options.");
        }
        Some("serve" | "up" | "serve-unified") => {
            println!("\
Start the HTTP server, WAL, and background compactor

Usage:
  pikatel serve [dir] [options]

Server:
      --listen <addr>           Bind IP address [default: 0.0.0.0]
  -p, --port <port>             Listen port [default: 8080]
      --auth-token <token>      Bearer auth token except /healthz [env: PIKATEL_TOKEN]
      --fleet <file>            Fleet membership JSON (writer or gateway)
      --max-connections <n>     Max connections, 0 = unlimited [default: 0, fleet: 256]

{STORAGE_HELP}

WAL & Lifecycle:
      --no-wal                  Disable the local write-ahead log
      --wal-sync <mode>         WAL fsync: <duration>, batch, or off [default: 1s]
      --flush-ms <ms>           Periodic head flush interval, 0 = off [default: 600000]
      --maintain-ms <ms>        Periodic maintenance interval, 0 = off [default: 300000]
      --head-flush-bytes <size> Flush head at size, 0 = off [default: 128MiB]
      --retention <dur>         Default retention (e.g. 30d, 12h)
      --logs-retention <dur>    Retention override for logs
      --metrics-retention <dur> Retention override for metrics
      --traces-retention <dur>  Retention override for traces

Caching:
      --cache-dir <path>        Enable node-local disk cache at directory
      --cache-disk-bytes <size> Disk cache size limit [default: 64GiB]
      --cache-memory-bytes <size>
                                In-memory object cache limit [default: 64MiB]

Options:
  -h, --help                    Show help (--help-all for budgets & engine tuning)");
            if all { println!("\n{TUNING_HELP}"); }
            println!("\nSizes accept byte counts or units (KiB, MiB, GiB, TiB, KB, MB, GB, TB).\nTerminate TLS at a reverse proxy.");
        }
        Some("ingest") => {
            println!("\
Load an NDJSON or .gz log file into storage and print compression stats

Usage:
  pikatel ingest [file] [options]    (file defaults to '-' for stdin)

Options:
  -t, --tenant <name>           Tenant name [default: default]
      --head-flush-bytes <size> Flush head at size, 0 = off [default: 128MiB]
  -h, --help                    Show help (--help-all for caching, budgets & tuning)

{STORAGE_HELP}");
            if all { println!("\n{TUNING_HELP}"); }
        }
        Some("maintain") => {
            println!("\
Run compaction and retention until settled (offline equivalent of POST /v1/maintain)

Usage:
  pikatel maintain [dir] [options]

Options:
  -t, --tenant <name>           Tenant name [default: default]
      --recompact               Rewrite existing objects with active codec/profile
      --now-ms <ms>             Override current time in epoch milliseconds
      --retention <dur>         Default retention (e.g. 30d, 12h)
      --logs-retention <dur>    Retention override for logs
      --metrics-retention <dur> Retention override for metrics
      --traces-retention <dur>  Retention override for traces
  -h, --help                    Show help (--help-all for compaction, budgets & tuning)

{STORAGE_HELP}");
            if all { println!("\n{TUNING_HELP}"); }
        }
        Some("sql") => {
            println!("\
Execute a DataFusion SQL query against stored telemetry

Usage:
  pikatel sql <query> [options]

Options:
  -t, --tenant <name>           Tenant name [default: default]
      --json                    Print results as JSON instead of an ASCII table
  -h, --help                    Show help (--help-all for budgets & tuning)

{STORAGE_HELP}");
            if all { println!("\n{TUNING_HELP}"); }
            if !pikatel::sql_addon::AVAILABLE {
                println!("\nNote: SQL is disabled in this build; rebuild with --features sql-datafusion.");
            }
        }
        Some("inspect") => println!("\
Inspect .tslog/.tspan object sections, column codecs, and embedded word index

Usage:
  pikatel inspect [path] [options]    (path defaults to /tmp/pikatel-data)

Options:
      --term <word>             Look up a case-sensitive word in the fingerprint index
  -h, --help                    Show this help message"),
        Some("profile") => println!("\
Manage zform compression profiles for a tenant

Usage:
  pikatel profile <show|train|set <hash>> [dir] [options]

Options:
  -t, --tenant <name>           Tenant name [default: default]
      --root <signal>           Signal root: logs or traces [default: logs]
      --sample-bytes <size>     Target sample size for 'train' [default: 64MiB]
      --max-rows <n>            Max rows sampled by 'train' [default: {TRAIN_MAX_ROWS}]
  -h, --help                    Show this help message

{STORAGE_HELP}"),
        Some(other) => die(format!("unknown command '{other}'"), Some("Run 'pikatel --help' to see available commands.")),
    }
}

// ---- Storage & DB setup -----------------------------------------------------

fn s3_config(opts: &mut Opts<'_>, env: impl Fn(&str) -> Option<String>) -> Result<Option<S3Config>, String> {
    let mut pick = |flag: &str, vars: &[&str]| -> Result<Option<String>, String> {
        Ok(opts.val(&[flag])?.filter(|s| !s.is_empty())
            .or_else(|| vars.iter().find_map(|k| env(k).filter(|s| !s.is_empty()))))
    };
    let bucket = pick("--s3-bucket", &["PIKA_S3_BUCKET"])?;
    let region = pick("--s3-region", &["PIKA_S3_REGION", "AWS_REGION"])?;
    let endpoint = pick("--s3-endpoint", &["PIKA_S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])?;
    let access_key = pick("--s3-access-key", &["PIKA_S3_ACCESS_KEY", "AWS_ACCESS_KEY_ID"])?;
    let secret_key = pick("--s3-secret-key", &["PIKA_S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY"])?;
    let Some(bucket) = bucket else { return Ok(None) };
    let region = region.unwrap_or_else(|| "us-east-1".into());
    let endpoint = endpoint.unwrap_or_else(|| {
        let domain = if region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
        format!("https://s3.{region}.{domain}")
    });
    Ok(Some(S3Config {
        bucket,
        region,
        endpoint,
        access_key: access_key.unwrap_or_else(|| "minioadmin".into()),
        secret_key: secret_key.unwrap_or_else(|| "minioadmin".into()),
    }))
}

struct DbOpts {
    s3: Option<S3Config>,
    bucket_dir: Option<PathBuf>,
    owner: Option<String>,
    cfg: EngineConfig,
    retire_delay: Option<i64>,
    cache_dir: Option<PathBuf>,
    cache_disk: u64,
    cache_mem: usize,
    metrics_cache_series: Option<usize>,
    no_hist_groups: bool,
    train_min: Option<u64>,
    train_sample: Option<u64>,
    no_auto_train: bool,
    whole_open: bool,
    term_index: Option<log_object::LogIndexMode>,
    ranked_fields: Vec<String>,
    embed_model_dir: Option<PathBuf>,
    embed_dim: Option<usize>,
    vector_fields: Vec<String>,
    vector_chunk_chars: u32,
}

impl DbOpts {
    fn parse(opts: &mut Opts<'_>) -> Result<Self, String> {
        let s3 = s3_config(opts, |k| std::env::var(k).ok())?;
        let bucket_dir = opts.val(&["--bucket-dir"])?.map(PathBuf::from);
        let owner = opts.val(&["--owner"])?;
        let mut cfg = EngineConfig {
            manifest_interval: opts.parse(&["--manifest-interval-ms"], "an integer")?.unwrap_or(5_000),
            ..Default::default()
        };
        let retire_delay = opts.parse(&["--retire-delay-ms"], "an integer")?;
        if let Some(n) = opts.size("--head-flush-bytes")? { cfg.head_flush_bytes = n; }
        match opts.val(&["--compaction"])?.as_deref() {
            None | Some("adaptive") => {}
            Some("fixed") => cfg.adaptive.fixed_windows = true,
            Some(other) => return Err(format!("--compaction={other}: expected adaptive or fixed")),
        }
        if let Some(n) = opts.size("--fetch-gap-bytes")? { cfg.fetch_gap_bytes = n; }
        if let Some(n) = opts.size("--fetch-align-bytes")? { cfg.fetch_align_bytes = n; }
        if let Some(n) = opts.parse(&["--fetch-parallelism"], "a nonnegative integer")? { cfg.fetch_parallelism = n; }
        if let Some(ms) = opts.parse(&["--peer-refresh-ms"], "a nonnegative integer")? {
            cfg.peer_refresh = Duration::from_millis(ms);
        }
        if let Some(n) = opts.size("--ingest-memory-bytes")? { cfg.ingest_limits.memory_bytes = n; }
        if let Some(n) = opts.size("--tenant-ingest-bytes")? { cfg.ingest_limits.tenant_bytes = n; }
        if let Some(n) = opts.size("--wal-max-bytes")? { cfg.ingest_limits.wal_bytes = n; }

        let mut limits = ResourceLimits::default();
        for (name, field) in [
            ("--memory-bytes", &mut limits.memory_bytes),
            ("--temporary-disk-bytes", &mut limits.temporary_disk_bytes),
            ("--scratch-memory-bytes", &mut limits.scratch_memory_bytes),
            ("--scratch-disk-bytes", &mut limits.scratch_disk_bytes),
            ("--compaction-memory-bytes", &mut limits.compaction_memory_bytes),
            ("--cache-live-memory-bytes", &mut limits.cache_live_memory_bytes),
            ("--request-memory-bytes", &mut limits.request_memory_bytes),
        ] {
            if let Some(n) = opts.size(name)? { *field = n; }
        }
        cfg = cfg.with_resource_limits(limits);

        for (signal, flag) in [
            ("", "--retention"), ("logs", "--logs-retention"),
            ("metrics", "--metrics-retention"), ("traces", "--traces-retention"),
        ] {
            if let Some(v) = opts.val(&[flag])? {
                let d = retention_ms(&v)?;
                if signal.is_empty() {
                    for lvl in ["raw", "1h", "1d"] { cfg.retention.insert(lvl.into(), d); }
                } else {
                    cfg.signal_retention.insert(signal.into(), d);
                }
            }
        }

        let cache_dir = opts.val(&["--cache-dir"])?.map(PathBuf::from);
        let cache_disk = opts.size("--cache-disk-bytes")?.unwrap_or(pikatel::disk_cache::DEFAULT_DISK_CACHE_BYTES);
        let cache_mem = usize::try_from(opts.size("--cache-memory-bytes")?.unwrap_or(64 << 20))
            .map_err(|_| "--cache-memory-bytes exceeds address space".to_string())?;
        let metrics_cache_series = opts.parse(&["--metrics-cache-series"], "a nonnegative integer")?;
        let no_hist_groups = opts.flag("--metrics-no-histogram-groups")?;
        let train_min = opts.size("--train-min-bytes")?;
        let train_sample = opts.size("--train-sample-bytes")?;
        let no_auto_train = opts.flag("--no-auto-train")?;
        let whole_open = opts.flag("--log-whole-open")?;
        let term_index = opts.opt_val("--log-term-index")
            .map(|v| log_object::LogIndexMode::from_flag(v.as_deref())).transpose()?;
        let mut ranked_fields = Vec::new();
        if let Some(names) = opts.val(&["--log-ranked-fields"])? {
            if term_index != Some(log_object::LogIndexMode::Ranked) {
                return Err("--log-ranked-fields requires --log-term-index=ranked".into());
            }
            for name in names.split(',').map(str::trim) {
                if name.is_empty() {
                    return Err("--log-ranked-fields requires nonempty field names".into());
                }
                ranked_fields.push(name.to_owned());
            }
        }
        let embed_model_dir = opts.val(&["--embed-model-dir"])?.map(PathBuf::from);
        let embed_dim: Option<usize> = opts.parse(&["--embed-dim"], "a positive integer")?;
        if embed_dim.is_some() && embed_model_dir.is_none() {
            return Err("--embed-dim requires --embed-model-dir".into());
        }
        let mut vector_fields = Vec::new();
        if let Some(names) = opts.val(&["--log-vector-fields"])? {
            if embed_model_dir.is_none() {
                return Err("--log-vector-fields requires --embed-model-dir".into());
            }
            for name in names.split(',').map(str::trim) {
                if name.is_empty() {
                    return Err("--log-vector-fields requires nonempty field names".into());
                }
                vector_fields.push(name.to_owned());
            }
        }
        let vector_chunk_chars: u32 = opts
            .parse(&["--log-vector-chunk-chars"], "a positive integer")?
            .unwrap_or(log_object::vector_index::DEFAULT_CHUNK_CHARS);
        if !(log_object::vector_index::MIN_CHUNK_CHARS..=log_object::vector_index::MAX_CHUNK_CHARS)
            .contains(&vector_chunk_chars)
        {
            return Err(format!(
                "--log-vector-chunk-chars must be between {} and {}",
                log_object::vector_index::MIN_CHUNK_CHARS,
                log_object::vector_index::MAX_CHUNK_CHARS
            ));
        }
        Ok(Self {
            s3, bucket_dir, owner, cfg, retire_delay, cache_dir, cache_disk, cache_mem,
            metrics_cache_series, no_hist_groups, train_min, train_sample, no_auto_train,
            whole_open, term_index, ranked_fields, embed_model_dir, embed_dim,
            vector_fields, vector_chunk_chars,
        })
    }

    fn open(mut self, dir: &Path, owner_override: Option<String>, read_peers: bool, default_retire_delay: i64, use_wal: bool) -> Result<Arc<UnifiedDb>, String> {
        let bucket: Arc<dyn ObjectStore> = if let Some(cfg) = self.s3 {
            S3Bucket::new(cfg).map_err(|e| e.to_string())?
        } else {
            FsBucket::open(self.bucket_dir.unwrap_or_else(|| dir.join("bucket")))
                .map_err(|e| format!("failed to open bucket directory: {e}"))?
        };
        let bucket: Arc<dyn ObjectStore> = pikatel::storage::MeteredStore::new(bucket);
        let bucket: Arc<dyn ObjectStore> = if let Some(cdir) = self.cache_dir {
            pikatel::disk_cache::DiskCache::open(bucket, cdir, self.cache_disk).map_err(|e| e.to_string())?
        } else {
            bucket
        };
        self.cfg.owner = owner_override
            .or(self.owner)
            .or_else(|| std::env::var("PIKA_OWNER").ok())
            .unwrap_or_else(|| "owner-1".into());
        self.cfg.read_peers = read_peers;
        self.cfg.retire_delay = self.retire_delay.unwrap_or(default_retire_delay);
        self.cfg.spool_dir = dir.join("spool");

        let vec_dir = dir.join("vectors");
        let db = if use_wal {
            let (db, replayed) = UnifiedDb::new_with_wal_and_config(bucket, vec_dir, dir.join("wal"), self.cfg, self.cache_mem)
                .expect("failed to init UnifiedDb with WAL");
            if replayed > 0 { println!("Replayed {replayed} records from WAL"); }
            Arc::new(db)
        } else {
            Arc::new(UnifiedDb::new_with_base_config(bucket, vec_dir, self.cfg, self.cache_mem).expect("failed to init UnifiedDb"))
        };

        let mut mopts = pikatel::metrics::MetricsWriteOptions::default();
        if let Some(n) = self.metrics_cache_series { mopts.cached_series = n; }
        mopts.histogram_groups = !self.no_hist_groups;
        db.metrics.set_write_options(mopts)?;

        let mut policy = TrainPolicy::default();
        if let Some(n) = self.train_min { policy.min_live_bytes = n; }
        if let Some(n) = self.train_sample { policy.sample_bytes = n; }
        db.logs.set_log_index_mode(self.term_index);
        db.logs.set_ranked_fields(self.ranked_fields);
        if let Some(dir) = &self.embed_model_dir {
            let model = pikatel::text::Model2VecWeights::load_dir_with_dim(dir, self.embed_dim)?;
            db.set_embedder(Some(Arc::new(model)));
        }
        db.logs.set_vector_fields(self.vector_fields);
        db.logs.set_vector_chunk_chars(self.vector_chunk_chars)?;
        db.logs.set_whole_open(self.whole_open);
        db.traces.logs_store().set_train_policy((!self.no_auto_train).then_some(policy.clone()));
        db.logs.set_train_policy((!self.no_auto_train).then_some(policy));
        Ok(db)
    }
}

// ---- Command helpers --------------------------------------------------------

/// Raw NDJSON handed to one parse; the store's size-triggered flush bounds the head.
const INGEST_CHUNK: usize = 64 << 20;

/// Streams plain or gzip NDJSON from `target` (`-` = stdin) into the logs head in
/// `INGEST_CHUNK` pieces. Returns (rows, uncompressed bytes).
fn ingest_lines(db: &UnifiedDb, tenant: &str, target: &str) -> Result<(usize, u64), String> {
    let mut input: Box<dyn BufRead> = if target == "-" {
        Box::new(BufReader::with_capacity(1 << 20, std::io::stdin().lock()))
    } else {
        let f = fs::File::open(target).map_err(|e| format!("{target}: {e}"))?;
        Box::new(BufReader::with_capacity(1 << 20, f))
    };
    let is_gz = target.ends_with(".gz")
        || input.fill_buf().map_err(|e| e.to_string())?.starts_with(&[0x1f, 0x8b]);
    let ingest = |chunk: &[u8]| match db.ingest_ndjson(tenant, chunk) {
        Err(e) if e.starts_with("resource exhausted:") => {
            db.flush_all(tenant).map_err(|e| e.to_string())?;
            db.ingest_ndjson(tenant, chunk)
        }
        r => r,
    };
    let (mut chunk, mut rows, mut raw_bytes) = (Vec::new(), 0usize, 0u64);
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
        let mut compressed = Vec::new();
        input.read_to_end(&mut compressed).map_err(|e| e.to_string())?;
        stream_gzip_bytes_lines(&compressed, &mut on_line)?;
    } else {
        let mut line = Vec::new();
        loop {
            line.clear();
            if input.read_until(b'\n', &mut line).map_err(|e| e.to_string())? == 0 { break; }
            if line.last() == Some(&b'\n') { line.pop(); }
            on_line(&line)?;
        }
    }
    if !chunk.is_empty() { rows += ingest(&chunk)?; }
    Ok((rows, raw_bytes))
}

fn collect_tslog_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() { out.push(path.to_path_buf()); return; }
    if let Ok(rd) = fs::read_dir(path) {
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|d| d.path())).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_tslog_files(&p, out);
            } else if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".tslog") || n.ends_with(".tspan")) {
                out.push(p);
            }
        }
    }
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
    for (name, bytes) in &ins.sections { println!("  section {:<10} {:>12} B", name, bytes); }
    for (name, bytes, blocks, modes) in &ins.columns {
        println!("    - {:<32} {:>12} B in {:>4} blocks  {}", name.escape_debug(), bytes, blocks, modes.join(","));
    }
}

fn lock_directory(dir: &Path) -> Result<fs::File, String> {
    use std::os::fd::AsRawFd;
    let lock = fs::OpenOptions::new().create(true).truncate(false).read(true).write(true)
        .open(dir.join("LOCK")).map_err(|e| e.to_string())?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err("another server owns this data directory".into());
    }
    Ok(lock)
}

// ---- Entrypoint -------------------------------------------------------------

fn main() {
    pikatel::configure_allocator();
    #[cfg(all(feature = "jemalloc-stats", target_os = "linux"))]
    pikatel::jemalloc_stats::spawn_reporter_from_env();

    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else { print_help(None, false); return; };
    let rest = &args[2..];

    match cmd {
        "-h" | "--help" => print_help(None, false),
        "-V" | "--version" | "version" => println!("pikatel {}", env!("CARGO_PKG_VERSION")),
        "help" => {
            let all = rest.iter().any(|a| matches!(a.as_str(), "-a" | "--all" | "--help-all"));
            let target = rest.iter().find(|a| !a.starts_with('-')).map(String::as_str);
            print_help(target, all);
        }
        "serve" | "up" | "serve-unified" => {
            const HINT: &str = "Run 'pikatel serve --help' for usage.";
            let mut opts = Opts::new(rest);
            if let Some(all) = opts.help_mode() { print_help(Some("serve"), all); return; }
            if let Err(e) = (|| -> Result<(), String> {
                let flag_dir = opts.val(&["-d", "--dir"])?;
                let listen: std::net::IpAddr = opts.parse(&["--listen"], "an IPv4 or IPv6 address")?
                    .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED));
                let port: u16 = opts.parse(&["-p", "--port"], "a port number (0-65535)")?.unwrap_or(8080);
                let addr = std::net::SocketAddr::new(listen, port).to_string();
                let fleet = opts.val(&["--fleet"])?.map(|path| {
                    fs::read(path).map_err(|e| format!("fleet: {e}"))
                        .and_then(|b| pikatel::fleet::Fleet::from_json(&b).map_err(|e| format!("fleet: {e}")))
                }).transpose()?;
                let flush_ms: u64 = opts.parse(&["--flush-ms"], "a nonnegative integer")?.unwrap_or(600_000);
                let maintain_ms: u64 = opts.parse(&["--maintain-ms"], "a nonnegative integer")?.unwrap_or(300_000);
                let no_wal = opts.flag("--no-wal")?;
                let wal_sync = opts.val(&["--wal-sync"])?.unwrap_or_else(|| "1s".into());
                let sync_every = match wal_sync.as_str() {
                    "batch" | "off" => None,
                    s => Some(parse_sync_interval(s).ok_or("--wal-sync must be batch, off, or an interval such as 100ms or 1s")?),
                };
                let token = opts.val(&["--auth-token"])?.or_else(|| std::env::var("PIKATEL_TOKEN").ok());
                let max_conns: u64 = opts.parse(&["--max-connections"], "a nonnegative integer")?
                    .unwrap_or(if fleet.is_some() { 256 } else { 0 });

                let db_opts = DbOpts::parse(&mut opts)?;
                let pos = opts.finish()?;
                if pos.len() > 1 { return Err(format!("unexpected argument '{}'", pos[1])); }
                let dir = resolve_dir(flag_dir, pos.first().copied())?;

                let owner_override = if let Some(f) = &fleet {
                    if db_opts.owner.as_deref().is_some_and(|o| o != f.node) {
                        return Err("--owner must match fleet node".into());
                    }
                    Some(f.node.clone())
                } else {
                    None
                };
                let is_gateway = fleet.as_ref().is_some_and(|f| f.gateway);
                let use_wal = !no_wal && !is_gateway;
                fs::create_dir_all(&dir).map_err(|e| format!("data directory: {e}"))?;
                let _lock = lock_directory(&dir)?;
                let exit_signals = use_wal.then(block_exit_signals);
                let db = db_opts.open(&dir, owner_override, fleet.is_none(), if fleet.is_some() { 600_000 } else { 5_000 }, use_wal)?;
                if let Some(f) = &fleet {
                    if !f.gateway { f.register_local_tenants(&db).map_err(|e| format!("fleet startup: {e}"))?; }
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
                let _worker = ((flush_ms > 0 || maintain_ms > 0) && !is_gateway)
                    .then(|| db.start_background_workers(flush_ms, maintain_ms));
                println!("pikatel listening on http://{addr} (dir={}, wal={use_wal}, wal_sync={wal_sync}, flush_ms={flush_ms})", dir.display());
                let mut srv = HttpServer::new(db).with_max_connections(max_conns).with_auth_token(token)?;
                if let Some(f) = fleet { srv = srv.with_fleet(f).map_err(|e| format!("fleet: {e}"))?; }
                if let Err(e) = srv.serve(&addr, None) { eprintln!("server error: {e}"); std::process::exit(1); }
                Ok(())
            })() { die(e, Some(HINT)); }
        }
        "ingest" => {
            const HINT: &str = "Run 'pikatel ingest --help' for usage.";
            let mut opts = Opts::new(rest);
            if let Some(all) = opts.help_mode() { print_help(Some("ingest"), all); return; }
            let dir = PathBuf::from(opts.val(&["-d", "--dir"]).unwrap_or_else(|e| die(e, Some(HINT))).unwrap_or_else(|| DEFAULT_DIR.into()));
            let tenant = opts.val(&["-t", "--tenant"]).unwrap_or_else(|e| die(e, Some(HINT))).unwrap_or_else(|| "default".into());
            let db_opts = DbOpts::parse(&mut opts).unwrap_or_else(|e| die(e, Some(HINT)));
            let pos = opts.finish().unwrap_or_else(|e| die(e, Some(HINT)));
            if pos.len() > 1 { die(format!("unexpected argument '{}'", pos[1]), Some(HINT)); }
            let target = pos.first().copied().unwrap_or("-");
            let db = db_opts.open(&dir, None, true, 5_000, false).unwrap_or_else(|e| die(e, Some(HINT)));

            let start = Instant::now();
            let (rows, raw_bytes) = ingest_lines(&db, &tenant, target).unwrap_or_else(|e| {
                eprintln!("error: ingest stopped, earlier rows may be partly stored: {e}"); std::process::exit(1);
            });
            if let Err(e) = db.flush_all(&tenant) {
                eprintln!("error: flush failed; unflushed rows were not stored: {e}"); std::process::exit(1);
            }
            let _ = db.logs.engine().commit_manifests();
            let objs = db.logs.engine().list_objects(&tenant).unwrap_or_default();
            let stored: u64 = objs.iter().map(|m| m.size).sum();
            let ratio = if stored > 0 { raw_bytes as f64 / stored as f64 } else { 0.0 };
            let elapsed = start.elapsed().as_secs_f64().max(1e-6);
            println!("Ingested {rows} rows in {elapsed:.2}s ({:.0} rows/sec)", rows as f64 / elapsed);
            println!("Raw NDJSON: {raw_bytes} bytes -> Stored .tslog: {stored} bytes ({ratio:.2}x compression across {} objects)", objs.len());
        }
        "maintain" => {
            const HINT: &str = "Run 'pikatel maintain --help' for usage.";
            let mut opts = Opts::new(rest);
            if let Some(all) = opts.help_mode() { print_help(Some("maintain"), all); return; }
            let flag_dir = opts.val(&["-d", "--dir"]).unwrap_or_else(|e| die(e, Some(HINT)));
            let tenant = opts.val(&["-t", "--tenant"]).unwrap_or_else(|e| die(e, Some(HINT))).unwrap_or_else(|| "default".into());
            let now_ms: i64 = opts.parse(&["--now-ms"], "an integer").unwrap_or_else(|e| die(e, Some(HINT)))
                .unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0));
            let recompact = opts.flag("--recompact").unwrap_or_else(|e| die(e, Some(HINT)));
            let db_opts = DbOpts::parse(&mut opts).unwrap_or_else(|e| die(e, Some(HINT)));
            let pos = opts.finish().unwrap_or_else(|e| die(e, Some(HINT)));
            if pos.len() > 1 { die(format!("unexpected argument '{}'", pos[1]), Some(HINT)); }
            let dir = resolve_dir(flag_dir, pos.first().copied()).unwrap_or_else(|e| die(e, Some(HINT)));
            let db = db_opts.open(&dir, None, true, 5_000, false).unwrap_or_else(|e| die(e, Some(HINT)));

            let start = Instant::now();
            if let Err(e) = db.maintain_settled_ns(&tenant, now_ms.saturating_mul(1_000_000)) {
                eprintln!("maintain failed: {e}"); std::process::exit(1);
            }
            if recompact {
                db.logs.engine().recompact(&tenant).expect("logs recompact failed");
                db.traces.logs_store().engine().recompact(&tenant).expect("traces recompact failed");
            }
            let mut by_level: std::collections::BTreeMap<String, (usize, u64)> = Default::default();
            for o in db.logs.engine().list_objects(&tenant).unwrap_or_default() {
                let e = by_level.entry(o.level).or_default();
                e.0 += 1; e.1 += o.size;
            }
            println!("Maintained tenant {tenant} in {:.2}s", start.elapsed().as_secs_f64());
            for (level, (n, bytes)) in by_level { println!("logs {level}: {n} objects, {bytes} bytes"); }
        }
        "sql" => {
            const HINT: &str = "Run 'pikatel sql --help' for usage.";
            let mut opts = Opts::new(rest);
            if let Some(all) = opts.help_mode() { print_help(Some("sql"), all); return; }
            if !pikatel::sql_addon::AVAILABLE { eprintln!("{}", pikatel::sql_addon::DISABLED); std::process::exit(2); }
            let dir = PathBuf::from(opts.val(&["-d", "--dir"]).unwrap_or_else(|e| die(e, Some(HINT))).unwrap_or_else(|| DEFAULT_DIR.into()));
            let tenant = opts.val(&["-t", "--tenant"]).unwrap_or_else(|e| die(e, Some(HINT))).unwrap_or_else(|| "default".into());
            let as_json = opts.flag("--json").unwrap_or_else(|e| die(e, Some(HINT)));
            let db_opts = DbOpts::parse(&mut opts).unwrap_or_else(|e| die(e, Some(HINT)));
            let pos = opts.finish().unwrap_or_else(|e| die(e, Some(HINT)));
            let [query] = pos.as_slice() else {
                let msg = if pos.is_empty() { "missing required <query> argument".into() } else { format!("unexpected argument '{}'", pos[1]) };
                die(msg, Some(HINT));
            };
            let db = db_opts.open(&dir, None, true, 5_000, false).unwrap_or_else(|e| die(e, Some(HINT)));
            match db.query_sql(&tenant, query) {
                Ok(tbl) if as_json => println!("{}", tbl.to_json()),
                Ok(tbl) => print!("{}", tbl.format_ascii_table()),
                Err(e) => { eprintln!("SQL error: {}", e.message); std::process::exit(1); }
            }
        }
        "inspect" => {
            const HINT: &str = "Run 'pikatel inspect --help' for usage.";
            let mut opts = Opts::new(rest);
            if opts.help_mode().is_some() { print_help(Some("inspect"), false); return; }
            let term = opts.val(&["--term"]).unwrap_or_else(|e| die(e, Some(HINT)));
            if let Some(w) = &term {
                if w.is_empty() || !w.bytes().all(pikatel::text::is_word_byte) {
                    die("--term requires one word of ASCII letters, digits, or underscores", Some(HINT));
                }
            }
            let pos = opts.finish().unwrap_or_else(|e| die(e, Some(HINT)));
            if pos.len() > 1 { die(format!("unexpected argument '{}'", pos[1]), Some(HINT)); }
            let target = PathBuf::from(pos.first().copied().unwrap_or(DEFAULT_DIR));
            let mut files = Vec::new();
            collect_tslog_files(&target, &mut files);
            if files.is_empty() { eprintln!("No .tslog or .tspan files found under {}", target.display()); std::process::exit(1); }
            let mut failed = false;
            for f in files {
                let Ok(bytes) = fs::read(&f).map_err(|e| { eprintln!("Failed to read {}: {e}", f.display()); failed = true; }) else { continue };
                match pikatel::text::store_view::inspect(&bytes) {
                    Ok(ins) => {
                        print_native_inspection(&f, bytes.len(), &ins);
                        if let Some(word) = &term {
                            match pikatel::text::store_view::inspect_term(&bytes, word.as_bytes()) {
                                Ok(r) => print_term_inspection(word, r),
                                Err(e) => { eprintln!("Failed to inspect term in {}: {e}", f.display()); failed = true; }
                            }
                        }
                    }
                    Err(e) => { eprintln!("Failed to inspect {}: {e}", f.display()); failed = true; }
                }
            }
            if failed { std::process::exit(1); }
        }
        "profile" => {
            const HINT: &str = "Run 'pikatel profile --help' for usage.";
            let Some(sub) = rest.first().map(String::as_str) else { print_help(Some("profile"), false); return; };
            if matches!(sub, "-h" | "--help" | "help") { print_help(Some("profile"), false); return; }
            if !matches!(sub, "show" | "train" | "set") {
                die(format!("unknown profile subcommand '{sub}' (expected show, train, or set)"), Some(HINT));
            }
            let mut opts = Opts::new(&rest[1..]);
            if opts.help_mode().is_some() { print_help(Some("profile"), false); return; }
            if let Err(e) = (|| -> Result<(), String> {
                let flag_dir = opts.val(&["-d", "--dir"])?;
                let tenant = opts.val(&["-t", "--tenant"])?.unwrap_or_else(|| "default".into());
                let root = opts.val(&["--root"])?.unwrap_or_else(|| "logs".into());
                let sample_bytes = if sub == "train" { opts.size("--sample-bytes")?.unwrap_or(TrainPolicy::default().sample_bytes) } else { 0 };
                let max_rows = if sub == "train" { opts.parse(&["--max-rows"], "a nonnegative integer")?.unwrap_or(TRAIN_MAX_ROWS) } else { 0 };
                let bucket_dir = opts.val(&["--bucket-dir"])?.map(PathBuf::from);
                let s3 = s3_config(&mut opts, |k| std::env::var(k).ok())?;
                let pos = opts.finish()?;
                let (action, pos_dir) = match (sub, pos.as_slice()) {
                    ("show", []) => (ProfileAction::Show, None),
                    ("show", [d]) => (ProfileAction::Show, Some(*d)),
                    ("train", []) => (ProfileAction::Train { sample_bytes, max_rows }, None),
                    ("train", [d]) => (ProfileAction::Train { sample_bytes, max_rows }, Some(*d)),
                    ("set", []) => return Err("missing required <hash> argument".into()),
                    ("set", [h]) => (ProfileAction::Set { hash: (*h).into() }, None),
                    ("set", [h, d]) => (ProfileAction::Set { hash: (*h).into() }, Some(*d)),
                    (_, extra) => return Err(format!("unexpected argument '{}'", extra[extra.len() - 1])),
                };
                let dir = resolve_dir(flag_dir, pos_dir)?;
                let bucket: Arc<dyn ObjectStore> = if let Some(cfg) = s3 {
                    S3Bucket::new(cfg).map_err(|e| e.to_string())?
                } else {
                    FsBucket::open(bucket_dir.unwrap_or_else(|| dir.join("bucket"))).map_err(|e| e.to_string())?
                };
                if let Err(e) = run_profile_action(&*bucket, &root, &tenant, action) {
                    eprintln!("error: {e}"); std::process::exit(1);
                }
                Ok(())
            })() { die(e, Some(HINT)); }
        }
        other => die(format!("unknown command '{other}'"), Some("Run 'pikatel --help' to see available commands.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vecs(xs: &[&str]) -> Vec<String> { xs.iter().map(|s| (*s).into()).collect() }

    #[test]
    fn opts_handles_flags_positionals_and_unknowns() {
        let raw = vecs(&["-p", "9090", "/data", "--cache-disk-bytes=32GiB", "--no-wal"]);
        let mut o = Opts::new(&raw);
        assert_eq!(o.parse::<u16>(&["-p", "--port"], "port").unwrap(), Some(9090));
        assert_eq!(o.size("--cache-disk-bytes").unwrap(), Some(32 << 30));
        assert!(o.flag("--no-wal").unwrap());
        assert_eq!(o.finish().unwrap(), vec!["/data"]);

        let bad = vecs(&["--prot=8080"]);
        assert!(Opts::new(&bad).finish().is_err());
        let missing = vecs(&["--port"]);
        assert!(Opts::new(&missing).val(&["--port"]).is_err());
    }

    #[test]
    fn s3_bucket_uses_the_regional_aws_endpoint() {
        let raw = vecs(&["--s3-bucket=telemetry"]);
        let cfg = s3_config(&mut Opts::new(&raw), |_| None).unwrap().unwrap();
        assert_eq!((cfg.bucket.as_str(), cfg.region.as_str(), cfg.endpoint.as_str()),
            ("telemetry", "us-east-1", "https://s3.us-east-1.amazonaws.com"));

        for (region, endpoint) in [
            ("eu-west-1", "https://s3.eu-west-1.amazonaws.com"),
            ("cn-north-1", "https://s3.cn-north-1.amazonaws.com.cn"),
        ] {
            let cfg = s3_config(&mut Opts::new(&raw), |k| (k == "AWS_REGION").then(|| region.into())).unwrap().unwrap();
            assert_eq!((cfg.region.as_str(), cfg.endpoint.as_str()), (region, endpoint));
        }
    }

    #[test]
    fn s3_endpoint_overrides_require_a_bucket() {
        let env = |k: &str| (k == "AWS_ENDPOINT_URL_S3").then(|| "http://localhost:9000".into());
        assert!(s3_config(&mut Opts::new(&[]), env).unwrap().is_none());
        let a = vecs(&["--s3-bucket=telemetry"]);
        assert_eq!(s3_config(&mut Opts::new(&a), env).unwrap().unwrap().endpoint, "http://localhost:9000");
        let b = vecs(&["--s3-bucket=telemetry", "--s3-endpoint=http://localhost:9001"]);
        assert_eq!(s3_config(&mut Opts::new(&b), env).unwrap().unwrap().endpoint, "http://localhost:9001");
    }

    #[test]
    fn wal_sync_interval_parses_ms_and_s() {
        assert_eq!(parse_sync_interval("100ms"), Some(Duration::from_millis(100)));
        assert_eq!(parse_sync_interval("2s"), Some(Duration::from_secs(2)));
        for bad in ["0ms", "1m", "ms", "1.5s", "-1s"] { assert_eq!(parse_sync_interval(bad), None, "{bad}"); }
    }
}
