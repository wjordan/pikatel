"""The engines the suite can measure, by name.

A released engine is a pinned release archive, verified by its sha256 and unpacked into
the cache on first use. Each runs in its single-binary mode with its documented defaults
except the settings in its `notes`, which say why each differs; they are recorded with
every run, as is the full command line and configuration file.
"""
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from urllib.parse import quote
from pathlib import Path

from . import corpus, dialects, search, sql
from .engine import Engine, Http, Pikatel, TsdbRs, free_port
from .process import Phase


def quiet(listing, still_s=1.0, poll_s=0.1, limit_s=600):
    """Returns once `listing()` has stayed the same for `still_s` seconds."""
    last, since, deadline = None, time.monotonic(), time.monotonic() + limit_s
    while time.monotonic() < deadline:
        now = listing()
        if now != last:
            last, since = now, time.monotonic()
        elif time.monotonic() - since >= still_s:
            return
        time.sleep(poll_s)
    raise RuntimeError("stored state did not settle")


def tree(root):
    """Sorted (path, size) of every file under `root`."""
    out = []
    for folder, _, files in os.walk(root):
        for name in files:
            try:
                out.append((os.path.join(folder, name), os.path.getsize(os.path.join(folder, name))))
            except OSError:  # removed while listed
                pass
    return sorted(out)


class Released(Engine):
    archive = sha256 = member = ""  # release URL, its digest, the executable's path inside it
    notes = ()                      # every setting that differs from the engine's defaults, and why
    on_request = ()                 # those of them that stop time-driven work; a streamed corpus leaves them at their defaults
    config_text = ""                # written to `config.yaml` in the work directory, if any
    config_name = "config.yaml"

    @classmethod
    def prepare(cls, cache):
        path = Path(cache) / f"{cls.name}-{cls.version}" / Path(cls.member).name
        if path.exists():
            return path
        try:
            with urllib.request.urlopen(cls.archive, timeout=600) as response:
                data = response.read()
        except OSError:
            data = subprocess.check_output(["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                                            "--retry", "3", "--retry-all-errors", "--connect-timeout", "20",
                                            "--max-time", "180", cls.archive], timeout=240)
        digest = hashlib.sha256(data).hexdigest()
        if digest != cls.sha256:
            raise RuntimeError(f"{cls.archive}: sha256 {digest}, pinned {cls.sha256}")
        if cls.archive.endswith(".zip"):
            binary = zipfile.ZipFile(io.BytesIO(data)).read(cls.member)
        elif cls.archive.endswith((".tar.gz", ".tgz")):
            binary = tarfile.open(fileobj=io.BytesIO(data)).extractfile(cls.member).read()
        else:
            binary = data
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(binary)
        part.chmod(0o755)
        part.rename(path)
        return path

    def config(self):
        return {"version": self.version, "archive_sha256": self.sha256, "args": self.args(),
                "config_file": self.config_text, "notes": [*self.notes, *(() if self.stream else self.on_request)],
                "cpus": len(self.cores) if self.cores else None, "object_store": self.object_store}

    def args(self):
        """Command-line arguments; `{port}`, `{data}` and `{config}` are filled in at start."""
        return []

    def command(self):
        config = self.workdir / self.config_name
        values = dict(port=self.port, data=self.workdir / "data", config=config,
                      work=self.workdir, endpoint=self.endpoint.removeprefix("http://"))
        if self.config_text:
            config.write_text(self.config_text.format(**values, **self.ports()))
        return [self.binary, *(a.format(**values) for a in self.args())]

    def ports(self):
        return {}

    def push(self, signal_name, body, headers, flush=False):
        return self.request("POST", self.push_paths[signal_name], body, headers)

    def graceful_stop(self):
        """Ends the process as an orchestrator would, and waits for it to exit without
        reaping it, so the phase still reads its counters; `stop` reaps it later."""
        self.proc.send_signal(signal.SIGTERM)
        os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT)


class LocalDisk(Released):
    """An engine whose data directory is its storage: a cold start keeps it."""
    object_store = False

    def wipe(self):
        self.stop()

    def stored(self, store):
        files = tree(self.workdir / "data")
        return {"stored_bytes": sum(size for _, size in files), "stored_objects": len(files)}

    def settle(self, store):
        quiet(lambda: tree(self.workdir / "data"))


class Prometheus(LocalDisk):
    """Every remote-write request is in the write-ahead log when it is acknowledged, and
    the log is written to the data directory at once, so there is nothing to flush.
    Head blocks are compacted only once the head spans 1.5 block ranges (3 h), which no
    corpus here reaches, so its lasting form is the log and the head chunks."""
    name, version = "prometheus", "3.16.0"
    archive = (f"https://github.com/prometheus/prometheus/releases/download/v{version}/"
               f"prometheus-{version}.linux-amd64.tar.gz")
    sha256 = "68727009472a2c02e1ff7f062fd5b3e637285bffc8fc2d340c76fb449d6e0f34"
    member = f"prometheus-{version}.linux-amd64/prometheus"
    signals = ("metrics",)
    dialects = {"metrics": dialects.PromQL()}
    push_paths = {"metrics": "/api/v1/write"}
    health = "/-/ready"
    config_text = "# no scrape targets: samples arrive by remote write\n"
    notes = ("--web.enable-remote-write-receiver: the workload writes by remote write",)

    def args(self):
        return ["--config.file={config}", "--storage.tsdb.path={data}", "--web.listen-address=127.0.0.1:{port}",
                "--web.enable-remote-write-receiver"]


def gauge(text, name):
    """Sum of a metric's samples in a Prometheus text exposition."""
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
               if line.startswith(name) and line[len(name)] in " {")


LOKI_CONFIG = """\
auth_enabled: false
analytics:
  reporting_enabled: false
server:
  http_listen_address: 127.0.0.1
  http_listen_port: {port}
  grpc_listen_address: 127.0.0.1
  grpc_listen_port: {grpc}
  grpc_server_max_recv_msg_size: 1073741824
  grpc_server_max_send_msg_size: 1073741824
  log_level: warn
common:
  instance_addr: 127.0.0.1
  path_prefix: {data}
  replication_factor: 1
  ring:
    kvstore:
      store: inmemory
  storage:
    s3:
      endpoint: {endpoint}
      bucketnames: bench
      access_key_id: bench
      secret_access_key: bench
      insecure: true
      s3forcepathstyle: true
schema_config:
  configs:
    - from: 2000-01-01
      store: tsdb
      object_store: s3
      schema: v13
      index:
        prefix: index_
        period: 24h
ingester:
  flush_check_period: {flush_check}
  lifecycler:
    min_ready_duration: 0s
  wal:
    checkpoint_duration: {checkpoint}
ingester_client:
  grpc_client_config:
    max_recv_msg_size: 1073741824
frontend:
  scheduler_address: 127.0.0.1:{grpc}
frontend_worker:
  scheduler_address: 127.0.0.1:{grpc}
storage_config:
  index_cache_validity: 1000000h
query_range:
  cache_index_stats_results: false
  cache_volume_results: false
  cache_series_results: false
  cache_label_results: false
limits_config:
  reject_old_samples: false
  ingestion_rate_mb: 100000
  ingestion_burst_size_mb: 100000
  per_stream_rate_limit: 100GB
  per_stream_rate_limit_burst: 100GB
  max_query_length: 0
  max_line_size: 0
  max_entries_limit_per_query: 0
  max_query_series: 1000000
  query_timeout: 10m
"""


class Loki(Released):
    """Loki's TSDB index reaches the bucket only when the ingester rotates its index
    head, every 15 minutes of wall-clock time, or when the process shuts down; neither
    can be configured shorter. A flush therefore writes chunks only, and settle ends with
    a graceful shutdown so the index is shipped. The compactor waits one compaction
    interval (10 min) after start before its first run, so it never runs here and the
    index stays as shipped."""
    name, version = "loki", "3.7.10"
    archive = f"https://github.com/grafana/loki/releases/download/v{version}/loki-linux-amd64.zip"
    sha256 = "200e74f7e631969bd0f2a066a2e1d33cdea9b3c0801aaaa7d78947c4ac29bddb"
    member = "loki-linux-amd64"
    signals = ("logs",)
    dialects = {"logs": dialects.LogQL()}
    push_paths = {"logs": "/loki/api/v1/push"}
    health = "/ready"
    config_text = LOKI_CONFIG
    notes = (
        "analytics.reporting_enabled=false: no usage reports from the benchmark host",
        "server and ingester_client gRPC message limits 1 GiB: whole-corpus read-backs pass between querier, "
        "frontend and ingester in one response",
        "ingester.lifecycler.min_ready_duration=0s: the 15 s readiness delay is a fixed rollout pause, not work",
        "frontend.scheduler_address and frontend_worker.scheduler_address set to this process: without them the "
        "frontend and querier find the scheduler through its ring, polled every 3-10 s, and the scheduler takes "
        "requests only after a ring check, so every start waits several seconds",
        "storage_config.index_cache_validity=1000000h: in single-binary mode the querier asks the ingester (which "
        "also reads the store) only for queries ending within max_chunk_age + this delay + 20 min of the wall "
        "clock; the corpora are years old, so unflushed rows would otherwise never be visible. It has no other "
        "effect with a TSDB index than keeping shipped index files on local disk longer",
        "query_range.cache_{index_stats,volume,series,label}_results=false: result caches off "
        "(cache_results is off by default); the embedded chunk cache stays on at its default",
        "limits: reject_old_samples=false, ingestion and per-stream rate limits raised, max_line_size=0, max_query_length=0 "
        "(a corpus spans 103 days), max_entries_limit_per_query=0, max_query_series=1e6, query_timeout=10m",
        "schema from 2000-01-01 (a corpus is from 2008)",
    )
    on_request = (
        "ingester.flush_check_period=24h (30s): no time-driven chunk flushes; the harness flushes (POST /flush)",
        "ingester.wal.checkpoint_duration=24h (5m): no time-driven WAL checkpoints",
    )

    def args(self):
        return ["-config.file={config}"]

    def ports(self):
        flush_check, checkpoint = ("30s", "5m") if self.stream else ("24h", "24h")
        return {"grpc": free_port(), "flush_check": flush_check, "checkpoint": checkpoint}

    def push(self, signal_name, body, headers, flush=False):
        status, reply, seconds = super().push(signal_name, body, headers)
        if flush and status in (200, 204):
            seconds += self.flush()
        return status, reply, seconds

    def flush(self):
        """Flushes every in-memory chunk to the bucket and waits until all are written:
        a flushed chunk leaves memory at the next flush sweep, so none left means done."""
        began = time.perf_counter()
        while True:
            status, body, _ = self.request("POST", "/flush")
            if status != 204:
                raise RuntimeError(f"flush failed: {status} {body[:200]!r}")
            if gauge(self.request("GET", "/metrics")[1].decode(), "loki_ingester_memory_chunks") == 0:
                return time.perf_counter() - began
            time.sleep(0.01)

    def settle(self, store):
        self.flush()
        self.graceful_stop()


TEMPO_CONFIG = """\
server:
  http_listen_address: 127.0.0.1
  http_listen_port: {port}
  grpc_listen_address: 127.0.0.1
  grpc_listen_port: {grpc}
  log_level: warn
usage_report:
  reporting_enabled: false
memberlist:
  bind_addr: [127.0.0.1]
  bind_port: {gossip}
distributor:
  receivers:
    otlp:
      protocols:
        http:
          endpoint: 127.0.0.1:{otlp}
live_store:
  wal:
    path: {data}/live-store/traces
    ingestion_time_range_slack: 100000h
  shutdown_marker_dir: {data}/live-store/shutdown-marker
  flush_check_period: 100ms
  max_trace_idle: 0s
  max_block_duration: 100ms
backend_scheduler:
  local_work_path: {data}/backend-scheduler
storage:
  trace:
    backend: s3
    s3:
      bucket: bench
      endpoint: {endpoint}
      access_key: bench
      secret_key: bench
      insecure: true
      forcepathstyle: true
    wal:
      path: {data}/wal
query_frontend:
  metrics:
    max_duration: 0s
  search:
    max_duration: 0s
    query_backend_after: {backend_after}
overrides:
  defaults:
    ingestion:
      rate_limit_bytes: 100000000000
      burst_size_bytes: 100000000000
    compaction:
      compaction_disabled: true
"""


class Tempo(Released):
    """Tempo's single binary keeps spans in its live store, cuts them into blocks on a
    timer and writes completed blocks to the bucket; nothing can ask it to flush, and a
    shutdown leaves unwritten blocks on local disk. The timers are therefore shortened
    so a flush is the wait for the bucket to hold every pushed span. Searches are routed
    by wall-clock age: newer than `query_backend_after` to the live store, older to the
    bucket. The corpora are years old, so before settle that setting is raised to send
    every search to the live store, which then holds all the data, and after settle it
    is back at its default, when the bucket holds all of it."""
    name, version = "tempo", "3.1.1"
    archive = f"https://github.com/grafana/tempo/releases/download/v{version}/tempo_{version}_linux_amd64.tar.gz"
    sha256 = "cc7efc370d2e5cfdf93792060da4ea9d6c2a3aae348ccc95cbaaaf3393e1d339"
    member = "tempo"
    signals = ("traces",)
    dialects = {"traces": dialects.TempoTraceQL()}
    push_paths = {"traces": "/v1/traces"}
    health = "/ready"
    config_text = TEMPO_CONFIG
    settled = False
    visible_after_s = 0.5  # until the live store cuts the newest spans into a block
    notes = (
        "usage_report.reporting_enabled=false: no usage reports from the benchmark host",
        "server, memberlist and OTLP/HTTP receiver on free loopback ports; WAL, live-store and scheduler "
        "paths in the work directory",
        "live_store.flush_check_period=100ms (5s), max_trace_idle=0s (5s), max_block_duration=100ms (30s): "
        "spans reach a block and the bucket only on these timers and nothing can ask for it, so they are made "
        "near-immediate; a flush waits for every pushed span to be in the bucket. Spans are searchable only "
        "once cut into a block, so fresh data is hidden for up to one check period (5-10 s by default)",
        "live_store.wal.ingestion_time_range_slack=100000h (2m): with the default, a block of years-old spans "
        "is recorded as covering the time it was written, so no time-bounded search over the corpus finds it",
        "query_frontend.search.query_backend_after=100000h before settle, default 15m after: searches are "
        "routed by wall-clock age, so years-old spans would be searched for only in the bucket even while they "
        "are in the live store; before settle every search goes to the live store, which then holds all the "
        "data, and after settle to the bucket, which then holds all of it",
        "query_frontend.search.max_duration=0 (168h): a corpus spans three years",
        "overrides ingestion rate_limit_bytes and burst_size_bytes raised to 1e11",
        "overrides compaction.compaction_disabled=true: compaction and retention are time-driven (first run "
        "after a minute) and cannot be asked for, so they are off and the blocks stay as flushed. Retention "
        "would also delete every corpus block, all older than the 14-day default",
        "no query result caches are configured by default, so none are turned off",
    )

    def args(self):
        return ["-config.file={config}"]

    def ports(self):
        self.otlp = free_port()
        return {"grpc": free_port(), "gossip": free_port(), "otlp": self.otlp,
                "backend_after": "15m" if self.settled else "100000h"}

    def push(self, signal_name, body, headers, flush=False):
        if getattr(self, "receiver", None) is None or self.receiver.port != self.otlp:
            self.receiver = Http(self.otlp)
        status, reply, seconds = self.receiver.request("POST", self.push_paths[signal_name], body, headers)
        if flush and status == 200:
            seconds += self.flush()
        return status, reply, seconds

    def flush(self, still_s=0.3):
        """Waits until no span is waiting to be cut into a block, completed or written, and
        that has held for longer than a cut takes (`flush_check_period` + `max_block_duration`)."""
        began = since = time.perf_counter()
        while True:
            text = self.request("GET", "/metrics")[1].decode()
            cut, done, written = (gauge(text, f"tempo_live_store_{name}") for name in
                                  ("blocks_cut_total", "blocks_completed_total", "local_blocks_flushed_total"))
            if gauge(text, "tempo_live_store_live_traces") or gauge(text, "tempo_live_store_complete_queue_length") \
                    or not cut == done == written:
                since = time.perf_counter()
            elif time.perf_counter() - since >= still_s:
                return time.perf_counter() - began
            time.sleep(0.02)

    def settle(self, store):
        self.flush()
        quiet(store.listing)
        self.settled = True  # takes effect at the next start


class VictoriaMetrics(LocalDisk):
    """Samples are buffered in memory: `/internal/force_flush` makes them searchable, and
    they reach disk on a timer (`-inmemoryDataFlushInterval`), so a flush waits for that.
    Parts are merged in the background, so settle waits for the data directory to stop
    changing."""
    name, version = "victoriametrics", "1.156.0"
    archive = (f"https://github.com/VictoriaMetrics/VictoriaMetrics/releases/download/v{version}/"
               f"victoria-metrics-linux-amd64-v{version}.tar.gz")
    sha256 = "54409ea381db0316f0bf6f242c718bc498085eb1eb37520b73526e6d86891601"
    member = "victoria-metrics-prod"
    signals = ("metrics",)
    dialects = {"metrics": dialects.MetricsQL()}
    push_paths = {"metrics": "/api/v1/write"}
    health = "/health"
    received = "vm_rows_received_by_storage_total"
    visible_after_s = 3.0  # unflushed rows become searchable on a timer, a second or two after the write
    value_tolerance = 1e-12  # sample values are kept to about 13 significant digits
    part_metrics = ("vm_rows", "vm_parts", "vm_pending_rows")
    notes = (
        "-retentionPeriod=100y (1 month): samples older than the retention period are dropped, and the "
        "corpora are years old",
        "-search.disableCache: the rollup result cache is off; the index and part caches cannot be turned off",
        "-search.maxQueryDuration=10m (30s)",
        "-search.minStalenessInterval=5m (derived from the scrape interval): a series that stops is answered for "
        "five minutes after its last sample, as PromQL defines",
        "MetricsQL rate() does not extrapolate to window edges; rate classes are checked against MetricsQL's rate formula",
    )
    on_request = (
        "-inmemoryDataFlushInterval=1s (5s), its minimum: acknowledged samples reach disk only on this timer, "
        "about 4 s after a flush at this setting",
    )

    def args(self):
        return ["-storageDataPath={data}", "-httpListenAddr=127.0.0.1:{port}", "-retentionPeriod=100y",
                "-search.disableCache", "-search.maxQueryDuration=10m", "-search.minStalenessInterval=5m",
                *(() if self.stream else ("-inmemoryDataFlushInterval=1s",))]

    def push(self, signal_name, body, headers, flush=False):
        status, reply, seconds = super().push(signal_name, body, headers)
        if flush and status in (200, 204):
            seconds += self.flush()
        return status, reply, seconds

    def await_visible(self, still_s=1.0, limit_s=60.0):
        """Wait for VictoriaMetrics's background flush to make all acknowledged rows
        searchable (in memory or on disk) without forcing a disk flush."""
        deadline = time.monotonic() + limit_s
        since = time.monotonic()
        rows, _, pending = self.part_metrics
        while time.monotonic() < deadline:
            text = self.request("GET", "/metrics")[1].decode()
            visible = sum(gauge(text, f'{rows}{{type="storage/{kind}"}}') for kind in ("inmemory", "small", "big"))
            waiting = gauge(text, f'{pending}{{type="indexdb"}}') + gauge(text, f'{pending}{{type="storage"}}')
            if visible != gauge(text, self.received) or waiting:
                since = time.monotonic()
            elif time.monotonic() - since >= still_s:
                return
            time.sleep(0.05)
        raise RuntimeError(f"{self.name} ingested rows did not become visible")

    def flush(self, still_s=1.5):
        """`force_flush` makes buffered samples searchable as in-memory parts, which reach
        disk on the in-memory flush timer. Ingested rows and the metrics page both lag by
        up to a second, so this waits until every sample received has been in a file part
        for longer than that."""
        began = since = time.perf_counter()
        status, body, _ = self.request("POST", "/internal/force_flush")
        if status != 200:
            raise RuntimeError(f"flush failed: {status} {body[:200]!r}")
        while time.perf_counter() - since < still_s:
            text = self.request("GET", "/metrics")[1].decode()
            rows, parts, pending = self.part_metrics
            on_disk = sum(gauge(text, f'{rows}{{type="storage/{kind}"}}') for kind in ("small", "big"))
            if on_disk != gauge(text, self.received) or \
                    gauge(text, f'{parts}{{type="indexdb/inmemory"}}') + gauge(text, f'{pending}{{type="indexdb"}}'):
                since = time.perf_counter()
            time.sleep(0.02)
        return time.perf_counter() - began

    def settle(self, store):
        self.flush()
        super().settle(store)


class VictoriaLogs(VictoriaMetrics):
    """Stores like VictoriaMetrics, and is flushed and settled the same way."""
    name, version = "victorialogs", "1.54.0"
    archive = (f"https://github.com/VictoriaMetrics/VictoriaLogs/releases/download/v{version}/"
               f"victoria-logs-linux-amd64-v{version}.tar.gz")
    sha256 = "739e78c82294520b6079bc8a6ae32a1f9fb95a543092929a53a2fe9ab7383016"
    member = "victoria-logs-prod"
    signals = ("logs",)
    dialects = {"logs": dialects.LogsQL()}
    push_paths = {"logs": "/insert/loki/api/v1/push"}
    received = "vl_rows_ingested_total"
    part_metrics = ("vl_storage_rows", "vl_storage_parts", "vl_pending_rows")
    notes = (
        "-retentionPeriod=100y (7d): rows older than the retention period are dropped, and the corpora are "
        "years old",
        "-loki.disableMessageParsing: by default a JSON log line pushed through the Loki API is split into "
        "fields and the line itself is not kept, so it could not be returned",
    )
    on_request = ("-inmemoryDataFlushInterval=1s (5s), its minimum: acknowledged rows reach disk only on this timer",)

    def args(self):
        return ["-storageDataPath={data}", "-httpListenAddr=127.0.0.1:{port}", "-retentionPeriod=100y",
                "-loki.disableMessageParsing", *(() if self.stream else ("-inmemoryDataFlushInterval=1s",))]


GREPTIME_CONFIG = """\
[http]
addr = "127.0.0.1:{port}"
timeout = "0s"
body_limit = "1GB"
[grpc]
bind_addr = "127.0.0.1:{grpc}"
[mysql]
enable = false
[postgres]
enable = false
[logging]
dir = "{data}/logs"
level = "warn"
[storage]
data_home = "{data}"
type = "S3"
bucket = "bench"
root = "data"
endpoint = "http://{endpoint}"
access_key_id = "bench"
secret_access_key = "bench"
region = "us-east-1"
cache_path = "{data}/cache"
cache_capacity = "1GB"
"""


class GreptimeDB(Released):
    """GreptimeDB's standalone mode keeps table data in the bucket and its catalog and
    write-ahead log on local disk: a cold start keeps the catalog and nothing else.
    Remote-write samples land in one physical table, which SQL can flush and compact."""
    name, version = "greptimedb", "1.3.1"
    archive = (f"https://github.com/GreptimeTeam/greptimedb/releases/download/v{version}/"
               f"greptime-linux-amd64-v{version}.tar.gz")
    sha256 = "11b1281b80b982d40a06d1fb0c95537c1caad730939a848f87f6db6638d85a8f"
    member = f"greptime-linux-amd64-v{version}/greptime"
    signals = ("logs", "metrics", "traces")
    dialects = {"logs": sql.GreptimeLogs(), "metrics": sql.GreptimeMetrics(), "traces": sql.GreptimeTraces()}
    push_paths = {"logs": "/v1/loki/api/v1/push", "metrics": "/v1/prometheus/write", "traces": "/v1/otlp/v1/traces"}
    health = "/health"
    config_text = GREPTIME_CONFIG
    tables = {"logs": "loki_logs", "metrics": "greptime_physical_table", "traces": "opentelemetry_traces"}
    notes = (
        "storage.type=S3 (File): table data in the harness's bucket with a 1 GB local object cache (wiped on cold start)",
        "http.timeout=0s (30s) and body_limit=1GB (64MB): whole-corpus read-backs",
        "mysql and postgres listeners off; HTTP and gRPC on free loopback ports",
        "the catalog (metadata/) stays on local disk across a cold start: standalone mode has no other place for it",
        "OTLP traces use GreptimeDB's v2 pipeline and JSON2 attributes on a single-partition table (standalone mode; skips the 16-way cluster trace_id sharding); logs use the Loki write endpoint.",
        "1.3.1 answers `rate` over a selector of many series wrongly for a few of them (the same series alone "
        "is right), which fails the alert class where it happens",
    )
    trace_ddl = (
        'CREATE TABLE IF NOT EXISTS "opentelemetry_traces" ('
        '"timestamp" TIMESTAMP(9) NOT NULL, '
        '"timestamp_end" TIMESTAMP(9) NULL, '
        '"duration_nano" BIGINT NULL, '
        '"parent_span_id" STRING NULL SKIPPING INDEX WITH(false_positive_rate = \'0.01\', granularity = \'10240\', type = \'BLOOM\'), '
        '"trace_id" STRING NULL SKIPPING INDEX WITH(false_positive_rate = \'0.01\', granularity = \'10240\', type = \'BLOOM\'), '
        '"span_id" STRING NULL, "span_kind" STRING NULL, "span_name" STRING NULL, '
        '"span_status_code" STRING NULL, "span_status_message" STRING NULL, '
        '"trace_state" STRING NULL, "scope_name" STRING NULL, "scope_version" STRING NULL, '
        '"service_name" STRING NULL SKIPPING INDEX WITH(false_positive_rate = \'0.01\', granularity = \'10240\', type = \'BLOOM\'), '
        '"span_attributes" JSON2(max_auto_expanded_paths = 100) NULL, '
        '"scope_attributes" JSON2(max_auto_expanded_paths = 100) NULL, '
        '"resource_attributes" JSON2(max_auto_expanded_paths = 100) NULL, '
        '"span_events" JSON NULL, "span_links" JSON NULL, '
        'TIME INDEX ("timestamp"), PRIMARY KEY ("service_name")'
        ') ENGINE=mito WITH(append_mode = \'true\', '
        '\'greptime.semantic.entity.service.id\' = \'service_name\', '
        '\'greptime.semantic.pipeline\' = \'greptime_trace_v2\', '
        '\'greptime.semantic.signal_type\' = \'trace\', '
        '\'greptime.semantic.source\' = \'opentelemetry\', '
        '\'greptime.semantic.trace.conventions\' = \'unknown\', '
        'table_data_model = \'greptime_trace_v2\')'
    )

    def initialize(self, signal):
        if signal == "traces":
            self.sql(self.trace_ddl)

    def args(self):
        return ["standalone", "start", "-c", "{config}"]

    def ports(self):
        return {"grpc": free_port()}

    def sql(self, statement):
        status, body, seconds = self.request("POST", "/v1/sql?db=public", "sql=" + quote(statement),
                                             {"Content-Type": "application/x-www-form-urlencoded"})
        if status != 200:
            raise RuntimeError(f"{statement}: {status} {body[:200]!r}")
        return seconds

    def push(self, signal_name, body, headers, flush=False):
        self.table = self.tables[signal_name]
        if signal_name == "traces":
            headers = dict(headers, **{"x-greptime-pipeline-name": "greptime_trace_v2"})
        status, reply, seconds = super().push(signal_name, body, headers)
        if flush and status in (200, 204):
            seconds += self.sql(f"ADMIN flush_table('{self.table}')")
        return status, reply, seconds

    def settle(self, store):
        self.sql(f"ADMIN flush_table('{self.table}')")
        self.sql(f"ADMIN compact_table('{self.table}')")
        quiet(store.listing)

    def wipe(self):
        self.stop()
        data = self.workdir / "data"
        for path in data.iterdir() if data.is_dir() else ():
            if path.name != "metadata":
                shutil.rmtree(path) if path.is_dir() else path.unlink()


class PrefixedPromQL(dialects.PromQL):
    def __init__(self, prefix):
        self.prefix = prefix

    def path(self, spec):
        return self.prefix + super().path(spec)


class OpenObservePromQL(PrefixedPromQL):
    rate_mode = "promql_legacy"

    def readback_specs(self, spec, names):
        return [dict(spec, expr=spec["expr"].replace('=~".+"', "=" + json.dumps(name), 1)) for name in names]

    def path(self, spec):
        spec = dict(spec)
        if "step" in spec:
            # One querier rounds its work down to whole five-minute partitions.
            partition = max(300, spec["step"])
            if spec["end"] - spec["start"] > partition:
                spec["end"] = spec["start"] + math.ceil((spec["end"] - spec["start"]) / partition) * partition
        for key in ("time", "start", "end"):
            if key in spec:
                spec[key] = dialects._rfc3339(round(float(spec[key]) * dialects.NS))
        if "step" in spec:
            spec["step"] = f"{spec['step']:g}s"
        return super().path(spec) + ("&no_cache=true" if "step" in spec else "")

    def answer(self, spec, body):
        result = super().answer(spec, body)
        if "step" in spec:
            end = round(spec["end"] * 1000)
            trimmed = {k: [p for p in ps if p[0] <= end] for k, ps in result["matrix"].items()}
            result = {"matrix": {k: ps for k, ps in trimmed.items() if ps}}
        # OpenObserve keeps empty tags and can omit the metric name on a single-metric selector.
        match = re.match(r'^\{__name__="([\w:]+)"|^([\w:]+)\{', spec["expr"])
        name = next((v for v in match.groups() if v), None) if match else None
        kind, series = next(iter(result.items()))
        normalized = {}
        for key, value in series.items():
            labels = {k: v for k, v in key if v != ""}
            if name:
                labels.setdefault("__name__", name)
            canonical = tuple(sorted(labels.items()))
            if canonical in normalized:
                raise ValueError("duplicate Prometheus label set after removing empty tags")
            normalized[canonical] = value
        return {kind: normalized}


class VictoriaTraceQL(dialects.TraceQL):
    service_field = "resource_attr:service.name"

    def path(self, spec):
        if "discover" not in spec and "page" not in spec:
            return "/select/tempo" + super().path(spec)
        filters = ["trace_id:*"]
        for key, field in (("service", self.service_field), ("name", "name")):
            if key in spec:
                filters.append(f"{json.dumps(field)}:={json.dumps(spec[key])}")
        start, end = (dialects._rfc3339(spec[k] * dialects.NS) for k in ("start_s", "end_s"))
        # Trace hosts can index by end time. Filter on the actual OTLP start.
        matching = (" ".join(filters) + ' | format "<time:start_time_unix_nano>" as _time'
                    + f" | filter _time:[{start},{end})")
        if "discover" in spec:
            field = self.service_field if spec["discover"] == "service" else "name"
            query = matching + f" | uniq by ({json.dumps(field)}) limit {spec['limit']}"
        else:
            ids = matching + f" | uniq by (trace_id) limit {spec['limit']}"
            root = 'if (parent_span_id:~"^0*$")'
            query = (f"trace_id:in({ids}) | stats by (trace_id) min(start_time_unix_nano) as first, "
                     f"max(end_time_unix_nano) as last, count() {root} as roots, max(name) {root} as operation, "
                     f"max({json.dumps(self.service_field)}) {root} as service")
        return "/select/logsql/query?query=" + quote(query)

    def answer(self, spec, body):
        if "page" in spec:
            rows = [json.loads(line) for line in body.splitlines()]
            if any(int(r["roots"]) != 1 for r in rows):
                raise ValueError("missing or ambiguous trace root")
            return [(r["trace_id"], r["service"], r["operation"], (int(r["last"]) - int(r["first"])) // 1_000_000)
                    for r in rows]
        if "discover" in spec:
            field = self.service_field if spec["discover"] == "service" else "name"
            return [json.loads(line)[field] for line in body.splitlines()]
        return super().answer(spec, body)


MIMIR_CONFIG = """\
multitenancy_enabled: false
server:
  http_listen_address: 127.0.0.1
  http_listen_port: {port}
  grpc_listen_address: 127.0.0.1
  grpc_listen_port: {grpc}
ingester:
  ring:
    instance_addr: 127.0.0.1
    replication_factor: 1
    min_ready_duration: 0s
    kvstore:
      store: inmemory
blocks_storage:
  backend: s3
  s3:
    endpoint: {endpoint}
    bucket_name: bench
    access_key_id: bench
    secret_access_key: bench
    insecure: true
  tsdb:
    dir: {data}/tsdb
  bucket_store:
    sync_dir: {data}/sync
    sync_interval: 1s
    ignore_blocks_within: 0s
compactor:
  data_dir: {data}/compact
  sharding_ring:
    instance_addr: 127.0.0.1
    kvstore:
      store: inmemory
store_gateway:
  sharding_ring:
    instance_addr: 127.0.0.1
    replication_factor: 1
    kvstore:
      store: inmemory
querier:
  query_store_after: 0s
limits:
  ingestion_rate: 1000000
  ingestion_burst_size: 1000000
  max_global_series_per_user: 1000000
"""


class Mimir(Released):
    name, version = "mimir", "3.2.6"
    archive = f"https://github.com/grafana/mimir/releases/download/mimir-{version}/mimir-linux-amd64"
    sha256 = "d244aded3078dda0a0170837fbfbebbd2b5377b1d277242285c6e637b6622f30"
    member = "mimir-linux-amd64"
    signals = ("metrics",)
    config_text = MIMIR_CONFIG
    health = "/ready"
    dialects = {"metrics": PrefixedPromQL("/prometheus")}
    push_paths = {"metrics": "/api/v1/push"}
    expected_blocks = 0
    notes = ("Run the classic single-node deployment with one replica and TSDB blocks in the benchmark bucket.",
             "Query both ingester and store for historical samples. Await the store gateway's loaded blocks at cold startup.")

    def args(self):
        return ["-config.file={config}", "-target=all", "-ingest-storage.enabled=false", "-log.level=warn",
                "-querier.query-ingesters-within=0s", "-query-frontend.instance-addr=127.0.0.1",
                "-ruler.rule-path={data}/rules", "-activity-tracker.filepath="]

    def ports(self):
        return {"grpc": free_port()}

    def start(self):
        super().start()
        if not self.expected_blocks:
            return self
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status, body, _ = self.request("GET", "/metrics")
            if status == 200 and gauge(body.decode(), "cortex_bucket_store_blocks_loaded") >= self.expected_blocks:
                return self
            time.sleep(0.05)
        raise RuntimeError("Mimir did not load the flushed S3 blocks")

    def settle(self, store):
        status, body, _ = self.request("POST", "/ingester/flush?wait=true")
        if status not in (200, 204):
            raise RuntimeError(f"Mimir flush: {status} {body[:240]!r}")
        quiet(store.listing)
        self.expected_blocks = sum(key.endswith("/meta.json") for key, _ in store.listing())
        if not self.expected_blocks:
            raise RuntimeError("Mimir did not ship any S3 blocks")


class VictoriaTraces(LocalDisk):
    name, version = "victoriatraces", "0.13.0"
    archive = (f"https://github.com/VictoriaMetrics/VictoriaTraces/releases/download/v{version}/"
               f"victoria-traces-linux-amd64-v{version}.tar.gz")
    sha256 = "789e006d076f3c8b99de7bb1d0277024a7db776db0294d1c27fcc5422d98c4bc"
    member = "victoria-traces-prod"
    signals = ("traces",)
    dialects = {"traces": VictoriaTraceQL()}
    push_paths = {"traces": "/insert/opentelemetry/v1/traces"}
    health = "/health"
    visible_after_s = 4.0
    notes = ("Keep the historical corpus with 100-year retention.",
             "Flush the trace index every second and raise the result limit for whole-corpus verification.")

    def args(self):
        return ["-storageDataPath={data}", "-httpListenAddr=127.0.0.1:{port}", "-retentionPeriod=100y",
                "-insert.indexFlushInterval=1s", "-search.latencyOffset=1s", "-search.maxTraces=100000", "-loggerLevel=WARN"]

    def settle(self, store):
        self.graceful_stop()


CLICKHOUSE_CONFIG = """\
<clickhouse>
  <listen_host>127.0.0.1</listen_host>
  <http_port>{port}</http_port>
  <path>{data}/</path>
  <async_load_databases>false</async_load_databases>
  <logger><level>warning</level><console>1</console></logger>
  <storage_configuration>
    <disks>
      <bench_s3_raw><type>s3</type><endpoint>http://{endpoint}/bench/clickhouse/</endpoint>
        <access_key_id>bench</access_key_id><secret_access_key>bench</secret_access_key>
      </bench_s3_raw>
      <bench_s3><type>cache</type><disk>bench_s3_raw</disk>
        <path>{data}/s3_cache/</path><max_size>1Gi</max_size>
      </bench_s3>
    </disks>
    <policies><bench_s3><volumes><main><disk>bench_s3</disk></main></volumes></bench_s3></policies>
  </storage_configuration>
  <merge_tree><old_parts_lifetime>1</old_parts_lifetime><cleanup_delay_period>1</cleanup_delay_period>
    <max_cleanup_delay_period>1</max_cleanup_delay_period>
    <cleanup_delay_period_random_add>0</cleanup_delay_period_random_add>
    <min_bytes_for_full_part_storage>536870912</min_bytes_for_full_part_storage></merge_tree>
  <profiles><default><allow_experimental_time_series_table>1</allow_experimental_time_series_table></default></profiles>
  <users><default><password/><networks><ip>127.0.0.1</ip></networks><profile>default</profile></default></users>
  <http_handlers>
    <rule><url_prefix>/prometheus/api/v1</url_prefix>
      <handler><type>prometheus_api_v1</type><database>default</database><table>metrics</table></handler>
    </rule>
    <defaults/>
  </http_handlers>
</clickhouse>
"""


class ClickHouse(Released):
    name, version = "clickhouse", "26.10.4.207"
    archive = (f"https://github.com/ClickHouse/ClickHouse/releases/download/v{version}-stable/"
               f"clickhouse-common-static-{version}-amd64.tgz")
    sha256 = "e68aac912e830b2879cefea6f6efcd3eb745d87efd2b2644eab4fd5e54facfa0"
    member = f"clickhouse-common-static-{version}/usr/bin/clickhouse"
    signals = ("logs", "metrics", "traces")
    dialects = {"logs": sql.ClickHouseLogs(), "metrics": PrefixedPromQL("/prometheus"), "traces": sql.ClickHouseTraces()}
    push_paths = {"metrics": "/prometheus/api/v1/write"}
    health = "/ping"
    config_name = "config.xml"
    config_text = CLICKHOUSE_CONFIG
    schemas = {
        "logs": "CREATE TABLE logs (ts Int64, labels Map(String, String), message String CODEC(ZSTD(3))) "
                "ENGINE = MergeTree ORDER BY ts SETTINGS storage_policy='bench_s3'",
        "traces": "CREATE TABLE traces (trace_id String, span_id String, parent_span_id String, span_name String, "
                  "start_ns Int64, end_ns Int64, service_name LowCardinality(String), span_attrs Map(String, String), "
                  "context String CODEC(ZSTD(3))) ENGINE = MergeTree ORDER BY (service_name, start_ns, trace_id) "
                  "SETTINGS storage_policy='bench_s3'",
        "metrics": "CREATE TABLE metrics ENGINE = TimeSeries "
                   "DATA ENGINE = MergeTree SETTINGS storage_policy='bench_s3' "
                   "TAGS ENGINE = ReplacingMergeTree SETTINGS storage_policy='bench_s3' "
                   "METRICS ENGINE = ReplacingMergeTree SETTINGS storage_policy='bench_s3' "
                   "TIME RANGES ENGINE = AggregatingMergeTree SETTINGS storage_policy='bench_s3' "
                   "RECENT SAMPLES ENGINE = MergeTree SETTINGS storage_policy='bench_s3'",
    }
    notes = ("Run the server directly so process counters include its workers.",
             "MergeTree data is on an S3 disk with a 1 GiB local filesystem cache (wiped on cold start); the catalog and part metadata remain local.",
             "Logs use a time-ordered MergeTree; traces use exporter-style span rows; metrics use TimeSeries with all inner tables on the S3 policy.",
             "merge_tree.min_bytes_for_full_part_storage=512 MiB (0): packs small MergeTree parts into a single S3 object instead of ~12 separate files per part.",
             "merge_tree.old_parts_lifetime=1s (8 min), cleanup_delay_period=1s (30 s) and max_cleanup_delay_period=1s (300 s): parts a merge replaced leave "
             "the bucket before stored bytes are read")

    def args(self):
        return ["server", "--config-file={config}"]

    def environment(self):
        return dict(os.environ, CLICKHOUSE_WATCHDOG_ENABLE="0")

    def initialize(self, signal):
        self.signal = signal
        status, body, _ = self.request("POST", "/", self.schemas[signal])
        if status != 200:
            raise RuntimeError(f"create {signal} table: {status} {body[:240]!r}")

    def log_batch(self, rows):
        return b"\n".join(json.dumps(dict(ts=ts, labels=labels, message=line)).encode() for ts, labels, line, _ in rows)

    def trace_batch(self, request):
        rows = []
        for resource in request["resourceSpans"]:
            labels = resource.get("resource", {})
            services = {a["key"]: a["value"] for a in labels.get("attributes", [])}
            service = services.get("service.name", {}).get("stringValue", "")
            for scope in resource["scopeSpans"]:
                for span in scope["spans"]:
                    attrs = {a["key"]: next(iter(a["value"].values()), None) for a in span.get("attributes", [])}
                    for a in span.get("attributes", []):
                        if "intValue" in a["value"]:
                            attrs[a["key"]] = int(attrs[a["key"]])
                        elif corpus._attribute_kind(a["value"]) is None:
                            attrs[a["key"]] = None
                    rest = {k: v for k, v in span.items() if k not in ("traceId", "spanId", "parentSpanId", "name",
                                                                    "startTimeUnixNano", "endTimeUnixNano", "attributes")}
                    rows.append(dict(trace_id=span["traceId"], span_id=span["spanId"], parent_span_id=span.get("parentSpanId", ""),
                                     span_name=span["name"], start_ns=int(span["startTimeUnixNano"]), service_name=service,
                                     end_ns=int(span["endTimeUnixNano"]), span_attrs={k: json.dumps(v, ensure_ascii=False) for k, v in attrs.items()},
                                     context=json.dumps(dict(resource=labels, scope=scope.get("scope", {}), span=rest))))
        return b"\n".join(json.dumps(row).encode() for row in rows)

    def push(self, signal_name, body, headers, flush=False):
        if signal_name in ("logs", "traces"):
            path = "/?query=" + quote(f"INSERT INTO {signal_name} FORMAT JSONEachRow")
            return self.request("POST", path, body)
        return super().push(signal_name, body, headers, flush)

    def settle(self, store):
        if self.signal == "metrics":
            _, body, _ = self.request("POST", "/", "SELECT name FROM system.tables WHERE database = 'default' AND name LIKE '.inner_id.%'")
            tables = [f"`{name}`" for name in body.decode().splitlines() if name.strip()]
        else:
            tables = [self.signal]
        for table in tables:
            status, body, _ = self.request("POST", "/", f"OPTIMIZE TABLE {table} FINAL")
            if status != 200:
                raise RuntimeError(f"merge {table}: {status} {body[:240]!r}")
        # Stored bytes are the bucket's, so the parts merges replaced must be gone from it.
        # Ignore 0-row TTL tombstone parts kept by TimeSeries's recent-samples inner table.
        replaced = lambda: self.request("POST", "/", "SELECT count() FROM system.parts WHERE NOT active AND rows > 0")[1].strip()
        deadline = time.monotonic() + 120
        while replaced() != b"0":
            if time.monotonic() > deadline:
                raise RuntimeError("replaced parts were not removed")
            time.sleep(0.2)
        quiet(store.listing)

    def wipe(self):
        self.stop()
        shutil.rmtree(self.workdir / "data" / "s3_cache", ignore_errors=True)


class OpenObserve(Released):
    name, version = "openobserve", "0.14.7"
    archive = f"https://github.com/openobserve/openobserve/releases/download/v{version}/openobserve-v{version}-linux-amd64.tar.gz"
    sha256 = "fcb275ce5f919875e05a51b0467dc8f1d4e55e5d75282cde2d4988a0effbfd19"
    member = "openobserve"
    signals = ("logs", "metrics", "traces")
    dialects = {"logs": sql.OpenObserveLogs(), "metrics": OpenObservePromQL("/api/default/prometheus")}
    push_paths = {"logs": "/api/default/logs/_json", "metrics": "/api/default/prometheus/api/v1/write",
                  "traces": "/api/default/v1/traces"}
    env = {"ZO_LOCAL_MODE": "true", "ZO_LOCAL_MODE_STORAGE": "s3",
           "ZO_S3_BUCKET_NAME": "bench", "ZO_S3_REGION_NAME": "us-east-1", "ZO_S3_PROVIDER": "s3",
           "ZO_TELEMETRY": "false", "ZO_COMPACT_DATA_RETENTION_DAYS": "36500",
           "ZO_INGEST_ALLOWED_UPTO": "8760000", "ZO_MEMORY_CACHE_ENABLED": "true", "ZO_DISK_CACHE_ENABLED": "true",
           "ZO_RESULT_CACHE_ENABLED": "false",
           "RUST_LOG": "warn"}
    timers = {"ZO_MAX_FILE_RETENTION_TIME": "2", "ZO_FILE_PUSH_INTERVAL": "1", "ZO_MEM_PERSIST_INTERVAL": "10"}
    notes = ("Store stream data in the benchmark bucket. Keep only the SQLite catalog on cold start.",
             "Accept the historical corpora; enable memory and disk object caches (wiped on cold start) with result caching off.",
             "Preserve raw logs, stream labels and the manifest's named JSON fields. Event time retains nanoseconds in a separate column.",
             "Metrics only become queryable after persisting to S3. Charge that visibility wait to metrics ingestion.")
    on_request = ("Buffer in memory for 10 s during burst ingest, trigger PUT /node/flush when settling, and use short WAL push intervals (2 s, 1 s).",)
    email, password = "bench@example.com", "benchmark-only"
    auth = "Basic " + base64.b64encode(f"{email}:{password}".encode()).decode()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dialects = dict(self.dialects, traces=sql.OpenObserveTraces())

    def config(self):
        return dict(super().config(), environment=self.settings())

    def settings(self):
        return self.env if self.stream else dict(self.env, **self.timers)

    def environment(self):
        return dict(os.environ, **self.settings(), ZO_ROOT_USER_EMAIL=self.email, ZO_ROOT_USER_PASSWORD=self.password,
                    ZO_S3_SERVER_URL=self.endpoint, ZO_S3_ACCESS_KEY="bench", ZO_S3_SECRET_KEY="bench",
                    ZO_DATA_DIR=str(self.workdir / "data") + "/", ZO_HTTP_ADDR="127.0.0.1", ZO_HTTP_PORT=str(self.port),
                    ZO_GRPC_ADDR="127.0.0.1", ZO_GRPC_PORT=str(free_port()))

    def request(self, method, path, body=None, headers=()):
        return super().request(method, path, body, dict(headers, Authorization=self.auth))

    def log_batch(self, rows):
        return json.dumps([dict(_timestamp=ts // 1000, ts=ts, message=line,
                                **{"label_" + key: value for key, value in labels.items()},
                                **{sql.openobserve_field(key): str(value) if value is not None else "" for key, value in fields.items()})
                           for ts, labels, line, fields in rows]).encode()

    def trace_batch(self, request):
        self.dialects["traces"].register(corpus.otlp_spans(request))
        return super().trace_batch(request)

    def initialize(self, signal):
        self.signal = signal

    def finish_ingest(self, store):
        if self.signal == "metrics":
            # PromQL reads the persisted stream; flush buffered batches before waiting for S3.
            start = time.perf_counter()
            self.settle(store)
            return time.perf_counter() - start
        return 0.0

    def push(self, signal_name, body, headers, flush=False):
        if signal_name == "logs":
            headers = {"Content-Type": "application/json"}
        return super().push(signal_name, body, headers, flush)

    def settle(self, store):
        status, reply, _ = self.request("PUT", "/node/flush", b"")
        if status != 200:
            raise RuntimeError(f"OpenObserve flush: {status} {reply[:200]!r}")
        self.wait_for_files(store)

    def wait_for_files(self, store):
        wal = self.workdir / "data" / "wal"
        # Streamed, nothing may be left on local disk: rows in memory have a log file there.
        deadline, left = time.monotonic() + (900 if self.stream else 120), "*" if self.stream else "*.parquet"
        while time.monotonic() < deadline:
            if any(key.startswith("files/") and key.endswith(".parquet") for key, _ in store.listing()):
                quiet(lambda: (store.listing(), tree(wal)), still_s=2)
                # Closing a metrics writer queues its immutable table. The worker removes
                # the WAL after writing Parquet. S3 can be quiet between those two events.
                pending_metrics = self.signal == "metrics" and any(p.is_file() for p in wal.glob("logs/*/*/metrics/*"))
                if not pending_metrics and not any(path.is_file() for path in wal.rglob(left)):
                    return
            time.sleep(0.1)
        raise RuntimeError("OpenObserve WAL did not settle into S3")

    def wipe(self):
        self.stop()
        data = self.workdir / "data"
        for path in data.iterdir() if data.is_dir() else ():
            if path.name != "db":
                shutil.rmtree(path) if path.is_dir() else path.unlink()


class Elasticsearch(LocalDisk):
    name, version = "elasticsearch", "9.5.6"
    archive = f"https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-{version}-linux-x86_64.tar.gz"
    sha256 = "11465be5584c7c228cc46fc36b647f401be8d0ce9e7e77d6112507e2bde8da44"
    member = f"elasticsearch-{version}/bin/elasticsearch"
    signals = ("logs",)
    dialects = {"logs": search.ElasticsearchLogs()}
    health = "/_cluster/health?wait_for_status=yellow"
    visible_after_s = 1.1
    notes = ("Single loopback-only node, zero replicas and a fixed 2 GiB JVM heap.",
             "Raw messages use the wildcard field type. The complete source and stream labels are retained.",
             "Refresh after ingest parts; flush and merge the shard to its durable form.")

    @classmethod
    def prepare(cls, cache):
        cache = Path(cache)
        root = cache / f"{cls.name}-{cls.version}"
        path = root / cls.member
        if path.exists():
            return path
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            archive = Path(stage) / "release.tgz"
            digest = hashlib.sha256()
            with urllib.request.urlopen(cls.archive, timeout=600) as response, archive.open("wb") as out:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != cls.sha256:
                raise RuntimeError(f"{cls.archive}: unexpected SHA-256 {digest.hexdigest()}")
            with tarfile.open(archive) as bundle:
                bundle.extractall(stage, filter="data")
            root.mkdir(exist_ok=True)
            (Path(stage) / cls.member.split("/")[0]).rename(root / cls.member.split("/")[0])
        return path

    def environment(self):
        return dict(os.environ, ES_JAVA_OPTS="-Xms2g -Xmx2g")

    def start(self):
        super().start()
        self.java_pid = int((self.workdir / "elasticsearch.pid").read_text())
        return self

    def phase(self):
        return Phase(self.java_pid, counter=self.counter)

    def args(self):
        return ["-p", "{work}/elasticsearch.pid", "-Ediscovery.type=single-node", "-Enetwork.host=127.0.0.1", "-Ehttp.port={port}",
                "-Etransport.port=0", "-Expack.security.enabled=false", "-Expack.ml.enabled=false",
                "-Epath.data={data}", "-Epath.logs={data}/../logs", "-Esearch.max_buckets=100001"]

    def action(self, method, path, data=None):
        status, body, _ = self.request(method, path, json.dumps(data) if data is not None else None, search.JSON)
        if status != 200:
            raise RuntimeError(f"Elasticsearch {path}: {status} {body[:240]!r}")

    def initialize(self, signal):
        self.action("PUT", "/logs", {
            "settings": {"number_of_shards": 1, "number_of_replicas": 0, "max_result_window": 1000000},
            "mappings": {"properties": {"ts": {"type": "long"}, "message": {"type": "wildcard"},
                                        "labels": {"type": "flattened"}, "fields": {"type": "flattened"}}},
        })

    def log_batch(self, rows):
        records = (json.dumps(dict(ts=ts, labels=labels, message=line,
                                   fields={sql.openobserve_field(k): sql.attribute_text(v) or "" for k, v in fields.items()}))
                   for ts, labels, line, fields in rows)
        return "".join('{"index":{}}\n' + line + "\n" for line in records).encode()

    def push(self, signal_name, body, headers, flush=False):
        path = "/logs/_bulk?refresh=true" if flush else "/logs/_bulk"
        status, reply, seconds = self.request("POST", path, body, {"Content-Type": "application/x-ndjson"})
        if status == 200 and json.loads(reply).get("errors"):
            item = next(item["index"] for item in json.loads(reply)["items"] if "error" in item["index"])
            return item["status"], json.dumps(item["error"]).encode(), seconds
        return status, reply, seconds

    def settle(self, store):
        self.action("POST", "/logs/_forcemerge?max_num_segments=1&flush=true")
        super().settle(store)

    def await_visible(self):
        self.action("POST", "/logs/_refresh")


QUICKWIT_CONFIG = """\
version: 0.8
node_id: bench
listen_address: 127.0.0.1
rest:
  listen_port: {port}
grpc_listen_port: {grpc}
data_dir: {data}
metastore_uri: s3://bench/indexes
default_index_root_uri: s3://bench/indexes
searcher:
  split_cache:
    max_num_bytes: 1G
storage:
  s3:
    endpoint: http://{endpoint}
    force_path_style_access: true
    region: us-east-1
"""


class Quickwit(Released):
    name, version = "quickwit", "0.9.3"
    archive = (f"https://github.com/quickwit-oss/quickwit/releases/download/v{version}/"
               f"quickwit-v{version}-x86_64-unknown-linux-gnu.tar.gz")
    sha256 = "8ffce7d904fb270aed3d0b2dc0003ec34329d5ba51d048a9d73e1d10109a8aaa"
    member = f"./quickwit-v{version}/quickwit"
    signals = ("traces",)
    health = "/health/readyz"
    config_text = QUICKWIT_CONFIG
    push_paths = {"traces": "/api/v1/otlp/v1/traces"}
    dialects = {"traces": search.QuickwitTraces()}
    index = "otel-traces-v0_9"
    notes = ("Use the built-in OpenTelemetry index with its metastore and splits in the benchmark bucket.",
             "Enable a 1 GiB local split_cache (wiped on cold start) and wait for its background downloads after verify.",
             "Include the wait for indexed spans to be published in ingest so their S3 uploads and indexing CPU are measured.")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spans = 0

    def config(self):
        return dict(super().config(), publication_in_ingest=True)

    def args(self):
        return ["run", "--config", "{config}"]

    def command(self):
        (self.workdir / "data").mkdir(parents=True, exist_ok=True)
        return super().command()

    def start(self):
        super().start()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status, body, _ = self.request("GET", "/api/v1/cluster")
            if status == 200 and json.loads(body).get("ready_nodes"):
                return self
            time.sleep(0.05)
        raise RuntimeError("Quickwit searcher did not join the cluster")

    def ports(self):
        return {"grpc": free_port()}

    def environment(self):
        return dict(os.environ, AWS_ACCESS_KEY_ID="bench", AWS_SECRET_ACCESS_KEY="bench", AWS_REGION="us-east-1",
                    QW_DISABLE_TELEMETRY="1", QW_SPLIT_DELETION_GRACE_PERIOD_SECS="5", RUST_LOG="warn")

    def trace_batch(self, request):
        self.spans += sum(1 for _ in corpus.otlp_spans(request))
        return super().trace_batch(request)

    def push(self, signal_name, body, headers, flush=False):
        start = time.monotonic()
        deadline = start + 45
        while True:
            status, reply, _ = super().push(signal_name, body, headers)
            if time.monotonic() >= deadline or not (status == 429 or (status == 500 and b"unavailable" in reply)):
                return status, reply, time.monotonic() - start
            time.sleep(0.05)

    def finish_ingest(self, store):
        start = time.monotonic()
        deadline = start + 150
        while time.monotonic() < deadline:
            status, body, _ = self.request("GET", f"/api/v1/indexes/{self.index}/describe")
            if status == 200 and json.loads(body).get("num_published_docs", 0) >= self.spans:
                return time.monotonic() - start
            time.sleep(0.1)
        raise RuntimeError("Quickwit did not publish all ingested spans")

    def settle(self, store):
        quiet(store.listing, still_s=5)

    def settle_cache(self, store):
        quiet(lambda: tree(self.workdir / "data"), still_s=0.5, limit_s=30)

    def request(self, method, path, body=None, headers=()):
        status, reply, seconds = super().request(method, path, body, headers)
        if "/_search" not in path:
            return status, reply, seconds
        deadline = time.monotonic() + 10
        while status == 500 and b"no available searcher nodes" in reply and time.monotonic() < deadline:
            pause = time.monotonic()
            time.sleep(0.05)
            seconds += time.monotonic() - pause
            status, reply, took = super().request(method, path, body, headers)
            seconds += took
        if status != 200 or not path.endswith("_search?scroll=30s"):
            return status, reply, seconds
        response = json.loads(reply)
        hits = response["hits"]["hits"]
        page = response
        while len(hits) < response["hits"]["total"]["value"] and page.get("_scroll_id"):
            args = json.dumps({"scroll_id": page["_scroll_id"], "scroll": "30s"})
            status, reply, elapsed = super().request("POST", "/api/v1/_elastic/_search/scroll", args, search.JSON)
            seconds += elapsed
            if status != 200:
                return status, reply, seconds
            page = json.loads(reply)
            part = page["hits"]["hits"]
            if not part:
                break
            hits.extend(part)
        if len(hits) != response["hits"]["total"]["value"]:
            return 502, b"incomplete Quickwit scroll", seconds
        return 200, json.dumps(response).encode(), seconds


ENGINES = {engine.name: engine for engine in (Pikatel, Prometheus, Loki, Tempo, VictoriaMetrics, VictoriaLogs, GreptimeDB,
                                            ClickHouse, OpenObserve, VictoriaTraces, Mimir, Elasticsearch, Quickwit)}
SWEEP_ENGINES = {
    "logs": ("pikatel", "greptimedb", "openobserve", "clickhouse", "victorialogs", "loki", "elasticsearch"),
    "metrics": ("pikatel", "greptimedb", "openobserve", "clickhouse", "victoriametrics", "mimir"),
    "traces": ("pikatel", "greptimedb", "clickhouse", "victoriatraces", "quickwit", "openobserve", "tempo"),
    "coverage": ("pikatel",),
    "logs-paced": ("pikatel",),
}
SWEEP_ENGINES["logs-stream"] = SWEEP_ENGINES["logs"]
