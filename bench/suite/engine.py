"""Runs the engine as a server and talks to it only through its public interfaces."""
import http.client
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

from . import dialects, wire, workload
from .process import Phase


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Http:
    """One keep-alive connection; returns (status, body, seconds)."""

    def __init__(self, port, timeout=300):
        self.port, self.timeout, self.conn = port, timeout, None

    def request(self, method, path, body=None, headers=()):
        for attempt in (0, 1):
            if self.conn is None:
                self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            start = time.perf_counter()
            try:
                self.conn.request(method, path, body=body, headers=dict(headers))
                response = self.conn.getresponse()
                data = response.read()
                return response.status, data, time.perf_counter() - start
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                self.close()  # the server closed an idle connection; retry once on a new one
                if attempt:
                    raise

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None


class Engine:
    """A database run as a server on a scratch directory, with the harness's store as
    its bucket where it can use one. Subclasses give the command line and how to push,
    flush and settle; workloads see only this interface and a dialect per signal."""
    name = ""
    version = ""         # of a released engine; pikatel is identified by its commit
    signals = ()         # of logs, metrics, traces
    dialects = {}        # {signal: dialect}, see dialects.py
    push_paths = {}      # {signal: path of its ingest route}
    health = "/healthz"
    object_store = True  # False: data stays in the scratch directory, and stored bytes are its size
    memory_limit = None  # peak RSS bytes a phase may reach; None records it without a limit
    visible_after_s = 0.0  # how long an acknowledged write can stay hidden from queries
    value_tolerance = 0.0  # relative error the engine's stored sample values may carry
    stream = False       # True while a corpus arrives on the wall clock: time-driven work stays at its defaults

    def __init__(self, binary, workdir, endpoint, counter=True, cores=None):
        self.binary, self.workdir, self.endpoint, self.counter = str(binary), Path(workdir), endpoint, counter
        self.cores, self.proc, self.http = cores, None, None

    @classmethod
    def prepare(cls, cache):
        """Path of the engine's executable, fetched into `cache` if absent."""
        raise NotImplementedError

    def config(self):
        return {"flags": self.command()[1:], "cpus": len(self.cores) if self.cores else None,
                "object_store": self.object_store}

    def command(self):
        raise NotImplementedError

    def environment(self):
        return None

    def start(self):
        """Starts the engine on its processors and returns once it answers a health check."""
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        # The engine inherits this thread's processors. Setting them in the child instead
        # makes Python copy the harness to spawn it, which takes longer the more memory the
        # harness holds, and a cold query's time counts from the spawn.
        own = os.sched_getaffinity(0)
        os.sched_setaffinity(0, self.cores or own)
        try:
            with open(self.workdir / "engine.log", "ab") as log:
                self.proc = subprocess.Popen(self.command(), stdout=log, stderr=log, env=self.environment())
        finally:
            os.sched_setaffinity(0, own)
        self.http = Http(self.port)
        deadline = time.monotonic() + 60
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited at start; see {self.workdir / 'engine.log'}")
            try:
                if self.http.request("GET", self.health)[0] == 200:
                    return self
            except OSError:
                self.http.close()
            if time.monotonic() > deadline:
                self.stop()
                raise RuntimeError("engine did not become healthy")
            time.sleep(0.001)

    def stop(self):
        """Kills the engine: nothing the harness reads afterwards depends on a clean exit."""
        if self.http:
            self.http.close()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def wipe(self):
        """Stops the engine and removes everything it keeps outside the store."""
        self.stop()
        shutil.rmtree(self.workdir / "data", ignore_errors=True)

    def phase(self):
        return Phase(self.proc.pid, counter=self.counter)

    def request(self, method, path, body=None, headers=()):
        return self.http.request(method, path, body, headers)

    def log_batch(self, rows):
        streams = {}
        for ts, labels, line, _ in rows:
            streams.setdefault(tuple(sorted(labels.items())), []).append((ts, line))
        return wire.loki_push(streams)

    def trace_batch(self, request):
        return wire.otlp_traces(request)

    def initialize(self, signal):
        """Prepare any schema needed before the first ingest request."""

    def finish_ingest(self, store):
        """Complete writes that must become durable before they can be read, in seconds."""
        return 0.0

    def await_visible(self):
        time.sleep(self.visible_after_s)

    def push(self, signal, body, headers, flush=False):
        """One ingest request; `flush` also writes that signal's buffered rows to the store."""
        raise NotImplementedError

    def stored(self, store):
        """{"stored_bytes", "stored_objects"} of everything the engine keeps."""
        return store.stored()

    def maintain(self, now_ns):
        """Flushes, then maintains as a server's periodic pass would at `now_ns` on the data's clock."""
        raise NotImplementedError

    def settle(self, store):
        """Flushes and maintains until the stored data has reached its lasting form."""
        raise NotImplementedError

    def settle_cache(self, store):
        """Waits for any background local-cache population triggered by `verify` before warm queries."""


class Pikatel(Engine):
    """`pikatel serve`. Time-driven background work is disabled so that flushes and
    maintenance happen only when the harness asks; counts then depend on the data, not
    the clock."""
    name = "pikatel"
    memory_limit = workload.MEMORY_LIMIT
    signals = ("logs", "logs-paced", "metrics", "traces", "coverage")
    push_paths = {"logs": "/loki/api/v1/push", "metrics": "/api/v1/write", "traces": "/v1/traces"}
    dialects = {"logs": dialects.LogQL(), "metrics": dialects.PromQL(), "traces": dialects.TraceQL()}
    flags = ("--flush-ms=86400000", "--maintain-ms=0", "--manifest-interval-ms=86400000", "--retire-delay-ms=0")
    # A streamed corpus meets the server's own timers. Replaced objects are still deleted
    # at once and not after ten minutes, so that the bucket holds what is stored.
    stream_flags = ("--retire-delay-ms=0",)

    def config(self):
        return dict(super().config(), flags=list(self.timers()), disk_cache=True)

    def timers(self):
        return self.stream_flags if self.stream else self.flags

    def command(self):
        data = self.workdir / "data"
        return [self.binary, "serve", str(data), f"--port={self.port}",
                f"--s3-endpoint={self.endpoint}", "--s3-bucket=bench",
                f"--cache-dir={data / 'cache'}", *self.timers()]

    def push(self, signal, body, headers, flush=False):
        return self.request("POST", self.push_paths[signal] + ("?flush=true" if flush else ""), body, headers)

    def maintain(self, now_ns=None):
        """`now_ns=None` is the wall clock, by which every corpus is long past."""
        status, body, _ = self.request("POST", "/v1/maintain", json.dumps({"now_ns": str(now_ns)}).encode() if now_ns else b"")
        if status != 200:
            raise RuntimeError(f"maintain failed: {status} {body[:200]!r}")

    def settle(self, store, rounds=8):
        """Flush and maintain until two consecutive rounds leave the bucket unchanged. A
        streamed corpus is stamped with the present, so its passes run a day later."""
        last = None
        for _ in range(rounds):
            self.maintain(time.time_ns() + 25 * 3600 * 10**9 if self.stream else None)
            now = store.listing()
            if now == last:
                return
            last = now
        raise RuntimeError("bucket did not settle")


TsdbRs = Pikatel
