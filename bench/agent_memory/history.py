"""Replay durable per-tenant appends and fixed logical event lookups against Pikatel or SQLite."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from urllib.parse import urlencode

# Also allow running this file directly from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suite.engine import Engine

DAY_NS = 86_400_000_000_000
MAX_BATCH = 64
BATCH_BYTES = 1 << 20


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode()


def records(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True)
class Event:
    tenant: str
    trajectory: str
    seq: int
    time_ns: int
    line: str


@dataclass(frozen=True)
class Case:
    id: str
    tenant: str
    anchors: tuple
    radius: int
    operation: str


def load(events, replay):
    rows = {}
    times = {}
    for r in records(events):
        t, name, seq, ns = (r[k] for k in ("tenant", "trajectory", "seq", "time_ns"))
        if not isinstance(t, str) or not t or not isinstance(name, str) or not name:
            raise ValueError("event needs a tenant and trajectory")
        if (
            type(seq) is not int
            or not 0 <= seq <= 2**53 - 1
            or type(ns) is not int
            or not 0 <= ns < 2**63
        ):
            raise ValueError("invalid event ordinal or nanosecond timestamp")
        key = (t, name, seq)
        if key in rows:
            raise ValueError(f"duplicate event {key}")
        rows[key] = Event(t, name, seq, ns, encode([seq, r["payload"]]).decode())
        lo, hi = times.get(t, (ns, ns))
        times[t] = min(lo, ns), max(hi, ns)
    cases = []
    seen = set()
    for r in records(replay):
        anchors = tuple(tuple(a) for a in r["anchors"])
        radius = r["radius"]
        qid = r["id"]
        t = r["tenant"]
        if (
            not isinstance(qid, str)
            or not qid
            or qid in seen
            or type(radius) is not int
            or radius < 0
            or not anchors
        ):
            raise ValueError(f"invalid or duplicated replay {qid!r}")
        for a in anchors:
            if len(a) != 2 or type(a[1]) is not int or (t, *a) not in rows:
                raise ValueError(f"unknown anchor {a} for {qid}")
        operation = r.get(
            "operation", r.get("kind", "exact" if radius == 0 else "neighbors")
        )
        if not isinstance(operation, str) or not operation:
            raise ValueError("invalid replay operation")
        seen.add(qid)
        cases.append(Case(qid, t, anchors, radius, operation))
    if not rows or not cases:
        raise ValueError("empty events or replay")
    return rows, times, cases


def windows(case):
    """Each query uses the same disjoint trajectory/ordinal ranges on both engines."""
    merged = []
    for name, lo, hi in sorted(
        (name, max(0, i - case.radius), i + case.radius) for name, i in case.anchors
    ):
        if merged and merged[-1][0] == name and lo <= merged[-1][2] + 1:
            merged[-1] = (name, merged[-1][1], max(hi, merged[-1][2]))
        else:
            merged.append((name, lo, hi))
    return merged


def assemble(case, found):
    """Preserve anchor order, then ascending local ordinal, retaining the first reference."""
    result = {}
    for name, i in case.anchors:
        if (name, i) not in found:
            raise ValueError(f"anchor {name}:{i} missing for {case.id}")
        for j in range(max(0, i - case.radius), i + case.radius + 1):
            key = name, j
            if key in found:
                result.setdefault(key, found[key])
    return encode(
        [
            [case.tenant, name, i, ns, payload]
            for (name, i), (ns, payload) in result.items()
        ]
    )


def expected(case, rows):
    # This oracle uses the original events directly, independently of range merging and storage.
    selected = {}
    for name, i in case.anchors:
        for j in range(max(0, i - case.radius), i + case.radius + 1):
            row = rows.get((case.tenant, name, j))
            if row is not None and (name, j) not in selected:
                selected[name, j] = [
                    row.tenant,
                    row.trajectory,
                    row.seq,
                    row.time_ns,
                    json.loads(row.line)[1],
                ]
    return encode(list(selected.values()))


def batches(rows):
    # Tenants have independent write streams. Ties do not encode any state identity.
    ordered = sorted(
        rows.values(), key=lambda r: (r.tenant, r.time_ns, r.trajectory, r.seq)
    )
    for tenant, items in groupby(ordered, key=lambda r: r.tenant):
        batch = []
        size = 0
        for row in items:
            n = len(row.line.encode())
            if batch and (len(batch) == MAX_BATCH or size + n > BATCH_BYTES):
                yield tenant, batch
                batch = []
                size = 0
            batch.append(row)
            size += n
        if batch:
            yield tenant, batch


class Pikatel(Engine):
    health = "/healthz"

    def command(self):
        return [
            self.binary,
            "serve",
            str(self.workdir / "data"),
            f"--port={self.port}",
            "--listen=127.0.0.1",
            "--wal-sync=batch",
            "--flush-ms=0",
            "--maintain-ms=0",
            "--head-flush-bytes=0",
            "--retention=0s",
            "--retire-delay-ms=0",
        ]

    def call(self, tenant, method, path, body=None):
        headers = {"X-Scope-OrgID": tenant, "Content-Type": "application/json"}
        if token := os.environ.get("PIKATEL_TOKEN"):
            headers["Authorization"] = "Bearer " + token
        status, data, elapsed = self.request(
            method, path, encode(body) if body is not None else None, headers
        )
        if status // 100 != 2:
            raise RuntimeError(f"{method} {path}: HTTP {status} {data[:300]!r}")
        return data, 1000 * elapsed

    def append(self, tenant, rows):
        streams = defaultdict(list)
        for r in rows:
            streams[r.trajectory].append([str(r.time_ns), r.line, {"seq": str(r.seq)}])
        body = {
            "streams": [
                {"stream": {"trajectory": name}, "values": items}
                for name, items in streams.items()
            ]
        }
        answer = json.loads(self.call(tenant, "POST", "/loki/api/v1/push", body)[0])
        if answer.get("ingested") != len(rows):
            raise ValueError("incomplete log append")

    def settle(self, times):
        for tenant, (_, latest) in times.items():
            self.call(
                tenant,
                "POST",
                "/v1/maintain",
                {"now_ns": str(min(latest + 2 * DAY_NS, 2**63 - 1))},
            )

    def lookup(self, tenant, name, lo, hi, time_range):
        predicate = (
            "seq=" + json.dumps(str(lo)) if lo == hi else f"seq >= {lo} | seq <= {hi}"
        )
        selector = (
            "{trajectory=" + json.dumps(name, ensure_ascii=False) + "} | " + predicate
        )
        # Loki interprets short integer timestamps as seconds. A decimal bound
        # preserves nanoseconds even for events close to the Unix epoch.
        # Loki's end is exclusive; the range holds a row at its last instant.
        first, last = time_range
        bounds = [f"{ns // 10**9}.{ns % 10**9:09d}" for ns in (first, min(last + 1, 2**63 - 1))]
        params = urlencode(
            {
                "query": selector,
                "start": bounds[0],
                "end": bounds[1],
                "direction": "forward",
                "limit": hi - lo + 2,
            }
        )
        data, read_ms = self.call(tenant, "GET", "/loki/api/v1/query_range?" + params)
        response = json.loads(data)
        if (
            response["status"] != "success"
            or response["data"]["resultType"] != "streams"
        ):
            raise ValueError("unexpected Loki response")
        result = []
        for stream in response["data"]["result"]:
            if stream["stream"].get("trajectory") != name:
                raise ValueError("wrong trajectory")
            for ns, line, *_ in stream["values"]:
                seq, payload = json.loads(line)
                result.append((seq, int(ns), payload))
        return result, len(data), read_ms


class SQLite:
    def __init__(self, path):
        self.path = path
        self.db = None

    def start(self):
        new = not self.path.exists()
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        if new:
            self.db.execute(
                "CREATE TABLE events (tenant TEXT, trajectory TEXT, seq INTEGER, time_ns INTEGER NOT NULL, line TEXT NOT NULL, PRIMARY KEY (tenant, trajectory, seq)) WITHOUT ROWID"
            )

    def stop(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def append(self, tenant, rows):
        with self.db:
            self.db.executemany(
                "INSERT INTO events VALUES (?,?,?,?,?)",
                ((tenant, r.trajectory, r.seq, r.time_ns, r.line) for r in rows),
            )

    def settle(self, times):
        busy, _, _ = self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy:
            raise RuntimeError("SQLite checkpoint blocked")

    def lookup(self, tenant, name, lo, hi, time_range):
        result = []
        start = time.perf_counter_ns()
        stored = self.db.execute(
            "SELECT seq,time_ns,line FROM events WHERE tenant=? AND trajectory=? AND seq BETWEEN ? AND ? AND time_ns BETWEEN ? AND ? ORDER BY seq",
            (tenant, name, lo, hi, *time_range),
        ).fetchall()
        read_ms = (time.perf_counter_ns() - start) / 1e6
        for i, ns, line in stored:
            seq, payload = json.loads(line)
            if seq != i:
                raise ValueError("stored ordinal mismatch")
            result.append((i, ns, payload))
        return result, None, read_ms


def query(engine, case, times):
    start = time.perf_counter_ns()
    found = {}
    body_bytes = 0
    read_ms = 0.0
    plans = windows(case)
    for name, lo, hi in plans:
        rows, wire, elapsed = engine.lookup(
            case.tenant, name, lo, hi, times[case.tenant]
        )
        read_ms += elapsed
        body_bytes = body_bytes + wire if wire is not None else None
        for seq, ns, payload in rows:
            if not lo <= seq <= hi or (name, seq) in found:
                raise ValueError(f"unexpected or duplicate returned key {(name, seq)}")
            found[name, seq] = ns, payload
    body = assemble(case, found)
    ms = (time.perf_counter_ns() - start) / 1e6
    return body, {
        "id": case.id,
        "operation": case.operation,
        "elapsed_ms": ms,
        "read_ms": read_ms,
        "rows": len(found),
        "canonical_bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "requests": len(plans),
        "response_body_bytes": body_bytes,
    }


def summarize(rows):
    ts = sorted(r["elapsed_ms"] for r in rows)
    return {
        "n": len(rows),
        "mean_ms": statistics.fmean(ts),
        "p50_ms": statistics.median(ts),
        "p95_ms": ts[math.ceil(0.95 * len(rows)) - 1],
        **{
            "mean_" + k: (
                statistics.fmean(r[k] for r in rows) if rows[0][k] is not None else None
            )
            for k in (
                "rows",
                "requests",
                "canonical_bytes",
                "response_body_bytes",
                "read_ms",
            )
        },
    }


def footprint(directory):
    # Checkpointed WAL segments may reserve large sparse files until the next open.
    totals = {
        "bytes": 0,
        "allocated_bytes": 0,
        "wal_bytes": 0,
        "wal_allocated_bytes": 0,
        "files": 0,
    }
    for path in directory.rglob("*"):
        if not path.is_file() or path.name == "engine.log":
            continue
        st = path.stat()
        allocated = st.st_blocks * 512
        totals["bytes"] += st.st_size
        totals["allocated_bytes"] += allocated
        totals["files"] += 1
        if "wal" in path.relative_to(directory).parts or path.name.endswith(
            ("-wal", "-shm")
        ):
            totals["wal_bytes"] += st.st_size
            totals["wal_allocated_bytes"] += allocated
    return totals


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(events, replay, output, pikatel=None, engine="both"):
    output = Path(output)
    if engine not in ("pikatel", "sqlite", "both"):
        raise ValueError("unknown engine")
    if engine != "sqlite" and not pikatel:
        raise ValueError("Pikatel executable required")
    rows, times, cases = load(events, replay)
    oracle = {q.id: hashlib.sha256(expected(q, rows)).hexdigest() for q in cases}
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "engines": {},
        "events_sha256": file_hash(events),
        "replay_sha256": file_hash(replay),
        "event_count": len(rows),
        "replay_count": len(cases),
        "batch_max_events": MAX_BATCH,
        "batch_target_line_bytes": BATCH_BYTES,
    }
    with (output / "queries.jsonl").open("w") as out, ExitStack() as stack:
        backends = {}
        for name in ("sqlite", "pikatel") if engine == "both" else (engine,):
            dest = output / name
            dest.mkdir()
            service = (
                SQLite(dest / "events.sqlite")
                if name == "sqlite"
                else Pikatel(
                    Path(pikatel).resolve(strict=True), dest, None, counter=False
                )
            )
            stack.callback(service.stop)
            service.start()
            backends[name] = service
            elapsed = []
            start = time.perf_counter()
            for tenant, batch in batches(rows):
                t = time.perf_counter()
                service.append(tenant, batch)
                elapsed.append(1e3 * (time.perf_counter() - t))
            append_s = time.perf_counter() - start
            t = time.perf_counter()
            service.settle(times)
            settle_s = time.perf_counter() - t
            service.stop()
            before_reopen = footprint(dest)
            service.start()
            report["engines"][name] = {
                "append": {
                    "seconds": append_s,
                    "batches": len(elapsed),
                    "mean_batch_ms": statistics.fmean(elapsed),
                    "events_per_s": len(rows) / append_s,
                },
                "settle": {"seconds": settle_s},
                "settled_before_reopen": before_reopen,
                **(
                    {"transport": "loopback_http", "binary_sha256": file_hash(pikatel)}
                    if name == "pikatel"
                    else {
                        "transport": "embedded_sqlite3",
                        "version": sqlite3.sqlite_version,
                    }
                ),
                "operations": {},
            }
        warmed = set()
        results = {name: defaultdict(list) for name in backends}
        for case in cases:
            key = (case.tenant, case.operation)
            if key in warmed:
                continue
            for service in backends.values():
                _, r = query(service, case, times)
                if r["sha256"] != oracle[case.id]:
                    raise ValueError("warm-up result mismatch for " + case.id)
            warmed.add(key)
        for i, case in enumerate(cases):
            for name in backends if i % 2 == 0 else reversed(backends):
                _, r = query(backends[name], case, times)
                if r["sha256"] != oracle[case.id]:
                    raise ValueError(f"{name} incorrect event rows for {case.id}")
                out.write(
                    json.dumps({"engine": name, **r}, separators=(",", ":")) + "\n"
                )
                results[name][case.operation].append(r)
        for name, groups in results.items():
            backends[name].stop()
            final = footprint(output / name)
            report["engines"][name]["final_storage"] = final
            report["engines"][name]["footprint_bytes"] = final["bytes"]
            report["engines"][name]["operations"] = {
                k: summarize(group) for k, group in groups.items()
            }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("events", "replay", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--pikatel", type=Path)
    p.add_argument("--engine", choices=["pikatel", "sqlite", "both"], default="both")
    a = p.parse_args(argv)
    print(json.dumps(run(a.events, a.replay, a.output, a.pikatel, a.engine), indent=2))


if __name__ == "__main__":
    main()
