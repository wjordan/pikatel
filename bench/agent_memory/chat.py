"""Measure durable turn appends, scoped session reads, and turn windows on LongMemEval-S."""

import argparse
import hashlib
import heapq
import json
import math
import os
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_memory.inputs import CHAT_REV, CHAT_SHA
from benchkit.corpus import sha256_file
from suite.engine import Engine

LIMIT = 1000
FLAGS = (
    "--listen=127.0.0.1",
    "--wal-sync=batch",
    "--head-flush-bytes=0",
    "--flush-ms=0",
    "--maintain-ms=0",
    "--logs-retention=36500d",
    "--retire-delay-ms=0",
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass
class Session:
    tenant: str
    session: str
    occurrence: int
    rows: list
    anchor: int | None

    @property
    def key(self):
        return self.tenant, self.session, self.occurrence


def history_objects(path):
    # Decode one complete history at a time. The official array is over 270 MB.
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as source:
        buf, separator = "", "["
        while True:
            buf = buf.lstrip()
            if not buf:
                buf = source.read(1 << 20)
                if not buf:
                    raise ValueError("incomplete histories array")
                continue
            if separator:
                if buf[0] == "]" and separator == ",":
                    return
                if buf[0] != separator:
                    raise ValueError("invalid histories array")
                buf, separator = buf[1:], ""
                continue
            try:
                record, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                chunk = source.read(1 << 20)
                if not chunk:
                    raise
                buf += chunk
                continue
            yield record
            buf, separator = buf[end:], ","


def corpus(path, count):
    if sha256_file(path) != CHAT_SHA:
        raise ValueError("wrong LongMemEval-S source SHA-256")
    eligible = (
        h
        for h in history_objects(path)
        if not h["question_id"].endswith("_abs") and h["answer_session_ids"]
    )
    selected = heapq.nsmallest(
        count, eligible, key=lambda h: sha(h["question_id"].encode())
    )
    if not selected or len(selected) != count:
        raise ValueError("--histories must be positive and fit the eligible corpus")
    sessions, queries = [], []
    for h in selected:
        tenant = h["question_id"]
        ids = h["haystack_session_ids"]
        gold = set(h["answer_session_ids"])
        if not gold <= set(ids):
            raise ValueError(f"missing evidence session for {tenant}")
        queries.append(
            {
                "tenant": tenant,
                "question": h["question"],
                "answer_session_ids": sorted(sha(s.encode()) for s in gold),
            }
        )
        occurrence = Counter()
        for sid, date, turns in zip(
            ids, h["haystack_dates"], h["haystack_sessions"], strict=True
        ):
            if not 0 < len(turns) < LIMIT:
                raise ValueError("session exceeds the read bound or is empty")
            # LongMemEval timestamps sessions to the minute. Add nanoseconds solely
            # to preserve its turn order. The read API only receives logical IDs.
            minute = date.split(" (")[0] + " " + date.rsplit(" ", 1)[1]
            stamp = (
                int(
                    datetime.strptime(minute, "%Y/%m/%d %H:%M")
                    .replace(tzinfo=UTC)
                    .timestamp()
                )
                * 10**9
            )
            rows = [
                (stamp + i, i, turn["role"], turn["content"])
                for i, turn in enumerate(turns)
            ]
            anchor = (
                next(
                    (i for i, t in enumerate(turns) if t.get("has_answer")),
                    len(rows) // 2,
                )
                if sid in gold
                else None
            )
            sessions.append(
                Session(tenant, sha(sid.encode()), occurrence[sid], rows, anchor)
            )
            occurrence[sid] += 1
    return sessions, queries


class PikatelChat(Engine):
    def command(self):
        return [
            self.binary,
            "serve",
            str(self.workdir / "data"),
            f"--port={self.port}",
            *FLAGS,
        ]

    @classmethod
    @contextmanager
    def open(cls, binary, workdir):
        db = cls(Path(binary).resolve(), Path(workdir).resolve(), endpoint=None)
        try:
            db.start()
            yield db
        finally:
            db.stop()

    def call(self, tenant, method, path, body=None):
        headers = {"X-Scope-OrgID": tenant, "Content-Type": "application/json"}
        if token := os.environ.get("PIKATEL_TOKEN"):
            headers["Authorization"] = "Bearer " + token
        status, raw, _ = self.request(
            method,
            path,
            encode(body) if body is not None else None,
            headers,
        )
        if status != 200:
            raise RuntimeError(f"Pikatel returned {status}: {raw[:300]!r}")
        return json.loads(raw)

    def append(self, tenant, session, occurrence, rows, *, flush=False):
        entries = [
            {
                "t": str(t),
                "line": encode([session, occurrence, seq, role, content]).decode(),
                "fields": {"turn": str(seq)},
            }
            for t, seq, role, content in rows
        ]
        payload = {
            "labels": {"session": session, "occurrence": str(occurrence)},
            "entries": entries,
        }
        if flush:
            payload["flush"] = True
        return self.call(tenant, "POST", "/v1/logs/ingest", payload)["ingested"]

    def read(self, tenant, session, occurrence, lo=None, hi=None):
        selector = (
            "{session="
            + json.dumps(session)
            + ",occurrence="
            + json.dumps(str(occurrence))
            + "}"
        )
        if lo is not None:
            selector += f" | turn >= {int(lo)} | turn <= {int(hi)}"
        params = urlencode(
            {
                "query": selector,
                "start": "1",
                "end": str(2**63 - 1),
                "limit": LIMIT,
                "direction": "forward",
            }
        )
        result = self.call(tenant, "GET", "/loki/api/v1/query_range?" + params)["data"][
            "result"
        ]
        rows = []
        for stream in result:
            if stream["stream"] != {"session": session, "occurrence": str(occurrence)}:
                raise ValueError("wrong Pikatel stream")
            for t, line, *_ in stream["values"]:
                sid, n, seq, role, content = json.loads(line)
                if (sid, n) != (session, occurrence):
                    raise ValueError("wrong session identity in Pikatel row")
                rows.append((int(t), seq, role, content))
        if len(rows) >= LIMIT:
            raise ValueError("session response may be truncated")
        return rows


class SqliteChat:
    def __init__(self, db):
        self.db = db

    def append(self, tenant, session, occurrence, rows):
        self.db.executemany(
            "INSERT INTO turns VALUES(?,?,?,?,?,?,?)",
            (
                (tenant, session, occurrence, seq, t, role, content)
                for t, seq, role, content in rows
            ),
        )
        self.db.commit()
        return len(rows)

    def read(self, tenant, session, occurrence, lo=None, hi=None):
        stmt = "SELECT stamp,turn,role,content FROM turns WHERE tenant=? AND session=? AND occurrence=?"
        params = [tenant, session, occurrence]
        if lo is not None:
            stmt += " AND turn BETWEEN ? AND ?"
            params.extend((lo, hi))
        return self.db.execute(stmt + " ORDER BY turn", params).fetchall()


def measured(fn, *args):
    start = time.perf_counter_ns()
    value = fn(*args)
    return value, (time.perf_counter_ns() - start) / 1e6


def distribution(values):
    return {
        "n": len(values),
        "mean_ms": statistics.mean(values),
        "p50_ms": statistics.median(values),
        "p95_ms": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def run(source, binary, out, histories):
    sessions, queries = corpus(source, histories)
    out.mkdir(parents=True, exist_ok=False)
    (out / "histories.jsonl").write_bytes(b"".join(encode(q) + b"\n" for q in queries))
    sqlite_path = out / "chat.sqlite"
    pikatel_root = out / "pikatel"
    cases = []
    build = Counter()

    def case(op, s, anchor, rows):
        payload = encode(rows)
        return {
            "case_id": f"{op}/{s.tenant}/{s.session}/{s.occurrence}",
            "operation": op,
            "tenant": s.tenant,
            "session_id": s.session,
            "occurrence": s.occurrence,
            "anchor": anchor,
            "rows": len(rows),
            "sha256": sha(payload),
            "bytes": len(payload),
        }

    def clients(pikatel, sqlite, n):
        pair = (("pikatel", pikatel), ("sqlite", sqlite))
        return pair if n % 2 == 0 else reversed(pair)

    latest = max(s.rows[-1][0] for s in sessions)
    with (
        closing(sqlite3.connect(sqlite_path)) as raw,
        PikatelChat.open(binary, pikatel_root) as p,
    ):
        db = SqliteChat(raw)
        start = time.perf_counter_ns()
        raw.execute("PRAGMA journal_mode=WAL")
        raw.execute("PRAGMA synchronous=FULL")
        raw.execute("""CREATE TABLE turns(tenant TEXT,session TEXT,occurrence INTEGER,turn INTEGER,
                    stamp INTEGER NOT NULL,role TEXT NOT NULL,content TEXT NOT NULL,
                    PRIMARY KEY(tenant,session,occurrence,turn))""")
        build["sqlite"] += (time.perf_counter_ns() - start) / 1e6
        for i, s in enumerate(sessions):
            last = s.rows[-1:]
            row = case("append_turn", s, last[0][1], last)
            for name, engine in clients(p, db, i):
                if s.rows[:-1]:
                    written, ms = measured(engine.append, *s.key, s.rows[:-1])
                    if written != len(s.rows) - 1:
                        raise ValueError(f"{name} failed to load {s.key}")
                    build[name] += ms
                written, ms = measured(engine.append, *s.key, last)
                if written != 1:
                    raise ValueError(f"{name} failed to append {s.key}")
                build[name] += ms
                row[name + "_ms"] = ms
            cases.append(row)
        # An acknowledged write must survive a lost server process before any
        # external flush or bake of the native source into compact objects.
        p.stop()
        p.start()
        checked = set()
        for s in sessions:
            if s.tenant not in checked:
                if p.read(*s.key) != s.rows:
                    raise ValueError(f"Pikatel WAL recovery mismatch: {s.key}")
                checked.add(s.tenant)

        def settle():
            for q in queries:
                p.call(
                    q["tenant"],
                    "POST",
                    "/v1/maintain",
                    {"now_ns": str(latest + 2 * 86400 * 10**9)},
                )

        _, ms = measured(settle)
        build["pikatel"] += ms

        def settle_sqlite():
            raw.execute("VACUUM")
            if raw.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("SQLite checkpoint blocked")

        _, ms = measured(settle_sqlite)
        build["sqlite"] += ms
    digest = hashlib.sha256()
    with (
        closing(sqlite3.connect(sqlite_path)) as raw,
        PikatelChat.open(binary, pikatel_root) as p,
    ):
        db = SqliteChat(raw)
        # Verify the entire stored history after reopening, and warm both engines.
        for s in sessions:
            for name, engine in clients(p, db, len(s.rows)):
                if engine.read(*s.key, 0, LIMIT - 1) != s.rows:
                    raise ValueError(f"{name} reopened source mismatch: {s.key}")
            digest.update(encode([*s.key, s.rows]) + b"\n")
        # Shared source IDs may exist across tenants. Their scoped data are checked
        # in full above; include a guaranteed absent tenant with an existing key.
        s = sessions[0]
        if p.read("missing-history", s.session, s.occurrence) or db.read(
            "missing-history", s.session, s.occurrence
        ):
            raise ValueError("cross-tenant response")
        gold_sessions = (s for s in sessions if s.anchor is not None)
        for i, s in enumerate(gold_sessions):
            lo, hi = max(0, s.anchor - 2), s.anchor + 2
            for op, bounds, expected in (
                ("recall_session", (), s.rows),
                ("read_window", (lo, hi), s.rows[lo : hi + 1]),
            ):
                row = case(op, s, s.anchor if bounds else None, expected)
                for name, engine in clients(p, db, i):
                    actual, ms = measured(engine.read, *s.key, *bounds)
                    if actual != expected:
                        raise ValueError(f"{name} wrong {op} for {s.key}")
                    row[name + "_ms"] = ms
                cases.append(row)
    files = [f for f in (pikatel_root / "data").rglob("*") if f.is_file()]
    size = {
        "pikatel": sum(f.stat().st_size for f in files),
        "sqlite": sum(
            f.stat().st_size for f in out.glob("chat.sqlite*") if f.is_file()
        ),
    }
    engines = {}
    for name in ("pikatel", "sqlite"):
        groups = defaultdict(list)
        for c in cases:
            groups[c["operation"]].append(c[name + "_ms"])
        engines[name] = {
            "storage_bytes": size[name],
            "build_ms": build[name],
            "operations": {op: distribution(values) for op, values in groups.items()},
        }
    report = {
        "schema": "agent-memory-chat/v1",
        "scenario": "chat",
        "source_sha256": CHAT_SHA,
        "source_revision": CHAT_REV,
        "pikatel_sha256": sha256_file(binary),
        "sqlite_version": sqlite3.sqlite_version,
        "parameters": {
            "histories": histories,
            "window_radius": 2,
            "pikatel_flags": list(FLAGS),
            "sqlite_sync": "WAL FULL",
            "store_filesystem": subprocess.check_output(
                ["df", "--output=fstype", out], text=True
            )
            .splitlines()[-1]
            .strip(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
        },
        "corpus": {
            "histories": histories,
            "sessions": len(sessions),
            "turns": sum(len(s.rows) for s in sessions),
            "content_bytes": sum(len(r[3].encode()) for s in sessions for r in s.rows),
            "evidence_sessions": sum(s.anchor is not None for s in sessions),
        },
        "correctness_sha256": digest.hexdigest(),
        "engines": engines,
    }
    (out / "cases.jsonl").write_bytes(b"".join(encode(c) + b"\n" for c in cases))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "pikatel", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--histories", type=int, default=24)
    args = parser.parse_args()
    print(
        json.dumps(run(args.source, args.pikatel, args.out, args.histories), indent=2)
    )


if __name__ == "__main__":
    main()
