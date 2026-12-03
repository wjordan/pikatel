"""Measure object-store traffic for native and indexed search followed by a scoped turn read."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from chat import PikatelChat, SqliteChat, distribution, encode, measured, sha
from inputs import sha256, write_row
from search import indexed_hits, native_hits, search_and_read, tenant_tables
from suite.objectstore import LATENCY_S, CountingStore


class ChatStore(CountingStore):
    def __init__(self):
        super().__init__()
        self.read_counts = dict.fromkeys(
            ("log_reads", "log_bytes_out", "manifest_reads", "manifest_bytes_out"), 0
        )

    def record(self, op, key, received=0, sent=0):
        super().record(op, key, received, sent)
        if op not in ("get", "range_get"):
            return
        if key.endswith(".tslog"):
            kind = "log"
        elif "/_manifest/" in key:
            kind = "manifest"
        else:
            return
        with self.lock:
            self.read_counts[kind + "_reads"] += 1
            self.read_counts[kind + "_bytes_out"] += sent

    def snapshot(self):
        counts = super().snapshot()
        with self.lock:
            return counts | self.read_counts


class ObjectChat(PikatelChat):
    def command(self):
        return [
            *super().command(),
            f"--s3-endpoint={self.endpoint}",
            "--s3-bucket=bench",
            "--owner=owner-1",
            f"--cache-dir={self.workdir / 'cache'}",
        ]

    def environment(self):
        return dict(
            os.environ,
            AWS_ACCESS_KEY_ID="bench",
            AWS_SECRET_ACCESS_KEY="bench",
            AWS_SESSION_TOKEN="",
            AWS_REGION="us-east-1",
        )


def _provision(db, source, queries, sessions_per_flush):
    # Release complete groups in source order to model multiple uncompacted objects.
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as conn:
        src = SqliteChat(conn)
        for question in queries:
            tenant = question["tenant"]
            sessions = conn.execute(
                """SELECT session,occurrence FROM turns WHERE tenant=?
                   GROUP BY session,occurrence ORDER BY min(stamp),session,occurrence""",
                (tenant,),
            ).fetchall()
            for i, (session, occ) in enumerate(sessions, 1):
                rows = src.read(tenant, session, occ)
                flush = bool(
                    sessions_per_flush
                    and (i % sessions_per_flush == 0 or i == len(sessions))
                )
                if db.append(tenant, session, occ, rows, flush=flush) != len(rows):
                    raise ValueError(
                        f"object-store append failed for {(tenant, session, occ)}"
                    )
        (newest,) = conn.execute("SELECT max(stamp) FROM turns").fetchone()
    if sessions_per_flush:
        return
    for query in queries:
        db.call(
            query["tenant"],
            "POST",
            "/v1/maintain",
            {"now_ns": str(newest + 2 * 86400 * 10**9)},
        )


def _diff(start, end):
    return {key: value - start[key] for key, value in end.items()}


def _request(rank, read, store, tenant, question):
    start = store.snapshot()
    ranked = None

    def measured_rank(tenant, question):
        nonlocal ranked
        hits = rank(tenant, question)
        ranked = store.snapshot()
        return hits

    hits, window, times = search_and_read(measured_rank, read, tenant, question)
    end = store.snapshot()
    traffic = {
        "search": _diff(start, ranked),
        "read_hit_window": _diff(ranked, end),
        "search_and_read": _diff(start, end),
    }
    return hits, window, times, traffic


def _replay(name, rank, read, store, queries, expected, out):
    phases = {}
    for phase in ("first", "warm"):
        counters = {}
        timings = {}
        for query in queries:
            tenant = query["tenant"]
            hits, window, times, traffic = _request(
                rank, read, store, tenant, query["question"]
            )
            digest = sha(encode([hits, window]))
            if digest != expected[phase, tenant]:
                raise ValueError(
                    f"{name}/{phase}/{tenant}: object-store evidence differs from local search"
                )
            case = {
                "id": tenant,
                "phase": phase,
                "engine": name,
                "sha256": digest,
                "references": [h[:3] for h in hits],
                "window_turns": len(window),
                **times,
                "store": traffic,
            }
            write_row(out, case)
            for op, counts in traffic.items():
                if op == "read_hit_window" and not hits:
                    continue
                counters.setdefault(op, Counter()).update(counts)
                timings.setdefault(op, []).append(times[op + "_ms"])
        phases[phase] = {
            op: {"timing": distribution(values), "store": dict(counters[op])}
            for op, values in timings.items()
        }
    return phases


def _reference_digests(cases, tenants):
    keys = {(phase, tenant) for tenant in tenants for phase in ("first", "warm")}
    expected = {"pikatel": {}, "sqlite_fts5": {}, "fts5_pikatel": {}}
    for case in cases:
        name, key = case["engine"], (case["phase"], case["id"])
        if name in expected:
            if key in expected[name]:
                raise ValueError(f"duplicate local search case {name}/{key}")
            expected[name][key] = case["sha256"]
    for name, evidence in expected.items():
        if keys != evidence.keys():
            raise ValueError(
                f"{name}: local search case set differs from requested histories"
            )
    if expected["fts5_pikatel"] != expected["sqlite_fts5"]:
        raise ValueError("local indexed search evidence differs across source backends")
    return expected


def _arm(name, reader, store, queries, expected, index, tables, out):
    before = store.snapshot()
    try:
        _, startup_ms = measured(reader.start)
        startup = {"ms": startup_ms, "store": _diff(before, store.snapshot())}
        # The indexed arm can resolve its references only through the remote Pikatel reader.
        sidecar = (
            nullcontext()
            if name == "pikatel_s3"
            else closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True))
        )
        with sidecar as fts:
            if fts is None:

                def rank(tenant, question):
                    return native_hits(reader, tenant, question)
            else:

                def rank(tenant, question):
                    return indexed_hits(
                        fts, tables[tenant], reader.read, tenant, question
                    )

            phases = _replay(name, rank, reader.read, store, queries, expected, out)
        return {"startup": startup, "phases": phases}
    finally:
        reader.stop()


def run(binary, chatdir, dest, sessions_per_flush=0):
    if sessions_per_flush < 0:
        raise ValueError("sessions per flush must be nonnegative")
    chatdir, dest = Path(chatdir).resolve(), Path(dest)
    queries = [
        json.loads(line)
        for line in (chatdir / "histories.jsonl").read_text().splitlines()
    ]
    cases = [
        json.loads(line) for line in (chatdir / "search.jsonl").read_text().splitlines()
    ]
    tenants = [q["tenant"] for q in queries]
    tables = tenant_tables(tenants)
    if not tenants or len(tables) != len(tenants):
        raise ValueError(f"{chatdir}: expected one question per distinct history")
    expected = _reference_digests(cases, tenants)
    index = chatdir / "fts.sqlite"
    dest.mkdir(parents=True, exist_ok=False)
    store = ChatStore()
    server, endpoint = store.serve()
    try:
        with TemporaryDirectory(prefix="pikatel-object-io-") as tmp:
            writer = ObjectChat(binary, Path(tmp) / "writer", endpoint)
            try:
                writer.start()
                _provision(writer, chatdir / "chat.sqlite", queries, sessions_per_flush)
            finally:
                writer.stop()
            setup = store.snapshot()
            stored = store.stored()
            logs = [size for key, size in store.listing() if key.endswith(".tslog")]
            stored.update(log_objects=len(logs), log_bytes=sum(logs))
            # Both arms start with a fresh process and empty cache against the same bucket.
            engines = {}
            with (dest / "cases.jsonl").open("x", encoding="utf-8") as out:
                for backend in ("pikatel", "fts5_pikatel"):
                    name = backend + "_s3"
                    reader = ObjectChat(binary, Path(tmp) / name, endpoint)
                    engines[name] = _arm(
                        name,
                        reader,
                        store,
                        queries,
                        expected[backend],
                        index,
                        tables,
                        out,
                    )
    finally:
        server.shutdown()
        server.server_close()
    report = {
        "schema": "agent-memory-object-io/v1",
        "simulated_store_rtt_ms": LATENCY_S * 1000,
        "histories": len(queries),
        "stored": stored,
        "provision_store": setup,
        "local_fts_index_bytes": index.stat().st_size,
        "sessions_per_flush_before_maintenance": sessions_per_flush or None,
        "engines": engines,
    }
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="completed run containing the chat workload"
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--sessions-per-flush",
        type=int,
        default=0,
        help="publish after N sessions and read before compaction (default: compact first)",
    )
    args = parser.parse_args()
    manifest = json.loads((args.baseline / "manifest.json").read_bytes())
    binary = Path(manifest["environment"]["binary"])
    if sha256(binary) != manifest["environment"]["binary_sha256"]:
        raise ValueError("baseline executable changed")
    run(binary, args.baseline / "chat", args.out, args.sessions_per_flush)
    print(args.out / "summary.json")
