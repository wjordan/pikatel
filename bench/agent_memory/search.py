"""Run a fixed question, follow its first hit, and check the returned source turns."""

import json
import re
import sqlite3
import time
from contextlib import closing, nullcontext
from functools import partial

from chat import PikatelChat, SqliteChat, distribution, encode, measured, sha
from inputs import write_row

K = 3
RADIUS = 2


def native_hits(db, tenant, question):
    result = db.call(tenant, "POST", "/v1/logs/query", {"bm25": question, "limit": K})
    hits = []
    for row in result["hits"]:
        session, occurrence, turn, role, content = json.loads(row["line"])
        hits.append((session, occurrence, turn, row["t"], role, content))
    return hits


def indexed_hits(index, table, read, tenant, question):
    # Literal terms keep punctuation in a question out of FTS5's expression grammar.
    words = re.findall(r"[^\W_]+", question, re.UNICODE)
    if not words:
        return []
    expr = " OR ".join('"' + word + '"' for word in words)
    refs = index.execute(
        f"""
        WITH hits AS MATERIALIZED (
            SELECT rowid AS id,rank AS score FROM {table} WHERE {table} MATCH ?
            ORDER BY rank,rowid LIMIT ?
        )
        SELECT session,occurrence,turn FROM hits JOIN refs USING(id)
        WHERE tenant=? ORDER BY hits.score,hits.id""",
        (expr, K, tenant),
    ).fetchall()
    found = []
    for sid, occ, turn in refs:
        rows = read(tenant, sid, occ, turn, turn)
        if len(rows) != 1 or rows[0][1] != turn:
            raise ValueError(f"{tenant}: stale search reference {(sid, occ, turn)}")
        stamp, _, role, content = rows[0]
        found.append((sid, occ, turn, stamp, role, content))
    return found


def tenant_tables(tenants):
    return {tenant: f"fts_{i}" for i, tenant in enumerate(tenants)}


def build_fts(path, source, tenants):
    # FTS5 collection statistics are scope-specific. Use one contentless index per history.
    tables = tenant_tables(tenants)
    with closing(sqlite3.connect(path)) as db:
        db.execute("ATTACH DATABASE ? AS source", (str(source),))
        db.execute("""CREATE TABLE refs(id INTEGER PRIMARY KEY,tenant TEXT,session TEXT,
                                        occurrence INTEGER,turn INTEGER)""")
        for tenant, table in tables.items():
            db.execute(
                f"CREATE VIRTUAL TABLE {table} USING fts5(content,content='',tokenize='porter unicode61')"
            )
            for session, occ, turn, content in db.execute(
                "SELECT session,occurrence,turn,content FROM source.turns WHERE tenant=? ORDER BY session,occurrence,turn",
                (tenant,),
            ):
                ref = db.execute(
                    "INSERT INTO refs(tenant,session,occurrence,turn) VALUES(?,?,?,?)",
                    (tenant, session, occ, turn),
                ).lastrowid
                db.execute(
                    f"INSERT INTO {table}(rowid,content) VALUES(?,?)", (ref, content)
                )
        db.commit()
    return tables


def search_and_read(rank, read, tenant, question):
    start = time.perf_counter_ns()
    hits = rank(tenant, question)
    split = time.perf_counter_ns()
    window = []
    if hits:
        sid, occurrence, turn, *_ = hits[0]
        window = read(tenant, sid, occurrence, max(0, turn - RADIUS), turn + RADIUS)
    end = time.perf_counter_ns()
    return (
        hits,
        window,
        {
            "search_ms": (split - start) / 1e6,
            "read_hit_window_ms": (end - split) / 1e6,
            "search_and_read_ms": (end - start) / 1e6,
        },
    )


def verify(hits, window, tenant, reference):
    ids = [h[:3] for h in hits]
    if len(ids) > K or len(ids) != len(set(ids)):
        raise ValueError(f"{tenant}: duplicate or excess search hits")
    for sid, occ, turn, stamp, role, content in hits:
        if reference.read(tenant, sid, occ, turn, turn) != [
            (stamp, turn, role, content)
        ]:
            raise ValueError(f"{tenant}: hit differs from scoped source")
    if hits:
        sid, occ, turn, *_ = hits[0]
        if (
            reference.read(tenant, sid, occ, max(0, turn - RADIUS), turn + RADIUS)
            != window
        ):
            raise ValueError(f"{tenant}: window differs from scoped source")


def run(binary, out):
    queries = [
        json.loads(line) for line in (out / "histories.jsonl").read_text().splitlines()
    ]
    source, index = out / "chat.sqlite", out / "fts.sqlite"
    tables, build_ms = measured(
        build_fts, index, source, [q["tenant"] for q in queries]
    )
    cases = []
    names = ("pikatel", "sqlite_fts5", "fts5_pikatel")
    control = {}
    with (
        (out / "search.jsonl").open("w") as raw,
        closing(sqlite3.connect(source)) as oracle,
    ):
        for name in names:
            storage = (
                closing(sqlite3.connect(source))
                if name == "sqlite_fts5"
                else PikatelChat.open(binary, out / "pikatel")
            )
            sidecar = (
                nullcontext() if name == "pikatel" else closing(sqlite3.connect(index))
            )
            with storage as store, sidecar as fts:
                read = SqliteChat(store).read if name == "sqlite_fts5" else store.read
                for phase in ("first", "warm"):
                    for q in queries:
                        tenant = q["tenant"]
                        rank = (
                            partial(native_hits, store)
                            if name == "pikatel"
                            else partial(indexed_hits, fts, tables[tenant], read)
                        )
                        hits, window, times = search_and_read(
                            rank, read, tenant, q["question"]
                        )
                        verify(hits, window, tenant, SqliteChat(oracle))
                        gold = set(q["answer_session_ids"])
                        found = gold & {h[0] for h in hits}
                        digest = sha(encode([hits, window]))
                        if name == "sqlite_fts5":
                            control[tenant, phase] = digest
                        if name == "fts5_pikatel" and digest != control[tenant, phase]:
                            raise ValueError(
                                f"{tenant}: FTS5 source backends returned different evidence"
                            )
                        case = {
                            "id": tenant,
                            "phase": phase,
                            "engine": name,
                            **times,
                            "references": [h[:3] for h in hits],
                            "window_turns": len(window),
                            "sha256": digest,
                            "evidence_sessions": len(gold),
                            "found_sessions": len(found),
                            "all_found": found == gold,
                        }
                        cases.append(case)
                        write_row(raw, case)
    summary = {
        "top_turns": K,
        "read_first_hit_radius": RADIUS,
        "fts_build_ms": build_ms,
        "fts_index_bytes": index.stat().st_size,
        "engines": {},
    }
    for name in names:
        groups = {}
        for phase in ("first", "warm"):
            rows = [r for r in cases if r["engine"] == name and r["phase"] == phase]
            metrics = {}
            for op in ("search", "read_hit_window", "search_and_read"):
                values = [
                    r[op + "_ms"]
                    for r in rows
                    if op != "read_hit_window" or r["references"]
                ]
                if values:
                    metrics[op] = distribution(values)
            groups[phase] = {
                "questions": len(rows),
                "with_hits": sum(bool(r["references"]) for r in rows),
                "any_evidence_session_at_3": sum(r["found_sessions"] > 0 for r in rows),
                "all_evidence_sessions_at_3": sum(r["all_found"] for r in rows),
                "operations": metrics,
            }
        summary["engines"][name] = groups
    return summary
