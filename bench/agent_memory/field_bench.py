"""Replay LongMemEval against the single-store field retrieval client."""

import argparse
import itertools
import json
import math
import re
import resource
import shutil
import statistics
import subprocess
import time
from collections import Counter
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from chat import history_objects
from external import RankedPikatel
from inputs import CHAT_NAME, CHAT_SHA, CHAT_URL, sha256, source_file, write_row
from local_retrieval import MiniLM, retrieve
from suite.process import Phase

FIELD = "user_text"
EPOCH = 1_700_000_000
LABELS = {"source": "sessions"}
MEDIUM_NAME = "longmemeval_m_cleaned.json"
MEDIUM_SHA = "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"
DATE_HEADER = re.compile(r"^(?:\[(?:Additional source session date|Source session date):[^\n]*\]\n)+")
ROLE_MARKER = re.compile(r"(?:^|\n\n)\[(user|assistant|system|tool)\] ")


class FieldPikatel(RankedPikatel):
    payload = None

    def command(self):
        return [*super().command(), f"--log-ranked-fields={FIELD}"]

    def request(self, method, path, body=None, headers=()):
        response = super().request(method, path, body, headers)
        if self.payload is not None:
            self.payload["request"] += len(body or b"")
            self.payload["response"] += len(response[1])
            self.payload[path.rsplit("/", 1)[-1] + "_response"] += len(response[1])
        return response


def section_sizes(binary, bucket):
    listing = subprocess.check_output([binary, "inspect", bucket], text=True)
    totals = Counter()
    for name, size in re.findall(r"^  section (.+?)\s+(\d+) B$", listing, re.MULTILINE):
        totals[name.strip()] += int(size)
    if not totals:
        raise ValueError("no object sections found after compaction")
    return totals


def latency_ms(samples):
    return {"p50": statistics.median(samples), "p95": sorted(samples)[math.ceil(0.95 * len(samples)) - 1]}


def documents(row):
    sessions = {}
    for sid, date, turns in zip(
        row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"], strict=True
    ):
        source, dates = sessions.setdefault(sid, (turns, []))
        if source != turns:
            raise ValueError(f"conflicting source for {sid}")
        if date not in dates:
            dates.append(date)
    records = []
    for i, (sid, (turns, dates)) in enumerate(sessions.items()):
        header = f"[Source session date: {dates[0]}]\n"
        header += "".join(f"[Additional source session date: {date}]\n" for date in dates[1:])
        formatted = [f"[{t['role']}] {t['content']}" for t in turns]
        user = [line for line, t in zip(formatted, turns) if t["role"] == "user"]
        records.append((sid, {
            "t": EPOCH + i,
            "line": header + "\n\n".join(formatted),
            "fields": {FIELD: header + "\n\n".join(user)},
        }))
    return records


def transcript_passages(row):
    turns = ROLE_MARKER.split(DATE_HEADER.sub("", row["line"]))
    user = [content for role, content in zip(turns[1::2], turns[2::2]) if role == "user"]
    return "\n".join(user), "\n".join(turns[2::2])


def check_hits(hits, records):
    found = []
    ids = set()
    for row in hits:
        # Timestamps identify fixture expectations only. The client hydrates every result by ID.
        index, remainder = divmod(int(row["t"]) - EPOCH * 10**9, 10**9)
        if remainder or not 0 <= index < len(records):
            raise ValueError("returned a timestamp outside the fixture")
        sid, expected = records[index]
        if (row["line"], row["fields"], row["labels"]) != (expected["line"], expected["fields"], LABELS):
            raise ValueError(f"source mismatch for {sid}")
        if row["id"] in ids:
            raise ValueError("duplicate source in final ranking")
        ids.add(row["id"])
        found.append(sid)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pikatel", type=Path, default=Path("target/release/pikatel"))
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/pikatel-bench/agent-memory")
    parser.add_argument("--split", choices=("small", "medium"), default="small")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="also run the local MiniLM reranker")
    parser.add_argument("--field-limit", type=int, default=60)
    parser.add_argument("--limit", type=int, help="run the first N answerable questions")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.field_limit < 1:
        parser.error("--field-limit must be positive")
    name, digest = (CHAT_NAME, CHAT_SHA) if args.split == "small" else (MEDIUM_NAME, MEDIUM_SHA)
    url = CHAT_URL.rsplit("/", 1)[0] + "/" + name
    data = source_file(args.cache / name, url, digest)
    binary = args.pikatel.resolve(strict=True)
    model = MiniLM(args.model_dir) if args.model_dir else None
    args.out.mkdir(parents=True, exist_ok=False)

    def questions():
        rows = (r for r in history_objects(data) if not r["question_id"].endswith("_abs"))
        return itertools.islice(rows, args.limit)

    arms = {"lexical": None}
    if model:
        arms["local_rerank"] = model
    durations = {k: [] for k in arms}
    first_probes = []
    traffic = {k: Counter() for k in arms}
    cpu = {k: Counter() for k in arms}
    engine_peak_rss = 0
    counts = dict.fromkeys(arms, 0)
    n = num_records = 0
    write_seconds = 0.0
    with TemporaryDirectory(prefix="pikatel-fields-") as directory:
        work = Path(directory)
        scratch_fs = None
        if shutil.which("findmnt"):
            info = subprocess.run(["findmnt", "-T", work, "-no", "FSTYPE"], capture_output=True, text=True)
            scratch_fs = info.stdout.strip() or None
        with FieldPikatel.open(binary, work) as db:
            for row in questions():
                tenant = row["question_id"]
                records = [entry for _, entry in documents(row)]
                start = time.perf_counter()
                for offset in range(0, len(records), 64):
                    batch = records[offset:offset + 64]
                    ack = db.call(tenant, "POST", "/v1/logs/ingest", {
                        "labels": LABELS, "entries": batch, "flush": offset + len(batch) == len(records),
                    })
                    if ack["ingested"] != len(batch):
                        raise ValueError(f"incomplete ingest for {tenant}")
                db.call(tenant, "POST", "/v1/maintain", {"now_ns": "1700172800000000000"})
                write_seconds += time.perf_counter() - start
                num_records += len(records)
        bucket = work / "data/bucket"
        bucket_bytes = sum(p.stat().st_size for p in bucket.rglob("*") if p.is_file())
        sections = section_sizes(binary, bucket)

        with FieldPikatel.open(binary, work) as db, (args.out / "evidence.ndjson").open("w") as evidence:
            for row in questions():
                n += 1
                records = documents(row)
                tenant = row["question_id"]
                question = row["question"]
                gold = set(row["answer_session_ids"])
                post = partial(db.call, tenant, "POST")
                start = time.perf_counter_ns()
                for selector in ({"line_only": True}, {"field": FIELD}):
                    post("/v1/logs/query", {
                        "bm25": question, "refs_only": True, "limit": args.field_limit, **selector,
                    })
                first_probes.append((time.perf_counter_ns() - start) / 1e6)
                for name, reranker in arms.items():
                    db.payload = Counter()
                    with Phase(db.proc.pid, counter=False) as engine:
                        cpu_start = time.process_time_ns()
                        start = time.perf_counter_ns()
                        hits = retrieve(
                            post, question, FIELD, reranker, passages=transcript_passages,
                            field_limit=args.field_limit,
                        )
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        client_ms = (time.process_time_ns() - cpu_start) / 1e6
                    cpu[name].update(client=client_ms, engine=engine.metrics["cpu_s"] * 1000)
                    engine_peak_rss = max(engine_peak_rss, engine.metrics["peak_rss_bytes"])
                    payload = db.payload
                    db.payload = None
                    traffic[name].update(payload)
                    sources = check_hits(hits, records)
                    passed = gold <= set(sources)
                    counts[name] += passed
                    durations[name].append(elapsed)
                    write_row(evidence, {
                        "question": tenant, "arm": name, "sources": sources, "ids": [h["id"] for h in hits],
                        "gold": sorted(gold), "strict": passed, "ms": elapsed, "payload_bytes": payload,
                    })
    if not n or (args.limit is None and n != 470):
        raise ValueError(f"incomplete replay: scored {n} questions")
    result = {
        "questions": n, "records": num_records, "strict_at_5": counts,
        "warm_ms": {name: latency_ms(samples) for name, samples in durations.items()},
        "first_field_probes_ms": latency_ms(first_probes),
        "mean_cpu_ms": {
            arm: {process: total / n for process, total in counter.items()}
            for arm, counter in cpu.items()
        },
        "engine_peak_query_rss_bytes": engine_peak_rss,
        "client_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "field_limit": args.field_limit, "write_and_compact_seconds": write_seconds,
        "object_section_bytes": sections,
        "mean_payload_bytes": {
            arm: {k: total / n for k, total in counter.items()} for arm, counter in traffic.items()
        },
        "bucket_bytes": bucket_bytes, "scratch_filesystem": scratch_fs,
        "binary_sha256": sha256(binary), "dataset_sha256": digest,
        "split": args.split,
    }
    if args.model_dir:
        weights = args.model_dir / "model.onnx"
        tokenizer = args.model_dir / "tokenizer.json"
        result["model_sha256"] = sha256(weights)
        result["tokenizer_sha256"] = sha256(tokenizer)
        result["model_and_tokenizer_bytes"] = weights.stat().st_size + tokenizer.stat().st_size
    report = json.dumps(result, indent=2) + "\n"
    (args.out / "summary.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
