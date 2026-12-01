"""Measure known-title retrieval through the public log search APIs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import tempfile

from suite import corpus, wire
from suite.engine import Pikatel
from suite.objectstore import CountingStore
from suite.workload import Run


def workload(seed):
    source = corpus.load("gharchive-2020-06-17-h16-20k")
    corpus.verify(source)
    titles = {}
    for stamp, _, line, _ in corpus.log_rows(source):
        payload = json.loads(line)["payload"]
        for field in ("issue", "pull_request"):
            title = payload.get(field, {}).get("title")
            if title:
                titles.setdefault(title, stamp)

    words = {
        title: sorted({w.lower() for w in re.findall(r"[a-zA-Z0-9_]+", title)
                       if len(w) >= 3 and w.isalpha()})
        for title in titles
    }
    containing = defaultdict(set)
    for title, tokens in words.items():
        for token in tokens:
            containing[token].add(title)
    rng = random.Random(seed)
    queries = []
    for title in rng.sample(list(titles), len(titles)):
        shared = [w for w in words[title] if len(containing[w]) > 1]
        if len(shared) >= 3:
            terms = rng.sample(shared, 3)
            if set.intersection(*(containing[w] for w in terms)) == {title}:
                queries.append((" ".join(terms), title))
        if len(queries) == 25:
            return titles, queries
    raise ValueError("corpus has fewer than 25 unambiguous three-word queries")


def request(engine, mode, query):
    if mode == "bm25":
        route, body = "/v1/logs/query", {"bm25": query, "limit": 20}
    else:
        route, body = "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "search", "arguments": {"query": query}}}
    status, reply, took = engine.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
    if status != 200:
        raise RuntimeError(f"{route}: HTTP {status}, {reply[:200]!r}")
    result = json.loads(reply)
    if mode == "hybrid":
        result = json.loads(result["result"]["content"][0]["text"])
    return status, result["hits"], took


def measure(engine, store, titles, queries, mode):
    run = Run(engine, store)
    warm, ranks = [], []
    for i, (query, target) in enumerate(queries):
        metrics, _, hits = run.measure(lambda: request(engine, mode, query), cold=i == 0)
        lines = [h["line"] for h in hits]
        scores = [h["score"] for h in hits]
        if (not 0 < len(lines) <= 20 or len(set(lines)) != len(lines)
                or any(titles.get(h["line"]) != h["t"] for h in hits)
                or not all(map(math.isfinite, scores)) or scores != sorted(scores, reverse=True)):
            raise ValueError(f"{mode}: invalid ranked hits for {query!r}")
        ranks.append(lines.index(target) + 1 if target in lines else 0)
        if i:
            warm.append(metrics)
        else:
            cold = metrics
    print(f"{mode:6}  found@20 {sum(bool(r) for r in ranks)}/{len(ranks)}"
          f"  MRR@20 {mean(1/r if r else 0 for r in ranks):.3f}"
          f"  cold {cold['wall_s'] * 1000:.1f} ms ({cold['rounds']} store rounds)"
          f"  warm {mean(m['wall_s'] for m in warm) * 1000:.2f} ms"
          f"  warm CPU {mean(m['cpu_s'] for m in warm) * 1000:.2f} ms")
    if 0 in ranks:
        raise ValueError(f"{mode} missed the source title for {queries[ranks.index(0)][0]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mode", choices=("bm25", "hybrid"), help="measure just one search API")
    args = parser.parse_args()
    titles, queries = workload(args.seed)
    print(f"{len(titles)} distinct titles, {len(queries)} queries, seed {args.seed}")
    store = CountingStore()
    server, endpoint = store.serve()
    with tempfile.TemporaryDirectory() as directory:
        engine = Pikatel(args.binary.resolve(), directory, endpoint, counter=False)
        try:
            engine.start()
            rows = [(t, {"source": "title"}, title, {}) for title, t in titles.items()]
            for i in range(0, len(rows), 512):
                status, body, _ = engine.push("logs", engine.log_batch(rows[i:i + 512]), wire.PROTOBUF, flush=True)
                if status not in (200, 204):
                    raise RuntimeError(f"log ingest: HTTP {status}, {body[:200]!r}")
            engine.settle(store)
            for mode in ([args.mode] if args.mode else ["bm25", "hybrid"]):
                measure(engine, store, titles, queries, mode)
        finally:
            engine.stop()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
