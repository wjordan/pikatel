"""Evaluate Pikatel's live `RBM2` + `VEC1` hybrid search on observability & ops corpora.

Runs the compiled `pikatel` binary end-to-end (no Python ranking simulation for Pikatel arms) on:
  1. LogQA (HDFS, OpenSSH, Spark): 751 zero-shot natural-language queries over unstructured system
     logs with exact `RawLog` ground truth.
  2. BEIR CQADupStack (`unix`: 47,382 docs / 1,072 queries; `webmasters`: 17,405 docs / 506 queries):
     real sysadmin & web-ops duplicate-incident / troubleshooting retrieval, also stress-testing
     single-tenant `VEC1` flat scan latency, compaction time, RSS, and storage overhead at ~50k docs.

Measures standard IR metrics (nDCG@10, MRR@10, Recall@5, Recall@10, Recall@20), live engine latency
(p50/p95 ms), ingest+compact wall time, peak RSS, and exact `VEC1` section bytes via `pikatel inspect`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from external import RankedPikatel
from field_bench import EPOCH, LABELS, section_sizes
from local_retrieval import CrossEncoder
from semantic_eval import OnnxBiEncoder, QuantizedMatrix, chunk_text, embed_with_cache, quantize_query_i8_dequant, rrf_fuse
from suite.process import Phase


# ---------------------------------------------------------------------------
# Standard IR Metrics (BEIR-exact nDCG@k, MRR@k, Recall@k)
# ---------------------------------------------------------------------------

def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k]):
        rel = rels.get(doc_id, 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(i + 2.0)
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0.0 else 0.0


def mrr_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    for i, doc_id in enumerate(ranked[:k]):
        if rels.get(doc_id, 0) > 0:
            return 1.0 / (i + 1.0)
    return 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    pos = {d for d, r in rels.items() if r > 0}
    if not pos:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in pos)
    return hits / len(pos)


def hit_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    return 1.0 if any(rels.get(d, 0) > 0 for d in ranked[:k]) else 0.0


def score_run(ranked_by_q: list[list[str]], qrels_list: list[dict[str, int]]) -> dict:
    n = len(qrels_list)
    return {
        "n": n,
        "ndcg_10": round(100.0 * sum(ndcg_at_k(r, q, 10) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
        "mrr_10": round(100.0 * sum(mrr_at_k(r, q, 10) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
        "recall_5": round(100.0 * sum(recall_at_k(r, q, 5) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
        "recall_10": round(100.0 * sum(recall_at_k(r, q, 10) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
        "recall_20": round(100.0 * sum(recall_at_k(r, q, 20) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
        "hit_1": round(100.0 * sum(hit_at_k(r, q, 1) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
        "hit_5": round(100.0 * sum(hit_at_k(r, q, 5) for r, q in zip(ranked_by_q, qrels_list)) / n, 2),
    }


def latency_summary(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    s = sorted(samples_ms)
    return {
        "p50_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[math.ceil(0.95 * len(s)) - 1], 2),
    }


# ---------------------------------------------------------------------------
# Live Pikatel Runner with VEC1 + RBM2 flags
# ---------------------------------------------------------------------------

class ObsPikatel(RankedPikatel):
    extra_flags: tuple[str, ...] = ()

    def command(self):
        return [*super().command(), *self.extra_flags]


def open_pikatel(binary: Path, work: Path, extra_flags: list[str]):
    class Configured(ObsPikatel):
        pass

    Configured.extra_flags = tuple(extra_flags)
    return Configured.open(binary, work)


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------

def load_logqa(root: Path, split: str):
    p = root / "logqa" / split
    docs: list[tuple[str, dict]] = []
    content_to_ids: dict[str, list[str]] = {}
    with (p / f"{split}_2k.log_structured.csv").open(encoding="utf8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            doc_id = f"L{row['LineId']}"
            content = row["Content"].strip()
            comp = row.get("Component", "").strip()
            level = row.get("Level", "").strip()
            # Store exact raw log content in `line` and metadata in fields (realistic log ingest).
            fields = {}
            if comp:
                fields["component"] = comp
            if level:
                fields["level"] = level
            docs.append((doc_id, {"t": EPOCH + i, "line": content, "fields": fields}))
            content_to_ids.setdefault(content, []).append(doc_id)

    queries: list[tuple[str, str]] = []
    qrels: list[dict[str, int]] = []
    for fname in ("qa.json.train", "qa.json.test"):
        fpath = p / fname
        if not fpath.exists():
            continue
        for j, line in enumerate(fpath.open(encoding="utf8")):
            if not line.strip():
                continue
            item = json.loads(line)
            raw = item["RawLog"].strip()
            gold_ids = content_to_ids.get(raw, [])
            if not gold_ids:
                continue
            queries.append((f"{split}_{fname}_{j}", item["Question"]))
            qrels.append({gid: 1 for gid in gold_ids})
    return docs, queries, qrels


def load_cqadupstack(root: Path, sub: str):
    p = root / f"cqadupstack-{sub}"
    docs: list[tuple[str, dict]] = []
    doc_ids_set: set[str] = set()
    with (p / "corpus.jsonl").open(encoding="utf8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            did = str(obj["_id"])
            title = (obj.get("title") or "").strip()
            text = (obj.get("text") or "").strip()
            full = f"{title}\n\n{text}".strip() if title else text
            docs.append((did, {"t": EPOCH + i, "line": full, "fields": {"title": title}}))
            doc_ids_set.add(did)

    q_text: dict[str, str] = {}
    with (p / "queries.jsonl").open(encoding="utf8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = obj["text"]

    qrels_by_q: dict[str, dict[str, int]] = {}
    with (p / "qrels_test.tsv").open(encoding="utf8") as f:
        header = next(f, None)
        del header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, cid, score = parts[0], parts[1], int(parts[2])
            if score > 0 and cid in doc_ids_set and qid in q_text:
                qrels_by_q.setdefault(qid, {})[cid] = score

    queries: list[tuple[str, str]] = []
    qrels: list[dict[str, int]] = []
    for qid in sorted(qrels_by_q):
        queries.append((qid, q_text[qid]))
        qrels.append(qrels_by_q[qid])
    return docs, queries, qrels


# ---------------------------------------------------------------------------
# End-to-End Evaluation Runner
# ---------------------------------------------------------------------------

def eval_corpus(
    name: str,
    docs: list[tuple[str, dict]],
    queries: list[tuple[str, str]],
    qrels: list[dict[str, int]],
    *,
    binary: Path,
    model_dir: Path,
    model_name: str,
    embed_dim: int | None,
    chunk_chars: int,
    ranked_fields: list[str],
    vector_fields: list[str],
    reranker: CrossEncoder | None,
    bge: OnnxBiEncoder | None,
    vec_cache: Path,
    rerank_limit: int | None = None,
) -> dict:
    tenant = name.replace("/", "_")
    has_title = "title" in ranked_fields
    extra_flags = [
        f"--embed-model-dir={model_dir}",
        f"--log-vector-fields={','.join(vector_fields)}",
        f"--log-vector-chunk-chars={chunk_chars}",
    ]
    if embed_dim is not None:
        extra_flags.append(f"--embed-dim={embed_dim}")
    if ranked_fields:
        extra_flags.append(f"--log-ranked-fields={','.join(ranked_fields)}")

    print(
        f"\n=== [{name}] docs={len(docs)}, queries={len(queries)}, model={model_name}(dim={embed_dim or 'full'}), "
        f"vec_fields={vector_fields}, chunk={chunk_chars} ===",
        flush=True,
    )

    doc_ids = [d[0] for d in docs]
    entries = [d[1] for d in docs]

    def hit_ids(hits: list[dict]) -> list[str]:
        out = []
        for h in hits:
            idx = (int(h["t"]) - EPOCH * 10**9) // 10**9
            out.append(doc_ids[idx])
        return out

    with TemporaryDirectory(prefix=f"pikatel-obs-{tenant}-") as tmp:
        work = Path(tmp)
        t0 = time.perf_counter()
        with open_pikatel(binary, work, extra_flags) as db:
            for off in range(0, len(entries), 256):
                batch = entries[off : off + 256]
                ack = db.call(
                    tenant,
                    "POST",
                    "/v1/logs/ingest",
                    {"labels": LABELS, "entries": batch, "flush": off + len(batch) == len(entries)},
                )
                if ack["ingested"] != len(batch):
                    raise RuntimeError("incomplete ingest")
            db.call(tenant, "POST", "/v1/maintain", {"now_ns": "1700172800000000000"})
        ingest_s = time.perf_counter() - t0

        bucket = work / "data/bucket"
        bucket_bytes = sum(p.stat().st_size for p in bucket.rglob("*") if p.is_file())
        secs = section_sizes(binary, bucket)
        vec_bytes = sum(v for k, v in secs.items() if k.startswith("vector "))
        non_vec_bytes = bucket_bytes - vec_bytes
        print(
            f"  Ingest+compact+VEC1: {ingest_s:.2f}s | bucket={bucket_bytes/1e6:.2f} MB "
            f"(non-vec={non_vec_bytes/1e6:.2f} MB, VEC1={vec_bytes/1e6:.2f} MB, +{100*vec_bytes/max(non_vec_bytes,1):.1f}%)",
            flush=True,
        )

        # Define live HTTP fuse configurations
        if has_title:
            arms_cfg = {
                "bm25_line": (True, [{"line_only": True}]),
                "bm25_line+title": (True, [{"line_only": True}, {"field": "title"}]),
                "vec1_line_only": (False, [{"line_only": True, "semantic": None}]),
                "hybrid_w0.5": (
                    True,
                    [{"line_only": True, "weight": 1.0}, {"field": "title", "weight": 1.0}, {"line_only": True, "semantic": True, "weight": 0.5}],
                ),
                "hybrid_w1.0": (
                    True,
                    [{"line_only": True, "weight": 1.0}, {"field": "title", "weight": 1.0}, {"line_only": True, "semantic": True, "weight": 1.0}],
                ),
                "hybrid_both_vec_w1.0": (
                    True,
                    [
                        {"line_only": True, "weight": 1.0},
                        {"field": "title", "weight": 1.0},
                        {"line_only": True, "semantic": True, "weight": 1.0},
                        {"field": "title", "semantic": True, "weight": 1.0},
                    ],
                )
                if "title" in vector_fields
                else None,
            }
        else:
            arms_cfg = {
                "bm25_line": (True, [{"line_only": True}]),
                "vec1_line_only": (False, [{"line_only": True, "semantic": None}]),
                "hybrid_w0.5": (True, [{"line_only": True, "weight": 1.0}, {"line_only": True, "semantic": True, "weight": 0.5}]),
                "hybrid_w1.0": (True, [{"line_only": True, "weight": 1.0}, {"line_only": True, "semantic": True, "weight": 1.0}]),
            }
        arms_cfg = {k: v for k, v in arms_cfg.items() if v is not None}

        arm_rankings: dict[str, list[list[str]]] = {k: [] for k in arms_cfg}
        arm_latencies: dict[str, list[float]] = {k: [] for k in arms_cfg}
        arm_passages: dict[str, list[list[tuple[str, float, list[str]]]]] = {}
        peak_rss = 0

        with open_pikatel(binary, work, extra_flags) as db:
            # Warm cache with one full hybrid query
            q0 = queries[0][1]
            warm_fuse = [{"line_only": True}, {"line_only": True, "semantic": True}]
            if has_title:
                warm_fuse.append({"field": "title"})
            if "title" in vector_fields:
                warm_fuse.append({"field": "title", "semantic": True})
            db.call(tenant, "POST", "/v1/logs/query", {"bm25": q0, "refs_only": True, "limit": 20, "fuse": warm_fuse})

            with Phase(db.proc.pid, counter=False) as eng_phase:
                for aname, (needs_bm25, template) in arms_cfg.items():
                    want_passages = reranker is not None and aname in (
                        "bm25_line+title" if has_title else "bm25_line",
                        "hybrid_both_vec_w1.0" if "hybrid_both_vec_w1.0" in arms_cfg else "hybrid_w1.0",
                    )
                    if want_passages:
                        arm_passages[aname] = []
                    for qi, (_, qtext) in enumerate(queries):
                        fuse = []
                        for sel in template:
                            s = dict(sel)
                            if s.get("semantic") is None and "semantic" in s:
                                s["semantic"] = qtext
                            fuse.append(s)
                        req: dict = {"fuse": fuse, "refs_only": True, "limit": 60, "fuse_depth": 60}
                        if needs_bm25:
                            req["bm25"] = qtext
                        if want_passages and (rerank_limit is None or qi < rerank_limit):
                            req["passages"] = {"count": 1, "chars": 512}
                        t_q = time.perf_counter_ns()
                        resp = db.call(tenant, "POST", "/v1/logs/query", req)
                        arm_latencies[aname].append((time.perf_counter_ns() - t_q) / 1e6)
                        hits = resp["hits"]
                        arm_rankings[aname].append(hit_ids(hits))
                        if want_passages and (rerank_limit is None or qi < rerank_limit):
                            cands = []
                            for h in hits[:20]:
                                did = doc_ids[(int(h["t"]) - EPOCH * 10**9) // 10**9]
                                ps = []
                                for grp in h.get("passages", []):
                                    for p in grp:
                                        txt = p["text"]
                                        if txt and txt not in ps:
                                            ps.append(txt)
                                cands.append((did, float(h["score"]), ps[:2]))
                            arm_passages[aname].append(cands)
            peak_rss = eng_phase.metrics["peak_rss_bytes"]

    results = {}
    for aname in arms_cfg:
        m = score_run(arm_rankings[aname], qrels)
        m["latency"] = latency_summary(arm_latencies[aname])
        results[aname] = m
        print(
            f"  {aname:22s}: nDCG@10={m['ndcg_10']:5.2f}  MRR@10={m['mrr_10']:5.2f}  "
            f"R@5={m['recall_5']:5.2f}  R@10={m['recall_10']:5.2f}  R@20={m['recall_20']:5.2f}  "
            f"p50={m['latency']['p50_ms']:5.2f}ms (p95={m['latency']['p95_ms']:5.2f}ms)",
            flush=True,
        )

    # Optional cross-encoder rerank over live Pikatel top-20 engine passages
    if reranker is not None:
        for aname, cand_lists in arm_passages.items():
            n_rr = len(cand_lists)
            rr_ranked: list[list[str]] = []
            rr_ms: list[float] = []
            for qi in range(n_rr):
                qtext = queries[qi][1]
                cands = cand_lists[qi]
                if not cands:
                    rr_ranked.append([])
                    continue
                t_r = time.perf_counter_ns()
                views = [tuple(ps) if ps else ("",) for _, _, ps in cands]
                logits = reranker.score(qtext, [t for v in views for t in v])
                neural = [max(logits[t] for t in v) for v in views]
                lo, hi = min(neural), max(neural)
                best = max(cands[0][1], 1e-12)
                scored = []
                for idx, (did, base_sc, _) in enumerate(cands):
                    nn = (neural[idx] - lo) / (hi - lo) if hi > lo else 0.5
                    scored.append((0.6 * (base_sc / best) + 0.4 * nn, did))
                scored.sort(key=lambda x: x[0], reverse=True)
                rr_ms.append((time.perf_counter_ns() - t_r) / 1e6)
                rr_ranked.append([did for _, did in scored])
            m = score_run(rr_ranked, qrels[:n_rr])
            m["latency"] = latency_summary(rr_ms)
            results[f"{aname}+minilm_d20"] = m
            print(
                f"  {aname + '+minilm_d20':22s}: nDCG@10={m['ndcg_10']:5.2f}  MRR@10={m['mrr_10']:5.2f}  "
                f"R@5={m['recall_5']:5.2f}  R@10={m['recall_10']:5.2f}  R@20={m['recall_20']:5.2f}  "
                f"p50={m['latency']['p50_ms']:5.2f}ms (N={n_rr})",
                flush=True,
            )

    # Optional BYOV bge-small-384 upper-bound arm (fused with Pikatel's live BM25 rankings)
    if bge is not None:
        q_vecs, q_st = embed_with_cache(bge, [q[1] for q in queries], vec_cache, f"obs_{tenant}_q", is_query=True)
        # Embed first 1024-char chunk (or all chunks for short logs)
        doc_texts = [e["line"] for e in entries]
        d_chunks: list[str] = []
        d_owner: list[int] = []
        for idx, txt in enumerate(doc_texts):
            for ch in chunk_text(txt, chunk_chars):
                d_chunks.append(ch)
                d_owner.append(idx)
        c_vecs, c_st = embed_with_cache(bge, d_chunks, vec_cache, f"obs_{tenant}_c{chunk_chars}")
        qm = QuantizedMatrix(c_vecs)
        d_owner_arr = np.array(d_owner, dtype=np.int32)
        bm25_base_key = "bm25_line+title" if has_title else "bm25_line"
        bge_only_lists, bge_hyb05_lists, bge_hyb10_lists = [], [], []
        for qi in range(len(queries)):
            q_i8 = quantize_query_i8_dequant(q_vecs[qi])
            scs = qm.i8_dequant @ q_i8
            # MaxSim per doc
            best_sc = np.full(len(docs), -1e9, dtype=np.float32)
            np.maximum.at(best_sc, d_owner_arr, scs)
            top = np.argpartition(-best_sc, min(60, len(docs) - 1))[:60]
            top = top[np.argsort(-best_sc[top])]
            vec_ids = [doc_ids[int(j)] for j in top]
            bge_only_lists.append(vec_ids)
            base_ids = arm_rankings[bm25_base_key][qi]
            bge_hyb05_lists.append([d for d, _ in rrf_fuse([base_ids, vec_ids], weights=[1.0, 0.5])])
            bge_hyb10_lists.append([d for d, _ in rrf_fuse([base_ids, vec_ids], weights=[1.0, 1.0])])
        for lbl, rlist in [
            ("byov_bge384_i8", bge_only_lists),
            ("byov_bge384_hyb_w0.5", bge_hyb05_lists),
            ("byov_bge384_hyb_w1.0", bge_hyb10_lists),
        ]:
            m = score_run(rlist, qrels)
            results[lbl] = m
            print(
                f"  {lbl:22s}: nDCG@10={m['ndcg_10']:5.2f}  MRR@10={m['mrr_10']:5.2f}  "
                f"R@5={m['recall_5']:5.2f}  R@10={m['recall_10']:5.2f}  R@20={m['recall_20']:5.2f}",
                flush=True,
            )

    return {
        "corpus": name,
        "docs": len(docs),
        "queries": len(queries),
        "model": model_name,
        "embed_dim": embed_dim,
        "chunk_chars": chunk_chars,
        "ingest_compact_seconds": round(ingest_s, 2),
        "bucket_bytes": bucket_bytes,
        "vec1_bytes": vec_bytes,
        "vec1_overhead_pct": round(100.0 * vec_bytes / max(non_vec_bytes, 1), 2),
        "sections": dict(secs),
        "engine_peak_rss_mb": round(peak_rss / (1 << 20), 1),
        "arms": results,
    }


def eval_live_byov(
    name: str,
    docs: list[tuple[str, dict]],
    queries: list[tuple[str, str]],
    qrels: list[dict[str, int]],
    *,
    binary: Path,
    bge: OnnxBiEncoder,
    vec_cache: Path,
) -> dict:
    """End-to-end live HTTP BYOV ingest -> VEC1 compaction -> fused {"all": true} + {"vector": ...}."""
    tenant = name.replace("/", "_").replace("-", "_")
    print(f"\n=== Live HTTP BYOV: {name} ({len(docs)} docs, {len(queries)} queries, bge-small-384) ===", flush=True)
    doc_ids = [d[0] for d in docs]
    ts_to_id = {d[1]["t"] * 1_000_000_000: d[0] for d in docs}
    d_texts = [d[1]["line"] for d in docs]
    q_texts = [q for _, q in queries]
    d_vecs, _ = embed_with_cache(bge, d_texts, vec_cache, f"obs_livebyov_{tenant}_docs")
    q_vecs, _ = embed_with_cache(bge, q_texts, vec_cache, f"obs_livebyov_{tenant}_q")

    entries = []
    for (_, entry), vec in zip(docs, d_vecs):
        e = dict(entry)
        e["vectors"] = {"_msg": [round(float(x), 6) for x in vec]}
        entries.append(e)

    # Deliberately omit --embed-model-dir and --log-ranked-fields!
    extra_flags = ["--log-term-index=ranked"]
    with TemporaryDirectory(prefix=f"obs-byov-{tenant}-") as td:
        work = Path(td)
        t0 = time.perf_counter()
        with open_pikatel(binary, work, extra_flags) as db:
            for off in range(0, len(entries), 256):
                batch = entries[off : off + 256]
                ack = db.call(
                    tenant,
                    "POST",
                    "/v1/logs/ingest",
                    {"labels": LABELS, "entries": batch, "flush": off + len(batch) == len(entries)},
                )
                if ack["ingested"] != len(batch):
                    raise RuntimeError("incomplete BYOV ingest")
            db.call(tenant, "POST", "/v1/maintain", {"now_ns": "1700172800000000000"})
        ingest_s = time.perf_counter() - t0

        bucket = work / "data/bucket"
        bucket_bytes = sum(p.stat().st_size for p in bucket.rglob("*") if p.is_file())
        secs = section_sizes(binary, bucket)
        vec_bytes = sum(v for k, v in secs.items() if k.startswith("vector "))
        print(
            f"  BYOV ingest+compact->VEC1: {ingest_s:.2f}s | bucket={bucket_bytes/1e6:.2f} MB "
            f"(VEC1={vec_bytes/1e6:.2f} MB, sections={dict(secs)})",
            flush=True,
        )

        arms_res: dict[str, dict] = {}
        with open_pikatel(binary, work, extra_flags) as db:
            # Warm once
            db.call(
                tenant,
                "POST",
                "/v1/logs/query",
                {
                    "bm25": q_texts[0],
                    "fuse": [{"all": True}, {"line_only": True, "vector": [float(x) for x in q_vecs[0]]}],
                    "limit": 20,
                    "refs_only": True,
                },
            )
            for arm_name, mode in [
                ("bm25_all", "all"),
                ("byov_vec1_only", "vec"),
                ("byov_hybrid_w1.0", "hyb"),
            ]:
                ranked, lats = [], []
                for qt, qv in zip(q_texts, q_vecs):
                    qv_list = [round(float(x), 6) for x in qv]
                    if mode == "all":
                        req = {"bm25": qt, "fuse": [{"all": True}], "limit": 20, "fuse_depth": 60, "refs_only": True}
                    elif mode == "vec":
                        req = {"fuse": [{"line_only": True, "vector": qv_list}], "limit": 20, "fuse_depth": 60, "refs_only": True}
                    else:
                        req = {
                            "bm25": qt,
                            "fuse": [{"all": True, "weight": 1.0}, {"line_only": True, "vector": qv_list, "weight": 1.0}],
                            "limit": 20,
                            "fuse_depth": 60,
                            "refs_only": True,
                        }
                    t_q = time.perf_counter()
                    resp = db.call(tenant, "POST", "/v1/logs/query", req)
                    lats.append((time.perf_counter() - t_q) * 1000.0)
                    ranked.append([ts_to_id[int(h["t"])] for h in resp["hits"]])
                m = score_run(ranked, qrels)
                m.update(latency_summary(lats))
                arms_res[arm_name] = m
                print(
                    f"  {arm_name:22s}: nDCG@10={m['ndcg_10']:5.2f}  MRR@10={m['mrr_10']:5.2f}  "
                    f"R@20={m['recall_20']:5.2f}  p50={m['p50_ms']:5.2f}ms  p95={m['p95_ms']:5.2f}ms",
                    flush=True,
                )
        return {
            "corpus": name,
            "mode": "live_http_byov",
            "ingest_compact_seconds": round(ingest_s, 2),
            "bucket_bytes": bucket_bytes,
            "vec1_bytes": vec_bytes,
            "sections": dict(secs),
            "arms": arms_res,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pikatel", type=Path, default=Path("target/release/pikatel"))
    parser.add_argument("--data-root", type=Path, default=Path.home() / ".cache/pikatel-bench/obs-retrieval")
    parser.add_argument("--models-dir", type=Path, default=Path.home() / ".cache/pikatel-bench/models")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=("logqa", "webmasters", "unix", "byov", "all"), default="all")
    parser.add_argument("--skip-bge", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    binary = args.pikatel.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    vec_cache = args.data_root.parent / "semantic-eval-cache"

    reranker = None if args.skip_rerank else CrossEncoder(args.models_dir / "minilm-l6", threads=4)
    bge = None if args.skip_bge else OnnxBiEncoder("bge-small-384", args.models_dir / "bge-small-en-v1.5", threads=args.threads)

    mrl_dir = args.models_dir / "static-retrieval-mrl-en-v1"
    potion_dir = args.models_dir / "potion-retrieval-32M"
    reports = []

    if args.suite in ("logqa", "all"):
        for split in ("HDFS", "OpenSSH", "Spark"):
            docs, queries, qrels = load_logqa(args.data_root, split)
            reports.append(
                eval_corpus(
                    f"logqa/{split}",
                    docs,
                    queries,
                    qrels,
                    binary=binary,
                    model_dir=mrl_dir,
                    model_name="static-mrl-128",
                    embed_dim=128,
                    chunk_chars=512,
                    ranked_fields=[],
                    vector_fields=["_msg"],
                    reranker=reranker,
                    bge=bge,
                    vec_cache=vec_cache,
                )
            )
            reports.append(
                eval_corpus(
                    f"logqa/{split}-potion",
                    docs,
                    queries,
                    qrels,
                    binary=binary,
                    model_dir=potion_dir,
                    model_name="potion-32M",
                    embed_dim=None,
                    chunk_chars=512,
                    ranked_fields=[],
                    vector_fields=["_msg"],
                    reranker=None,
                    bge=None,
                    vec_cache=vec_cache,
                )
            )

    if args.suite in ("webmasters", "all"):
        docs, queries, qrels = load_cqadupstack(args.data_root, "webmasters")
        reports.append(
            eval_corpus(
                "cqadupstack/webmasters-mrl256",
                docs,
                queries,
                qrels,
                binary=binary,
                model_dir=mrl_dir,
                model_name="static-mrl-256",
                embed_dim=256,
                chunk_chars=1024,
                ranked_fields=["title"],
                vector_fields=["_msg", "title"],
                reranker=reranker,
                bge=bge,
                vec_cache=vec_cache,
            )
        )
        reports.append(
            eval_corpus(
                "cqadupstack/webmasters-potion",
                docs,
                queries,
                qrels,
                binary=binary,
                model_dir=potion_dir,
                model_name="potion-32M",
                embed_dim=None,
                chunk_chars=1024,
                ranked_fields=["title"],
                vector_fields=["_msg", "title"],
                reranker=None,
                bge=None,
                vec_cache=vec_cache,
            )
        )

    if args.suite in ("unix", "all"):
        docs, queries, qrels = load_cqadupstack(args.data_root, "unix")
        # 47,382 docs in ONE tenant — tests real single-tenant VEC1 scaling!
        reports.append(
            eval_corpus(
                "cqadupstack/unix-mrl128",
                docs,
                queries,
                qrels,
                binary=binary,
                model_dir=mrl_dir,
                model_name="static-mrl-128",
                embed_dim=128,
                chunk_chars=1024,
                ranked_fields=["title"],
                vector_fields=["_msg", "title"],
                reranker=None,
                bge=None,
                vec_cache=vec_cache,
            )
        )
        reports.append(
            eval_corpus(
                "cqadupstack/unix-mrl256",
                docs,
                queries,
                qrels,
                binary=binary,
                model_dir=mrl_dir,
                model_name="static-mrl-256",
                embed_dim=256,
                chunk_chars=1024,
                ranked_fields=["title"],
                vector_fields=["_msg", "title"],
                reranker=reranker,
                bge=None,
                vec_cache=vec_cache,
                rerank_limit=300,
            )
        )
        reports.append(
            eval_corpus(
                "cqadupstack/unix-potion",
                docs,
                queries,
                qrels,
                binary=binary,
                model_dir=potion_dir,
                model_name="potion-32M",
                embed_dim=None,
                chunk_chars=1024,
                ranked_fields=["title"],
                vector_fields=["_msg", "title"],
                reranker=None,
                bge=None,
                vec_cache=vec_cache,
            )
        )

    if args.suite == "byov":
        assert bge is not None, "--suite=byov requires bge model (omit --skip-bge)"
        docs, queries, qrels = load_logqa(args.data_root, "Spark")
        reports.append(
            eval_live_byov(
                "logqa/Spark-byov",
                docs,
                queries,
                qrels,
                binary=binary,
                bge=bge,
                vec_cache=vec_cache,
            )
        )

    out_path = args.out / f"obs_eval_{args.suite}.json"
    out_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf8")
    print(f"\nWrote observability retrieval report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
