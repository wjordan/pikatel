"""Evaluate lightweight semantic search architectures alongside Pikatel's native BM25 engine.

Runs stock Pikatel (`--log-term-index=ranked`) to capture real lexical rankings, passages,
query latency, and settled zform/RBM2 storage bytes, then evaluates candidate vector-index
designs (static Model2Vec / StaticEmbedding vs BYOV ONNX bi-encoder, session vs chunk
granularity, f32 / int8 affine / 1-bit binary quantization, hybrid RRF, and cross-encoder
reranking) on LongMemEval-S and LoCoMo before committing to an engine storage format.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import struct
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# Allow importing sibling benchmark modules when invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat import history_objects
from external import RankedPikatel
from field_bench import EPOCH, FIELD, LABELS, FieldPikatel, documents, section_sizes
from inputs import CHAT_NAME, CHAT_SHA, CHAT_URL, source_file
from local_retrieval import CrossEncoder

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
RRF_K = 60.0
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ---------------------------------------------------------------------------
# Minimal pure-Python WordPiece tokenizer (models a ~80-line pure-Rust port)
# ---------------------------------------------------------------------------

class MinimalWordPiece:
    """Greedy longest-match WordPiece using only tokenizer.json's vocab map.

    Mirrors what Pikatel can ship in pure Rust with zero external ML/tokenizer crates.
    """

    def __init__(self, tokenizer_json: Path, max_word_chars: int = 100):
        data = json.loads(tokenizer_json.read_text(encoding="utf8"))
        vocab = data["model"]["vocab"]
        if isinstance(vocab, list):
            vocab = {item[0] if isinstance(item, list) else item: idx for idx, item in enumerate(vocab)}
        self.vocab: dict[str, int] = vocab
        self.unk_id: int = vocab.get("[UNK]", 100)
        self.max_word_chars = max_word_chars

    @staticmethod
    def _is_punct(ch: str) -> bool:
        cp = ord(ch)
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(ch).startswith("P")

    def _basic_tokens(self, text: str) -> list[str]:
        # Matches BertNormalizer(lowercase=True, strip_accents=None) + BertPreTokenizer
        out: list[str] = []
        buf: list[str] = []
        for ch in text.lower():
            if ch.isspace() or unicodedata.category(ch).startswith("C"):
                if buf:
                    out.append("".join(buf))
                    buf.clear()
            elif self._is_punct(ch):
                if buf:
                    out.append("".join(buf))
                    buf.clear()
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def encode_ids(self, text: str) -> list[int]:
        ids: list[int] = []
        vocab = self.vocab
        for word in self._basic_tokens(text):
            if len(word) > self.max_word_chars:
                continue
            tid = vocab.get(word)
            if tid is not None:
                ids.append(tid)
                continue
            start = 0
            n = len(word)
            sub_ids: list[int] = []
            bad = False
            while start < n:
                end = n
                found = None
                while start < end:
                    piece = word[start:end] if start == 0 else "##" + word[start:end]
                    t = vocab.get(piece)
                    if t is not None:
                        found = t
                        break
                    end -= 1
                if found is None:
                    bad = True
                    break
                sub_ids.append(found)
                start = end
            if not bad:
                ids.extend(sub_ids)
        return ids


# ---------------------------------------------------------------------------
# Embedders: Static Safetensors (zero-ML-runtime) & BYOV ONNX Bi-Encoder
# ---------------------------------------------------------------------------

def load_safetensors_2d(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr.get("embeddings") or hdr.get("embedding.weight")
        if meta is None:
            for k, v in hdr.items():
                if k != "__metadata__" and isinstance(v, dict) and len(v.get("shape", [])) == 2:
                    meta = v
                    break
        if meta is None:
            raise ValueError(f"no 2D tensor in {path}")
        dtype_map = {"F32": np.float32, "F16": np.float16}
        dtype = dtype_map[meta["dtype"]]
        start, end = meta["data_offsets"]
        f.seek(8 + hdr_len + start)
        raw = f.read(end - start)
    arr = np.frombuffer(raw, dtype=dtype).reshape(tuple(meta["shape"]))
    return arr.astype(np.float32, copy=False)


class StaticEmbedder:
    """Pure lookup-table embedder (Model2Vec / SentenceTransformers StaticEmbedding)."""

    def __init__(
        self,
        name: str,
        model_dir: Path,
        *,
        truncate_dim: int | None = None,
        minimal_wordpiece: bool = False,
    ):
        self.name = name
        weights = load_safetensors_2d(model_dir / "model.safetensors")
        if truncate_dim is not None:
            weights = weights[:, :truncate_dim].copy()
        else:
            weights = weights.copy()
        self.weights = weights
        self.vocab_size, self.dim = weights.shape
        self.minimal_wordpiece = minimal_wordpiece
        self.model_bytes_f16 = self.vocab_size * self.dim * 2
        self.model_bytes_i8 = self.vocab_size * self.dim
        tok_path = model_dir / "tokenizer.json"
        if minimal_wordpiece:
            self.min_tok = MinimalWordPiece(tok_path)
            self.hf_tok = None
            self.unk_id = self.min_tok.unk_id
        else:
            from tokenizers import Tokenizer

            self.hf_tok = Tokenizer.from_file(str(tok_path))
            self.hf_tok.no_padding()
            self.hf_tok.no_truncation()
            self.min_tok = None
            self.unk_id = self.hf_tok.token_to_id("[UNK]")
            if self.unk_id is None:
                self.unk_id = 100

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> tuple[np.ndarray, float, float]:
        del is_query
        t0 = time.perf_counter()
        c0 = time.process_time()
        n = len(texts)
        out = np.zeros((n, self.dim), dtype=np.float32)
        w = self.weights
        unk = self.unk_id
        if self.minimal_wordpiece:
            assert self.min_tok is not None
            for i, txt in enumerate(texts):
                ids = self.min_tok.encode_ids(txt)
                if ids:
                    out[i] = w[ids].mean(axis=0)
        else:
            assert self.hf_tok is not None
            # Process in chunks to keep memory bounded
            for off in range(0, n, 4096):
                encs = self.hf_tok.encode_batch(texts[off : off + 4096], add_special_tokens=False)
                for j, enc in enumerate(encs):
                    ids = [tid for tid in enc.ids if tid != unk and tid < self.vocab_size]
                    if ids:
                        out[off + j] = w[ids].mean(axis=0)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, np.maximum(norms, 1e-12), out=out)
        return out, time.perf_counter() - t0, time.process_time() - c0


class OnnxBiEncoder:
    """BYOV neural bi-encoder (Xenova/bge-small-en-v1.5 INT8 ONNX on CPU)."""

    def __init__(self, name: str, model_dir: Path, *, threads: int = 8, query_prefix: str = BGE_QUERY_PREFIX):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name = name
        self.query_prefix = query_prefix
        self.dim = 384
        self.model_bytes_f16 = (model_dir / "model.onnx").stat().st_size
        self.model_bytes_i8 = self.model_bytes_f16
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=256)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> tuple[np.ndarray, float, float]:
        t0 = time.perf_counter()
        c0 = time.process_time()
        n = len(texts)
        if is_query and self.query_prefix:
            prefixed = [self.query_prefix + t for t in texts]
        else:
            prefixed = texts
        encs = self.tok.encode_batch(prefixed)
        order = sorted(range(n), key=lambda i: len(encs[i].ids))
        out = np.zeros((n, self.dim), dtype=np.float32)
        for off in range(0, n, 64):
            batch = order[off : off + 64]
            width = max((len(encs[i].ids) for i in batch), default=1)
            ii = np.zeros((len(batch), width), dtype=np.int64)
            am = np.zeros((len(batch), width), dtype=np.int64)
            tt = np.zeros((len(batch), width), dtype=np.int64)
            for pos, i in enumerate(batch):
                ids = encs[i].ids
                ii[pos, : len(ids)] = ids
                am[pos, : len(ids)] = encs[i].attention_mask
            cls_vecs = self.sess.run(None, {"input_ids": ii, "attention_mask": am, "token_type_ids": tt})[0][:, 0, :]
            for pos, i in enumerate(batch):
                out[i] = cls_vecs[pos]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, np.maximum(norms, 1e-12), out=out)
        return out, time.perf_counter() - t0, time.process_time() - c0


# ---------------------------------------------------------------------------
# Chunking & Quantization (matching Pikatel's docs/ranked-search.md & BYV3)
# ---------------------------------------------------------------------------

def chunk_text(text: str, chars: int = 512) -> list[str]:
    """Overlapping windows matching docs/ranked-search.md (`step = chars - chars // 4`)."""
    if not text:
        return [""]
    n = len(text)
    if n <= chars:
        return [text]
    step = chars - (chars // 4)
    chunks: list[str] = []
    pos = 0
    while pos + chars < n:
        chunks.append(text[pos : pos + chars])
        pos += step
    chunks.append(text[max(0, n - chars) : n])
    return chunks


class QuantizedMatrix:
    """Holds f32, Pikatel-exact int8 affine, and 1-bit sign representations for a corpus."""

    def __init__(self, f32: np.ndarray):
        # Ensure L2-normalized float32
        self.f32 = np.ascontiguousarray(f32, dtype=np.float32)
        self.n, self.dim = self.f32.shape

        # 1. Exact Pikatel `QuantizedVecEntry` per-vector int8 affine quantization:
        #    q = round((x - min_v) * (254 / span) - 127).clamp(-127, 127)
        #    x_hat = (min_v + 127 * scale) + q * scale
        min_v = self.f32.min(axis=1, keepdims=True)
        max_v = self.f32.max(axis=1, keepdims=True)
        span = np.maximum(max_v - min_v, 1e-9)
        self.scale = (span / 254.0).astype(np.float32).reshape(-1)
        self.ax = (min_v.reshape(-1) + 127.0 * self.scale).astype(np.float32)
        q = np.clip(np.rint((self.f32 - min_v) * (254.0 / span) - 127.0), -127.0, 127.0).astype(np.int8)
        self.q_i8 = np.ascontiguousarray(q)
        self.sum_x = self.q_i8.astype(np.int32).sum(axis=1)
        # Dequantized f32 view lets us score exact affine-i8 dot product via BLAS fast in Python
        # while remaining bit-exact with QuantizedVecEntry::cosine_quantized (up to f32 rounding).
        self.i8_dequant = np.ascontiguousarray(
            self.ax[:, None] + self.q_i8.astype(np.float32) * self.scale[:, None], dtype=np.float32
        )

        # 2. 1-bit binary quantization (sign bit -> {+1, -1} packed into bytes / uint64 popcnt)
        #    Centering per dimension (or raw sign on zero-mean unit vectors)
        bits = (self.f32 >= 0.0)
        self.packed_bits = np.packbits(bits, axis=1)
        # Signed +-1 float representation scaled by 1/sqrt(dim) gives exact Hamming/cosine ordering
        self.bin_pm1 = np.where(bits, 1.0, -1.0).astype(np.float32)

    def bytes_f32(self) -> int:
        return self.n * self.dim * 4

    def bytes_i8(self) -> int:
        # Pikatel QuantizedVecEntry: min_val(4) + scale(4) + sum_x(4) + dim * 1 byte
        return self.n * (12 + self.dim)

    def bytes_bin1(self) -> int:
        return self.n * ((self.dim + 7) // 8)


def quantize_query_i8_dequant(q_f32: np.ndarray) -> np.ndarray:
    min_v = float(q_f32.min())
    max_v = float(q_f32.max())
    span = max(max_v - min_v, 1e-9)
    scale = span / 254.0
    ax = min_v + 127.0 * scale
    q = np.clip(np.rint((q_f32 - min_v) * (254.0 / span) - 127.0), -127.0, 127.0).astype(np.int8)
    return (ax + q.astype(np.float32) * scale).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset Loaders (LongMemEval-S and LoCoMo)
# ---------------------------------------------------------------------------

def load_longmemeval_s(cache: Path, limit: int | None):
    path = source_file(cache / CHAT_NAME, CHAT_URL, CHAT_SHA)
    rows = [r for r in history_objects(path) if not r["question_id"].endswith("_abs")]
    if limit is not None:
        rows = rows[:limit]
    cases = []
    for row in rows:
        recs = documents(row)  # list[(sid, {"t", "line", "fields": {"user_text": ...}})]
        cases.append({
            "tenant": row["question_id"],
            "question": row["question"],
            "category": row.get("question_type", "unknown"),
            "gold": set(row["answer_session_ids"]),
            "records": recs,
            "has_user_field": True,
        })
    return cases


def load_locomo(cache: Path, limit: int | None):
    path = cache / "locomo10.json"
    if not path.exists():
        raise FileNotFoundError(f"Expected LoCoMo at {path}")
    data = json.loads(path.read_bytes())
    cases = []
    for ci, conv_obj in enumerate(data):
        conv = conv_obj["conversation"]
        snums = sorted(int(k.split("_")[1]) for k in conv if k.startswith("session_") and not k.endswith("_date_time"))
        records = []
        valid_sids = set()
        for idx, sn in enumerate(snums):
            sid = f"D{sn}"
            valid_sids.add(sid)
            dt = conv.get(f"session_{sn}_date_time", "")
            header = f"[Source session date: {dt}]\n" if dt else ""
            turns = conv[f"session_{sn}"]
            lines = []
            for t in turns:
                blip = f" (image: {t['blip_caption']})" if t.get("blip_caption") else ""
                lines.append(f"[{t['speaker']}] {t['text']}{blip}")
            records.append((sid, {"t": EPOCH + idx, "line": header + "\n".join(lines), "fields": {}}))
        tenant = f"locomo_{ci}"
        for qi, qa in enumerate(conv_obj["qa"]):
            if qa["category"] == 5:
                continue
            gold = {f"D{m}" for e in qa.get("evidence", []) for m in re.findall(r"D(\d+):\d+", e)}
            if not gold or not (gold <= valid_sids):
                continue
            cases.append({
                "tenant": tenant,
                "qid": f"{tenant}_q{qi}",
                "question": qa["question"],
                "category": f"cat_{qa['category']}",
                "gold": gold,
                "records": records,
                "has_user_field": False,
            })
    if limit is not None:
        cases = cases[:limit]
    return cases


# ---------------------------------------------------------------------------
# Pikatel Ingestion & Lexical Extraction
# ---------------------------------------------------------------------------

def run_pikatel_lexical(
    binary: Path,
    cases: list[dict],
    has_user_field: bool,
    fuse_depth: int = 60,
):
    """Ingest tenants into real Pikatel, compact, and fetch BM25 rankings + passages."""
    unique_tenants: dict[str, list[tuple[str, dict]]] = {}
    for c in cases:
        unique_tenants.setdefault(c["tenant"], c["records"])

    cls = FieldPikatel if has_user_field else RankedPikatel
    bm25_results: list[dict] = []
    bm25_times_ms: list[float] = []
    write_seconds = 0.0

    with TemporaryDirectory(prefix="pikatel-semeval-") as tmp:
        work = Path(tmp)
        with cls.open(binary, work) as db:
            for tenant, recs in unique_tenants.items():
                entries = [entry for _, entry in recs]
                t0 = time.perf_counter()
                for off in range(0, len(entries), 64):
                    batch = entries[off : off + 64]
                    ack = db.call(
                        tenant,
                        "POST",
                        "/v1/logs/ingest",
                        {"labels": LABELS, "entries": batch, "flush": off + len(batch) == len(entries)},
                    )
                    if ack["ingested"] != len(batch):
                        raise RuntimeError(f"incomplete ingest for {tenant}")
                db.call(tenant, "POST", "/v1/maintain", {"now_ns": "1700172800000000000"})
                write_seconds += time.perf_counter() - t0

        bucket = work / "data/bucket"
        bucket_bytes = sum(p.stat().st_size for p in bucket.rglob("*") if p.is_file())
        sections = section_sizes(binary, bucket)

        fuse = [{"line_only": True}, {"field": FIELD}] if has_user_field else [{"line_only": True}]
        passages_cfg = {"count": 2 // len(fuse), "chars": 512}

        with cls.open(binary, work) as db:
            # Warm-up one query per tenant so timings match field_bench's warm regime
            warmed = set()
            for c in cases:
                tenant = c["tenant"]
                recs = c["records"]
                post = partial(db.call, tenant, "POST")
                if tenant not in warmed:
                    post("/v1/logs/query", {
                        "bm25": c["question"], "refs_only": True, "limit": fuse_depth,
                        "fuse": fuse, "fuse_depth": fuse_depth,
                    })
                    warmed.add(tenant)

                t0 = time.perf_counter_ns()
                resp = post("/v1/logs/query", {
                    "bm25": c["question"],
                    "fuse": fuse,
                    "fuse_depth": fuse_depth,
                    "limit": fuse_depth,
                    "refs_only": True,
                    "passages": passages_cfg,
                })
                bm25_times_ms.append((time.perf_counter_ns() - t0) / 1e6)

                hits = resp["hits"]
                ordered_sids: list[str] = []
                bm25_scores: dict[str, float] = {}
                idf_passages: dict[str, list[str]] = {}
                for h in hits:
                    idx, rem = divmod(int(h["t"]) - EPOCH * 10**9, 10**9)
                    if rem != 0 or not (0 <= idx < len(recs)):
                        raise ValueError("unexpected timestamp from Pikatel")
                    sid = recs[idx][0]
                    ordered_sids.append(sid)
                    bm25_scores[sid] = float(h["score"])
                    idf_passages[sid] = [p["text"] for group in h.get("passages", []) for p in group]

                # Also fetch individual field rankings for 3-way RRF comparison when user_text exists
                line_sids = ordered_sids
                user_sids: list[str] = []
                if has_user_field:
                    r_line = post("/v1/logs/query", {
                        "bm25": c["question"], "line_only": True, "refs_only": True, "limit": fuse_depth,
                    })["hits"]
                    line_sids = [recs[(int(h["t"]) - EPOCH * 10**9) // 10**9][0] for h in r_line]
                    r_user = post("/v1/logs/query", {
                        "bm25": c["question"], "field": FIELD, "refs_only": True, "limit": fuse_depth,
                    })["hits"]
                    user_sids = [recs[(int(h["t"]) - EPOCH * 10**9) // 10**9][0] for h in r_user]

                bm25_results.append({
                    "fused_sids": ordered_sids,
                    "line_sids": line_sids,
                    "user_sids": user_sids,
                    "bm25_scores": bm25_scores,
                    "idf_passages": idf_passages,
                })

    return {
        "results": bm25_results,
        "bm25_ms_p50": statistics.median(bm25_times_ms),
        "bm25_ms_p95": sorted(bm25_times_ms)[math.ceil(0.95 * len(bm25_times_ms)) - 1],
        "write_and_compact_seconds": write_seconds,
        "bucket_bytes": bucket_bytes,
        "object_section_bytes": dict(sections),
    }


# ---------------------------------------------------------------------------
# Vector Embedding Cache & Scoring
# ---------------------------------------------------------------------------

def embed_with_cache(
    embedder,
    texts: list[str],
    cache_dir: Path,
    cache_tag: str,
    *,
    is_query: bool = False,
) -> tuple[np.ndarray, dict]:
    h = hashlib.sha256()
    h.update(f"{embedder.name}:{cache_tag}:{len(texts)}:{is_query}".encode())
    for t in texts:
        b = t.encode("utf8")
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    key = h.hexdigest()[:20]
    cache_path = cache_dir / f"{embedder.name}_{cache_tag}_{key}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        return z["vecs"], {
            "cached": True,
            "count": len(texts),
            "wall_s": float(z["wall_s"]),
            "cpu_s": float(z["cpu_s"]),
            "docs_per_s": len(texts) / max(float(z["wall_s"]), 1e-9),
        }
    vecs, wall_s, cpu_s = embedder.embed_texts(texts, is_query=is_query)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, vecs=vecs, wall_s=np.array(wall_s), cpu_s=np.array(cpu_s))
    return vecs, {
        "cached": False,
        "count": len(texts),
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "docs_per_s": len(texts) / max(wall_s, 1e-9),
    }


def score_session_chunks(
    q_f32: np.ndarray,
    q_i8: np.ndarray,
    q_bin: np.ndarray,
    qm: QuantizedMatrix,
    chunk_indices: np.ndarray,
    chunk_sids: list[str],
    chunk_texts: list[str],
    mode: str,
    coarse_k: int = 64,
) -> tuple[list[tuple[str, float, str]], float]:
    """Score one tenant's chunk vectors and aggregate per session via MaxSim."""
    t0 = time.perf_counter_ns()
    if mode == "f32":
        scores = qm.f32[chunk_indices] @ q_f32
        cand_pos = np.arange(len(chunk_indices))
    elif mode == "i8":
        scores = qm.i8_dequant[chunk_indices] @ q_i8
        cand_pos = np.arange(len(chunk_indices))
    elif mode == "bin1":
        scores = qm.bin_pm1[chunk_indices] @ q_bin
        cand_pos = np.arange(len(chunk_indices))
    elif mode == "bin1_i8":
        coarse = qm.bin_pm1[chunk_indices] @ q_bin
        k = min(coarse_k, len(chunk_indices))
        if k < len(chunk_indices):
            top = np.argpartition(coarse, -k)[-k:]
        else:
            top = np.arange(len(chunk_indices))
        cand_pos = top
        scores = qm.i8_dequant[chunk_indices[top]] @ q_i8
    else:
        raise ValueError(mode)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

    # MaxSim per session + keep the winning chunk text for passage reranking
    best_per_sid: dict[str, tuple[float, str]] = {}
    for local_i, sc in zip(cand_pos, scores.tolist()):
        sid = chunk_sids[local_i]
        prev = best_per_sid.get(sid)
        if prev is None or sc > prev[0]:
            best_per_sid[sid] = (sc, chunk_texts[local_i])
    ranked = sorted(
        ((sid, sc, txt) for sid, (sc, txt) in best_per_sid.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked, elapsed_ms


def rrf_fuse(lists: list[list[str]], weights: list[float] | None = None, depth: int = 60) -> list[tuple[str, float]]:
    if weights is None:
        weights = [1.0] * len(lists)
    scores: dict[str, float] = {}
    first_seen: dict[str, tuple[int, int]] = {}
    for li, (sids, w) in enumerate(zip(lists, weights)):
        for r, sid in enumerate(sids[:depth]):
            scores[sid] = scores.get(sid, 0.0) + w / (RRF_K + r + 1.0)
            if sid not in first_seen:
                first_seen[sid] = (li, r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------

def eval_ranking(
    cases: list[dict],
    ranked_lists: list[list[str]],
) -> dict:
    n = len(cases)
    at5 = at15 = at30 = 0
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "at5": 0, "at15": 0, "at30": 0})
    for c, sids in zip(cases, ranked_lists):
        gold = c["gold"]
        cat = c["category"]
        by_cat[cat]["n"] += 1
        if gold <= set(sids[:5]):
            at5 += 1
            by_cat[cat]["at5"] += 1
        if gold <= set(sids[:15]):
            at15 += 1
            by_cat[cat]["at15"] += 1
        if gold <= set(sids[:30]):
            at30 += 1
            by_cat[cat]["at30"] += 1
    return {
        "n": n,
        "strict_at_5": at5,
        "strict_at_5_pct": round(100.0 * at5 / n, 2),
        "strict_at_15": at15,
        "strict_at_15_pct": round(100.0 * at15 / n, 2),
        "strict_at_30": at30,
        "strict_at_30_pct": round(100.0 * at30 / n, 2),
        "by_category": {
            k: {
                "n": v["n"],
                "at5": v["at5"],
                "at5_pct": round(100.0 * v["at5"] / v["n"], 1),
                "at15": v["at15"],
                "at15_pct": round(100.0 * v["at15"] / v["n"], 1),
            }
            for k, v in sorted(by_cat.items())
        },
    }


def rerank_candidates(
    reranker: CrossEncoder,
    cases: list[dict],
    candidate_lists: list[list[tuple[str, float]]],
    idf_passages_list: list[dict[str, list[str]]],
    sem_passages_list: list[dict[str, str]] | None,
    depth: int = 15,
    max_passages: int = 2,
    lexical_weight: float = 0.6,
) -> tuple[list[list[str]], float, float]:
    """Run local_retrieval.py's cross-encoder fusion under a fixed passage budget per candidate.

    When `sem_passages_list` is supplied, keeps the same `max_passages` cap (default 2) by
    taking 1 lexical IDF passage + 1 winning semantic chunk passage (filling from remaining
    IDF passages if semantic is absent or identical), so reranker CPU matches the baseline.
    """
    out_lists: list[list[str]] = []
    wall_ms: list[float] = []
    cpu_ms: list[float] = []
    for i, c in enumerate(cases):
        cands = candidate_lists[i][:depth]
        if not cands:
            out_lists.append([])
            continue
        t0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        views: list[tuple[str, ...]] = []
        idf_map = idf_passages_list[i]
        sem_map = sem_passages_list[i] if sem_passages_list is not None else None
        rec_map: dict[str, dict] | None = None
        for sid, _ in cands:
            ps: list[str] = []
            idf_ps = idf_map.get(sid, [])
            if sem_map is not None and sid in sem_map:
                if idf_ps:
                    ps.append(idf_ps[0])
                st = sem_map[sid]
                if st and st not in ps:
                    ps.append(st)
                for extra in idf_ps[1:]:
                    if len(ps) >= max_passages:
                        break
                    if extra not in ps:
                        ps.append(extra)
            else:
                ps.extend(idf_ps[:max_passages])
            if not ps:
                if rec_map is None:
                    rec_map = dict(c["records"])
                ps = [rec_map[sid]["line"][:512]]
            views.append(tuple(ps[:max_passages]))
        logits = reranker.score(c["question"], [txt for v in views for txt in v])
        neural = [max(logits[txt] for txt in v) for v in views]
        low, high = min(neural), max(neural)
        best = max(cands[0][1], 1e-12)
        scored = []
        for idx, (sid, base_sc) in enumerate(cands):
            n_norm = (neural[idx] - low) / (high - low) if high > low else 0.5
            comb = lexical_weight * (base_sc / best) + (1.0 - lexical_weight) * n_norm
            scored.append((comb, sid))
        scored.sort(key=lambda x: x[0], reverse=True)
        wall_ms.append((time.perf_counter_ns() - t0) / 1e6)
        cpu_ms.append((time.process_time_ns() - c0) / 1e6)
        out_lists.append([sid for _, sid in scored])
    return (
        out_lists,
        statistics.median(wall_ms) if wall_ms else 0.0,
        sum(cpu_ms) / max(len(cpu_ms), 1),
    )


# ---------------------------------------------------------------------------
# Main Evaluation Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("longmemeval-s", "locomo"), required=True)
    parser.add_argument("--pikatel", type=Path, default=Path("target/release/pikatel"))
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/pikatel-bench/agent-memory")
    parser.add_argument("--models-dir", type=Path, default=Path.home() / ".cache/pikatel-bench/models")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="limit to first N questions")
    parser.add_argument("--skip-bge", action="store_true", help="skip ONNX bge-small BYOV arm")
    parser.add_argument("--skip-rerank", action="store_true", help="skip cross-encoder reranking arms")
    parser.add_argument("--bge-field", choices=("auto", "user", "full"), default="auto",
                        help="text view for bge-small chunks (default: user on LME-S, full on LoCoMo)")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    binary = args.pikatel.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    vec_cache = args.cache.parent / "semantic-eval-cache"

    if args.dataset == "longmemeval-s":
        cases = load_longmemeval_s(args.cache, args.limit)
        has_user_field = True
    else:
        cases = load_locomo(args.cache, args.limit)
        has_user_field = False

    print(f"[{args.dataset}] Loaded {len(cases)} questions; ingesting into Pikatel...", flush=True)
    lex = run_pikatel_lexical(binary, cases, has_user_field)
    print(
        f"[{args.dataset}] Pikatel settled bucket={lex['bucket_bytes']/1e6:.2f} MB, "
        f"BM25 warm p50={lex['bm25_ms_p50']:.2f} ms, p95={lex['bm25_ms_p95']:.2f} ms",
        flush=True,
    )

    bm25_results = lex["results"]
    arms_summary: dict[str, dict] = {}
    arms_summary["bm25_native"] = eval_ranking(cases, [r["fused_sids"] for r in bm25_results])
    print(
        f"  bm25_native: strict@5={arms_summary['bm25_native']['strict_at_5']}/{len(cases)} "
        f"({arms_summary['bm25_native']['strict_at_5_pct']}%), "
        f"strict@15={arms_summary['bm25_native']['strict_at_15']}",
        flush=True,
    )

    # Deduplicate session texts across all cases so each unique session is embedded once.
    # Keyed by (tenant, sid) for LoCoMo and sid for LME-S (verified identical text per sid).
    uniq_sess_key_to_idx: dict[tuple[str, str], int] = {}
    uniq_sess_full: list[str] = []
    uniq_sess_user: list[str] = []
    # For chunking: map each unique session -> slice of chunk indices
    full_chunks: list[str] = []
    sess_full_chunk_ranges: list[tuple[int, int]] = []
    user_chunks: list[str] = []
    sess_user_chunk_ranges: list[tuple[int, int]] = []

    for c in cases:
        for sid, entry in c["records"]:
            k = ("" if args.dataset == "longmemeval-s" else c["tenant"], sid)
            if k not in uniq_sess_key_to_idx:
                idx = len(uniq_sess_full)
                uniq_sess_key_to_idx[k] = idx
                full_txt = entry["line"]
                user_txt = entry["fields"].get(FIELD, full_txt)
                uniq_sess_full.append(full_txt)
                uniq_sess_user.append(user_txt)

                fc = chunk_text(full_txt, 512)
                sess_full_chunk_ranges.append((len(full_chunks), len(full_chunks) + len(fc)))
                full_chunks.extend(fc)

                if has_user_field:
                    uc = chunk_text(user_txt, 512)
                    sess_user_chunk_ranges.append((len(user_chunks), len(user_chunks) + len(uc)))
                    user_chunks.extend(uc)

    total_tenant_sessions = sum(len(c["records"]) for c in cases) if args.dataset == "longmemeval-s" else len(uniq_sess_full)
    # Count total chunks across the actual stored Pikatel tenants (matches real bucket footprint)
    unique_tenants_map = {}
    for c in cases:
        unique_tenants_map.setdefault(c["tenant"], c["records"])
    stored_sessions = sum(len(recs) for recs in unique_tenants_map.values())
    stored_full_chunks = 0
    stored_user_chunks = 0
    for tenant, recs in unique_tenants_map.items():
        for sid, _ in recs:
            sidx = uniq_sess_key_to_idx[("" if args.dataset == "longmemeval-s" else tenant, sid)]
            a, b = sess_full_chunk_ranges[sidx]
            stored_full_chunks += b - a
            if has_user_field:
                ua, ub = sess_user_chunk_ranges[sidx]
                stored_user_chunks += ub - ua

    print(
        f"[{args.dataset}] Stored tenants={len(unique_tenants_map)}, sessions={stored_sessions}, "
        f"full_chunks={stored_full_chunks}, user_chunks={stored_user_chunks} "
        f"(unique sessions={len(uniq_sess_full)}, full_chunks={len(full_chunks)}, user_chunks={len(user_chunks)})",
        flush=True,
    )

    # Pre-build per-case chunk lookup arrays for fast scoring
    case_full_meta = []
    case_user_meta = []
    case_sess_indices = []
    for c in cases:
        s_idxs = []
        f_idxs, f_sids, f_txts = [], [], []
        u_idxs, u_sids, u_txts = [], [], []
        for sid, _ in c["records"]:
            sidx = uniq_sess_key_to_idx[("" if args.dataset == "longmemeval-s" else c["tenant"], sid)]
            s_idxs.append((sidx, sid))
            a, b = sess_full_chunk_ranges[sidx]
            for ci in range(a, b):
                f_idxs.append(ci)
                f_sids.append(sid)
                f_txts.append(full_chunks[ci])
            if has_user_field:
                ua, ub = sess_user_chunk_ranges[sidx]
                for ci in range(ua, ub):
                    u_idxs.append(ci)
                    u_sids.append(sid)
                    u_txts.append(user_chunks[ci])
        case_sess_indices.append((np.array([x[0] for x in s_idxs], dtype=np.int64), [x[1] for x in s_idxs]))
        case_full_meta.append((np.array(f_idxs, dtype=np.int64), f_sids, f_txts))
        if has_user_field:
            case_user_meta.append((np.array(u_idxs, dtype=np.int64), u_sids, u_txts))

    questions = [c["question"] for c in cases]

    # Configure embedders
    embedders = [
        StaticEmbedder("static-mrl-256", args.models_dir / "static-retrieval-mrl-en-v1", truncate_dim=256),
        StaticEmbedder(
            "static-mrl-256-minwp",
            args.models_dir / "static-retrieval-mrl-en-v1",
            truncate_dim=256,
            minimal_wordpiece=True,
        ),
        StaticEmbedder("static-mrl-512", args.models_dir / "static-retrieval-mrl-en-v1", truncate_dim=512),
        StaticEmbedder("potion-32M", args.models_dir / "potion-retrieval-32M"),
    ]
    if not args.skip_bge:
        embedders.append(OnnxBiEncoder("bge-small-384", args.models_dir / "bge-small-en-v1.5", threads=args.threads))

    embedder_stats: dict[str, dict] = {}
    # Keep best hybrid shortlists & semantic passages for cross-encoder reranking
    rerank_inputs: dict[str, tuple[list[list[tuple[str, float]]], list[dict[str, str]]]] = {}

    for emb in embedders:
        is_onnx = isinstance(emb, OnnxBiEncoder)
        print(f"\n--- Evaluating {emb.name} (dim={emb.dim}) ---", flush=True)
        q_vecs, q_stat = embed_with_cache(emb, questions, vec_cache, f"{args.dataset}_q", is_query=True)
        q_i8_list = [quantize_query_i8_dequant(q_vecs[i]) for i in range(len(cases))]
        q_bin_list = [np.where(q_vecs[i] >= 0.0, 1.0, -1.0).astype(np.float32) for i in range(len(cases))]

        # Decide which views to embed: static models are so fast we embed session + full_chunks + user_chunks!
        # For ONNX bge-small on LongMemEval-S, user_chunks (~50k chunks) is ~3-4 min vs full_chunks (~400k chunks).
        do_full_chunks = (not is_onnx) or (args.dataset == "locomo") or (args.bge_field == "full")
        do_user_chunks = has_user_field and ((not is_onnx) or (args.bge_field in ("auto", "user")))
        do_session = not is_onnx or args.dataset == "locomo"

        estats: dict = {
            "dim": emb.dim,
            "model_bytes_f16": emb.model_bytes_f16,
            "model_bytes_i8": emb.model_bytes_i8,
            "query_embed": q_stat,
            "storage_estimates": {},
            "scan_ms_p50": {},
        }

        # 1. Whole-session embeddings (granularity ablation)
        if do_session:
            sess_src = uniq_sess_user if has_user_field else uniq_sess_full
            s_vecs, s_stat = embed_with_cache(emb, sess_src, vec_cache, f"{args.dataset}_sess")
            estats["session_embed"] = s_stat
            s_qm = QuantizedMatrix(s_vecs)
            estats["storage_estimates"]["session_i8_bytes"] = stored_sessions * (12 + emb.dim)
            estats["storage_estimates"]["session_i8_pct_of_bucket"] = round(
                100.0 * stored_sessions * (12 + emb.dim) / lex["bucket_bytes"], 2
            )
            sess_ranked_i8 = []
            sess_hybrid_i8 = []
            for i in range(len(cases)):
                s_idxs, s_sids = case_sess_indices[i]
                scs = s_qm.i8_dequant[s_idxs] @ q_i8_list[i]
                order = np.argsort(-scs)
                vec_sids = [s_sids[j] for j in order]
                sess_ranked_i8.append(vec_sids)
                if has_user_field:
                    fused = rrf_fuse([bm25_results[i]["line_sids"], bm25_results[i]["user_sids"], vec_sids])
                else:
                    fused = rrf_fuse([bm25_results[i]["fused_sids"], vec_sids])
                sess_hybrid_i8.append([sid for sid, _ in fused])
            arms_summary[f"{emb.name}_sess_i8"] = eval_ranking(cases, sess_ranked_i8)
            arms_summary[f"hybrid_{emb.name}_sess_i8"] = eval_ranking(cases, sess_hybrid_i8)
            print(
                f"  session i8: vec={arms_summary[f'{emb.name}_sess_i8']['strict_at_5']}/{len(cases)}, "
                f"hybrid={arms_summary[f'hybrid_{emb.name}_sess_i8']['strict_at_5']}/{len(cases)}",
                flush=True,
            )

        # 2. Chunked embeddings (the target VEC1 design!)
        # Track primary chunk view per model (user_chunks on LME-S for bge, both user & full for static)
        chunk_views = []
        if do_user_chunks:
            chunk_views.append(("user_chunk", user_chunks, case_user_meta, stored_user_chunks))
        if do_full_chunks:
            chunk_views.append(("full_chunk", full_chunks, case_full_meta, stored_full_chunks))

        view_ranked_i8: dict[str, tuple[list[list[str]], list[dict[str, str]]]] = {}

        for vname, chunk_list, case_meta, stored_nchunks in chunk_views:
            c_vecs, c_stat = embed_with_cache(emb, chunk_list, vec_cache, f"{args.dataset}_{vname}")
            estats[f"{vname}_embed"] = c_stat
            c_qm = QuantizedMatrix(c_vecs)
            estats["storage_estimates"][f"{vname}_f32_bytes"] = stored_nchunks * emb.dim * 4
            estats["storage_estimates"][f"{vname}_i8_bytes"] = stored_nchunks * (12 + emb.dim)
            estats["storage_estimates"][f"{vname}_bin1_bytes"] = stored_nchunks * ((emb.dim + 7) // 8)
            estats["storage_estimates"][f"{vname}_i8_pct_of_bucket"] = round(
                100.0 * stored_nchunks * (12 + emb.dim) / lex["bucket_bytes"], 2
            )
            estats["storage_estimates"][f"{vname}_bin1_pct_of_bucket"] = round(
                100.0 * stored_nchunks * ((emb.dim + 7) // 8) / lex["bucket_bytes"], 2
            )

            # Quantization sweep on the primary chunk view
            qmodes = ("f32", "i8", "bin1", "bin1_i8") if emb.name != "static-mrl-256-minwp" else ("i8",)
            for qm_name in qmodes:
                vec_lists: list[list[str]] = []
                hyb_lists: list[list[str]] = []
                hyb_scored: list[list[tuple[str, float]]] = []
                sem_passages: list[dict[str, str]] = []
                scan_ms: list[float] = []
                for i in range(len(cases)):
                    c_idxs, c_sids, c_txts = case_meta[i]
                    ranked, ms = score_session_chunks(
                        q_vecs[i], q_i8_list[i], q_bin_list[i], c_qm, c_idxs, c_sids, c_txts, qm_name
                    )
                    scan_ms.append(ms)
                    vec_sids = [sid for sid, _, _ in ranked]
                    vec_lists.append(vec_sids)
                    sem_passages.append({sid: txt for sid, _, txt in ranked[:30]})
                    if has_user_field:
                        # 3-way RRF: bm25(line) + bm25(user_text) + semantic_chunks
                        fused = rrf_fuse([bm25_results[i]["line_sids"], bm25_results[i]["user_sids"], vec_sids])
                    else:
                        fused = rrf_fuse([bm25_results[i]["fused_sids"], vec_sids])
                    hyb_lists.append([sid for sid, _ in fused])
                    hyb_scored.append(fused)

                estats["scan_ms_p50"][f"{vname}_{qm_name}"] = round(statistics.median(scan_ms), 3)
                arms_summary[f"{emb.name}_{vname}_{qm_name}"] = eval_ranking(cases, vec_lists)
                arms_summary[f"hybrid_{emb.name}_{vname}_{qm_name}"] = eval_ranking(cases, hyb_lists)
                if qm_name == "i8":
                    view_ranked_i8[vname] = (vec_lists, sem_passages)
                    # Also check lexical-favored RRF (vec weight 0.5) so a weaker static embedder
                    # doesn't crowd out exact BM25 matches in top-5.
                    hyb_w05_lists = []
                    hyb_w05_scored = []
                    for i in range(len(cases)):
                        if has_user_field:
                            fused_w = rrf_fuse(
                                [bm25_results[i]["line_sids"], bm25_results[i]["user_sids"], vec_lists[i]],
                                weights=[1.0, 1.0, 0.5],
                            )
                        else:
                            fused_w = rrf_fuse([bm25_results[i]["fused_sids"], vec_lists[i]], weights=[1.0, 0.5])
                        hyb_w05_lists.append([sid for sid, _ in fused_w])
                        hyb_w05_scored.append(fused_w)
                    arms_summary[f"hybrid_w05_{emb.name}_{vname}_i8"] = eval_ranking(cases, hyb_w05_lists)
                    if (vname == "user_chunk" and has_user_field) or (vname == "full_chunk" and not has_user_field):
                        rerank_inputs[f"{emb.name}_{vname}"] = (hyb_scored, sem_passages)
                    print(
                        f"  {vname} i8 w0.5 : hybrid@5={arms_summary[f'hybrid_w05_{emb.name}_{vname}_i8']['strict_at_5']}/{len(cases)} "
                        f"(@15={arms_summary[f'hybrid_w05_{emb.name}_{vname}_i8']['strict_at_15']})",
                        flush=True,
                    )
                print(
                    f"  {vname} {qm_name:7s}: vec@5={arms_summary[f'{emb.name}_{vname}_{qm_name}']['strict_at_5']}/{len(cases)} "
                    f"(@15={arms_summary[f'{emb.name}_{vname}_{qm_name}']['strict_at_15']}), "
                    f"hybrid@5={arms_summary[f'hybrid_{emb.name}_{vname}_{qm_name}']['strict_at_5']}/{len(cases)} "
                    f"(@15={arms_summary[f'hybrid_{emb.name}_{vname}_{qm_name}']['strict_at_15']}), "
                    f"scan_p50={estats['scan_ms_p50'][f'{vname}_{qm_name}']:.3f}ms",
                    flush=True,
                )

        # If we embedded both user_chunk and full_chunk (LongMemEval-S static models), test 4-way RRF too!
        if "user_chunk" in view_ranked_i8 and "full_chunk" in view_ranked_i8:
            u_vecs_lists, u_pass = view_ranked_i8["user_chunk"]
            f_vecs_lists, f_pass = view_ranked_i8["full_chunk"]
            hyb4_lists = []
            hyb4_scored = []
            merged_pass = []
            for i in range(len(cases)):
                fused = rrf_fuse(
                    [
                        bm25_results[i]["line_sids"],
                        bm25_results[i]["user_sids"],
                        u_vecs_lists[i],
                        f_vecs_lists[i],
                    ]
                )
                hyb4_lists.append([sid for sid, _ in fused])
                hyb4_scored.append(fused)
                # Prefer user_chunk passage, fallback to full_chunk passage
                mp = dict(f_pass[i])
                mp.update(u_pass[i])
                merged_pass.append(mp)
            arms_summary[f"hybrid_{emb.name}_both_chunks_i8"] = eval_ranking(cases, hyb4_lists)
            rerank_inputs[f"{emb.name}_both_chunks"] = (hyb4_scored, merged_pass)
            print(
                f"  both_chunks i8 4-way RRF: hybrid@5={arms_summary[f'hybrid_{emb.name}_both_chunks_i8']['strict_at_5']}/{len(cases)} "
                f"(@15={arms_summary[f'hybrid_{emb.name}_both_chunks_i8']['strict_at_15']})",
                flush=True,
            )

        embedder_stats[emb.name] = estats

    # 3. Cross-Encoder Reranking Arms (BM25 baseline vs Hybrid + Semantic Passage)
    rerank_stats: dict[str, dict] = {}
    if not args.skip_rerank:
        print("\n--- Evaluating Cross-Encoder Reranking (ms-marco-MiniLM-L6-v2) ---", flush=True)
        reranker = CrossEncoder(args.models_dir / "minilm-l6", threads=min(4, args.threads))
        idf_passages_list = [r["idf_passages"] for r in bm25_results]
        bm25_scored_list = [
            [(sid, r["bm25_scores"][sid]) for sid in r["fused_sids"]] for r in bm25_results
        ]

        # Baseline: current local_retrieval.py (BM25 top-15 -> MiniLM-L6)
        rr_lists, p50_ms, mean_cpu = rerank_candidates(
            reranker, cases, bm25_scored_list, idf_passages_list, None, depth=15
        )
        arms_summary["bm25+minilm_d15"] = eval_ranking(cases, rr_lists)
        rerank_stats["bm25+minilm_d15"] = {"p50_ms": round(p50_ms, 2), "mean_cpu_ms": round(mean_cpu, 2)}
        print(
            f"  bm25+minilm_d15: strict@5={arms_summary['bm25+minilm_d15']['strict_at_5']}/{len(cases)} "
            f"({arms_summary['bm25+minilm_d15']['strict_at_5_pct']}%), p50={p50_ms:.1f}ms",
            flush=True,
        )

        # Hybrid + Semantic Passage -> MiniLM-L6 (fixed 2-passage budget matching baseline)
        for key, (hyb_scored, sem_pass) in rerank_inputs.items():
            if "minwp" in key or "static-mrl-512" in key:
                continue
            depths = (15, 25) if key in ("static-mrl-256_user_chunk", "static-mrl-256_full_chunk", "bge-small-384_user_chunk", "bge-small-384_full_chunk") else (15,)
            for depth in depths:
                arm_name = f"hybrid_{key}+minilm_d{depth}"
                rr_lists, p50_ms, mean_cpu = rerank_candidates(
                    reranker, cases, hyb_scored, idf_passages_list, sem_pass, depth=depth
                )
                arms_summary[arm_name] = eval_ranking(cases, rr_lists)
                rerank_stats[arm_name] = {"p50_ms": round(p50_ms, 2), "mean_cpu_ms": round(mean_cpu, 2)}
                print(
                    f"  {arm_name}: strict@5={arms_summary[arm_name]['strict_at_5']}/{len(cases)} "
                    f"({arms_summary[arm_name]['strict_at_5_pct']}%), p50={p50_ms:.1f}ms",
                    flush=True,
                )

    report = {
        "dataset": args.dataset,
        "questions": len(cases),
        "stored_tenants": len(unique_tenants_map),
        "stored_sessions": stored_sessions,
        "stored_full_chunks": stored_full_chunks,
        "stored_user_chunks": stored_user_chunks,
        "pikatel_lexical": {
            "bm25_ms_p50": round(lex["bm25_ms_p50"], 3),
            "bm25_ms_p95": round(lex["bm25_ms_p95"], 3),
            "write_and_compact_seconds": round(lex["write_and_compact_seconds"], 2),
            "bucket_bytes": lex["bucket_bytes"],
            "object_section_bytes": lex["object_section_bytes"],
        },
        "embedders": embedder_stats,
        "rerank_timing": rerank_stats,
        "arms": arms_summary,
    }
    out_path = args.out / f"summary_{args.dataset}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(f"\nWrote full report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
