# Fused lexical and semantic log search

One request ranks a tenant's logs across one to eight lexical, semantic or vector selectors over a
single snapshot, combines the rankings by weighted reciprocal rank, and returns the winning rows or
their covering passages. Lexical selectors need `--log-term-index=ranked`; built-in semantic
selectors need `--embed-model-dir`; pre-indexed chunk vectors are written at compaction for fields
listed in `--log-vector-fields`. Single-field BM25 and source reads are described in the
[README](../README.md#interfaces).

```sh
curl -sS localhost:8080/v1/logs/query --json '{
  "bm25": "when did the build fail",
  "fuse": [
    {"line_only": true, "weight": 1.0},
    {"field": "user_text", "weight": 1.0},
    {"field": "user_text", "semantic": true, "weight": 0.5}
  ],
  "limit": 15, "refs_only": true, "passages": {"count": 1, "chars": 512}}'
```

```json
{"hits":[{"id":"9f…","t":"1700000004000000000","score":0.04072191293772202,
  "passages":[[{"text":"…the build failed on Tuesday…","score":7.31}],
              [{"text":"…","score":2.4}],
              [{"text":"…CI broke after the refactor…","score":0.84}]]}]}
```

## Request

| Key | Meaning | Default | Range |
|---|---|---|---|
| `bm25` | Lexical query text. Required when any lexical selector or `"semantic": true` is present. | | |
| `fuse` | 1–8 selectors, each targeting `{"all":true}` (lexical only), `{"line_only":true}`, or `{"field":NAME}`. | | 1–8 |
| `fuse_depth` | Hits each selector contributes to fusion. | 60 | 1–10,000 |
| `limit` | Hits returned after fusion. | 100 | |
| `refs_only` | Omit `line`, `labels` and `fields` from each hit. | false | |
| `passages` | `{"count":N,"chars":C}`: per selector, up to N windows of C characters. | none | 1–16, 16–65,536 |
| `min_t`, `max_t` | Bound returned rows. Lexical corpus statistics still cover all live rows. | | |

Each selector in `fuse` targets `{"all":true}` (message plus all logical fields, lexical BM25 only),
`{"line_only":true}` (the message), or `{"field":NAME}` (a nonempty logical field), accepts an
optional positive finite `"weight"` (default `1.0`), and chooses one scoring mode:

| Selector mode | Syntax | Requirements |
|---|---|---|
| Lexical BM25 | *(default — omit `semantic` and `vector`)* | Top-level `bm25` and `--log-term-index=ranked` |
| Built-in semantic | `"semantic": true` (reuses `bm25`) or `"semantic": TEXT` | `--embed-model-dir`; requires `line_only` or `field` |
| Bring-your-own vector | `"vector": [f32, ...]` | Nonempty finite vector matching row/object dimension; requires `line_only` or `field` |

`fuse` excludes top-level `field` and `line_only`. `passages` and `fuse_depth` require `fuse`.

## Ranking and fusion

Every selector ranks the same snapshot: one revision of the tenant's live objects plus unflushed
rows, with replayed rows excluded once.

- **Lexical selectors** score with their field's corpus document frequencies and average length
  (`RBM2` postings, or on-the-fly analysis for unflushed head and unindexed objects). `{"all":true}`
  always uses the aggregate `SEC_RANKED` postings without requiring `--log-ranked-fields`; on objects
  whose `SEC_FIELDS` v2 directory certifies zero logical fields, `{"line_only":true}` reuses the same
  aggregate postings directly.
- **Semantic and vector selectors** score overlapping chunks of the target field using affine `int8`
  cosine similarity and aggregate per row by MaxSim, keeping each row's winning `(byte_start,
  byte_len)` span. Objects with a matching `VEC1` section load only that field's range through the
  bounded cache; unflushed head rows and raw objects score client-supplied BYOV vectors directly (for
  `"vector"` selectors) or chunk and embed on the fly (for `"semantic"` selectors) so fresh writes
  are immediately searchable.
- A row at 1-based rank `r` of a selector's top-`fuse_depth` list earns `weight / (60 + r)`. A row's
  score is the sum across selectors. Equal scores preserve first-appearance order: earlier selector,
  then rank within it.

## Passages

`passages[i]` belongs to selector `i`:

- **Lexical selectors** return up to `count` windows of `chars` Unicode scalar values starting every
  `chars - chars/4` characters (the last aligned to the end of the text), scored by
  `Σ idf(term) × (1 + 0.1 × ln(1 + n))`. Equal scores prefer the earlier window.
- **Semantic and vector selectors** return the winning chunk span `(text, cosine)` recorded during
  MaxSim scoring, trimmed to `chars` characters if wider. A row absent from that selector's
  `fuse_depth` shortlist returns an empty list.

## Built-in static embedder

Start `pikatel serve` or `pikatel maintain` with `--embed-model-dir=<dir>` pointing to a directory
containing `model.safetensors` (`F32` or `F16` 2D tensor named `"embeddings"`, `"embedding.weight"`,
or the first 2D tensor) and a HuggingFace `tokenizer.json` WordPiece vocabulary. Tested open-source
models include `sentence-transformers/static-retrieval-mrl-en-v1` (Apache-2.0) and
`minishlab/potion-retrieval-32M` (MIT).

- `--embed-dim=<N>` slices the first `N` dimensions of each token row for Matryoshka models (e.g.
  `128` or `256` from a `1024`-dim table) without rewriting the safetensors file.
- Tokenization runs in pure Rust with zero ML runtime dependencies: lowercase + BERT punctuation
  splitting + greedy longest-match WordPiece (`##` continuations), ignoring `[UNK]`, unweighted
  mean pool across matched tokens, and L2 normalization.
- The loaded `Model2VecWeights` instance is shared with vector namespaces (`POST /v1/namespaces/:ns/upsert`
  auto-embedding and `POST /v1/namespaces/:ns/query` with `"semantic": TEXT` or
  `["text","Semantic",TEXT]`).

## Bring-your-own vectors (BYOV) ingest

Clients using an external neural encoder (e.g. `bge-small-en-v1.5`, `e5`, or an API model) can
attach pre-computed embeddings per entry on `POST /v1/logs/ingest` without configuring
`--embed-model-dir`:

```json
{
  "labels": {"service": "checkout"},
  "entries": [{
    "t": 1700000000,
    "line": "checkout timeout after upstream stall",
    "fields": {"notes": "prefix noise. database connection pool exhausted"},
    "vectors": {
      "_msg": [0.12, -0.04, "..."],
      "notes": [
        {"start": 0, "len": 14, "vector": [0.01, 0.02, "..."]},
        {"start": 14, "len": 34, "vector": [0.85, -0.11, "..."]}
      ]
    }
  }]
}
```

- Each key in `"vectors"` names a logical field (`"_msg"` for the message). Its value is either a
  single finite float array (whole-field span) or a nonempty array of `{"start", "len", "vector"}`
  chunk objects whose UTF-8 byte spans slice the target field text (omitting both `start` and `len`
  defaults to the full field). All vectors in a batch/object share one dimension (`1–65,535`).
- At ingest, vectors are immediately affine-`int8` quantized (`BV1` blob) and stored as an opaque
  trailer inside the row's `Fields` buffer—invisible to logical field iteration, JSON output, row
  equality and logical IDs, with zero overhead on rows without vectors.
- Unflushed rows persist in `TLW2` WAL frames (`TLW1` is unchanged for normal batches) and flush to
  raw objects under internal column `"\u{1}vec"`. Compaction moves `"\u{1}vec"` chunks into `VEC1`
  (`model_fingerprint = 0` for pure BYOV) and strips `"\u{1}vec"` from compacted zform columns so
  vectors are stored once; subsequent `draft → 1d` and `1d → 1d` compactions carry BYOV `VEC1`
  chunks forward without re-quantization.

## `VEC1` object section format

When `--embed-model-dir` + `--log-vector-fields=<names>` (comma-separated; `_msg` denotes the
message) are configured, or when compaction inputs carry BYOV vectors, compaction writes one
contiguous `VEC1` payload per vector field before the object's lazy line region and records a compact
`SEC_VECTOR_FIELDS` (section kind `21`, version `1`) directory in the metadata tail. Telemetry
objects without configured or supplied vectors carry zero vector bytes and pay zero compaction or
query cost. Size `--cache-memory-bytes` above the active tenant's `VEC1` working set to keep warm
scans memory-resident.

- **Chunking**: overlapping windows of `--log-vector-chunk-chars` (default `1024`, range `16–65,536`)
  Unicode scalar values with stride `chars - chars/4`, matching lexical passage windowing.
- **Quantization**: per-chunk L2 normalization followed by affine `int8` quantization
  (`x_hat = (min_val + 127 * scale) + q * scale`, storing `min_val: f32`, `scale: f32`, `sum_x: i32`
  and `dim` `i8` bytes).
- **`VEC1` binary layout (little-endian)**:
  1. Header (20 B): magic `b"VEC1"`, `dim: u16`, `flags: u16` (`0`), `chunk_chars: u32`, `rows: u32`, `chunks: u32`.
  2. Chunk spans (`chunks × 12 B`): `(row_id: u32, byte_start: u32, byte_len: u32)` in monotonic `row_id` order.
  3. Affine metadata (`chunks × 12 B`): `(min_val: f32, scale: f32, sum_x: i32)`.
  4. Quantized vectors (`chunks × dim` bytes of `i8`, row-major).
  5. Trailing IEEE CRC-32 (`4 B`) covering all preceding bytes.
- **`SEC_VECTOR_FIELDS` directory**: `base_offset: u64`, `dim: u16`, `chunk_chars: u32`,
  `model_fingerprint: u64`, `field_count: uvarint`, repeated `(name: bytes, payload_len: uvarint)`
  (empty name `""` denotes the message), and trailing IEEE CRC-32 (`4 B`). Readers verify
  `model_fingerprint` and `dim` before serving cached ranges.

## Measured retrieval tradeoffs

Choosing passages in the engine and combining lexical + semantic recall were evaluated on
LongMemEval-S (`470` answerable questions, `175.7 MB` settled bucket) and LoCoMo (`1,536` answerable
questions with evidence, `0.72 MB` settled bucket) using [semantic_eval.py](../bench/agent_memory/semantic_eval.py).
Strict@5 requires every gold evidence session in the first five hits:

| Pipeline | LongMemEval-S (470) | LoCoMo (1,536) | Notes |
|---|---:|---:|---|
| BM25 only (`fuse`) | 411 (87.5%) | 1,201 (78.2%) | `3.7 ms` / `1.8 ms` warm p50; lexical baseline |
| BM25 + `static-mrl-128` (`user_text`, 1024c `i8`) | 426 (90.6%) | — | `+3.6%` bucket bytes (`6.4 MB`); `<0.03 ms` vector scan |
| BM25 + `static-mrl-128` (`_msg` + `user_text`, 512c `i8`) | 433 (92.1%) | — | Matches MiniLM-L6 cross-encoder with zero neural runtime |
| BM25 + `potion-32M` (512c `i8`, `weight: 0.5`) | 425 (90.4%) | 1,218 (79.3%) | Lexical-favored weight avoids entity regressions on LoCoMo |
| BM25 + `bge-small-384` BYOV (`i8`, `weight: 0.5–1.0`) | 432 (91.9%) | 1,228 (80.0%) | `433` vec-only on LME-S; ~260× more ingest CPU than static |
| BM25 top-15 (IDF passages) + MiniLM-L6 | 432 (91.9%) | 1,284 (83.6%) | `~92 ms` client CPU rerank |
| Hybrid `static-mrl-256` + MiniLM-L6 (d15, 2 passages) | 439 (93.4%) | — | Same 2-passage budget (`~94 ms`); multi-session `78% → 93%` |
| Hybrid `bge-small-384` + MiniLM-L6 (d15 / d25) | 436 (92.8%) | 1,293 / 1,300 (84.6%) | Open-domain `cat_3` `44% → 54%` |

Key findings encoded by this design:

- **Affine `int8` vs `f32`**: 0–3 questions difference across both benchmarks at 4× smaller storage.
- **Chunk granularity**: whole-session vectors lose heavily on multi-turn logs (`624` vs `1,030` on
  LoCoMo for `bge-small-384`); overlapping windows preserve needle recall and emit passages directly.
- **Per-selector `weight`**: equal `1:1` RRF with a static embedder regressed entity-heavy LoCoMo
  (`1,201 → 1,133`), whereas `weight: 0.5` prevented regression and lifted `potion-32M` (`+17`) and
  `bge-small-384` (`+27`).
- **Rejected after earlier measurement**: pseudo-relevance feedback (RM3) gained 10–18 questions on
  LongMemEval-S and lost 6–30 on LoCoMo; BM25F, per-turn score pooling and `k1`/`b` changes gained
  at most 4 questions on LongMemEval-S.

### Observability & ops retrieval grounding (`LogQA` and `CQADupStack`)

Measured live against the compiled `pikatel` binary using [obs_retrieval_eval.py](../bench/agent_memory/obs_retrieval_eval.py)
across unstructured system logs (`LogQA`: HDFS, OpenSSH, Spark; 751 zero-shot queries with exact
`RawLog` ground truth) and technical troubleshooting corpora (`BEIR CQADupStack`: `webmasters`
17,405 docs / 506 queries; `unix` 47,382 docs in one tenant / 1,072 queries; `chunk=1024`):

| Corpus | `BM25` (`nDCG@10` / `R@20`) | `VEC1` static (`static-mrl` / `potion`) | Hybrid `BM25 + VEC1` (`w=0.3–1.0`) | BYOV `bge-small-384` `i8` (vec / hybrid) | `VEC1` p50 & size |
|---|---:|---:|---:|---:|---|
| `LogQA/HDFS` (`blk_*` IDs, 2k lines) | **93.55** / 97.8% | 88.55 / 90.28 | 92.29 / 97.8% | 36.40 / 88.60 | `0.43 ms`, `+155%` (`128d`) |
| `LogQA/OpenSSH` (auth/security, 2k) | 61.33 / 91.8% | 69.71 / **75.86** | 72.43 / **92.9%** | **79.04** / 74.16 (`94.1%` R@20) | `0.32 ms`, `+342%` (`128d`) |
| `LogQA/Spark` (Java/RDD logs, 2k) | 70.11 / 88.8% | 34.37 / 50.03 | 66.73 / 87.7% | 76.15 / **82.13** (`92.7%` R@20) | `0.34 ms`, `+360%` (`128d`) |
| `CQADupStack/webmasters` (17k docs) | 31.33 / 42.5% | 21.64 / 23.01 | 30.92 / **45.5%** (`w=0.3`) | 35.71 / **35.80** (**53.5%** R@20) | `2.73 ms`, `6.1 MB` (`+55%`) |
| `CQADupStack/unix` (47k docs, 1 tenant) | 28.75 / 41.8% | 17.79 / 19.64 | 27.74 / **43.2%** (`w=0.3`) | — | `5.47 ms` (`128d`) / `9.27 ms` (`256d`) |

Operational boundary established by these measurements:

- **Where built-in static `VEC1` (`--embed-model-dir`) pays off directly**: multi-turn transcripts
  and agent histories (`LongMemEval-S`: `+15` to `+22` strict@5 at `+3.9%` bytes), security/auth
  natural-language log search (`LogQA/OpenSSH`: `+8.4` to `+14.5` nDCG@10), and widening `R@20`
  shortlists ahead of a cross-encoder (`webmasters` `30.59 → 32.07`, `unix` `31.99 → 33.06` nDCG@10).
- **Where neural BYOV embeddings (`bge-small`, etc.) are needed**: large technical troubleshooting
  corpora (`webmasters`: `+4.5` nDCG@10, `+11.0%` R@20) and structured numeric/code logs
  (`LogQA/Spark`: `+12.0` nDCG@10). Static bag-of-words lookup tables trail `BM25` standalone on both.
- **Where plain `BM25` (`RBM2`) wins outright**: opaque high-cardinality identifier lookups
  (`LogQA/HDFS`: `BM25` `93.55` vs `bge-small` `36.40`). Per-line `VEC1` on short repetitive system
  logs also inflates compressed zform storage by `155–360%`, so `--log-vector-fields` should target
  prose, symptom, error, incident or transcript fields rather than high-volume raw INFO logs.
- **Single-tenant flat `VEC1` scaling**: on `47,382` documents (`~70k` chunks in one tenant), ingest
  + zform compaction + `RBM2` + `VEC1` took `4.38–4.79 s`, and flat `i8` scans scaled linearly with
  dimension (`5.47 ms` at `128d`, `9.27 ms` at `256d`, `17.53 ms` at `512d` p50). Above ~50k–100k
  chunks per object is where optional two-level IVF inside `VEC1` becomes worthwhile.
