# Fused ranked log search

One request ranks a tenant's logs by several text fields, combines the rankings, and returns the
best rows or the passages of them that cover the query. It needs `--log-term-index=ranked`.
Single-field ranking and source reads are described in the [README](../README.md#interfaces).

```sh
curl -sS localhost:8080/v1/logs/query --json '{
  "bm25": "when did the build fail",
  "fuse": [{"line_only": true}, {"field": "user_text"}],
  "limit": 15, "refs_only": true, "passages": {"count": 1, "chars": 512}}'
```

```json
{"hits":[{"id":"9f…","t":"1700000004000000000","score":0.03252247488101534,
  "passages":[[{"text":"…the build failed on Tuesday…","score":7.31}],[{"text":"…","score":2.4}]]}]}
```

## Request

| Key | Meaning | Default | Range |
|---|---|---|---|
| `bm25` | Query text. Required. | | |
| `fuse` | Selectors, each `{"line_only":true}` (the message) or `{"field":NAME}`. | | 1–8 |
| `fuse_depth` | Hits each selector contributes. | 60 | 1–10,000 |
| `limit` | Hits returned after fusion. | 100 | |
| `refs_only` | Omit `line`, `labels` and `fields` from each hit. | false | |
| `passages` | `{"count":N,"chars":C}`: return up to N windows of C characters per selector. | none | 1–16, 16–65,536 |
| `min_t`, `max_t` | Bound returned rows. Corpus statistics still cover all live rows. | | |

`fuse` excludes `field` and `line_only` at the top level. `passages` and `fuse_depth` require `fuse`.

## Ranking

Every selector ranks the same snapshot: one revision of the tenant's objects plus unflushed rows,
with replayed rows removed once. Each selector scores with its own document frequencies and
lengths and keeps its first `fuse_depth` hits in the order its single-field `refs_only` query
returns them.

A row at 1-based rank `r` of a selector's list earns `1 / (60 + r)`. A row's score is the sum over
the lists it appears in. Equal scores keep first-appearance order: the earlier selector's list, then
rank within it. So a `fuse` request returns exactly what a client gets by fusing the separate
`refs_only` requests in that way, without the extra round trips or a read by ID.
`fused_ranking_equals_fusing_field_references_and_returns_covering_passages` holds this.

## Passages

`passages[i]` belongs to selector `i` and lists that field's windows of the row, best first.
A window is `chars` characters; windows start every `chars - chars/4` characters and the last one
ends at the end of the text. A window scores

    Σ idf(term) × (1 + 0.1 × ln(1 + n))

over the distinct query terms that occur `n > 0` times wholly inside it, using the selector's
corpus `idf`. Equal scores prefer the earlier window, so a field without query terms returns its
opening text with score 0. A row without the field returns an empty list.

The windows are substrings of the stored value. They may cut a word at either edge.

## Why passages come from the engine

A cross-encoder reads about 512 tokens per input. Sending it each candidate's opening text works
when the evidence sits early and fails when it does not. Measured strict@5 (all evidence rows in
the first five), reranking 15 candidates with MiniLM-L6:

| Model input | LongMemEval-S | LongMemEval-M | LoCoMo |
|---|---:|---:|---:|
| BM25 only | 411/470 | 348/470 | 1199/1527 |
| First 512 characters per field | 434 | 377 | 859 |
| Best window per field (two for one field) | 432 | 378 | 1287 |

Choosing windows in the engine adds 0.9 ms of CPU for 15 rows of about 15 KB each and returns
19 KB where the whole rows are 224 KB. Rejected after measurement: pseudo-relevance feedback
(RM3) gained 10–18 questions on LongMemEval-S and lost 6–30 on LoCoMo; BM25F, per-turn score
pooling and `k1`/`b` changes gained at most 4 questions on LongMemEval-S.
