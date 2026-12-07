# pikatel

A single-binary observability engine for logs, metrics, and traces backed by object storage. It ingests OTLP/JSON, Prometheus remote-write, and Loki push over HTTP, packs telemetry into indexed S3 objects via [`zform`](https://github.com/wjordan/zform), and answers PromQL, LogQL, TraceQL, MCP, and optional DataFusion SQL.

There is no UI, dashboard builder, or alerting engine inside it. Point Grafana at one URL for all three data sources, or let an agent query it over MCP during an incident.

```sh
cargo build --release
./target/release/pikatel serve /var/lib/pikatel --port=8080 --s3-bucket=my-telemetry
```

## observability engine benchmarks

Complete observability stacks averaged equally across logs, metrics, and traces on identical public corpora and verified query oracles. Multipliers compare each stack against `pikatel` (lower is better). Interactive charts live at [wjordan-pikatel-benchmarks.kedge.run](https://wjordan-pikatel-benchmarks.kedge.run).

| stack | binary size | storage ratio | cold query | warm query | 3-mo cost / TB |
|---|---:|---:|---:|---:|---:|
| **pikatel** | **8.2 MiB** (1x) | **5.6%** (1x) | **38.5 ms** (1x) | **4.8 ms** (1x) | **$4.75** (1x) |
| Grafana OSS (Loki, Mimir, Tempo) | 377 MiB (46x) | 16.9% (3.0x) | 427 ms (11x) | 238 ms (49x) | $13.58 (2.9x) |
| Victoria (VL, VM, VT) | 77 MiB (9.4x) | 17.0% (3.0x) | n/a | 29.2 ms (6.0x) | $31.65 (6.7x) |
| GreptimeDB | 605 MiB (74x) | 18.5% (3.3x) | 332 ms (8.6x) | 83.3 ms (17x) | $74.14 (16x) |
| ClickHouse | 852 MiB (104x) | 13.2% (2.4x) | 95.0 ms (2.5x) | 21.3 ms (4.4x) | $88.53 (19x) |
| OpenObserve | 195 MiB (24x) | 54.0% (9.7x) | 2,054 ms (53x) | 62.1 ms (13x) | $135 (28x) |
| Grafana Cloud Pro | n/a | n/a | n/a | n/a | $3,568 (751x) |
| Datadog | n/a | n/a | n/a | n/a | $8,269 (1,739x) |

<details>
<summary>methodology and pricing</summary>

Single-binary runs on four cores with a simulated 10 ms S3 RTT and a 512 MiB cap for `pikatel` (see [`bench/SPEC.md`](bench/SPEC.md)). Data comes from the 2026-11-29 cross-engine sweep.

Self-hosted 3-month costs sum AWS us-east-1 Fargate vCPU, S3 PUT/LIST requests, and S3 Standard (or EBS gp3 for Victoria) storage per raw TB. Datasets are bytes-weighted within each signal and averaged equally across logs, metrics, and traces.

Managed list prices keep all ingested data searchable using each corpus's measured density (594k log events/GB, 2.51M spans/GB, 386k active series per raw TB/month). Grafana Cloud Pro prices logs and traces at $0.45/GB plus $0.10/GB/month, and metrics at $6.50 per 1,000 DPM-normalized series. Datadog prices Flex Starter logs ($100/TB plus $0.60/M events/month), APM traces ($100/TB plus $1.70/M indexed spans), and custom metrics ($0.05/series/month).

</details>

## storage and compression

All storage compression is delegated to [`zform`](https://github.com/wjordan/zform). Incoming rows land in a local WAL and in-memory head, then flush to `raw` objects in S3. Recent flushes merge into indexed `draft` objects. Full or aged groups compact once into final `1d` objects with learned templates, sparse JSON trees, cross-field rules, and a shared value dictionary.

GH Archive 2020-06-17 hours 16 and 17 (<!--claim gh2h-rows-->250,493<!--/claim--> events, <!--claim gh2h-raw-mb-->999<!--/claim--> MB raw NDJSON, no profile supplied):

<!--table gh2h-sizes-->
| store | bytes | vs raw | vs zstd -3 |
|---|---:|---:|---:|
| zstd -3 of the NDJSON | 105,935,831 | 9.4x | 1.00 |
| zstd -19 of the NDJSON | 74,818,606 | 13.4x | 1.42 |
| pikatel, settled bucket | 40,383,540 | 24.7x | 2.62 |
<!--/table-->

Unstructured HDFS logs (400,000 lines) settle <!--claim hdfs-raw-ratio-->43x<!--/claim--> smaller than raw (<!--claim hdfs-vs-zstd19-->0.39x<!--/claim--> the size of `zstd -19`). Captured `node_exporter` metrics (<!--claim node-exporter-samples-->98,280<!--/claim--> samples) settle into <!--claim node-exporter-kb-->52.1<!--/claim--> kB, index and manifest included. Measurements marked in this file are checked by `bench/bench claims check` against [`bench/claims.jsonl`](bench/claims.jsonl).

## interfaces

| | endpoints |
|---|---|
| ingest logs | `POST /loki/api/v1/push`, `POST /v1/logs` (OTLP/JSON), `POST /insert/jsonline`, `POST /v1/logs/ingest` |
| ingest metrics | `POST /api/v1/write` (remote-write protobuf v1/v2, text exposition, JSON), `POST /v1/metrics` (OTLP/JSON) |
| ingest traces | `POST /v1/traces` (OTLP/HTTP JSON or protobuf), `POST /v1/traces/ingest` |
| query | `POST /v1/logs/query` (BM25 or substring), `POST /v1/logs/read` (batch by reference), Prometheus `/api/v1/query`, `query_range`, `labels`, `series`; Loki `/loki/api/v1/query_range`, `labels`, `series`, `index/volume`; Tempo `/api/traces/{id}`, `/api/search`, `/api/v2/search/tags`; optional `POST /v1/sql` |
| batch query | [`POST /api/v1/query_batch`](docs/fleet.md#batch-promql-queries) evaluates up to 64 PromQL expressions at one instant or on one range grid |
| vector namespaces | `GET /v1/namespaces`, `POST /v1/namespaces/:ns/upsert`, `POST /v1/namespaces/:ns/query` |
| agent tools | `POST /mcp`: hybrid log search (BM25 and token-hash embeddings), trace lookup, PromQL, optional SQL |
| operate | `POST /v1/maintain`, `GET /v1/stats`, `GET /api/v1/status/cache`, `GET /healthz` |

Tenant is selected via `X-Scope-OrgID` (default `default`). Set `--auth-token=TOKEN` or `PIKATEL_TOKEN` to require `Authorization: Bearer TOKEN` on every route except `/healthz`.

For ranked text search over a tenant's log history, start the server with
`pikatel serve ./data --log-term-index=ranked`. This request returns the five
best matching log entries with their original text, labels and fields.

```sh
curl -sS localhost:8080/v1/logs/query --json '{"bm25":"recover a stuck writer","limit":5}'
```

BM25 scores words in the message and field values using their frequency across
the tenant's live logs. Compaction writes the index alongside the source rows.
Fresh writes and older objects use the same scorer and are searchable immediately.
Each hit includes a tenant-scoped `id` that survives compaction. To index an
existing archive, run `pikatel maintain ./data --tenant=NAME --recompact --log-term-index=ranked`.
Use the same flag on subsequent server and maintenance runs.

<details>
<summary>rank individual fields and read the source rows</summary>

Start Pikatel with `--log-term-index=ranked --log-ranked-fields=user_text`. Ingest the
full transcript as `line` and the user messages as `fields.user_text` on the same entry.
Rank either view with its own document frequencies and lengths.

```sh
curl -sS localhost:8080/v1/logs/query --json \
  '{"bm25":"stuck writer","field":"user_text","refs_only":true,"limit":60}' |
  jq '{refs: [.hits[:5][] | {id,t}]}' |
  curl -sS localhost:8080/v1/logs/read --json @-
```

Use `"line_only":true` to score the message, or omit both selectors to search the
message and all field values together. With `refs_only`, each hit carries a tenant-scoped
ID, a nanosecond timestamp as a decimal string, and a score. Send the ID and timestamp
back under the same tenant. The batch returns one entry per reference in request order.
A missing or expired reference returns `null`.

List multiple indexed fields with commas. Each field adds compressed postings at compaction.
The message and combined ranking have their own postings. A query loads the postings for
its selected field. Missing or empty field values do not count toward that field's corpus.

Older objects and fields without an index remain searchable through a scan. Use the same
flags with `pikatel maintain ./data --tenant=NAME --recompact` to index an existing archive.
`"fuse":[{"all":true},{"field":"user_text"},{"field":"user_text","semantic":true,"weight":0.5}]` ranks lexical and optional `VEC1` semantic or BYOV (`"vector":[...]`) views in one request, combines them by weighted reciprocal rank, and returns covering passages (configure `--embed-model-dir` + `--log-vector-fields=user_text` for built-in static vectors, or attach `"vectors"` per entry on `POST /v1/logs/ingest` for external embeddings).
[Fused lexical & semantic search](docs/ranked-search.md) · [CPU reranking client](bench/agent_memory/README.md)

</details>

<details>
<summary>vector namespace queries</summary>

```sh
curl -sS localhost:8080/v1/namespaces/runbooks/upsert --json '{
  "upserts":[{"id":"wal","text":"recover a stuck writer","vector":[0.9,0.1],"attributes":{"service":"logs","priority":2}}]}'
curl -sS localhost:8080/v1/namespaces/runbooks/query --json '{
  "rank_by":["text","BM25","stuck writer"],"top_k":5,
  "filters":["And",[["service","In",["logs","traces"]],["priority","Gte",2]]]}'
```

Use `["vector","ANN",[0.9,0.1]]` for nearest neighbors. Omit `rank_by` for matching rows in insertion order.
Each query filters active records before applying `top_k` (default 10) and returns `rows` with `id`, `text`, `attributes` and `dist_score`.
Higher scores rank first. Filter-only rows score 1. Upserting an existing ID replaces its previous record.

Filters accept `And`, `Or`, `Not`, comparisons (`Eq`, `NotEq`, `Lt`, `Lte`, `Gt`, `Gte`), string membership (`In`), and case-insensitive `Like` / `Glob` patterns (`%` or `*` for any sequence, `_` for one byte).
`Regex` accepts anchors, `.`, `.*`, `.+` and simple alternatives. Use a JSON number for numeric comparisons.
Tenant and namespace names accept ASCII letters, digits, underscores and hyphens.

</details>

<details>
<summary>CLI and optional DataFusion SQL</summary>

```sh
pikatel serve <dir> [--listen=0.0.0.0] --port=8080 [--s3-bucket=B[/prefix]] [--s3-region=R] [--s3-endpoint=https://...] [--owner=writer-1]
pikatel ingest <file.ndjson[.gz] | -> --dir=<dir> --tenant=default
pikatel maintain <dir> --tenant=default
pikatel sql "SELECT ..." --dir=<dir>          # requires --features sql-datafusion
pikatel inspect <file.tslog | file.tspan | dir> [--term WORD]
pikatel profile show|train|set <hash> [dir] [--tenant=default] [--s3-bucket=...]
```

`inspect --term` shows which blocks the embedded word index selects and how many
rows share the word's fingerprint. It also reports when an object has no word index.

With `--s3-bucket`, pikatel uses the AWS S3 endpoint for `--s3-region`, `PIKA_S3_REGION`, or `AWS_REGION` (default `us-east-1`). Supply credentials through `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Set `--s3-endpoint` for an S3-compatible store. A bucket path such as `--s3-bucket=telemetry/prod` confines all object keys and listings to `prod/`.

SQL is an opt-in DataFusion addon (`cargo build --release --features sql-datafusion`, Rust 1.94+). Core protocols (HTTP, SigV4, protobuf, snappy, regex) stay in-tree so the default stripped binary stays at 8.2 MiB.

</details>

## building and testing

Cargo fetches the pinned [zform](https://github.com/wjordan/zform) revision from GitHub.

```sh
cargo build --locked --release
cargo test --locked --release --workspace
```

To work on zform locally, copy `Cargo.lock` to `.cargo/local/Cargo.lock` and add the
following to `.cargo/config.toml`. Create the directories first and use the path to
your checkout. The separate lockfile keeps local dependency changes out of the
committed lockfile.

```toml
[patch."https://github.com/wjordan/zform"]
zform = { path = "../zform/crates/zform" }

[resolver]
lockfile-path = ".cargo/local/Cargo.lock"
```

Run `cargo check` once to resolve the local patch. Remove these settings to switch
back to the pinned build.

Run benchmark suite checks:

```sh
PYTHONPATH=bench python3 -m unittest discover -s bench/tests
bench/bench claims check
```

## documentation

- [`docs/architecture.md`](docs/architecture.md): workspace layout and component boundaries
- [`docs/storage.md`](docs/storage.md): S3 object lifecycle, manifests, compaction, and conditional `If-Match` ownership
- [`docs/fleet.md`](docs/fleet.md): multi-writer pools, gateways, and live-head reads
- [`docs/metrics-tsm2.md`](docs/metrics-tsm2.md): TSM2 metrics format, postings, and selective reads
- [`docs/log-wal.md`](docs/log-wal.md): local WAL format and crash recovery
- [`docs/ranked-search.md`](docs/ranked-search.md): fused multi-field BM25 requests and query-covering passages
- [`docs/scope.md`](docs/scope.md): supported protocols, query coverage, and intentional limits
- [`docs/sql-datafusion.md`](docs/sql-datafusion.md): optional DataFusion SQL schemas and limits
- [`docs/performance-limits.md`](docs/performance-limits.md): recorded architectural tradeoffs against other engines
- [`bench/SPEC.md`](bench/SPEC.md): benchmark methodology, corpora, and scoring rules

## license

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
