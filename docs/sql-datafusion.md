# optional DataFusion SQL experiment

`sql-datafusion` enables SQL through HTTP `/v1/sql`, CLI `sql`, MCP `sql`, and
`UnifiedDb::query_sql`. It is off by default. OTLP ingestion, Prometheus remote-write,
PromQL, Loki/LogQL, Tempo/TraceQL, native queries, and vector namespace APIs work
without it. Disabled HTTP SQL returns 501 with the build flag; MCP omits the SQL tool.

Build with Rust 1.94 or newer:

```sh
cargo build --release --features sql-datafusion
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo test --release --workspace --features sql-datafusion
cargo check --workspace --all-targets --features sql-datafusion
```

The test command disables LTO to avoid optimizing the entire query engine into each
test executable. The shipped release binary still uses the normal LTO profile.

The build enables SQL, date/time, string, Unicode, regex, math and nested expressions.
Nested expressions support SQL array literals and map lookups. The session registers
the native signal catalog and search functions. The runtime starts on the first SQL request.

```sh
curl localhost:8080/v1/sql -d '{"sql":"SELECT name, AVG(value) FROM metrics WHERE timestamp >= 1794513600000 GROUP BY name ORDER BY AVG(value) DESC LIMIT 10"}'
curl localhost:8080/v1/sql -d '{"sql":"SELECT service, COUNT(*) FROM logs GROUP BY service"}'
curl localhost:8080/v1/sql -d '{"sql":"SELECT trace_id, SUM(duration_ns) FROM traces GROUP BY trace_id"}'
```

One read-only SELECT, WITH, EXPLAIN, SHOW TABLES or SHOW COLUMNS statement is
accepted per request. DataFusion owns expression evaluation, grouping, ordering,
limits, joins, windows, subqueries, set operations and NULL semantics. Use distinct
output aliases when an aggregate alias and a qualified source column share a name;
DataFusion rejects that ambiguous output schema.
Queries have no implicit result limit. `LIMIT 0` returns zero rows.

## tables

| Table | Rows | Fixed columns |
|---|---|---|
| `logs` | Log entries | `timestamp`, `t` (i64 nanoseconds); `_time` (RFC3339 text); `_msg`, `line`, `service`, `level` (text) |
| `metrics` | Deduplicated samples | `timestamp`, `t` (i64 milliseconds); `value`, `v` (f64); `name`, `__name__` (text) |
| `traces` | Individual spans | `start_ns`, `end_ns`, `duration_ns` (i64 nanoseconds); `trace_id`, `span_id`, `parent_span_id`, `name`, `service`, `status`, `kind` (text) |

Additional scalar fields and labels are nullable text columns. Quote dotted names,
for example `SELECT "actor.login" FROM logs`. Use `CAST` for numeric arithmetic on
text fields. Known fields absent from a row are SQL NULL; unknown column names are
planning errors. Empty strings retained by the native reader remain empty strings;
existing storage drops empty stored overrides that cannot be derived from the
message. The addon cannot recover those values.

The catalog binds columns to their actual tables. `SELECT *`, `SHOW COLUMNS`, and
`information_schema` use the same schema, fixed for each query. Immutable objects
cache their field names; new log/span objects include a small optional field-name
directory that compaction preserves. Older objects need a one-time decoded scan
per object per process, subject to catalog cache eviction. Metrics discover labels
from indexes without reading samples. Buffered head fields remain visible.

Trace resource and span attributes appear as text columns. `service` maps to
the resource's `service.name`. Events and links appear as JSON text when present.

JSON responses include `columns`, `rows`, `returned_rows` and `wall_ms`.
Cells contain formatted strings or JSON null. Wall time includes planning and execution.

## search and text filters

```sql
SELECT timestamp, line FROM logs WHERE has_word(line, 'timeout');
SELECT timestamp, line FROM logs WHERE contains(line, 'timed out');

SELECT timestamp, line, score
FROM search_logs('connection timeout', 20, 'hybrid')
ORDER BY score DESC;

SELECT id, attributes['lang'], score
FROM search_vectors('runbooks', [0.9, 0.1], 10, 'lang', 'rust')
ORDER BY score DESC;
```

`has_word` matches a whole word, ignoring ASCII case. Letters, digits and underscores
form ASCII words. `contains` matches a case-sensitive substring. A literal search
on `logs.line` or `logs._msg` uses the native log filters during the scan.

| Table function | Search | Result columns |
|---|---|---|
| `search_logs(query, k [, mode [, start_ns, end_ns [, service]]])` | BM25 by default. Use `'hybrid'` to combine lexical and semantic ranking. Time bounds are inclusive nanoseconds. | `timestamp`, `line`, `service`, `level`, `attributes`, `score` |
| `search_vectors(namespace, query, k [, attribute, value])` | A numeric array runs nearest-neighbor search. A string ranks namespace records by BM25. | `id`, `text`, `attributes`, `score` |

Both functions return up to `k` hits in the request tenant. Function arguments are
constants. The log time and service arguments and the vector attribute equality
restrict candidates **before** ranking. An outer `WHERE` filters the returned hits.
For example, supplying `'lang', 'rust'` returns the nearest Rust records. Filtering
`attributes['lang']` outside the function can return fewer rows.
Use `ORDER BY score DESC` for ranked display after a join or other SQL operation.

By default, log search weights query terms equally and uses BM25 term saturation
with fixed length normalization. Start Pikatel with `--log-term-index=ranked` to
score lexical queries using tenant-wide document frequencies and average length.
Compacted objects carry an index over messages and field values. Buffered rows
and older objects contribute to the same statistics. Time and service filters
restrict which rows can appear in the results.

Hybrid search combines the default lexical rank with similarity rank from
hashed words and word pairs using reciprocal rank fusion. A hit matching every query
word gets one extra point, so it sorts above partial and vector-only matches.
Ranked results count each distinct combination of stream labels, timestamp, line and
fields once. The service argument uses the stream label when present and falls back
to the row field, matching the returned `service` column.
Fleet SQL can search logs across owners. Vector search is available in standalone mode.
Tenant and namespace names for vector search accept ASCII letters, digits, underscores and hyphens.

## execution and limits

Log scans retain block/time pruning and requested-field projection. Eligible LIMIT
queries stop reading after enough rows. Numeric time comparisons are pushed down;
metric label equality also reaches the postings reader. DataFusion rechecks time and
metric label predicates. The native reader evaluates literal text filters on log messages.
Fleet SQL snapshots include every signal referenced in joins, subqueries and CTEs.

Native reads run on blocking workers and yield batches of at most 4,096 rows. Metrics
use the existing deduplicating selector, which materializes matching samples before
batching. Span scans reconstruct spans; log head snapshots copy matching buffered
rows. These are initial adapter costs, not claims of performance parity with native
queries. DataFusion performs aggregation over emitted batches.

DataFusion's large operator state shares a pool per database instance capped at one
quarter of `--memory-bytes`; that pool is separate from the native budget tree.
Spilling is disabled until it can use the database's disk accounting. Result cells
are materialized and charged to the native memory budget, with charges held through
`/v1/sql` transmission. Ranked scans also charge their retained hit lists while emitting batches.
Planning, transient ranking and Arrow allocations, codec working memory, and JSON
serialization are not fully accounted. SQL is an experimental addon, not a hard RSS
limit. Use explicit limits for large result sets.

## measured footprint

These measurements predate the SQL search functions. The Linux x86-64 release build used
Rust 1.95.0, thin LTO, one codegen unit and the default jemalloc allocator. Sizes use decimal MB.

| Build | Release executable | After stripping symbols | Selected packages |
|---|---:|---:|---:|
| default | 9.6 MB | 8.6 MB | 30 |
| `sql-datafusion` | 94.6 MB | 81.8 MB | 227 |

The default graph contains no Arrow, DataFusion, or Tokio. Disabled dependency features
and the minimal session reduce the addon footprint, but the SQL engine remains substantial.

To measure a build without changing its profiling binary:

```sh
strip -o /tmp/pikatel.stripped target/release/pikatel
stat -c '%s bytes' /tmp/pikatel.stripped
```
