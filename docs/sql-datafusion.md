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

DataFusion's top-level default features are disabled. SQL, recursive stack
protection, and date/time, string, Unicode, regex and math functions are selected.
Parquet, Avro and crypto are disabled. The top-level compression and nested-function
flags are also disabled, but transitive dependencies still retain compression
codecs and nested helpers. In DataFusion 55.2.0, dependencies re-enable the scalar
function crate's defaults, including encoding functions. Top-level feature flags
alone do not remove those implementations. Arrow and the core query engine remain substantial.
The session also omits file-format registrations, external table factories, and
table functions. The optional runtime is initialized on the first SQL request.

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
There is no implicit result limit; standard `LIMIT 0` returns zero rows. The former
handwritten evaluator remains a library/benchmark reference, not a server fallback.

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

Traces expose spans rather than the old SQL search summaries. Resource attributes
and span attributes are available as extra text columns. `service` maps to the
resource's `service.name`. Events and links are available as JSON text when present; Tempo remains the native
trace interface.
Vector SQL tables and the old BM25/HYBRID/ANN SQL syntax are not registered; use the
native search and vector APIs.

Results retain the `columns`/`rows` envelope. Non-null cells are formatted strings;
NULL cells are JSON null. `returned_rows` counts output rows, and `wall_ms` includes
planning and execution. The old scan/cache telemetry and pre-limit `matched_rows`
are not synthesized.

## execution and limits

Log scans retain block/time pruning and requested-field projection. Eligible LIMIT
queries stop reading after enough rows. Numeric time comparisons are pushed down;
metric label equality also reaches the postings reader. Pushed predicates remain
inexact, so DataFusion verifies the final result. Fleet SQL snapshots include every
signal referenced in joins, subqueries, and CTEs.

Native reads run on blocking workers and yield batches of at most 4,096 rows. Metrics
use the existing deduplicating selector, which materializes matching samples before
batching. Span scans reconstruct spans; log head snapshots copy matching buffered
rows. These are initial adapter costs, not claims of performance parity with native
queries. Compressed-domain aggregation and ranked-query operators are future work.

DataFusion's large operator state shares a pool per database instance capped at one
quarter of `--memory-bytes`; that pool is separate from the native budget tree.
Spilling is disabled until it can use the database's disk accounting. Result cells
are materialized and charged to the native memory budget, with charges held through
`/v1/sql` transmission. Planning, transient Arrow batches, codec working memory, and JSON
serialization are not fully accounted. SQL is an experimental addon, not a hard RSS
limit. Use explicit limits for large result sets.

## measured footprint

Linux x86-64, Rust 1.95.0, release optimization with thin LTO, one codegen unit,
and the default jemalloc allocator. Sizes use decimal MB:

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
