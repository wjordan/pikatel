# Engine scope

The Rust engine owns telemetry ingestion, durable WAL/recovery, immutable
objects, manifests, indexes, compaction, retention, query execution and fleet reads.
Zform owns storage compression, numeric payload programs, message models and
compressed projection/matching. No frozen Go engine is needed at runtime or build time.

| Interface | Current scope | Outside current scope |
|---|---|---|
| Metrics | Prometheus remote-write v1/v2, text and OTLP/JSON ingest; selectors, arithmetic, common aggregations, rates, classic histogram quantiles | Full PromQL, recording/alerting rules, Alertmanager delivery, configured remote-read sources |
| Logs | Loki push, OTLP/JSON and NDJSON; stream/field filters, projection, aggregates, SQL and ranked search | Full LogQL, live tail, pattern/line-format pipelines |
| Traces | OTLP/JSON; trace lookup, span trees, resource/span filters, Tempo JSON/protobuf responses | OTLP protobuf ingestion, full TraceQL, structural operators and TraceQL metrics |
| SQL addon | Optional `sql-datafusion`: read-only SQL over logs, metric samples and spans | Vector SQL tables, legacy ranking syntax; see [experiment limits](sql-datafusion.md) |
| Storage | Local or S3-compatible buckets; per-owner manifests, bounded memory/cache/spill, WAL replay and maintenance | Old Go or superseded Rust storage formats |
| Fleet | Writer ownership, gateway routing, live head reads and publication | Replicated WAL and automatic recovery of a lost writer disk |

The [README](../README.md) lists query syntax and routes. Existing parser and API tests
define supported behavior. Full compatibility with the older Go product is not a
condition for extracting this engine; unsupported syntax must remain explicit.

Trace events and links retain their order, identifiers, exact nanosecond timestamps,
names and string attributes through WAL, flush, compaction and Tempo responses.
They occupy optional stored fields and do not widen the columns read by trace
summaries. Scalar OTLP attributes are converted to strings, as for existing span
attributes; nested AnyValue structures, dropped counts, flags and trace state are
not represented by the current model.

The global bearer token grants access to every tenant; tenant selection is not an
authorization boundary. Incoming TLS terminates at a proxy. A successful write's
local durability follows the configured WAL sync policy. See [fleet](fleet.md) and
[WAL policy](log-wal.md) for the operational boundary.

Keep performance records separate from claims about the current implementation.
Small fixtures establish correctness and read accounting; large workloads and
remote-store measurements remain manual gates.
