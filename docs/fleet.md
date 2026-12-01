# fleet ingestion and live reads

Fleet mode puts metrics, logs, and traces behind one tenant endpoint. The same binary runs as a writer or gateway. Writers can receive application traffic directly, through gateways, or both.

```sh
cargo build --release
./target/release/pikatel serve /var/lib/pikatel/w1 --fleet=writer.json \
  --s3-endpoint=https://s3.example.com --s3-bucket=telemetry
./target/release/pikatel serve /var/lib/pikatel/g1 --fleet=gateway.json \
  --s3-endpoint=https://s3.example.com --s3-bucket=telemetry
```

Use environment variables for S3 credentials, as in the [README](../README.md). For local processes, replace S3 flags with `--bucket-dir=/tmp/shared-bucket`. Each process needs its own data directory. A process lock prevents two servers opening the same directory.

## configuration

A gateway configuration with one pooled writer and one direct collector:

```json
{
  "node": "g1",
  "role": "gateway",
  "peer_token": "replace-with-private-peer-credential",
  "members": [
    {"id": "w1", "url": "http://127.0.0.1:8081"},
    {"id": "edge1", "url": "http://127.0.0.1:8082"}
  ],
  "tenants": [
    {
      "id": "app1",
      "token": "replace-with-tenant-credential",
      "writers": ["w1"],
      "readers": ["w1", "edge1"],
      "archive_owners": [],
      "ingest_concurrency": 8,
      "query_concurrency": 4
    }
  ]
}
```

Copy this configuration for each writer, changing `node` to its member ID and `role` to `writer`. Gateways use distinct node IDs outside `members`. All members use the same bucket and compatible tenant assignments. Unknown configuration fields fail startup.

`writers` selects gateway ingestion destinations. `readers` declares every writer that can hold this tenant's live data; it defaults to `writers`. Direct collectors belong in `readers` even when gateways never send them traffic. `archive_owners` retains object manifests from retired writers without contacting those processes.

For entries in `tenants`, the bearer credential selects the tenant on writes and queries. An optional `X-Scope-OrgID` or `X-Tenant` header must match it. The peer credential authorizes internal forwarding and snapshot requests; keep it private to fleet nodes. It cannot authenticate application requests. `--auth-token` is incompatible with fleet mode.

A trusted service can route new tenants to a shared writer pool. Add this top-level field on each fleet node.

```json
{
  "default_tenant": {
    "token": "replace-with-private-service-credential",
    "writers": ["w1"],
    "readers": ["w1", "edge1"]
  }
}
```

The service authenticates its caller, then sends its own bearer credential and the caller's authorized tenant ID in `X-Scope-OrgID`. This credential can read and write **every unlisted tenant**. Keep it on the service. Give tenants that need individual credentials or dedicated writers an explicit entry in `tenants`. Only their own credentials authorize application requests for those IDs.

The default accepts the same placement and concurrency fields as a named tenant. Its concurrency limits apply across the pool. You can omit `tenants` when every tenant uses the default. New IDs must be 1–128 ASCII letters, digits, hyphens, or underscores.

A gateway selects a writer by hashing `X-Tsdb-Source`, or by round robin when the header is absent. Use a stable source ID to preserve locality. Omit it to distribute a hot source across the pool. Tenant placement is explicit: small tenants can share a writer pool; large tenants can have separate pools. Gateways can be replicated behind one application endpoint.

Set `--listen=127.0.0.1` to bind only loopback behind a local proxy. The server accepts HTTP. Use a TLS reverse proxy for public access; member URLs support HTTP and HTTPS. Fleet membership and credentials are loaded at startup.

## ownership and durability

A successful ingest response means a writer has accepted ownership. With WAL enabled, the writer has appended a framed record and published the rows into its head. The default `--wal-sync=1s` syncs in the background. Requests do not wait for that sync or for object storage.

`--wal-sync=batch` waits for sync; `--wal-sync=off` relies on the OS buffer until checkpoint or clean shutdown. `--no-wal` permits loss on process failure. A process restart with the same intact disk replays valid WAL records. Permanent host loss can lose accepted rows that have not reached object storage. This is the intended telemetry failure model.

The gateway acknowledges the writer's response and keeps no forwarding queue. A failed or ambiguous request returns an error. Clients retain failed batches and retry with backoff. The next retry can select another writer after a writer failure; the gateway never automatically repeats an ambiguous write. Delivery is at-least-once, and a crash between upload and WAL retirement stores rows twice. Metrics merge duplicate series/timestamps; conflicting values across writers have no global write ordering. Log rows equal in stream, timestamp, line and fields are one row to row queries and compaction, while aggregations count stored copies ([duplicate rules](storage.md#assumptions)).

Writers flush on the interval or head size threshold. Defaults are 10 minutes and 128 MiB. Metrics use admitted head bytes for the size threshold; logs and traces use their head estimates. Each tenant and signal has at most one upload in progress, preserving metric overwrite order. In-flight uploads remain visible and charged until completion. Failed uploads restore the head. Checkpointing retries deferred heads and commits dirty manifests before retiring covered WAL segments.

Periodic maintenance runs separately, every 60 seconds by default. Fleet workers maintain locally owned tenants. At startup, a writer in the default pool lists each signal root to find its own tenants with stored data. Standalone workers list the bucket for stored tenants on their first pass and every ten minutes after. `--maintain-ms=0` disables maintenance; `--flush-ms=0` disables periodic flushing and checkpoints. Size-triggered flushing remains enabled unless `--head-flush-bytes=0`.

## live and archive reads

The default query mode reads all declared live owners and their objects. Each owner snapshots its head, pending uploads, and object plan under the same publication lock. The coordinator merges those snapshots, then evaluates the existing query implementation. Aggregations run after merging; per-node rates or averages are not added together.

This gives a consistent head/object boundary on each writer. It does not provide a globally simultaneous snapshot across writers. A required peer or object-read failure returns an error; it does not silently produce a complete-looking partial result.

Literal PromQL matchers and explicit time windows prune live metric transfers. Instant selectors transfer the latest eligible samples; range selectors retain their window. The coordinator pins implicit instant-query time before fanout. Simple Loki selectors and native log time windows prune log transfers. Tempo trace-by-ID requests preserve the API's raw and padded-ID lookup behavior while pruning unrelated live spans. Other query forms use a bounded full-head snapshot.

Instant metric evaluation keeps one eligible point per series, including stale markers. Ordered heads use timestamp searches; out-of-order heads use a scan. Immutable object plans share the bounded object cache and preserve full series identity until merging finishes. A newer point can eliminate an older chunk read. Plan-cache admission failure falls back to an ordinary windowed read. These optimizations apply to instant selectors, including historical queries and offsets; range selectors still read their sample windows. Every live query contacts the declared owners, even when its object plans are cached.

Poll normal query endpoints for live-tail visibility. Loki's WebSocket `/tail` endpoint remains unsupported. This change does not add a separate streaming protocol.

Add `consistency=archive` to query only committed object manifests. This remains available when writers are down, but it omits their unflushed data. Archive readers cache manifests for two seconds by default; visibility can lag publication by that interval. Owner manifests are fetched by exact key. Routine fleet reads do not LIST the bucket. Startup recovery may LIST an owner's raw prefix to find uncommitted uploads.

Live manifest revisions avoid retransmitting unchanged object lists. Metadata caches are bounded. Each owner currently supplies its full object manifest when its revision changes; very large manifests can reach the snapshot limit. Published objects are immutable; fleet writers default to a ten-minute deletion grace for pinned query plans. Keep the grace longer than query execution and catalog staleness. Queries that outlive it may fail explicitly on deleted objects.

### batch PromQL queries

`POST /api/v1/query_batch` accepts 1 to 64 expressions for one tenant. For a live batch, each writer supplies the samples needed by all expressions in one snapshot. The coordinator evaluates each expression against that shared view.

```json
{
  "time": 1700000000,
  "queries": [
    {"refId": "requests", "query": "sum by (service) (requests_total)"},
    {"refId": "workers", "query": "max by (service) (active_workers)"}
  ]
}
```

Send the body as `application/json`. Omit `time` to use the coordinator's current time. For a range, replace `time` with `"start": 1700000000, "end": 1700000300, "step": "30s"`. Timestamps are Unix seconds. Each `refId` must be unique within the batch.

An HTTP 200 response contains a `results` object keyed by `refId`. Each value is the usual Prometheus success or error response for that expression. An invalid envelope or time grid returns HTTP 400 before fan-out. If a required writer is unavailable, the live batch returns HTTP 503. Use `?consistency=archive` to query committed objects without contacting writers.

## resource limits

| setting | default | scope |
| --- | ---: | --- |
| `--ingest-memory-bytes` | 512 MiB | admitted heads and in-flight flushes per writer |
| `--tenant-ingest-bytes` | 512 MiB | admitted bytes per tenant, across signals |
| `--wal-max-bytes` | 4 GiB | retained WAL backlog |
| `--max-connections` | 256 | connections per fleet server |
| tenant `ingest_concurrency` | 8 | simultaneous tenant writes per node |
| tenant `query_concurrency` | 4 | simultaneous tenant queries per node |
| `query_concurrency` | 8 | simultaneous queries per node |
| `peer_parallelism` | 8 | concurrent peers per query |
| `peer_timeout_ms` | 1000 | peer connection/socket timeout |
| `max_snapshot_bytes` | 64 MiB | each peer's snapshot admission and wire decode limit |
| `catalog_memory_bytes` | 64 MiB | estimated retained manifest cache bytes |
| `catalog_ttl_ms` | 2000 | archive manifest cache lifetime |

The top-level JSON settings start at the global `query_concurrency` row. `ingest_concurrency` and the per-tenant `query_concurrency` belong inside each tenant entry. Byte budgets cover their named allocations, not total RSS. Encoding, transport buffers, indexes, and caches also consume memory. WAL preallocation and reusable spare segments are additional disk overhead. Ingestion admission tracks at most 1,024 active tenants per writer by default.

Overload rejects requests before ownership is accepted, generally with 503. Snapshot overflow fails the query with an instruction to narrow it. Choose flush thresholds below head budgets, and enough space for a new head while an older one uploads. Size the WAL budget for encoded intake over the checkpoint interval. Reduce `--flush-ms` or raise `--wal-max-bytes` if backlog fills despite successful size-triggered uploads. A stalled object store eventually fills the admitted-head or WAL budget and applies backpressure.

`GET /_fleet/v1/stats` requires the peer credential, `X-Scope-OrgID`, and `X-Tsdb-Target`. It reports retained ingest/WAL bytes and logical GET, ranged GET, PUT, LIST, DELETE, HEAD, and transfer-byte counters. These counters include failed calls; S3 retries and LIST pagination may add physical requests.

## membership changes

Each owner ID must have exactly one active writer. The directory lock covers one disk; a second host using the same owner ID is refused at its first manifest write and exits with status 3 ([conditional manifest writes](storage.md#ownership)). Stop the old process before starting a replacement with its disk and identity. Otherwise assign a new ID and retain the old owner in the read configuration.

To add a writer, start it, add it to every relevant `readers` list, then add it to ingestion placement. To retire one, stop routing new writes to it, flush its remaining data, and keep it in `readers` until that flush is complete. Move it to `archive_owners` afterwards and keep that entry until its data is past retention; readers skip an archived owner's expired objects. `pikatel maintain --owner=<id>` from any machine publishes a lost writer's last flushes and deletes what has expired ([dead owners](storage.md#dead-owners)). There is no automatic membership, replication, or failover of unflushed rows.

The explicit roster keeps this first implementation small. Large fleets of short-lived owners will need a separately benchmarked catalog/adoption mechanism; retaining thousands of dead owners indefinitely is not an efficient archive layout.

## validation

A separate topology harness tests writer and gateway processes, checks query results, records request latency and resource counters, and verifies SIGKILL/WAL recovery.

The correctness review added regressions for overlapping metric flushes and checkpoint admission accounting behind an active upload. It also covers standalone tenant discovery after restart and Loki GET parameter handling during live snapshot pruning. The recorded optimization benchmarks precede these fixes; their binary hashes identify the measured builds.

Review validation passed: 409 Rust tests and release-build SIGKILL recovery. Direct, pooled, and hybrid smoke runs each accepted 304,000 samples with no ingestion, query, or background errors. These three-second runs check the final build; they are not new capacity measurements.

The explicit-membership feature is implemented. Remaining validation is sustained ingestion and querying across separate hosts with real S3, including compaction, retention, store failures, writer restarts, and membership changes. Measure provider request counts, memory and WAL growth, and latency through those cycles. High-cardinality range queries and higher-rate ingestion also need longer comparisons; the short 1M-samples/s run did not establish latency superiority. Automatic membership, archive adoption, and replication are separate extensions, not requirements for the ownership acknowledgment model.
