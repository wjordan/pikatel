# component boundaries

The workspace separates reusable libraries from database lifecycle, tenant policy,
protocol adapters, and serving. [Engine scope](scope.md) records the supported
interfaces and intentional limits.

```text
pikatel (database, storage adapters, CLI, server)
  ├── zform (sibling repository)
  ├── log-object
  │     ├── zform (sibling repository)
  │     ├── resource-budget
  │     └── telemetry-digest
  ├── resource-budget
  └── telemetry-digest
```

The libraries have no dependency on the engine. Cargo enforces this dependency direction.
Internal libraries use `publish = false`. The engine and `log-object` inherit one
zform path dependency from the workspace and build the sibling checkout directly.
Compression belongs to zform.

| component | owns | excludes |
| --- | --- | --- |
| `crates/log-object` | database object assembly, zform adapter, term/identifier indexes, column dependency names and selective reads | tenant profiles, database manifests, object-store clients, query orchestration, HTTP |
| `crates/resource-budget` | hierarchical reservations, tracked buffers, spill files, bounded cache and concurrent miss coordination | default database limits, CLI flags, per-query policy |
| `crates/telemetry-digest` | streaming SHA-256, HMAC-SHA256 and hexadecimal encoding | object-store clients and signing policy |
| `src/resources.rs`, `resource_runtime.rs` | database budget tree and query lifetime accounting | generic allocation and cache implementation |
| `src/text` | ingestion adapters, tenant profiles, compaction, offline search and vector namespaces | codec implementation |
| `src/metrics/encoder.rs`, `index.rs` | TSM2 object assembly, histogram families, shared clocks, descriptors and postings | scalar payload codec implementation |
| `src/storage.rs` | bucket adapters, [object lifecycle](storage.md), manifests, maintenance and WAL | text training or metric payload selection |

## optional SQL

`sql-datafusion` adds DataFusion and its runtime only when selected at compile time.
`sql_addon` owns the interface gate and result envelope; `datafusion_sql` owns table
providers and execution. Native signal APIs call the existing readers directly.
The addon pushes time and message filters to native readers. Its search table functions call the tenant-scoped log and vector rankers.
See [SQL experiment scope](sql-datafusion.md) for schemas and resource limits.

## structured text

Standalone compression belongs to zform.

Database object consumers use `log-object` interfaces:
`store_view::NativeView`, object encoders, indexes, and selective decoding.
Its zform adapter embeds message data and index regions and translates missing byte
ranges into the host's cache and batched fetch protocol. All compaction writes zform
messages. Offline ranked search uses a codec-independent vocabulary
index with row postings, block upper bounds and IVF vector probing.

Logs and traces share bounded WAL row batches; recovery does not use database object decoders.

The crate separates object framing (`format`, `wire`, `object`), object assembly
(`ingest_raw`, `object_write`), indexes, and selective reads (`lines`, `projection`, `scan`).
Stored fields, timestamps, message payloads and peer-column references use zform.
`access` handles read-ahead for memory-mapped line data. `training_policy` tracks drift
evidence using a default of 32 tried rows and a residual share above 5%.

Engine adapters supply storage and policy. `src/text/rows.rs` owns store targets and row
publication; `profile_store.rs` owns tenant profiles; `compaction.rs` owns publication of
compacted objects. Database CLI dispatch and multi-object query orchestration remain in the engine.
The term-index library builds one index file; its engine adapter discovers stores and
handles command-line output.

The binary dispatches database and profile commands. The library's
`text::run_native_cli` in `src/text/cli.rs` also provides offline ingestion,
compaction, index building and ranked search over object files.

Offline ranking stores vocabulary and row postings in a compressed `.postings` sidecar
bound to the object's SHA-256 digest. A missing, stale or pre-digest sidecar is rebuilt
from the mapped object. A bounded cache holds decoded postings. Only semantic queries
prepare embeddings and IVF clusters. The offline term-index adapter names its `.tix`
files by object digest. Rebuild old basename-keyed files with its `ti-build` command.

A vector namespace stores rows, IVF clusters and tombstones in one snapshot. Bucket
writes check the previous object's version. Stores without atomic conditional writes
need a single writer per namespace. A server can serve its cached snapshot until it
reloads or encounters a write conflict. Local writes use an atomic rename. Older BYOV
and BYV2 snapshots need their matching `.tomb` file and migrate on the next successful
write. Each write still rewrites the namespace.

Public format types support query adapters without shared module scope or private-interface
suppression. Codec tests live in the codec crate; store/query integration tests live in the
engine. The `test-support` feature enables small block limits and collision fixtures for
integration tests; normal builds leave it disabled.

Term-index fingerprint semantics are unchanged. Fingerprint counts are approximate;
queries needing exact results must verify decoded rows.

## compatibility

`pikatel::text` exposes database object adapters. Metric timestamps and IEEE value
bits use zform numeric payload programs. Histogram payload programs accept the prior
bucket as an external base. The metric index contains counts and clock references,
with no codec tags or parameters. WAL, index and fleet byte blocks use zform's bounded
byte framing. There is no local numeric, dictionary, identifier or entropy decoder.

There is no production data compatibility requirement. Format changes can discard old
readers. Existing synthetic metric fixtures exercise float-bit and timestamp fidelity;
they do not require retaining an obsolete codec after replacement.

## benchmarks and checks

Standalone codec benchmarks belong to zform. The database benchmark suite is specified in
[`bench/SPEC.md`](../bench/SPEC.md).

```sh
cargo check --workspace --all-targets
cargo test --release --workspace
PYTHONPATH=bench python3 -m unittest discover -s bench/tests
bench/bench claims check
```
