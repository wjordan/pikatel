# log-object

Database object layout, indexes, row ordering, and selective reads. Compression belongs
to [zform](../../../../zform/README.md); this crate contains no independent storage codec.

```sh
cargo test --release --manifest-path rs/Cargo.toml -p log-object
```

`lines` embeds zform data and index regions. Its reader uses the host cache and missing-range
fetch loop. Projection reads column parts, dictionary predicates run before row materialization,
and selected message rows go to zform before reconstruction. Compaction trains through zform
or uses a published profile. Stored fields and timestamps contain self-describing payloads.

The host owns stream labels, row joins, peer dependency names, indexes and memory/disk
budgets. `resource-budget` supplies budgets and `telemetry-digest` supplies hashes.
The crate is unpublished. `test-support` enables small-block integration fixtures.

See the [migration measurements](../../../docs/plan-zform-integration.md) for the remaining
performance gates.
