# Development rules

## Rust checks

Run `cargo test --release --workspace` for the engine and its internal crates.
Check all targets with `cargo check --workspace --all-targets`.

## Benchmarks

`bench/SPEC.md` is authoritative. Compare an engine change with its parent before landing it:

```sh
bench/bench run --commit HEAD --run-id before   # clean build of the committed engine
bench/bench run --run-id after                  # builds and measures the working tree
bench/bench compare before after
```

`reject` blocks the change. A run takes about 25 seconds after the build and fails on any wrong answer.
A win that comes from how the suite measures, not from less work for a real client, is a suite defect;
report it instead of taking it.

Keep changes to `bench/suite`, `bench/corpora` and `bench/claims.*` out of commits that touch engine
Rust code (`src/`, `crates/`, `Cargo.toml`). If a check, metric or band looks wrong, stop and report it;
never adjust the suite to pass.

The suite runs the same queries on other engines (`bench/bench run --engine`, the CI sweep). Where
another engine is ahead on time, CPU or store round trips and a mechanism is plausible, close the gap
or record architectural limits in [`docs/performance-limits.md`](docs/performance-limits.md).

Published measurements are rendered by `bench/bench claims update`, not edited by hand.
Suite unit tests: `PYTHONPATH=bench python3 -m unittest discover -s bench/tests`.
