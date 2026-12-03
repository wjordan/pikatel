# Benchmark suite

`bench/bench` measures pikatel through its public APIs, checks every answer, and compares
two builds. An engine change is judged against it and published numbers come from it.
This file says what the suite promises; `bench/suite/` is the detail. Keep both small:
write a thing down here when it is built, not before.

```sh
bench/bench corpus prepare                      # download and pin the corpora, once
bench/bench run --commit HEAD --run-id before   # clean build of a commit
bench/bench run --run-id after                  # builds and measures the working tree
bench/bench compare before after                # accept, reject or neutral
bench/bench show after --phases                 # every phase's metrics
bench/bench run --engine loki --run-id loki     # the same benchmarks on another engine
```

## Purpose

The engine is written by a model climbing this suite, and any part of it may be
rewritten to score better. The suite is what lasts: it decides which rewrites are kept.
The engine's own tests guard query-language semantics; the suite owns performance and
checks end-to-end answers on real data. For that it has to be:

- **Honest.** The optimizer takes the cheapest route to a better number, so the cheapest
  way to improve each scored number must be one that helps a user. Whatever is neither
  checked nor scored is free to spend, and will be.
- **Authentic.** Real data, the wire formats real clients send and the queries people
  run, at shapes where a tradeoff points the same way as it does at production scale.
  Query latency counts as a user feels it: round trips to the object store from a cold
  start, and elapsed time, so that parallel execution is rewarded.
- **General.** A win must hold on data and parameters the optimizer has not seen.
- **Decisive.** One binary measured twice gets one verdict, and a pure win in one area
  never shows as a loss in another. Tradeoffs between areas are not priced: a change
  that makes any area worse needs a person to accept it.
- **Lean.** The default set runs in well under a minute, and behaviour that needs scale
  goes to the slow set. Each benchmark and area earns its seconds. The harness is the only
  trusted code here, so it stays small enough to read in one sitting.

[Gaps](#gaps) lists where the suite falls short of this.

## Rules

1. **Measure from outside.** Scores use what the harness observes: the bucket's contents,
   requests and bytes at the harness's object store, operating-system counters for the
   engine process, and the response. Nothing the engine reports about itself is scored.
2. **A wrong answer has no score.** Every answer is checked against one computed from the
   corpus source by harness code. A failed check drops that measurement and fails the run.
3. **Counts before clocks.** Work is scored in numbers that repeat: requests, bytes,
   instructions. Elapsed time is scored where a user waits for it, with the store's
   round trip modeled and the engine's processors fixed so that it repeats too.
4. **No single score.** A change is accepted when at least one area improves and none
   regresses.
5. **Published numbers are rendered from records**, never typed.

## A benchmark

A benchmark is one workload over one corpus, such as `logs/hdfs-v1-400k`; `bench list`
shows them. The engine runs as a server on an empty in-memory directory, pinned to four
processors, with time-driven background work off so that counts depend on the data and
not the clock. Its bucket is the harness's S3 store, which answers every request after
10 ms, as a remote store would: elapsed time then shows whether a query's fetches ran in
sequence or together. Benchmarks run side by side, each on its own processors. The phases:

1. `ingest`: push the corpus in a client's batch sizes over one connection, in four
   parts, flushing to the store after each but the last. The store then holds several
   objects and the newest rows are still in memory.
2. `fresh`: read everything back and compare it with the source, before anything settles.
   Two query classes per signal are then asked of this state too (`<class>_live`), so
   a store that is only fast once compacted pays for it.
3. `settle`: run maintenance until the bucket stops changing.
4. `verify`: from a cold start, read everything back again, which also populates any
   configured local object or disk cache.
5. One phase pair per query class, over four draws of its parameters. Warm: after waiting
   for any background cache population from `verify` to finish, ask the last three draws
   of every class against that hydrated process; result caches stay off and no query is
   asked twice, so warm queries measure execution against warm local storage rather than
   result reuse or draw-0 read-ahead. Cold (object-store engines only): for each class,
   kill the engine, delete its local directory (including its local disk cache), start it
   and ask the first draw; time and store traffic count from the process's spawn, so work
   done at start is part of the answer.

`logs-paced/<corpus>` is the write path of a running server, where a row is encoded
again each time its object is merged into a larger one. Rows go in time order, flushed
every 2 min and maintained every 60 s of the corpus's own clock (pikatel's
defaults), so `ingest` counts the maintenance done on the way. `fresh` and the live classes
are asked of that state; `settle` maintains at the wall clock, by which every row is old;
no class is asked of the settled store. Only pikatel runs it: no other engine's
compaction takes a clock.

`logs-stream/<corpus>` is that write path for every engine, on the wall clock. The rows
are restamped to span ten minutes from now and each second's rows are pushed as it
passes, in bodies of a megabyte at most. Nothing is flushed on request: an engine runs
with the time-driven settings it ships with, and `ingest` counts what it does on them.
`settle` brings the store to its lasting form as in any benchmark, then `verify`; no
query class is asked. The record carries the seconds streamed and the furthest a push
fell behind. The corpora set the rates: 8, 11 and 144 GB a day. Only the sweep runs
these (`bench run --sweep`, or `--select` one), ten minutes an engine.

Cold phases also record time to readiness, time spent serving object-store reads before
readiness, and time for the first request. The store counts overlapping reads once.
The comparison charts add the pre-readiness reads to first-request latency and show
the rest of startup as process init. The CI regression area `cold_time` still uses
spawn-to-answer time.

A phase that takes the engine past 512 MiB of memory fails its check.

| signal | in | query classes |
|---|---|---|
| logs | Loki push, protobuf | newest N of a stream; time window; word with a limit, newest first; rare word; inside of a word; word that is absent; either of two words (regex); one value of a JSON field or one identifier, in at most 2% of rows; count over time by label; the same for lines with a word; count by label; count by a JSON field |
| metrics | remote write | point; one series over the range; `rate` panel by label; `histogram_quantile` panel; gauge panel (`sum`, `avg`, `max` by label); count by a high-cardinality label; `min`/`max_over_time`; regex selection; alert rule (`rate(...) > threshold`); HTTP 5xx-to-total rate panel by label; selector that matches nothing |
| traces | OTLP, protobuf | trace by id; search by service and name; by span attribute; by duration; slow spans of one service; attribute value that is absent; first page of 20 trace summaries; service and operation discovery |

A workload states each query as a spec; a dialect (`suite/dialects.py`: LogQL, PromQL,
TraceQL and the Victoria dialects) turns it into an engine's request and the response
into a canonical answer. Parameters are drawn from the corpus by a seeded generator, and
the expected answer comes from scanning the source; `rate` and `histogram_quantile`
follow Prometheus's definitions. Classes use only operations on which the reference
engines agree: windows and evaluation times sit off the timestamp grid, so no answer
turns on whether a boundary is inclusive; log counts are asked on multiples of their
step, where Loki puts them regardless; log rows equal in stream, timestamp and line are
sent once, since engines keep all, some or one of them; a label with an empty value is no
label; a span is identified by trace id and span id.

The error-ratio panel uses request counters with HTTP status codes. Its oracle sums
the counter rates for each group and evaluation time, then divides the 5xx sum by
the total. A missing numerator produces no sample. A zero over zero produces NaN.
GreptimeDB computes the panel in SQL over its counter table. Each source series gets
its own reset correction and boundary extrapolation before grouping. OpenObserve
runs PromQL with its result cache disabled and requests complete five-minute
partitions. The client discards padding after the requested end. Its pinned evaluator
limits extrapolation to counter zero before applying the sample-spacing threshold.
The oracle checks that rule at every requested timestamp.

A first page must contain 20 distinct qualifying traces drawn from more than 20 matches.
Every hit must give the root service, root operation and elapsed milliseconds from the
earliest span start to the latest span end across the entire trace. The service filter
can match a child. Any qualifying page order is accepted. Page draws filter by service, operation or
time window where each matching trace has one explicit root and unique span IDs.
Discovery checks the complete distinct service or operation names, including service
and time filters. On corpora that reuse span IDs, it uses a window of complete traces
with unique IDs. The engine breakdown shows each class even when a failed check keeps
it out of the shared latency average.

Tempo uses a TraceQL span count grouped by service or operation for exact discovery.
Its autocomplete endpoint can include values from other times in the same block.
Tempo fetches the full trace for every page hit because search can return metadata
from a partial trace. All lookups, response bytes and client assembly are charged to
the page. VictoriaTraces uses LogsQL to filter by span start and compute root fields
and whole-trace bounds for the selected IDs.

`coverage/api` is the exception: it pushes a few built-in rows and checks one API
behaviour per case (an inclusive `start`, the five-minute lookback, a 404 for an unknown
trace). A failing case does not fail the run; the `coverage` area counts them, so a new
failure is a regression and a fix an improvement.

**Corpora.** A manifest in `bench/corpora/` names the public source, the slice taken, the
file hashes and facts about the data (rows, raw bytes, `zstd -3` and `-19` sizes). Data is
downloaded from the source into `$BENCH_DATA` (default `~/.cache/pikatel-bench/data`) on each
host; nothing third-party is committed or rehosted. A changed corpus gets a new id. Each
signal has corpora from different sources, so a change that suits one shape of data shows
up as a regression on another. Metrics has no large public capture, so two of its corpora
are generated: TSBS's devops data, which other metric stores publish against
(`benchkit/tsbs.py`, committed beside the node exporter's), and a fleet of services as
Prometheus scrapes it (`benchkit/synthetic.py`): counters that reset at restarts, full
histograms, and instances that leave and join. Benchmarks marked `slow` in
`suite/catalog.py` run only with `--all`.

**Records.** A run writes one JSON line per benchmark to
`~/.cache/pikatel-bench/runs/<run id>/records.jsonl`: the engine's commit, binary hash and compiler,
the corpus, the host, the seed, and each phase's metrics and checks. The identity must
describe the binary measured, so `bench run` builds the working tree first, `--commit`
builds a clean export, and `--binary` records only the hash.

## Comparing two runs

An area is the geometric mean of one metric over every corpus or query that has it, each
plus a small floor so that zeros and near-empty queries do not dominate. All are
lower-is-better. Sizes are taken against raw bytes, never stored bytes, so that storing
less cannot count against another area.

| area, per signal | metric | kind |
|---|---|---|
| `density` | stored bytes / raw bytes, after `settle` | bytes |
| `live_density` | paced: stored bytes after each maintenance pass / raw bytes pushed by then | bytes |
| `write_bytes` | bytes written to the store / raw bytes (informational: S3 ingress is $0/GB) | bytes |
| `write_requests` | S3-priced store requests in `ingest` and `settle`, per raw GB (Class A + 0.08× Class B; free DELETEs excluded) | count |
| `ingest_cpu` | CPU of `ingest` and `settle`, per raw GB | CPU |
| `peak_rss` | peak RSS across usable phases | rss |
| `read_bytes` | bytes fetched by a cold query / raw bytes | bytes |
| `read_requests` | S3 read requests (`get`, `range_get`, `head`, `list`) of a cold query | count |
| `read_rounds` | a cold query's round trips to the store, plus its bytes at 1.5 MiB to the round | rounds |
| `cold_time` | seconds from a cold process's spawn to its answer | time |
| `query_time` | seconds of the warm draws | time |
| `query_cpu` | CPU of the warm draws | CPU |
| `coverage` (one area) | failing cases | count |

CPU is user-mode instructions from `perf stat` when both runs have them, and CPU seconds
otherwise. An area has changed when its ratio leaves the band for its kind:

| kind | band | why |
|---|---|---|
| cold log read requests (`read_requests.logs`) | 0.6% | the aggregate varied by up to 0.29% across 16 archived CI comparisons with unchanged engine source |
| other counts | 0 | expected to repeat exactly |
| bytes | 0.1% | repeats within 0.02%: object names carry a random number of varying length |
| instructions | 0.5% | repeats within 0.29%; small queries move by up to a million instructions with thread scheduling, which the floor (ten million) absorbs |
| time | 8% | repeats within 4.1%: benchmarks run side by side and a cold query is timed once |
| rounds | 4% | repeats within 1.7%: whether requests for several objects overlap depends on timing |
| rss | 5% | allocator/OS page residency varies slightly across runs; the 512 MiB hard cap still fails checks |
| CPU seconds; time without a counter | 30% | hosts without a performance counter are shared virtual machines |

The bands are constants in `suite/score.py`, about twice the widest movement over six
runs of one binary on the development host. If comparing a build with itself is not
`neutral`, widen the band there.

`bench compare A B` prints each area's ratio and `better`, `worse` or `same`, followed by
derived monthly TCO profiles (`$/raw-TB/month`, also available via `bench cost RUN [B]`).
The verdict is `reject` when any area is worse, any answer is wrong or a measurement A had
is gone; `accept` when something is better; `neutral` otherwise. Query-local trades are
strict: `query_cpu` that grows while `query_time` shrinks by a larger factor is `traded`;
`read_bytes` that grows while `read_rounds` does not get worse is `priced`; `read_requests`
that grows while `read_rounds` shrinks by a larger factor and `cold_time` does not regress
is `traded`; `write_bytes` ($0/GB S3 ingress) is `priced`. For write/storage/memory areas
(`density`, `live_density`, `ingest_cpu`, `write_requests`, `peak_rss`), bounded tradeoffs
(up to +5% density, +15% CPU/requests/RSS) are marked `cost-traded` when net TCO improves
by at least 2% without regressing any applicable profile for that signal by more than 1%
AND with zero query regressions. A regression smaller than its band passes, so now and then
compare against an older commit as well as the parent.

## Other engines

`bench run --engine NAME` puts a released engine through the same benchmarks, bodies and
checks. The full sweep runs each corpus and its engines on a single runner, up to four
corpora at once. `bench engines-for SIGNAL` lists the engines. An adapter in `suite/engines.py` pins the release archive by
hash and runs its single binary with documented defaults. It says how to flush and
settle it, and lists each setting that differs with the reason; the list is saved in
every record. Settings that only stop time-driven work (`on_request`) are left out of a
streamed benchmark. What an adapter may declare, and nothing else:

- a query class its language cannot state, recorded as `unsupported`;
- local disk instead of the bucket: stored bytes are the data directory, and the store
  areas and cold query timings do not apply. Only the last three draws of each class are
  measured after `verify`;
- how long an acknowledged write stays hidden from queries, which the harness waits out
  before `fresh`;
- the error its stored values carry (VictoriaMetrics keeps about 13 digits), allowed on
  every value it returns.

The memory limit is pikatel's alone; other engines' peaks are recorded. A reference
engine that fails a check here is either showing a real difference or a wrong oracle:
find out which before touching the check.

`bench dashboard` serves the records as four pages. The overview leads with estimated
pikatel ingest and settle CPU plus object-store request charges per decimal TB of raw
input, averaged across checked datasets for each signal. The Cost page shows those
estimates by engine and dataset and can add storage for a selected retention period.
The overview gives each dataset equal
weight in four per-signal averages: stored fraction, ingest CPU per raw GB, and cold and
warm query latency. Latencies are means over queries from shared answered classes within
each dataset. Cold charts include object-store engines only. An engine averages its
checked datasets. A coverage popover names the omitted datasets. Trend points use the
same dataset subset as the current average. Between sweeps, each main push refreshes the datasets and engines it measured.
Records must match the sweep's corpus digest, seed, processor allocation and storage mode.
Reference engines keep their sweep release. Query classes and CPU models can differ.
`engines.html` (`bench engines RUN...` renders it
alone) shows the arithmetic mean for each metric in its measurement units, using the same
checked tests for every displayed engine. Expanding a metric shows charts per dataset and
query class. Archives with the timing split show cold query time and process init
separately. `ci.html` has each push against its parent. `cost.html` prices a raw terabyte
on each engine and dataset from `ingest` and `settle`: CPU seconds at the Fargate vCPU
rate, object-store requests at S3's (writes and lists, reads; deletes are free), and
stored bytes for each month kept (1, 3, 6 or 12) at S3 Standard, or gp3 for an engine on
local disk. It uses a signal's streamed benchmarks where pikatel has them and says so
where it has only the burst ones. Queries, memory and idle machines are not priced.

## ranked log search

For a paired log-ranking measurement, run `python3 bench/ranked_search.py target/release/pikatel`.
It ingests distinct issue and pull request titles from the prepared GH Archive 20k
corpus. It queries the settled store through native BM25 and MCP hybrid search.
Each seeded query draws three words that occur in other titles but together identify
one source title. The run checks the top 20, reports mean reciprocal rank, and measures
one cold query and 24 different warm queries per mode. This measures known-title
retrieval. Paraphrase relevance and vector-namespace ANN recall need separate ground truth.

## Agent memory replay

The [external session retrieval benchmark](agent_memory/README.md#compare-session-retrieval-against-a-published-system)
uses a published memory system's loader, scorer, and per-question reference results.
Run `python3 bench/agent_memory/external.py --pikatel target/release/pikatel --out /tmp/memory-external`.

The [manual agent-memory workload](agent_memory/README.md) measures scoped appends, ranked
discovery, verbatim context reads and object-store traffic on conversation and tool histories.
Run it separately with `python3 bench/agent_memory run --out /tmp/memory-run --object-io`.

## Other seeds

`--seed N` (default 1) picks the query parameters. A seed other than 1 also takes each
sliced corpus from another part of its source; expected answers are computed from the
source, so nothing is precomputed. Use it to check that a win is not fitted to the
default data. CI repeats the comparison with a seed held as a secret, which an agent
optimizing locally never sees. Both runs of a comparison must use the same seed and the
same benchmarks: they run side by side, and a slow neighbour moved one cold-time area
by 40%.

`BENCH_HELD_OUT` names corpora from other sources that the repository never sees: a JSON
array of manifests, or a file holding one. Each becomes a benchmark called
`<signal>/held-out-N`, and logs and records carry only that alias.

## Published numbers

`bench/claims.toml` gives each published number an id and an expression over a
benchmark's record; `bench/claims.jsonl` holds those records. Documents mark the text the
suite owns:

```
<!--claim gh2h-stored-mb-->40.9<!--/claim-->
<!--table gh2h-reads-->...<!--/table-->
```

`bench claims update RUN` takes the records from a run and rewrites the marked text.
`bench claims check` fails when a document differs from what the committed records give,
and prints each record's date and commit. Records behind claims come from `--commit` runs.
An unmarked number is not a measurement of the current engine and is dated in prose.

## Changing the suite

| to add | edit |
|---|---|
| a corpus | a manifest in `bench/corpora/` and a line in `suite/catalog.py`; `bench corpus prepare ID` fills in hashes |
| a query class | the signal's workload (`suite/logs.py`, `metrics.py`, `traces.py`): the spec and its expected answer; a new kind of spec also needs each dialect |
| an engine | an adapter in `suite/engines.py`: how to start, push, flush, settle and wipe it, and its dialects |
| an API behaviour | a line in `CASES` in `suite/coverage.py` |
| an area or band | `items` or `BAND` in `suite/score.py` |

Keep suite changes out of commits that touch `src/` or `crates/`, so no result depends on a harness
change made alongside it. The engine must not name a corpus.

## Where it runs

- Locally, before an engine change lands (`AGENTS.md`): about 25 s after the build.
- `.github/workflows/bench.yml`, on Kedge's GitHub Actions runners for every push. One
  job builds the pushed commit and the branch's previous tip; one job per benchmark
  measures both on the same machine, on the default seed and the secret one; a last job
  merges the records and compares. The runners have no performance counter, so CPU
  falls back to seconds and time gets the wide band. Pushes to `main` add the slow set,
  and measure the released engines beside pikatel, one signal per machine; those records
  are kept with the run and are the dashboard's points. The full sweep is dispatched by
  hand and is the only run of the streamed benchmarks.
- `claims update` is run by hand from `bench/bench run --all --commit main`.

## Gaps

Where the suite falls short of its purpose, worst first:

- **Scale.** The default corpora are megabytes and settle to a handful of objects; the
  slow set reaches a two-hour log window and 7 million samples. Only logs are compacted
  as they arrive, over two hours at most. Nothing measures a day of data, many tenants,
  or a tenant that sends little (`bench/tsbs-scale` stands alone).
- **One client.** Queries run one at a time against an idle engine: no concurrent
  queries, and none during ingest.
- **Metrics data.** The real corpus is fifteen minutes of one node exporter; the rest is
  generated, and TSBS has no counters or histograms.
- **Other engines** run as single binaries at corpus sizes far below what they are built
  for and, except when streamed, with timers shortened so that they flush on request;
  Loki and Tempo never compact and Prometheus never cuts a block. A streamed corpus is ten
  minutes at one rate. Read their numbers as this workload on one machine.
  GreptimeDB is measured on metrics only: its logs and traces are asked in SQL, which
  needs a dialect each. Its cold start keeps the catalog on local disk.
- **Time on CI.** The 30% band for shared hosts is a guess.
- **A cold process's start** counts in time and store traffic but not in instructions.
- **Semantics** beyond the query classes rest on the engine's own tests and the few
  `coverage` cases.
- Not checked, by decision: that acknowledged data survives a crash.

