# Research notes: ranking "what changed" across logs, metrics and traces

Survey from 2026-12-04, taken before any design. Question: given a vague prompt and a time
window, which mechanism surfaces the relevant signals across all telemetry types, and how is it
measured? Marks: **V** read in a primary source, **S** search snippet only.

## What products ship

| Primitive | Computation | Where | Signals |
|---|---|---|---|
| Selection vs baseline | Count each attribute's values in two row sets; rank by difference | Honeycomb BubbleUp (V), ClickStack Event Deltas (V, source), Elastic log rate analysis (V), Datadog Watchdog Insights (V), Kusto `diffpatterns` (V), Axiom `spotlight` (V), Lightstep (V), OpenObserve (V), Grafana Traces Drilldown (S) | Logs, spans |
| Pattern counts | Mine log templates; count per pattern over time; compare two periods | CloudWatch `pattern` + `diff` (V), Loki pattern ingester (V), ClickStack (V), Datadog (V/S), Grafana Sift (V) | Log text |
| Series shift | Two-window test or change-point per series | Netdata metric correlations, KS test (V/S); Elastic `CHANGE_POINT` (V); Datadog Watchdog Explains (V) | Metrics, derived counts |
| Topology walk | Follow the dependency graph from the symptom | Dynatrace (S), Coroot (V/S), Datadog Watchdog RCA (V) | Needs traces or eBPF |
| Agent loop | LLM calls query tools, forms hypotheses | Datadog Bits (V), Grafana Assistant (S) | Whatever the tools reach |

- Selection vs baseline is the most shipped and the cheapest. Event Deltas samples about 1,000
  rows per side by span-ID hash and scores each attribute by max |p_sel(v) − p_base(v)|; it hides
  fields more than 90% unique. Kusto documents the same score as `PercentDiffAB`, threshold 0.05.
  Elastic uses a significant-terms p-value plus frequent item sets.
- Nobody applies attribute comparison to pre-aggregated metric series. The metric equivalent is a
  per-series two-window test. The cross-signal join in practice is a shared `service` label plus
  the window.
- Topology is narrow: Watchdog RCA names four cause types and never latency or errors.
- Vendors report naive agent loops as the worst performer. Datadog moved to hypothesis trees after
  upstream errors misled the first design. Coroot keeps the LLM out of diagnosis.
- Agent tool surfaces: Elastic exposes `run_log_rate_analysis`, `get_*_change_points`,
  `get_apm_correlations`; Honeycomb exposes `run_bubbleup`; Grafana kept `query_loki_patterns` and
  `diff_tempo_traces` and dropped its Sift tools in v2.0.0; Axiom and SigNoz pass queries through.
- Embeddings: no published evidence that embedding raw telemetry helps find a cause. The one
  verified production use is Sentry issue grouping (deduplication, fine-tuned model; a general
  embedding model "flops"). Other uses are runbooks, past incidents and prompt-to-query mapping.
- Documented failure modes: selections inside the main cluster, wide time ranges, mixing services
  (confounding), near-unique fields, samples of a few dozen rows, 15% spurious change points on
  series with no change (Elastic's own synthetic test).

Sources: [BubbleUp](https://docs.honeycomb.io/investigate/analyze/identify-outliers/),
[Event Deltas](https://clickhouse.com/docs/clickstack/features/event-deltas),
[log rate analysis](https://www.elastic.co/blog/elastic-stack-aiops-labs-8-12-ga-of-log-rate-analysis),
[`diffpatterns`](https://learn.microsoft.com/kusto/query/diffpatterns-plugin),
[`spotlight`](https://axiom.co/docs/apl/aggregation-function/spotlight),
[CloudWatch compare](https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/CWL_AnalyzeLogData_Compare.html),
[Netdata](https://learn.netdata.cloud/docs/troubleshooting-and-machine-learning/metric-correlations),
[`CHANGE_POINT`](https://www.elastic.co/search-labs/blog/change-point-detection-time-series-esql),
[Watchdog RCA](https://docs.datadoghq.com/watchdog/rca/),
[Coroot](https://coroot.com/blog/anatomy-of-ai-powered-root-cause-analysis/),
[Bits](https://www.datadoghq.com/blog/building-bits-ai-sre/),
[Sentry grouping](https://blog.sentry.io/enhancing-issue-grouping).

## What the literature says works

- **Robust shift per series (BARO, V from code).** Fit median and IQR on the normal window, scale
  the anomalous window, score by the maximum. Multi-source BARO applies the same score to log
  template counts and to per-operation error and slow-span counts, so one loop ranks metric, log
  and trace candidates together.
- **Alert voting (SimpleRCA, V).** Count 3-sigma metric violations, P95 latency above 3× baseline
  and error-keyword log lines per service; the service with the most wins.
- **DIFF / MacroBase (V).** `DIFF outliers, inliers ON attrs COMPARE BY risk_ratio, support`: the
  published form of selection vs baseline, used at Microsoft for tail-latency explanation.
  Trace methods such as TraceRCA reduce to it.
- **Drain** remains the fastest template miner with the best grouping accuracy without a GPU on
  Loghub-2.0 (V).
- No localization study shows embeddings beating lexical plus statistical ranking.

Simple methods match or beat complex ones wherever both were measured:

| Dataset | Simple | Best published |
|---|---|---|
| RCAEval RE2 Train Ticket, AC@1 | BARO 0.67 | TraceRCA 0.66; CIRCA 0.32; RCD 0.09 |
| Nezha Train Ticket, Top@1 | SimpleRCA 0.93 | Nezha 0.87 |
| RCAEval RE2 Online Boutique, Top@1 | SimpleRCA 0.47 | BARO 0.14 |
| Fault-propagation set, Top@1 / Top@5 | SimpleRCA 0.28 / 0.80 | MicroRCA 0.37; BARO 0.36 |
| PetShop, top-1 | Correlation ranking 0.65 | Causal methods lower |

LLM agents: 11.34% of OpenRCA cases solved by the best model with an agent (V); 25.3% on
ORCA-bench Medium (S).

Sources: [RCAEval](https://arxiv.org/abs/2412.17015),
[fault-propagation benchmark](https://arxiv.org/abs/2510.04711),
[DIFF](https://people.eecs.berkeley.edu/~matei/papers/2019/vldb_macrobase_diff.pdf),
[Loghub-2.0](https://arxiv.org/abs/2308.10828),
[PetShop](https://github.com/amazon-science/petshop-root-cause-analysis),
[OpenRCA](https://github.com/microsoft/OpenRCA).

## Benchmarks

| Benchmark | Cases | Signals | Labels | Scoring | Size, license | Fit |
|---|---:|---|---|---|---|---|
| [RCAEval](https://github.com/phamquiluan/RCAEval) RE2 + RE3 | 270 + 90 | Metrics, logs, traces (CSV/parquet) | Service; indicator such as `svc_cpu` | Offline, exact match, AC@1/3/5 | 3.4 GB, MIT | Primary |
| [Fault-propagation set](https://doi.org/10.5281/zenodo.17105974) | 1,430 | OpenTelemetry in ClickHouse schema | Service down to function | Offline | 13.4 GB, CC BY 4.0 | Hard set; archive format unverified |
| OpenRCA | 335 | Metrics, logs, traces (CSV) | Time, component, reason | Exact match, one answer | 68.5 GB, CC BY-NC | Too large, no ranked list |
| ITBench, AIOpsLab, SREGym | 48–90 | Live cluster | Varies | Needs Kubernetes | | Not offline |
| ORCA-bench | 1,079 | Recorded Prometheus, Jaeger, OpenSearch | Free text | LLM judge | CC BY 4.0 | Only one with vague prompts |

- RCAEval's blind export gives each case a window, candidate lists and a separate answers file, and
  scores a submitted ranked list with tool-call and wall-time usage beside it.
- RCAEval hands methods the injection time, so it tests ranking and not detection.
- A good score on RCAEval alone means little: the root-cause service usually shows the largest
  symptom. Report BARO and SimpleRCA on the same cases and confirm on the hard set.
- No benchmark combines vague natural-language prompts with deterministic scoring. Prompts must
  be authored from the user-visible symptom without naming the faulty service, with a
  window-only arm to measure what the text adds.
- Conversion for RCAEval: wide `{service}_{metric}` columns to remote-write series; `logs.csv` to
  JSON lines with a service label; `traces.csv` to OTLP (µs durations, gRPC status 0 is OK).
