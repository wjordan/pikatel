"""The benchmarks the suite runs. Ids are `<signal>/<corpus id>`."""
from collections import namedtuple
from functools import partial
from types import SimpleNamespace

from . import corpus, coverage, logs, metrics, traces

# `slow` benchmarks run with `--all`; `sweep` ones only in the cross-engine sweep or when named.
Benchmark = namedtuple("Benchmark", "id workload corpus slow sweep", defaults=(False, False))

logs_paced = SimpleNamespace(run=partial(logs.run, paced=True))
logs_stream = SimpleNamespace(run=partial(logs.run, stream=True))

# Each signal's first benchmark is the one the dashboard's overview opens on.
BENCHMARKS = [
    Benchmark("logs/hdfs-v1-400k", logs, "hdfs-v1-400k"),
    Benchmark("logs/gharchive-2020-06-17-h16-20k", logs, "gharchive-2020-06-17-h16-20k"),
    Benchmark("logs/cloudtrail-flaws-30k", logs, "cloudtrail-flaws-30k"),
    Benchmark("logs/gharchive-2020-06-17-h16-17", logs, "gharchive-2020-06-17-h16-17", slow=True),  # 5 minutes
    Benchmark("logs-paced/hdfs-v1-400k", logs_paced, "hdfs-v1-400k"),
    Benchmark("logs-paced/gharchive-2020-06-17-h16-20k", logs_paced, "gharchive-2020-06-17-h16-20k"),
    Benchmark("logs-paced/gharchive-2020-06-17-h16-17", logs_paced, "gharchive-2020-06-17-h16-17", slow=True),
    Benchmark("logs-stream/hdfs-v1-400k", logs_stream, "hdfs-v1-400k", sweep=True),  # ten minutes an engine
    Benchmark("logs-stream/gharchive-2020-06-17-h16-20k", logs_stream, "gharchive-2020-06-17-h16-20k", sweep=True),
    Benchmark("logs-stream/gharchive-2020-06-17-h16-17", logs_stream, "gharchive-2020-06-17-h16-17", slow=True, sweep=True),
    Benchmark("metrics/tsbs-devops-2020x360", metrics, "tsbs-devops-2020x360"),
    Benchmark("metrics/node-exporter-1638x60", metrics, "node-exporter-1638x60"),
    Benchmark("metrics/synthetic-fleet-3300x480", metrics, "synthetic-fleet-3300x480"),
    Benchmark("metrics/synthetic-fleet-16500x480", metrics, "synthetic-fleet-16500x480", slow=True),
    Benchmark("traces/rcaeval-re2ob-100req", traces, "rcaeval-re2ob-100req"),
    Benchmark("traces/crisp-2611-400req", traces, "crisp-2611-400req"),
    Benchmark("coverage/api", coverage, None),  # builds its own data
]


def held_out():
    """Benchmarks on the corpora of `corpus.held_out`, where a host has them."""
    workloads = {"logs": logs, "metrics": metrics, "traces": traces}
    return [Benchmark(f"{m['signal']}/{alias}", workloads[m["signal"]], alias, m.get("slow", False))
            for alias, m in corpus.held_out().items()]


def select(slow=False, pattern=None, sweep=False):
    """The quick benchmarks, or all of them with `slow`, and the sweep's own with `sweep`,
    narrowed to the id `pattern` or, when it is not one, to ids containing it."""
    every = BENCHMARKS + held_out()
    exact = [b for b in every if b.id == pattern]
    return exact or [b for b in every if (sweep or not b.sweep) and (slow or sweep or not b.slow)
                     and (not pattern or pattern in b.id)]
