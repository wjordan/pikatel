"""Metrics workload: remote write in, and the PromQL that dashboards and alert rules send.

Answers are computed here from the corpus samples. `rate` and `histogram_quantile`
follow Prometheus's definitions; queries are evaluated a second off the scrape grid, so
no answer depends on whether a range includes a sample exactly on its boundary.
"""
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict

from . import corpus, wire
from .workload import Query, Run, draws

BATCH_SAMPLES = 10_000
LOOKBACK_MS = 300_000
STEP_S = 60
COUNTER_SUFFIXES = ("_total", "_count", "_sum", "_bucket")
LIVE = ('point', 'rate_panel')  # classes also asked before the store settles
SUM_TOLERANCE = 1e-9  # relative, where the order of a floating-point sum is free


def _selector(labels):
    rest = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()) if k != "__name__")
    return f"{labels['__name__']}{{{rest}}}"


def _present(labels):
    """A series' labels as stored: an empty value is the same as no label at all."""
    return tuple((k, v) for k, v in labels if v != "")


def _key(labels):
    return tuple(sorted(labels.items()))


def _close(got, want, tolerance):
    return math.isclose(got, want, rel_tol=tolerance) or (math.isnan(got) and math.isnan(want))


def _vector(spec, want, tolerance=0.0):
    def check(answer):
        got = answer.get("vector", {})
        ok = got.keys() == want.keys() and all(_close(got[k], want[k], tolerance) for k in want)
        return ok, f"{len(got)} series, expected {len(want)}", len(got)
    return Query(spec, check)


def _matrix(spec, want, tolerance=0.0):
    """`want` is {label pairs: [(timestamp_ms, value)]}; series without points are absent."""
    want = {k: v for k, v in want.items() if v}

    def check(answer):
        got = answer.get("matrix", {})
        count = sum(len(points) for points in got.values())
        if got.keys() != want.keys():
            return False, f"series mismatch: {len(want.keys() - got.keys())} missing, {len(got.keys() - want.keys())} extra", count
        for labels, expected in want.items():
            points = got[labels]
            if len(points) != len(expected):
                return False, f"{labels}: {len(points)} points, expected {len(expected)}", count
            for (t, v), (stamp, value) in zip(points, expected):
                if t != stamp or not _close(v, value, tolerance):
                    return False, f"{labels}: got {(t, v)}, expected {(stamp, value)}", count
        return True, f"{len(got)} series", count
    return Query(spec, check)


class Series:
    def __init__(self, labels, points):
        self.labels, self.points = {k: v for k, v in dict(labels).items() if v != ""}, points
        self.times = [t for t, _ in points]

    def latest(self, at_ms):
        """The newest sample within the lookback, as an instant selector sees it."""
        i = bisect_right(self.times, at_ms)
        return self.points[i - 1][1] if i and self.times[i - 1] > at_ms - LOOKBACK_MS else None

    def window(self, at_ms, range_ms):
        return self.points[bisect_right(self.times, at_ms - range_ms):bisect_right(self.times, at_ms)]

    def rate(self, at_ms, range_ms, legacy=False):
        """Prometheus's `rate`: the increase over the samples in range, with counter
        resets added back, extrapolated towards the range's ends, per second."""
        if legacy:  # The older evaluator includes the left endpoint and caps extrapolation after the zero check.
            samples = self.points[bisect_left(self.times, at_ms - range_ms):bisect_right(self.times, at_ms)]
        else:
            samples = self.window(at_ms, range_ms)
        if len(samples) < 2:
            return None
        (first_t, first), (last_t, last) = samples[0], samples[-1]
        increase, previous = last - first, first
        for _, value in samples[1:]:
            if value < previous:
                increase += previous
            previous = value
        sampled = (last_t - first_t) / 1000
        average = sampled / (len(samples) - 1)
        to_start, to_end = (first_t - (at_ms - range_ms)) / 1000, (at_ms - last_t) / 1000
        if not legacy and to_start >= average * 1.1:
            to_start = average / 2
        if increase > 0 and first >= 0:  # a counter is not extrapolated below zero
            to_start = min(to_start, sampled * (first / increase))
        if legacy and to_start >= average * 1.1:
            to_start = average / 2
        if to_end >= average * 1.1:
            to_end = average / 2
        return increase * ((sampled + to_start + to_end) / sampled) / (range_ms / 1000)

    def metricsql_rate(self, at_ms, range_ms):
        """MetricsQL's `rate`: includes the sample immediately before the window when
        present and divides the reset-adjusted increase by the exact sample span."""
        lo = bisect_right(self.times, at_ms - range_ms)
        hi = bisect_right(self.times, at_ms)
        if lo > 0 and self.times[lo - 1] >= at_ms - range_ms - LOOKBACK_MS:
            lo -= 1
        samples = self.points[lo:hi]
        if len(samples) < 2:
            return None
        (first_t, first), (last_t, last) = samples[0], samples[-1]
        if last_t <= first_t:
            return None
        increase, previous = last - first, first
        for _, value in samples[1:]:
            if value < previous:
                increase += previous
            previous = value
        return increase / ((last_t - first_t) / 1000)


def bucket_quantile(q, buckets):
    """Prometheus's `histogram_quantile` over [(upper bound, cumulative count)]."""
    buckets = sorted(buckets)
    if len(buckets) < 2 or not math.isinf(buckets[-1][0]):
        return math.nan
    counts = []
    for _, count in buckets:  # cumulative counts never fall
        counts.append(max(count, counts[-1]) if counts else count)
    if counts[-1] == 0:
        return math.nan
    rank = q * counts[-1]
    b = next((i for i in range(len(buckets) - 1) if counts[i] >= rank), len(buckets) - 1)
    if b == len(buckets) - 1:
        return buckets[-2][0]
    if b == 0 and buckets[0][0] <= 0:
        return buckets[0][0]
    low, count = (buckets[b - 1][0], counts[b] - counts[b - 1]) if b else (0.0, counts[b])
    rank -= counts[b - 1] if b else 0
    return low + (buckets[b][0] - low) * (rank / count)


def build_queries(series, seed, corpus_id, slack=0.0, rate_mode="promql"):
    """[(class name, [Query])] with answers derived from the series. `slack` is the
    relative error the engine's stored values carry, allowed on every value returned.
    `rate_mode` selects the pinned evaluator’s counter extrapolation and boundary rules."""
    def loosened(check):
        return lambda spec, want, tolerance=0.0: check(spec, want, max(tolerance, slack))
    vector, matrix = loosened(_vector), loosened(_matrix)
    def rate_of(s, t, d):
        if rate_mode == "metricsql":
            return s.metricsql_rate(t, d)
        return s.rate(t, d, legacy=rate_mode == "promql_legacy")

    series = [Series(labels, points) for labels, points in series]
    by_name = defaultdict(list)
    for s in series:
        by_name[s.labels["__name__"]].append(s)
    start_ms = min(s.times[0] for s in series)
    end_ms = max(s.times[-1] for s in series)
    at_ms = end_ms + 1000
    interval_s = (series[0].times[1] - series[0].times[0]) // 1000
    steps = list(range(start_ms + 1000, at_ms + 1, STEP_S * 1000))
    panel = dict(start=steps[0] / 1000, end=steps[-1] / 1000, step=STEP_S)
    wide = sorted(n for n, members in by_name.items() if len(members) >= 8) or sorted(by_name)
    counters = [n for n in wide if n.endswith(COUNTER_SUFFIXES)]
    gauges = [n for n in wide if not n.endswith(COUNTER_SUFFIXES)] or wide
    histograms = [n for n in counters if n.endswith("_bucket") and all("le" in s.labels for s in by_name[n])]

    def varied(name, skip=()):
        """Labels of a metric that take more than one value, fewest values first."""
        values = defaultdict(set)
        for s in by_name[name]:
            for k, v in s.labels.items():
                if k != "__name__" and k not in skip:
                    values[k].add(v)
        return [k for _, k in sorted((len(v), k) for k, v in values.items() if len(v) > 1)], values

    def group(s, label):
        return ((label, s.labels[label]),) if label and s.labels.get(label) else ()

    def grouped(name, label, value_of, reducer):
        groups = defaultdict(list)
        for s in by_name[name]:
            value = value_of(s)
            if value is not None:
                groups[group(s, label)].append(value)
        return {k: reducer(v) for k, v in groups.items()}

    def over_steps(name, label, value_at, reducer):
        """A range query's answer: one reduced value per group and step."""
        out = defaultdict(list)
        for t in steps:
            for key, value in grouped(name, label, lambda s: value_at(s, t), reducer).items():
                out[key].append((t, value))
        return out

    def by(label):
        return f" by ({label})" if label else ""

    def point(r):
        s = r.choice(series)
        stamp = r.choice(s.times) + 1000
        return vector(dict(expr=_selector(s.labels), time=stamp / 1000), {_key(s.labels): s.latest(stamp)})

    def one_series(r):
        s = r.choice(series)
        spec = dict(expr=_selector(s.labels), start=s.times[0] / 1000, end=s.times[-1] / 1000,
                    step=(s.times[1] - s.times[0]) / 1000)
        return matrix(spec, {_key(s.labels): list(s.points)})

    def rate_panel(r):
        if not counters:
            return None
        name = r.choice(counters)
        label = r.choice(varied(name)[0] or [None])
        range_s = r.choice((120, 300, 600))
        want = over_steps(name, label, lambda s, t: rate_of(s, t, range_s * 1000), math.fsum)
        return matrix(dict(panel, expr=f"sum{by(label)} (rate({name}[{range_s}s]))"), want, SUM_TOLERANCE)

    def error_ratio(r):
        name = "http_requests_total"
        members = by_name.get(name, [])
        def is_error(s):
            code = s.labels.get("code", "")
            return len(code) == 3 and code.startswith("5") and code.isascii() and code.isdigit()
        errors = {s for s in members if is_error(s)}
        if not errors or len(errors) == len(members):
            return None
        dimensions, _ = varied(name, skip=("code",))
        label = r.choice(dimensions or [None])
        window, step = r.choice((120, 300)), r.choice((15, 60))
        numerator = f'sum{by(label)} (rate({name}{{code=~"5[0-9][0-9]"}}[{window}s]))'
        denominator = f'sum{by(label)} (rate({name}[{window}s]))'
        want = defaultdict(list)
        for t in range(start_ms + 1000, at_ms + 1, step * 1000):
            failed, total = defaultdict(list), defaultdict(list)
            for s in members:
                value = rate_of(s, t, window * 1000)
                if value is not None:
                    key = group(s, label)
                    total[key].append(value)
                    if s in errors:
                        failed[key].append(value)
            for key, rates in failed.items():
                n, d = math.fsum(rates), math.fsum(total[key])
                want[key].append((t, n / d if d else math.inf if n else math.nan))
        tags = sorted({k for s in members for k in s.labels if k != "__name__"})
        spec = dict(expr=f"{numerator} / {denominator}", start=(start_ms + 1000) / 1000, end=at_ms / 1000, step=step,
                    error_ratio=dict(metric=name, tags=tags, group=label, window_s=window))
        return matrix(spec, want, SUM_TOLERANCE)

    def quantile_panel(r):
        if not histograms:
            return None
        name, q, range_s = r.choice(histograms), r.choice((0.5, 0.9, 0.95, 0.99)), r.choice((120, 300, 600))
        want = []
        for t in steps:
            sums = grouped(name, "le", lambda s: rate_of(s, t, range_s * 1000), math.fsum)
            if sums:
                want.append((t, bucket_quantile(q, [(float(k[0][1]), v) for k, v in sums.items()])))
        expr = f"histogram_quantile({q}, sum by (le) (rate({name}[{range_s}s])))"
        return matrix(dict(panel, expr=expr), {(): want}, 1e-6)

    def gauge_panel(r):
        name, fn = r.choice(gauges), r.choice(("sum", "avg", "max"))
        label = r.choice(varied(name)[0] or [None])
        reducer = {"sum": math.fsum, "avg": lambda v: math.fsum(v) / len(v), "max": max}[fn]
        want = over_steps(name, label, lambda s, t: s.latest(t), reducer)
        return matrix(dict(panel, expr=f"{fn}{by(label)} ({name})"), want, SUM_TOLERANCE)

    def group_high(r):
        name = r.choice(wide)
        labels = varied(name)[0]
        if not labels:
            return None
        want = grouped(name, labels[-1], lambda s: s.latest(at_ms), lambda v: float(len(v)))
        return vector(dict(expr=f"count by ({labels[-1]}) ({name})", time=at_ms / 1000), want)

    def over_time(r):
        name, fn = r.choice(wide), r.choice(("max", "min"))
        label = r.choice(varied(name)[0] or [None])
        range_s = (end_ms - start_ms) // 1000 // r.choice((1, 2, 4)) // interval_s * interval_s + interval_s // 2 + 1
        reducer = max if fn == "max" else min
        want = grouped(name, label, lambda s: reducer((v for _, v in s.window(at_ms, range_s * 1000)), default=None), reducer)
        return vector(dict(expr=f"{fn}{by(label)} ({fn}_over_time({name}[{range_s}s]))", time=at_ms / 1000), want)

    def select_regex(r):
        name = r.choice(wide)
        labels, values = varied(name)
        if not labels:
            return None
        value = r.choice(sorted(values[labels[-1]]))
        prefix = value[:max(1, len(value) - 1)]
        want = {_key(s.labels): v for s in by_name[name] if s.labels.get(labels[-1], "").startswith(prefix)
                and (v := s.latest(at_ms)) is not None}
        escaped = "".join("\\\\" + c if c in ".+*?()[]{}|^$\\" else c for c in prefix)
        return vector(dict(expr=f'{name}{{{labels[-1]}=~"{escaped}.*"}}', time=at_ms / 1000), want)

    def alert(r):
        """An alert rule: the series of a counter whose rate is over a threshold."""
        if not counters:
            return None
        name, stamp = r.choice(counters), r.choice(steps[len(steps) // 2:])
        rates = {s: s.rate(stamp, 300_000) for s in by_name[name]}
        distinct = sorted({v for v in rates.values() if v is not None})
        gaps = [(a + b) / 2 for a, b in zip(distinct, distinct[1:]) if b - a > 1e-6 * max(abs(a), abs(b))]
        if not gaps:
            return None
        threshold = r.choice(gaps)
        eval_rates = rates if rate_mode == "promql" else {s: rate_of(s, stamp, 300_000) for s in by_name[name]}
        want = {_key({k: v for k, v in s.labels.items() if k != "__name__"}): v
                for s, v in eval_rates.items() if v is not None and v > threshold}
        return vector(dict(expr=f"rate({name}[300s]) > {threshold!r}", time=stamp / 1000), want, SUM_TOLERANCE)

    def miss(r):
        name = r.choice(wide)
        labels, values = varied(name)
        if not labels:
            return None
        label = r.choice(labels)
        return vector(dict(expr=f'{name}{{{label}="{r.choice(sorted(values[label]))}-absent"}}', time=at_ms / 1000), {})

    classes = [("point", point), ("range", one_series), ("rate_panel", rate_panel), ("quantile_panel", quantile_panel),
               ("error_ratio", error_ratio), ("gauge_panel", gauge_panel), ("group_high", group_high), ("over_time", over_time),
               ("select_regex", select_regex), ("alert", alert), ("miss", miss)]
    return [(name, queries) for name, queries in ((name, draws(seed, corpus_id, name, build)) for name, build in classes)
            if queries]


def run(engine, store, manifest, seed):
    series = corpus.metric_series(manifest)
    samples = sum(len(points) for _, points in series)
    run = Run(engine, store)

    # ingest: scrape by scrape, as a remote-write sender would
    length = max(len(points) for _, points in series)
    scrapes = max(1, BATCH_SAMPLES // len(series))
    bodies = [wire.write_request([(labels, points[i:i + scrapes]) for labels, points in series if points[i:i + scrapes]])
              for i in range(0, length, scrapes)]

    # every sample of every series, bit for bit
    start_ms = min(points[0][0] for _, points in series)
    end_ms = max(points[-1][0] for _, points in series)
    everything = dict(expr='{__name__=~".+"}[' + str((end_ms - start_ms) // 1000 + 2) + "s]", time=end_ms / 1000 + 1)
    dialect = engine.dialects["metrics"]
    want = {_present(labels): points for labels, points in series}
    names = sorted({dict(labels)["__name__"] for labels, _ in series})
    readback = dialect.readback_specs(everything, names) if hasattr(dialect, "readback_specs") else [everything]

    def read_back():
        seconds, values = 0.0, {}
        for spec in readback:
            status, body, took = engine.request("GET", dialect.path(spec))
            seconds += took
            if status != 200:
                return status, values, seconds
            values.update(dialect.answer(spec, body)["matrix"])
        return 200, values, seconds

    slack = engine.value_tolerance

    def same(a, b):
        return a == b or bool(slack) and len(a) == len(b) and all(
            t == u and (v == w or abs(v - w) <= slack * abs(v)) for (t, v), (u, w) in zip(a, b))

    def check(got):
        matched = sum(1 for k, points in want.items() if same(points, got.get(k, ())))
        return matched == len(want) == len(got), f"{matched} of {len(want)} series match, {samples} samples"

    rate_mode = getattr(dialect, "rate_mode", "promql")
    classes = build_queries(series, seed, manifest["id"], slack, rate_mode=rate_mode)
    run.lifecycle("metrics", bodies, wire.REMOTE_WRITE_HEADERS, read_back, check,
                  live=[c for c in classes if c[0] in LIVE])
    run.queries("metrics", classes)
    engine.stop()
    return run.phases
