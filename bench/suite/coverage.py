"""Coverage workload: one case per API behaviour, answered from a settled bucket.

Each case states what the served API (Loki, Prometheus, Tempo) defines for a small fixed
data set. A failing case does not void the run: the `coverage` area counts the cases not
passing, so a new failure is a regression and a fixed one an improvement.
"""
import json
from urllib.parse import quote

from . import wire
from .workload import Run

T = 1_700_000_000  # seconds
NS = 1_000_000_000

# logs: stream a has ten lines one second apart, every third an error; stream b has three
LOG_A = [(T + i, f"msg {i} level={'error' if i % 3 == 0 else 'info'}") for i in range(10)]
LOG_B = [(T + i, f"other {i}") for i in range(3)]
# metrics: twenty scrapes fifteen seconds apart; a gauge per job and a linear counter
SCRAPES = [(T + 15 * i) * 1000 for i in range(20)]
SERIES = [([("__name__", "up_level"), ("job", job)], [(t, float(i * k)) for i, t in enumerate(SCRAPES)])
          for job, k in (("x", 1), ("y", 2))]
SERIES.append(([("__name__", "work_total"), ("job", "x")], [(t, 1000.0 + 30 * i) for i, t in enumerate(SCRAPES)]))
# traces: one fast trace and one with a two-second span
FAST, SLOW, UNKNOWN = "0af7651916cd43dd8448eb211c80319c", "1bf7651916cd43dd8448eb211c80319d", "f" * 32


def _span(trace, span, name, start_s, seconds, parent=""):
    return {"traceId": trace, "spanId": span, "parentSpanId": parent, "name": name,
            "startTimeUnixNano": str(start_s * NS), "endTimeUnixNano": str(int((start_s + seconds) * NS)),
            "attributes": [{"key": "http.route", "value": {"stringValue": "/" + name}}]}


TRACES = {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "shop"}}]},
                             "scopeSpans": [{"scope": {}, "spans": [
                                 _span(FAST, "00000000000000a1", "cart", T, 0.01),
                                 _span(SLOW, "00000000000000b1", "checkout", T + 1, 2.0),
                                 _span(SLOW, "00000000000000b2", "charge", T + 1, 0.5, "00000000000000b1")]}]}]}


def _lines(engine, expr, start_s, end_s, limit=100, direction="forward"):
    """Lines of a log query, in response order; times are seconds."""
    status, body, _ = engine.request("GET", f"/loki/api/v1/query_range?query={quote(expr)}&start={int(start_s * NS)}"
                                            f"&end={int(end_s * NS)}&limit={limit}&direction={direction}")
    if status != 200:
        raise LookupError(f"status {status}: {body[:120]!r}")
    values = [v for stream in json.loads(body)["data"]["result"] for v in stream["values"]]
    return [line for _, line in values]


def _vector(engine, expr, at_s):
    """{job or "": value} for an instant PromQL query."""
    status, body, _ = engine.request("GET", f"/api/v1/query?query={quote(expr)}&time={at_s}")
    if status != 200:
        raise LookupError(f"status {status}: {body[:120]!r}")
    return {r["metric"].get("job", ""): float(r["value"][1]) for r in json.loads(body)["data"]["result"]}


def _search(engine, expr):
    status, body, _ = engine.request("GET", f"/api/search?q={quote(expr)}&start={T - 10}&end={T + 10}&limit=10")
    if status != 200:
        raise LookupError(f"status {status}: {body[:120]!r}")
    return sorted(t["traceID"] for t in json.loads(body)["traces"])


def _near(got, want):
    return got.keys() == want.keys() and all(abs(got[k] - want[k]) <= 1e-9 * max(1.0, abs(want[k])) for k in want)


A, LAST = '{app="a"}', SCRAPES[-1] // 1000
texts = [line for _, line in LOG_A]

# (name, what the API defines, got, want)
CASES = [
    ("logs.start_inclusive", "a row at `start` is returned",
     lambda e: _lines(e, A, T, T + 0.5), texts[:1]),
    ("logs.end_exclusive", "a row at `end` is not returned",
     lambda e: _lines(e, A, T, T + 2), texts[:2]),
    ("logs.forward_limit", "forward order returns the oldest `limit` rows",
     lambda e: _lines(e, A, T - 1, T + 60, limit=3), texts[:3]),
    ("logs.backward_limit", "backward order returns the newest `limit` rows, newest first",
     lambda e: _lines(e, A, T - 1, T + 60, limit=3, direction="backward"), texts[:-4:-1]),
    ("logs.line_filters", "`|=`, `!=` and `|~` filters chain",
     lambda e: _lines(e, A + ' |= "error" != "msg 3" |~ "msg [0-9] "', T - 1, T + 60), [texts[0], texts[6], texts[9]]),
    ("logs.matchers", "regex and negative label matchers combine",
     lambda e: _lines(e, '{app=~".+", app!="a"}', T - 1, T + 60), [line for _, line in LOG_B]),
    ("logs.duplicate_once", "a row pushed twice is stored once",
     lambda e: _lines(e, '{app="b"}', T - 1, T + 60), [line for _, line in LOG_B]),
    ("metrics.lookback", "an instant query sees a sample for five minutes and no longer",
     lambda e: (_vector(e, 'up_level{job="x"}', LAST + 299), _vector(e, 'up_level{job="x"}', LAST + 301)), ({"x": 19.0}, {})),
    ("metrics.rate_linear", "`rate` of a linear counter is its slope",
     lambda e: _near(_vector(e, "rate(work_total[1m])", T + 150), {"x": 2.0}), True),
    ("metrics.offset", "`offset` shifts evaluation back",
     lambda e: _vector(e, 'up_level{job="x"} offset 1m', T + 150), {"x": 6.0}),
    ("metrics.arithmetic", "scalar arithmetic drops the metric name and keeps labels",
     lambda e: _vector(e, "up_level * 2 + 1", T + 150), {"x": 21.0, "y": 41.0}),
    ("metrics.aggregate", "`sum`, `avg` and `topk` over a vector",
     lambda e: (_vector(e, "sum(up_level)", T + 150), _vector(e, "avg(up_level)", T + 150), _vector(e, "topk(1, up_level)", T + 150)),
     ({"": 30.0}, {"": 15.0}, {"y": 20.0})),
    ("metrics.absent", "`absent` of a missing metric is 1",
     lambda e: _vector(e, "absent(no_such_metric)", T + 150), {"": 1.0}),
    ("traces.unknown_id", "an unknown trace id is 404",
     lambda e: e.request("GET", f"/api/traces/{UNKNOWN}")[0], 404),
    ("traces.duration", "`duration` compares span durations",
     lambda e: _search(e, "{duration>1s}"), [SLOW]),
    ("traces.span_attribute", "span attributes are searchable",
     lambda e: _search(e, '{span.http.route="/cart"}'), [FAST]),
]


def run(engine, store, manifest, seed):
    run = Run(engine, store)
    run.cold_start()
    logs = [wire.loki_push({(("app", app),): [(t * NS, line) for t, line in rows]})
            for app, rows in (("a", LOG_A), ("b", LOG_B), ("b", LOG_B))]  # the last is a repeat

    def push():
        replies = [engine.push("logs", body, wire.PROTOBUF) for body in logs]
        replies.append(engine.push("metrics", wire.write_request(SERIES), wire.REMOTE_WRITE_HEADERS))
        replies.append(engine.push("traces", wire.otlp_traces(TRACES), wire.PROTOBUF))
        return max(r[0] for r in replies), b"", sum(r[2] for r in replies)
    metrics, status, _ = run.measure(push)
    run.phase("ingest", metrics, [{"name": "accepted", "ok": status in (200, 204), "detail": f"status {status}"}])
    run.settle()
    run.cold_start()
    for name, meaning, got, want in CASES:
        try:
            value = got(engine)
            ok, detail = value == want, f"{meaning}: got {value!r}, expected {want!r}"
        except LookupError as error:
            ok, detail = False, f"{meaning}: {error}"
        run.phases[f"case.{name}"] = {"status": "ok", "pass": int(ok), "checks": [{"name": name, "ok": ok, "detail": detail[:300]}]}
    engine.stop()
    return run.phases
