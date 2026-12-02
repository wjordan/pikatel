"""Query languages. A workload states each query as a spec; a dialect turns the spec into
an engine's request and the response into the canonical answer the workload checks, so
one workload runs unchanged on every engine that has a dialect.

Canonical answers
  logs rows     [(timestamp_ns, line)]
  logs counts   {(group value, bucket end in seconds): count}, zero cells left out
  metrics       {"vector": {label pairs: value}} or {"matrix": {label pairs: [(timestamp_ms, value)]}}
  traces        lookup spans, search IDs, page (ID, root service, root name, duration_ms) rows or discovery values
"""
import base64
import calendar
import json
import time
from urllib.parse import quote

NS = 1_000_000_000


class Unsupported(Exception):
    """Raised by `path` for a query the language cannot express. The class is recorded as
    unsupported for that engine: not a wrong answer, and not a result either."""


def request(dialect, spec):
    """HTTP arguments for a query. Most dialects use a GET with no body."""
    if hasattr(dialect, "request"):
        return dialect.request(spec)
    return "GET", dialect.path(spec)


def _quoted(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


class LogQL:
    """Loki's query API. Row specs: `labels` ({name: value}, or None for every stream),
    `contains` (substrings that must all occur), `any_of` (words of which one must occur),
    `field` ((name, value) of a JSON field), `start`/`end` in nanoseconds, `limit`,
    `backward`. Count specs add `by`, `by_field`, `start_s`, `end_s`, `step_s` and
    `range_s`: one count per group for the `range_s` seconds up to each step."""

    def _pipeline(self, spec):
        labels = spec.get("labels")
        if labels is None:
            selector = "{" + spec["any_label"] + '=~".+"}'
        else:
            selector = "{" + ",".join(f"{k}={_quoted(v)}" for k, v in sorted(labels.items())) + "}"
        stages = "".join(f" |= {_quoted(needle)}" for needle in spec.get("contains", ()))
        if spec.get("any_of"):
            stages += " |~ " + _quoted("|".join(spec["any_of"]))
        if spec.get("field") or spec.get("by_field"):
            stages += " | json"
        if spec.get("field"):
            name, value = spec["field"]
            stages += f" | {name.replace('.', '_')}={_quoted(value)}"
        return selector + stages

    def path(self, spec):
        if "step_s" in spec:
            by = spec["by"].replace(".", "_")
            expr = f"sum by ({by}) (count_over_time({self._pipeline(spec)}[{spec['range_s']}s]))"
            return (f"/loki/api/v1/query_range?query={quote(expr)}&start={spec['start_s'] * NS}"
                    f"&end={spec['end_s'] * NS}&step={spec['step_s']}")
        return (f"/loki/api/v1/query_range?query={quote(self._pipeline(spec))}&start={spec['start']}&end={spec['end']}"
                f"&limit={spec['limit']}&direction={'backward' if spec.get('backward') else 'forward'}")

    def answer(self, spec, body):
        result = json.loads(body)["data"]["result"]
        if "step_s" not in spec:
            return [(int(ts), line) for stream in result for ts, line in stream["values"]]
        by, out = spec["by"].replace(".", "_"), {}
        for series in result:
            for t, value in series["values"]:
                if float(value):
                    out[(series["metric"].get(by, ""), int(t))] = int(float(value))
        return out


def _rfc3339(ns):
    seconds, fraction = divmod(ns, NS)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{fraction:09d}Z"


def _ns(text):
    """Nanoseconds since the epoch of an RFC 3339 UTC time with an optional fraction."""
    whole, _, fraction = text.rstrip("Z").partition(".")
    return calendar.timegm(time.strptime(whole, "%Y-%m-%dT%H:%M:%S")) * NS + int(fraction.ljust(9, "0")[:9] or 0)


def _regex(text):
    return "".join("\\" + c if c in ".^$*+?()[]{}|\\" else c for c in text)


class LogsQL:
    """VictoriaLogs' query API for the same specs as `LogQL`. Rows come from
    `/select/logsql/query` as JSON lines; counts are `stats` over `_time` buckets offset
    so that each bucket is the `range_s` seconds up to a step, right end included, as in
    LogQL. Fields of a JSON line keep their dotted names."""

    def _filters(self, spec, start, end):
        labels = spec.get("labels")
        if labels is None:
            stream = "{" + spec["any_label"] + '=~".+"}'
        else:
            stream = "{" + ",".join(f"{k}={_quoted(v)}" for k, v in sorted(labels.items())) + "}"
        out = f"_time:{start} {stream}"
        out += "".join(f" _msg:~{_quoted(_regex(needle))}" for needle in spec.get("contains", ()))
        if spec.get("any_of"):
            out += f" _msg:~{_quoted('|'.join(spec['any_of']))}"
        if spec.get("field") or spec.get("by_field"):
            out += " | unpack_json"
        if spec.get("field"):
            name, value = spec["field"]
            out += f" | filter {_quoted(name)}:={_quoted(value)}"
        return out + end

    def path(self, spec):
        if "step_s" in spec:
            step, first = spec["step_s"] * NS, (spec["start_s"] - spec["range_s"]) * NS
            window = f"({_rfc3339(first)}, {_rfc3339(spec['end_s'] * NS)}]"
            offset = -(first + 1) % step  # buckets start at multiples of the step minus the offset
            query = self._filters(spec, window, f" | stats by (_time:{spec['step_s']}s offset {offset}ns, "
                                                f"{_quoted(spec['by'])}) count() as n")
        else:
            order = "desc" if spec.get("backward") else ""
            window = f"[{_rfc3339(spec['start'])}, {_rfc3339(spec['end'])})"
            query = self._filters(spec, window, f" | sort by (_time {order}) | limit {spec['limit']}")
        return f"/select/logsql/query?query={quote(query)}"

    def answer(self, spec, body):
        rows = [json.loads(line) for line in body.splitlines() if line.strip()]
        if "step_s" not in spec:
            return [(_ns(r["_time"]), r.get("_msg", "")) for r in rows]
        step = spec["step_s"] * NS
        return {(r.get(spec["by"], ""), (_ns(r["_time"]) + step - 1) // NS): int(r["n"]) for r in rows if int(r["n"])}


class PromQL:
    """The Prometheus query API. Specs carry the expression: `expr` with `time` (seconds)
    for an instant query, or with `start`, `end` and `step` for a range query."""

    def path(self, spec):
        if "time" in spec:
            return f"/api/v1/query?query={quote(spec['expr'])}&time={spec['time']}"
        return f"/api/v1/query_range?query={quote(spec['expr'])}&start={spec['start']}&end={spec['end']}&step={spec['step']}"

    def answer(self, spec, body):
        data = json.loads(body)["data"]
        key = lambda metric: tuple(sorted(metric.items()))
        kind, rows = data["resultType"], data["result"]
        if kind == "vector":
            series = {key(r["metric"]): float(r["value"][1]) for r in rows}
        elif kind == "matrix":
            series = {key(r["metric"]): [(round(float(t) * 1000), float(v)) for t, v in r["values"]] for r in rows}
        else:
            raise ValueError(f"unexpected Prometheus result type {kind}")
        if len(series) != len(rows):
            raise ValueError("duplicate Prometheus label set")
        return {kind: series}


class GreptimePromQL(PromQL):
    """GreptimeDB serves the Prometheus query API under `/v1/prometheus`. A metric is a
    table with a column per label, so a series comes back with every label of its metric,
    empty where it has none; an empty label is no label, and is dropped here. So is the
    metric name it leaves on the result of `rate`."""

    def path(self, spec):
        return "/v1/prometheus" + super().path(spec)

    def answer(self, spec, body):
        drop = ("__name__",) if "rate(" in spec["expr"] else ()
        return {kind: {tuple(pair for pair in key if pair[1] != "" and pair[0] not in drop): value
                       for key, value in series.items()}
                for kind, series in super().answer(spec, body).items()}


class MetricsQL(PromQL):
    """VictoriaMetrics' query API: PromQL's wire format, with MetricsQL's non-extrapolating
    `rate` definition (which includes the sample immediately before the window)."""
    rate_mode = "metricsql"


def _hex(otel_id):
    """Tempo encodes 8-byte span and 16-byte trace IDs as base64. OTLP/JSON uses hex."""
    return base64.b64decode(otel_id).hex() if len(otel_id) in (12, 24) else otel_id


class TraceQL:
    """Tempo's query API. `{"trace": id}` looks one trace up; a search spec has `start_s`,
    `end_s`, `limit` and any of `service`, `name`, `attribute` ((key, value, TraceQL type) on a span)
    and `longer_ms`, all of which one span must satisfy."""

    def path(self, spec):
        if "trace" in spec:
            return f"/api/traces/{spec['trace']}"
        terms = []
        if "service" in spec:
            terms.append(f"resource.service.name={_quoted(spec['service'])}")
        if "name" in spec:
            terms.append(f"name={_quoted(spec['name'])}")
        if "attribute" in spec:
            key, value, kind = spec["attribute"]
            terms.append(f"span.{key}={_quoted(value) if kind == 'string' else value}")
        if "longer_ms" in spec:
            terms.append(f"duration>{spec['longer_ms']}ms")
        expr = "{" + " && ".join(terms) + "}"
        params = f"start={spec['start_s']}&end={spec['end_s']}&limit={spec['limit']}"
        if "discover" in spec:
            field = "resource.service.name" if spec["discover"] == "service" else "name"
            return f"/api/v2/search/tag/{field}/values?{params}" + (f"&q={quote(expr)}" if terms else "")
        return f"/api/search?q={quote(expr)}&{params}"

    def answer(self, spec, body):
        from . import corpus, traces
        if "trace" in spec:
            return sorted(traces.identity(dict(s, span=_hex(s["span"]), parent=_hex(s["parent"])))
                          for s in corpus.otlp_spans(json.loads(body)))
        # Tempo writes a search hit's trace id without its leading zeros
        data = json.loads(body)
        if "discover" in spec:
            return [v["value"] for v in data.get("tagValues", [])]
        if "page" in spec:
            return [(t["traceID"].zfill(32), t.get("rootServiceName", ""), t.get("rootTraceName", ""), int(t.get("durationMs", 0)))
                    for t in data.get("traces", [])]
        return {t["traceID"].zfill(32) for t in data.get("traces", [])}


class TempoTraceQL(TraceQL):
    def path(self, spec):
        if "discover" not in spec:
            return super().path(spec)
        # The tag autocomplete endpoint can return every value in an overlapping block.
        field = "resource.service.name" if spec["discover"] == "service" else "span:name"
        selector = "resource.service.name=" + _quoted(spec["service"]) if "service" in spec else ""
        query = "{" + selector + "} | count_over_time() by (" + field + ")"
        return (f"/api/metrics/query?q={quote(query)}&start={spec['start_s'] * NS}"
                f"&end={spec['end_s'] * NS - 1}")

    def execute(self, send, spec, args):
        if "page" not in spec:
            return send(*args)
        from . import corpus
        # A matching block can contain only part of a trace, even after all spans are durable.
        began = time.perf_counter()
        status, body, _ = send(*args)
        if status == 200:
            rows = []
            for hit in json.loads(body).get("traces", []):
                tid = hit["traceID"].zfill(32)
                status, body, _ = send("GET", self.path({"trace": tid}))
                if status != 200:
                    break
                spans = list(corpus.otlp_spans(json.loads(body)))
                if any(_hex(s["trace"]).zfill(32) != tid for s in spans):
                    return 502, b"unexpected trace ID", time.perf_counter() - began
                roots = [s for s in spans if not _hex(s["parent"]).strip("0")]
                if len(roots) != 1:
                    return 502, b"missing or ambiguous trace root", time.perf_counter() - began
                ns = max(s["end"] for s in spans) - min(s["start"] for s in spans)
                rows.append((tid, roots[0]["service"], roots[0]["name"], ns // 1_000_000))
            if status == 200:
                body = json.dumps(rows).encode()
        return status, body, time.perf_counter() - began

    def answer(self, spec, body):
        if "page" in spec:
            return json.loads(body)
        if "discover" not in spec:
            return super().answer(spec, body)
        data = json.loads(body)
        stats = data.get("metrics", {})
        if data.get("status") in (1, "PARTIAL") or stats.get("totalJobs") != stats.get("completedJobs"):
            raise ValueError("partial Tempo metrics query")
        return [s["labels"][0]["value"]["stringValue"] for s in data.get("series", []) if s.get("value", 0) > 0]
