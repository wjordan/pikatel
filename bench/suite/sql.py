"""Native SQL requests for the suite's log and trace queries."""
from collections import defaultdict
import json
import re
from urllib.parse import quote

from .dialects import NS, GreptimePromQL, Unsupported


def literal(value):
    return "'" + value.replace("'", "''") + "'"


def column(name):
    return '"' + name.replace('"', '""') + '"'


def greptime_rows(body):
    return json.loads(body)["output"][0]["records"]["rows"]


def clickhouse_rows(body):
    return [json.loads(line) for line in body.splitlines()]


class GreptimeMetrics(GreptimePromQL):
    def request(self, spec):
        if "error_ratio" not in spec:
            return "GET", self.path(spec)
        ratio = spec["error_ratio"]
        keys = {tag: f"k{i}" for i, tag in enumerate(ratio["tags"])}
        columns = ", ".join(f"{column(tag)} AS {alias}" for tag, alias in keys.items())
        tags = ", ".join(keys.values())
        partition = ", ".join(map(column, keys))
        group = ", " + keys[ratio["group"]] if ratio["group"] else ""
        error = f"regexp_like({keys['code']}, '^5[0-9][0-9]$')"
        start, end = (round(spec[k] * 1000) for k in ("start", "end"))
        step, window = round(spec["step"] * 1000), ratio["window_s"] * 1000
        # Expand a sample only into evaluation windows that can use it. A reset preceding
        # the first sample in a window belongs to the previous window.
        stmt = f"""WITH points AS (
            SELECT {columns}, arrow_cast(greptime_timestamp, 'Int64') AS t, greptime_value AS v,
                lag(greptime_value) OVER (PARTITION BY {partition} ORDER BY greptime_timestamp) AS prev
            FROM {column(ratio['metric'])}
            WHERE greptime_timestamp > arrow_cast({start-window}, 'Timestamp(Millisecond, None)')
              AND greptime_timestamp <= arrow_cast({end}, 'Timestamp(Millisecond, None)')
        ), windows AS (
            SELECT {tags}, t, v, CASE WHEN v < prev THEN prev ELSE 0.0 END AS reset,
                {start} + CAST(ceil((t - {start}) / {step}.0) AS BIGINT) * {step}
                + {step} * unnest(generate_series(0, {(window + step - 1)//step - 1})) AS tick
            FROM points
        ), ranges AS (
            SELECT {tags}, tick, min(t) AS t0, max(t) AS t1, count(*) AS n, first_value(v ORDER BY t) AS v0,
                last_value(v ORDER BY t) - first_value(v ORDER BY t)
                + sum(reset) - first_value(reset ORDER BY t) AS delta
            FROM windows WHERE tick BETWEEN {start} AND {end} AND t > tick - {window}
            GROUP BY {tags}, tick HAVING count(*) > 1
        ), edges AS (
            SELECT *, (t1-t0)*1.0/(n-1) AS spacing, t0 - (tick-{window}) AS l, tick - t1 AS r FROM ranges
        ), increases AS (
            SELECT *, delta / (t1-t0) * ((t1-t0)
                + least(CASE WHEN l >= 1.1*spacing THEN spacing/2 ELSE l END,
                        CASE WHEN delta > 0 AND v0 >= 0 THEN (t1-t0)*v0/delta ELSE l END)
                + CASE WHEN r >= 1.1*spacing THEN spacing/2 ELSE r END) AS incr FROM edges
        ) SELECT tick{group}, CAST(sum(CASE WHEN {error} THEN incr END) / sum(incr) AS STRING) AS ratio
          FROM increases GROUP BY tick{group} HAVING count(CASE WHEN {error} THEN 1 END) > 0 ORDER BY tick"""
        return "POST", "/v1/sql", "sql=" + quote(stmt), {"Content-Type": "application/x-www-form-urlencoded"}

    def answer(self, spec, body):
        if "error_ratio" not in spec:
            return super().answer(spec, body)
        group = spec["error_ratio"]["group"]
        series = defaultdict(list)
        for stamp, *labels, value in greptime_rows(body):
            key = ((group, labels[0]),) if labels and labels[0] else ()
            series[key].append((stamp, float(value)))
        return {"matrix": series}


class LogSQL:
    """Row queries order by event time. Counts use the suite's right-closed buckets."""
    table, timestamp, message = "logs", "ts", "message"
    contains = "strpos"
    literal = staticmethod(literal)

    def label(self, name):
        return column(name)

    def bucket(self, step):
        return f"CAST(({self.timestamp} - 1) / {step * NS} AS BIGINT) * {step} + {step}"

    def statement(self, spec):
        counts = "step_s" in spec
        if counts:
            start, end = (spec["start_s"] - spec["range_s"]) * NS + 1, spec["end_s"] * NS + 1
            if spec["range_s"] != spec["step_s"]:
                raise Unsupported("overlapping SQL count windows")
        else:
            start, end = spec["start"], spec["end"]
        terms = [f"{self.timestamp} >= {start}", f"{self.timestamp} < {end}"]
        terms.extend(f"{self.label(k)} = {self.literal(v)}" for k, v in sorted((spec.get("labels") or {}).items()))
        terms.extend(f"{self.contains}({self.message}, {self.literal(v)}) > 0" for v in spec.get("contains", ()))
        if spec.get("any_of"):
            terms.append("(" + " OR ".join(f"{self.contains}({self.message}, {self.literal(v)}) > 0"
                                          for v in spec["any_of"]) + ")")
        if spec.get("field"):
            key, value = spec["field"]
            terms.append(f"{self.field(key)} = {self.literal(value)}")
        tail = f"FROM {self.table} WHERE " + " AND ".join(terms)
        if counts:
            by = self.field(spec["by"]) if spec.get("by_field") else self.label(spec["by"])
            return f"SELECT COALESCE({by}, '') AS grp, {self.bucket(spec['step_s'])} AS bucket_end, COUNT(*) AS n {tail} GROUP BY 1, 2"
        order = "DESC" if spec.get("backward") else "ASC"
        return f"SELECT {self.timestamp} AS stamp, {self.message} AS msg {tail} ORDER BY stamp {order} LIMIT {spec['limit']}"

    def answer(self, spec, body):
        rows = self.rows(spec, body)
        if "step_s" in spec:
            return {(group, int(end)): int(n) for group, end, n in rows}
        return [(int(ts), line) for ts, line in rows]


class GreptimeLogs(LogSQL):
    table, timestamp, message = "loki_logs", "CAST(greptime_timestamp AS BIGINT)", "line"

    def field(self, name):
        return f"json_get_string(parse_json(line), {literal('$.' + name)})"

    def path(self, spec):
        return "/v1/sql?sql=" + quote(self.statement(spec))

    def rows(self, spec, body):
        return greptime_rows(body)


class ClickHouseLogs(LogSQL):
    contains = "position"

    @staticmethod
    def literal(value):
        return literal(value.replace("\\", "\\\\"))

    def label(self, name):
        return f"labels[{self.literal(name)}]"

    def field(self, name):
        keys = ", ".join(self.literal(part) for part in name.split("."))
        return f"JSONExtractString(message, {keys})"

    def bucket(self, step):
        return f"intDiv(ts - 1, {step * NS}) * {step} + {step}"

    def path(self, spec):
        return "/?query=" + quote(self.statement(spec) + " FORMAT JSONCompactEachRow")

    def rows(self, spec, body):
        return clickhouse_rows(body)


def openobserve_field(name):
    return "field_" + name.encode().hex()


class OpenObserveLogs(LogSQL):
    def label(self, name):
        return column("label_" + name)

    def field(self, name):
        return column(openobserve_field(name))

    def request(self, spec):
        if "step_s" in spec:
            start, end = (spec["start_s"] - spec["range_s"]) * NS, spec["end_s"] * NS
        else:
            start, end = spec["start"], spec["end"]
        return openobserve_query(self.statement(spec), start, end, spec.get("limit", 1_000_000))

    def rows(self, spec, body):
        columns = ("grp", "bucket_end", "n") if "step_s" in spec else ("stamp", "msg")
        return [tuple(row[k] for k in columns) for row in openobserve_rows(body)]


def openobserve_query(statement, start, end, limit, signal="logs"):
    query = dict(sql=statement, start_time=start // 1000, end_time=end // 1000 + 1,
                 **{"from": 0, "size": limit})
    return "POST", f"/api/default/_search?type={signal}", json.dumps({"query": query}), {"Content-Type": "application/json"}


def openobserve_rows(body):
    response = json.loads(body)
    if response.get("is_partial"):
        raise ValueError(f"partial OpenObserve response: {response.get('function_error', [])}")
    return response["hits"]


def attribute_text(value):
    return str(value).lower() if isinstance(value, bool) else None if value is None else str(value)


class TraceSQL:
    table = "traces"
    stamp, end, duration = "start_ns", "end_ns", "(end_ns - start_ns)"
    operation, parent = "span_name", "parent_span_id"
    attrs = "span_attrs"
    literal = staticmethod(literal)

    def lookup(self):
        return f"span_id, parent_span_id, span_name, {self.stamp}, {self.end}, service_name, {self.attrs}"

    def page_groups(self, predicate, limit):
        ids = f"SELECT DISTINCT trace_id FROM {self.table} WHERE {predicate} LIMIT {limit}"
        return f"WHERE trace_id IN ({ids}) GROUP BY trace_id"

    def statement(self, spec):
        if "trace" in spec:
            return f"SELECT {self.lookup()} FROM {self.table} WHERE trace_id = {self.literal(spec['trace'])}"
        terms = [f"{self.stamp} >= {spec['start_s'] * NS}", f"{self.stamp} < {spec['end_s'] * NS}"]
        for param, column_name in (("service", "service_name"), ("name", self.operation)):
            if param in spec:
                terms.append(f"{column_name} = {self.literal(spec[param])}")
        if "longer_ms" in spec:
            terms.append(f"{self.duration} > {spec['longer_ms'] * 1_000_000}")
        if "attribute" in spec:
            terms.append(self.attribute(*spec["attribute"]))
        predicate = " AND ".join(terms)
        if "discover" in spec:
            field = "service_name" if spec["discover"] == "service" else self.operation
            return f"SELECT DISTINCT {field} AS val FROM {self.table} WHERE {predicate} LIMIT {spec['limit']}"
        if "page" in spec:
            root = f"({self.parent} IS NULL OR {self.parent} IN ('','0000000000000000'))"
            return (f"SELECT trace_id, MAX(CASE WHEN {root} THEN service_name END) AS svc, "
                    f"MAX(CASE WHEN {root} THEN {self.operation} END) AS opname, MAX({self.end}) - MIN({self.stamp}) AS dur "
                    f"FROM {self.table} " + self.page_groups(predicate, spec["limit"]))
        return f"SELECT DISTINCT trace_id FROM {self.table} WHERE {predicate} LIMIT {spec['limit']}"

    def attributes(self, values):
        return tuple(sorted((k, attribute_text(v)) for k, v in values.items()))

    def answer(self, spec, body):
        rows = self.rows(body)
        if "discover" in spec:
            return [r[0] for r in rows]
        if "page" in spec:
            return [(tid, svc, op, int(duration) // 1_000_000) for tid, svc, op, duration in rows]
        if "trace" not in spec:
            return {trace for trace, in rows}
        return sorted((span, parent or "", name, int(start), int(end), service or "", self.attributes(attrs))
                      for span, parent, name, start, end, service, attrs in rows)


class GreptimeTraces(TraceSQL):
    table = "opentelemetry_traces"
    stamp, end, duration = 'CAST("timestamp" AS BIGINT)', "CAST(timestamp_end AS BIGINT)", "duration_nano"
    attrs = "span_attributes"

    def attribute(self, key, value, kind):
        path = literal("$[" + json.dumps(key) + "]")
        fn = dict(string="string", int="int", float="float", bool="bool")[kind]
        argument = literal(value) if kind == "string" else value
        return f"json_get_{fn}({self.attrs}, {path}) = {argument}"

    def path(self, spec):
        return "/v1/sql?sql=" + quote(self.statement(spec))

    rows = staticmethod(greptime_rows)


class ClickHouseTraces(TraceSQL):
    literal = staticmethod(ClickHouseLogs.literal)

    def attribute(self, key, value, kind):
        if kind != "string":
            value = json.loads(value)
        return f"span_attrs[{self.literal(key)}] = {self.literal(json.dumps(value, ensure_ascii=False))}"

    def attributes(self, values):
        return super().attributes({k: json.loads(v) for k, v in values.items()})

    def path(self, spec):
        return "/?query=" + quote(self.statement(spec) + " FORMAT JSONCompactEachRow")

    rows = staticmethod(clickhouse_rows)


class OpenObserveTraces(TraceSQL):
    table = '"default"'
    stamp, end = "start_time", "end_time"
    duration = "(end_time - start_time)"

    def __init__(self):
        self.fields = {}
        self.start, self.stop = 1 << 63, 0

    def register(self, spans):
        for span in spans:
            self.start = min(self.start, span["start"])
            self.stop = max(self.stop, span["end"])
            for key in span["attributes"]:
                self.fields[key] = re.sub(r"[^a-z0-9_]", "_", key.lower())

    def attribute(self, key, value, kind):
        if kind != "string":
            raise Unsupported("OpenObserve's trace ingestion stores attributes as strings")
        return f"{column(self.fields[key])} = {literal(value)}"

    def lookup(self):
        return "*"

    operation, parent = "operation_name", "reference_parent_span_id"

    def page_groups(self, predicate, limit):
        # The search API applies the request size to the outer query.
        return f"GROUP BY trace_id HAVING MAX(CASE WHEN {predicate} THEN 1 ELSE 0 END) = 1 LIMIT {limit}"

    def request(self, spec):
        statement = self.statement(spec)
        if "trace" in spec or "page" in spec:
            return openobserve_query(statement, self.start, self.stop, spec.get("limit", 1_000_000), "traces")
        return openobserve_query(statement, spec["start_s"] * NS, spec["end_s"] * NS, spec["limit"], "traces")

    def answer(self, spec, body):
        rows = openobserve_rows(body)
        if "discover" in spec:
            return [r["val"] for r in rows]
        if "page" in spec:
            return [(r["trace_id"], r.get("svc"), r.get("opname"), int(r["dur"]) // 1_000_000) for r in rows]
        if "trace" not in spec:
            return {row["trace_id"] for row in rows}
        return sorted((row["span_id"], row.get("reference_parent_span_id") or "", row["operation_name"],
                       row["start_time"], row["end_time"], row.get("service_name") or "",
                       tuple(sorted((key, row[column_name]) for key, column_name in self.fields.items()
                                    if row.get(column_name) is not None))) for row in rows)
