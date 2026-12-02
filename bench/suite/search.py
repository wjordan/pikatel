"""Search APIs for the suite's document and span queries."""
import json
import time
from collections import defaultdict

from .dialects import NS, Unsupported, _rfc3339
from .sql import attribute_text, openobserve_field

JSON = {"Content-Type": "application/json"}


def term(field, value):
    return {"term": {field: value}}


def range_of(field, **bounds):
    return {"range": {field: bounds}}


def wildcard(value):
    escaped = "".join("\\" + char if char in "\\*?" else char for char in value)
    return {"wildcard": {"message": "*" + escaped + "*"}}


class ElasticsearchLogs:
    def request(self, spec):
        counts = "step_s" in spec
        if counts:
            bounds = dict(gt=(spec["start_s"] - spec["range_s"]) * NS, lte=spec["end_s"] * NS)
        else:
            bounds = dict(gte=spec["start"], lt=spec["end"])
        filters = [range_of("ts", **bounds)]
        filters.extend(term("labels." + k, v) for k, v in (spec.get("labels") or {}).items())
        filters.extend(wildcard(needle) for needle in spec.get("contains", ()))
        if spec.get("any_of"):
            filters.append({"bool": {"should": [wildcard(v) for v in spec["any_of"]], "minimum_should_match": 1}})
        if spec.get("field"):
            key, value = spec["field"]
            filters.append(term("fields." + openobserve_field(key), value))
        query = {"query": {"bool": {"filter": filters}}, "track_total_hits": False}
        if counts:
            step = spec["step_s"]
            group = "fields." + openobserve_field(spec["by"]) if spec.get("by_field") else "labels." + spec["by"]
            query.update(size=0, runtime_mappings={"bucket_end": {"type": "long", "script": {
                "source": "emit(((doc['ts'].value - 1) / params.width + 1) * params.step)",
                "params": {"width": step * NS, "step": step}}}},
                aggs={"counts": {"composite": {"size": 100000, "sources": [
                    {"group": {"terms": {"field": group, "missing_bucket": True}}},
                    {"end": {"terms": {"field": "bucket_end"}}}]}}})
        else:
            query.update(size=spec["limit"], _source=["ts", "message"],
                         sort=[{"ts": "desc" if spec.get("backward") else "asc"}])
        return "POST", "/logs/_search", json.dumps(query), JSON

    def answer(self, spec, body):
        data = json.loads(body)
        if data.get("timed_out") or data["_shards"]["failed"]:
            raise ValueError("partial Elasticsearch response")
        if "step_s" in spec:
            return {(row["key"]["group"] or "", row["key"]["end"]): row["doc_count"]
                    for row in data["aggregations"]["counts"]["buckets"]}
        return [(row["_source"]["ts"], row["_source"]["message"]) for row in data["hits"]["hits"]]


class QuickwitTraces:
    def request(self, spec):
        if "longer_ms" in spec:
            raise Unsupported("Quickwit's trace index rounds span duration to milliseconds")
        if "trace" in spec:
            filters = [term("trace_id", spec["trace"])]
        else:
            filters = [range_of("span_start_timestamp_nanos", gte=_rfc3339(spec["start_s"] * NS),
                                lt=_rfc3339(spec["end_s"] * NS))]
            filters.extend(term(field, spec[key]) for key, field in (("service", "service_name"), ("name", "span_name"))
                           if key in spec)
            if "attribute" in spec:
                key, value, kind = spec["attribute"]
                filters.append(term("span_attributes." + key, value if kind == "string" else json.loads(value)))
        path = "/api/v1/_elastic/otel-traces-v0_9/_search"
        query = {"query": {"bool": {"filter": filters}}, "size": 10000}
        if "discover" in spec:
            field = "service_name" if spec["discover"] == "service" else "span_name"
            query.update(size=0, aggs={"values": {"terms": {"field": field, "size": spec["limit"]}}})
            return "POST", path, json.dumps(query), JSON
        if "page" in spec:
            query.update(size=64, _source=["trace_id"])
            return "POST", path + "?scroll=1m", json.dumps(query), JSON
        return "POST", path + "?scroll=30s", json.dumps(query), JSON

    def execute(self, send, spec, args):
        if "page" not in spec:
            return send(*args)
        # Search for enough distinct IDs, then fetch their full traces in one batch.
        # Count scrolling, transfer and client-side assembly in first-page latency.
        began = time.perf_counter()
        groups = defaultdict(list)
        limit = spec["limit"]
        def hits(args, hydrate):
            seen = 0
            while True:
                status, body, _ = send(*args)
                if status != 200:
                    return status, body
                data = json.loads(body)
                if data.get("timed_out") or data["_shards"]["failed"]:
                    return 502, b"partial Quickwit page"
                batch = data["hits"]["hits"]
                for hit in batch:
                    row = hit["_source"]
                    bucket = groups[row["trace_id"]]
                    if hydrate:
                        bucket.append(row)
                    elif len(groups) == limit:
                        return 200, b""
                seen += len(batch)
                if seen >= data["hits"]["total"]["value"]:
                    return 200, b""
                if not batch or not data.get("_scroll_id"):
                    return 502, b"incomplete Quickwit page"
                args = "POST", "/api/v1/_elastic/_search/scroll", json.dumps({"scroll_id": data["_scroll_id"], "scroll": "1m"}), JSON

        status, body = hits(args, False)
        if status == 200 and groups:
            terms = [term("trace_id", tid) for tid in groups]
            query = {"size": 1000, "query": {"bool": {"should": terms, "minimum_should_match": 1}},
                     "_source": ["trace_id", "parent_span_id", "service_name", "span_name",
                                 "span_start_timestamp_nanos", "span_end_timestamp_nanos"]}
            status, body = hits(("POST", args[1], json.dumps(query), JSON), True)
        if status == 200:
            rows = []
            for tid, spans in groups.items():
                roots = [s for s in spans if not (s.get("parent_span_id") or "").strip("0")]
                if len(roots) != 1:
                    return 502, b"missing or ambiguous trace root", time.perf_counter() - began
                duration = max(s["span_end_timestamp_nanos"] for s in spans) - min(s["span_start_timestamp_nanos"] for s in spans)
                rows.append((tid, roots[0]["service_name"], roots[0]["span_name"], duration // 1_000_000))
            body = json.dumps(rows).encode()
        return status, body, time.perf_counter() - began

    def answer(self, spec, body):
        if "page" in spec:
            return json.loads(body)
        data = json.loads(body)
        if data.get("timed_out") or data["_shards"]["failed"]:
            raise ValueError("partial Quickwit response")
        if "discover" in spec:
            return [r["key"] for r in data["aggregations"]["values"]["buckets"]]
        rows = [row["_source"] for row in data["hits"]["hits"]]
        if "trace" not in spec:
            return {r["trace_id"] for r in rows}
        return sorted((r["span_id"], r.get("parent_span_id") or "", r["span_name"], r["span_start_timestamp_nanos"],
                       r["span_end_timestamp_nanos"], r["service_name"],
                       tuple(sorted((k, attribute_text(v)) for k, v in r.get("span_attributes", {}).items()))) for r in rows)
