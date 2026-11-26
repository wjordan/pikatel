"""Traces workload: OTLP in, trace lookups and searches out."""
import json
import random
from collections import defaultdict

from . import corpus, dialects, wire
from .workload import Query, Run, draws

VERIFY_TRACES = 20
REQUEST_BYTES = 4 << 20
REQUEST_SPANS = 2000
NS = 1_000_000_000
LIVE = ('trace_by_id', 'search_attribute')  # classes also asked before the store settles


def identity(span):
    return (span["span"], span["parent"], span["name"], span["start"], span["end"], span["service"],
            tuple(sorted(span["attributes"].items())))


def _ambiguous(spans):
    """Traces that reuse a span id. A span is identified by trace and span id, as in
    Tempo, so which copy survives is not defined; such traces are left out of answers."""
    seen, repeated = set(), set()
    for span in spans:
        key = (span["trace"], span["span"])
        if key in seen:
            repeated.add(span["trace"])
        seen.add(key)
    return frozenset(repeated)


def _batches(line):
    """A corpus request as the requests an exporter would send: a large one is split
    into batches of spans, each keeping its resource and scope."""
    if len(line) <= REQUEST_BYTES:
        return [line]
    out, batch, count = [], [], 0
    for resource_spans in json.loads(line)["resourceSpans"]:
        for scope_spans in resource_spans["scopeSpans"]:
            spans, i = scope_spans["spans"], 0
            while i < len(spans):
                part = spans[i:i + REQUEST_SPANS - count]
                i += len(part)
                batch.append(dict(resource_spans, scopeSpans=[dict(scope_spans, spans=part)]))
                count += len(part)
                if count >= REQUEST_SPANS:
                    out.append(json.dumps({"resourceSpans": batch}).encode())
                    batch, count = [], 0
    if batch:
        out.append(json.dumps({"resourceSpans": batch}).encode())
    return out


def build_queries(spans, seed, corpus_id):
    """[(class name, [Query])] with answers derived from the spans."""
    ambiguous = _ambiguous(spans)
    whole = dict(start_s=min(s["start"] for s in spans) // NS - 1, end_s=max(s["end"] for s in spans) // NS + 1,
                 limit=len({s["trace"] for s in spans}) + 1000)
    spans = [s for s in spans if s["trace"] not in ambiguous]
    by_trace = defaultdict(list)
    for span in spans:
        by_trace[span["trace"]].append(span)
    ids = sorted(by_trace)
    durations = sorted(s["end"] - s["start"] for s in spans)
    plain = [(s, k, v) for s in spans[::max(1, len(spans) // 5000)]
             for k, v in sorted(s["attributes"].items()) if v and v.isascii() and '"' not in v and "\\" not in v]
    values = {v for s in spans for v in s["attributes"].values() if v}

    def search(terms, test):
        want = {s["trace"] for s in spans if test(s)}

        def check(got):
            got = got - ambiguous
            return got == want, f"{len(got)} traces, expected {len(want)}", len(got)
        return Query(dict(whole, **terms), check)

    def slower_than(r, pool):
        """A whole-millisecond duration that the slowest few of `pool` exceed."""
        return max(1, pool[len(pool) * r.choice((980, 990, 995, 999)) // 1000] // 1_000_000)

    def trace_by_id(r):
        trace = r.choice(ids)
        want = sorted(identity(s) for s in by_trace[trace])
        return Query(dict(trace=trace), lambda got: (got == want, f"{len(got)} spans, expected {len(want)}", len(got)))

    def service_and_name(r):
        span = r.choice(spans)
        service, name = span["service"], span["name"]
        return search(dict(service=service, name=name), lambda s: s["service"] == service and s["name"] == name)

    def span_attribute(r):
        if not plain:
            return None
        span, key, value = r.choice(plain)
        kind = span["types"][key]  # TraceQL compares typed values: an int attribute never equals a string
        return search(dict(attribute=(key, value, kind)),
                      lambda s: s["attributes"].get(key) == value and s["types"][key] == kind)

    def duration(r):
        ms = slower_than(r, durations)
        return search(dict(longer_ms=ms), lambda s: s["end"] - s["start"] > ms * 1_000_000)

    def slow_in_service(r):
        service = r.choice(spans)["service"]
        ms = slower_than(r, sorted(s["end"] - s["start"] for s in spans if s["service"] == service))
        return search(dict(service=service, longer_ms=ms),
                      lambda s: s["service"] == service and s["end"] - s["start"] > ms * 1_000_000)

    def miss(r):
        if not plain:
            return None
        _, key, value = r.choice(plain)
        absent = value + "-absent"
        return None if absent in values else search(dict(attribute=(key, absent, "string")), lambda s: False)

    classes = [("trace_by_id", trace_by_id), ("search_attribute", service_and_name), ("search_span_attribute", span_attribute),
               ("search_duration", duration), ("search_slow_service", slow_in_service), ("miss", miss)]
    return [(name, queries) for name, queries in ((name, draws(seed, corpus_id, name, build)) for name, build in classes)
            if queries]


def run(engine, store, manifest, seed):
    requests = [json.loads(batch) for line in corpus.trace_requests(manifest) for batch in _batches(line)]
    spans = [span for request in requests for span in corpus.otlp_spans(request)]
    run = Run(engine, store)

    # every trace is listed, and a sample matches span for span
    ambiguous = _ambiguous(spans)
    by_trace = defaultdict(list)
    for span in spans:
        by_trace[span["trace"]].append(span)
    ids = set(by_trace)
    clear = sorted(ids - ambiguous)
    sample = random.Random(f"{seed}:{manifest['id']}:verify").sample(clear, min(VERIFY_TRACES, len(clear)))
    dialect = engine.dialects["traces"]
    listing = dict(start_s=min(s["start"] for s in spans) // NS - 1, end_s=max(s["end"] for s in spans) // NS + 1,
                   limit=len(ids) + 1000)

    def read_back():
        status, body, seconds = engine.request(*dialects.request(dialect, listing))
        got = [dialect.answer(listing, body)] if status == 200 else []
        for trace in sample:
            if status != 200:
                break
            status, body, took = engine.request(*dialects.request(dialect, {"trace": trace}))
            seconds += took
            if status == 200:
                got.append(dialect.answer({"trace": trace}, body))
        return status, got, seconds

    def check(got):
        matched = sum(1 for trace, found in zip(sample, got[1:]) if found == sorted(identity(s) for s in by_trace[trace]))
        return got[0] == ids and matched == len(sample), (
            f"all {len(ids)} traces listed: {got[0] == ids}, {matched} of {len(sample)} sampled traces match")

    classes = build_queries(spans, seed, manifest["id"])
    run.lifecycle("traces", [engine.trace_batch(request) for request in requests], wire.PROTOBUF, read_back, check,
                  live=[c for c in classes if c[0] in LIVE])
    run.phases["settle"]["ambiguous_traces"] = len(ambiguous)
    run.queries("traces", classes)
    engine.stop()
    return run.phases
