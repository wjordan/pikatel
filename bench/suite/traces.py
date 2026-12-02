"""Traces workload: OTLP in, trace lookups and searches out."""
import json
import random
from collections import defaultdict, deque

from . import corpus, dialects, wire
from .workload import Query, Run, draws

PAGE_SIZE = 20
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


def _clean_windows(bounds, invalid, page=False):
    """Time windows between ambiguous traces. Cut only in gaps between whole traces."""
    components = []
    for trace, (start, end) in sorted(bounds.items(), key=lambda item: item[1]):
        lo, hi = start // NS, end // NS + 1
        if components and lo <= components[-1][1]:
            components[-1][1] = max(hi, components[-1][1])
            components[-1][2].add(trace)
        else:
            components.append([lo, hi, {trace}])
    run, members = deque(), set()
    for component in components:
        lo, hi, ids = component
        if ids & invalid:
            if run and not page:
                yield run[0][0], run[-1][1], members
            run.clear()
            members = set()
            continue
        run.append(component)
        members.update(ids)
        if page and len(members) > PAGE_SIZE:
            while len(members) - len(run[0][2]) > PAGE_SIZE:
                members.difference_update(run.popleft()[2])
            yield run[0][0], hi, members.copy()
    if run and not page:
        yield run[0][0], run[-1][1], members


def _discovery_and_pages(spans, seed, corpus_id, ambiguous, whole):
    rng = random.Random(f"{seed}:{corpus_id}:trace_browsing")
    by_trace, by_service = defaultdict(list), defaultdict(set)
    for s in spans:
        by_trace[s["trace"]].append(s)
        by_service[s["service"]].add(s["trace"])
    bounds, summaries = {}, {}
    for tid, rows in by_trace.items():
        start, end = min(s["start"] for s in rows), max(s["end"] for s in rows)
        bounds[tid] = start, end
        roots = [s for s in rows if not s["parent"].strip("0")]
        if len(roots) == 1 and tid not in ambiguous:
            root = roots[0]
            summaries[tid] = (root["service"], root["name"], (end - start) // 1_000_000)
    invalid = by_trace.keys() - summaries.keys()
    lo, hi = whole["start_s"], whole["end_s"]
    choices = [(dict(start_s=lo, end_s=hi, service=svc), ids) for svc, ids in sorted(by_service.items())
               if len(ids) > PAGE_SIZE and not (ids & invalid)]
    rng.shuffle(choices)
    used = set()
    for sliding in (False, True):
        if len(choices) >= 4:
            break
        windows = [(a, b, ids) for a, b, ids in _clean_windows(bounds, invalid, page=sliding)
                   if len(ids) > PAGE_SIZE and (a, b) not in used]
        rng.shuffle(windows)
        choices.extend((dict(start_s=a, end_s=b), ids) for a, b, ids in windows)
        used.update((a, b) for a, b, _ in windows)

    if len(choices) < 4:
        # An incomplete trace can overlap every time window in a busy slice.
        operations = defaultdict(set)
        for s in spans:
            operations[s["service"], s["name"]].add(s["trace"])
        filters = [(dict(start_s=lo, end_s=hi, service=svc, name=name), ids)
                   for (svc, name), ids in sorted(operations.items())
                   if PAGE_SIZE < len(ids) < len(by_service[svc]) and not (ids & invalid)]
        rng.shuffle(filters)
        choices.extend(filters)

    def page(spec, ids):
        def check(rows):
            unique = {tid for tid, *_ in rows}
            if len(rows) != PAGE_SIZE or len(unique) != PAGE_SIZE:
                return False, f"{len(rows)} hits, {len(unique)} distinct, expected {PAGE_SIZE}", len(rows)
            for tid, service, name, duration in rows:
                if tid not in ids:
                    return False, f"trace {tid} does not match the page filter", len(rows)
                if (service, name, duration) != summaries[tid]:
                    return False, f"{tid}: got {(service, name, duration)}, expected {summaries[tid]}", len(rows)
            return True, f"{PAGE_SIZE} matching trace summaries", len(rows)
        return Query(dict(spec, page=True, limit=PAGE_SIZE), check)

    classes = []
    if len(choices) >= 4:
        classes.append(("search_page", [page(spec, ids) for spec, ids in choices[:4]]))

    # Conflicting versions of a span ID can carry different resource and operation names.
    if ambiguous:
        windows = _clean_windows(bounds, ambiguous)
        best = max(windows, key=lambda w: sum(len(by_trace[t]) for t in w[2]), default=None)
        if best is None:
            return classes
        lo, hi, ids = best
        spans = [s for s in spans if s["trace"] in ids]

    def discovery(field, a, b, service=None):
        values = {s[field] for s in spans if a * NS <= s["start"] < b * NS and (service is None or s["service"] == service)}
        spec = dict(start_s=a, end_s=b, discover=field, limit=10_000)
        if service is not None:
            spec["service"] = service
        def check(rows):
            ok = len(rows) == len(values) and set(rows) == values
            return ok, f"{len(rows)} values, expected {len(values)}; {len(values.difference(rows))} missing", len(rows)
        return Query(spec, check)

    # Browse services, all operations, then drill into one service and a shorter incident window.
    services = sorted({s["service"] for s in spans}, key=lambda svc: (-len(by_service[svc]), svc))[:8]
    service, other = rng.choice(services), rng.choice(services)
    times = sorted(s["start"] // NS for s in spans if s["service"] == other)
    a, b = times[len(times) // 4], times[3 * len(times) // 4] + 1
    discover = [discovery("service", lo, hi), discovery("name", lo, hi),
                discovery("name", lo, hi, service), discovery("name", a, b, other)]
    if max(len({s[field] for s in spans}) for field in ("name", "service")) <= 10_000:
        classes.append(("trace_discovery", discover))
    return classes


def build_queries(spans, seed, corpus_id):
    """[(class name, [Query])] with answers derived from the spans."""
    ambiguous = _ambiguous(spans)
    whole = dict(start_s=min(s["start"] for s in spans) // NS - 1, end_s=max(s["end"] for s in spans) // NS + 1,
                 limit=len({s["trace"] for s in spans}) + 1000)
    browsing = _discovery_and_pages(spans, seed, corpus_id, ambiguous, whole)
    spans = [s for s in spans if s["trace"] not in ambiguous]
    if not spans:
        return browsing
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
            if queries] + browsing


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
