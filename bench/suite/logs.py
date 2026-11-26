"""Logs workload: Loki push in, and the queries people run from a log explorer and from
dashboards. Answers are computed here from the corpus rows; nothing is taken from the engine.
"""
import hashlib
import math
import random
import re
import time
from collections import Counter, defaultdict

from . import corpus, dialects, wire
from .workload import STREAM_S, Query, Run, draws, paced as cut

NS = 1_000_000_000
BATCH_BYTES = 1 << 20  # what a log shipper sends at a time
NEWEST = 100
VERIFY_SLICE_BYTES = 32 << 20
SAMPLE_ROWS = 5_000

LIVE = ('newest', 'term')  # classes also asked before the store settles
STREAM_LEAD_S = 30  # from stamping a streamed corpus to its first second: the engine starts and bodies are built
IDENTIFIER_SHARE = 0.02  # most of the rows one identifier is in; the commonest word asked for is in as many


def _hash_rows(h, pairs):
    for ts, line in sorted(pairs):
        h.update(f"{ts}\t{line}\n".encode())


def _text(value):
    if value is None:
        return ""
    return str(value).lower() if isinstance(value, bool) else str(value)


def _exact(spec, expected):
    """A query answered by exactly the (timestamp, line) multiset `expected`."""
    want = Counter(expected)

    def check(got):
        return Counter(got) == want, f"{len(got)} rows, expected {len(expected)}", len(got)
    return Query(dict(spec, limit=len(expected) + 1000), check)


def _newest(spec, matching):
    """The newest `NEWEST` of `matching`, newest first. Rows sharing the oldest timestamp
    returned are interchangeable, so times must be equal and every row must be a match."""
    times = sorted((ts for ts, _ in matching), reverse=True)[:NEWEST]
    pool = Counter(matching)

    def check(got):
        ok = sorted((t for t, _ in got), reverse=True) == times and not (Counter(got) - pool)
        return ok, f"{len(got)} rows, expected the newest {len(times)}", len(got)
    return Query(dict(spec, limit=NEWEST, backward=True), check)


def _counts(spec, expected):
    def check(got):
        wrong = sum(1 for k in got.keys() | expected.keys() if got.get(k) != expected.get(k))
        return wrong == 0, f"{len(got)} cells, {wrong} differ from {len(expected)} expected", len(got)
    return Query(spec, check)


def build_queries(rows, spec, seed, corpus_id):
    """[(class name, [Query])] for one corpus and seed, with source-derived answers."""
    label_names = sorted(rows[0][1])
    everything = {"labels": None, "any_label": label_names[0]}
    lo, hi = min(r[0] for r in rows), max(r[0] for r in rows)
    start, end = lo - NS // 2, hi + NS // 2  # off the whole-second grid: no boundary ties
    start_s, span_s = lo // NS, hi // NS - lo // NS
    whole = dict(everything, start=start, end=end)

    pairs = [(ts, line) for ts, _, line, _ in rows]
    streams = defaultdict(list)
    for ts, labels, line, _ in rows:
        streams[tuple(sorted(labels.items()))].append((ts, line))

    # Needles are words of a sample of lines, placed by how often they occur in it.
    sample = random.Random(f"{seed}:{corpus_id}:sample").sample(rows, min(SAMPLE_ROWS, len(rows)))
    frequency = Counter(w for row in sample for w in re.findall(r"[A-Za-z]{6,}", row[2]))
    words = sorted(frequency)

    def needle(r, share, inside=False):
        """A word (or the inside of one) found in about `share` of rows."""
        target = max(1.0, share * len(sample))
        near = [w for w in words if target / 3 <= frequency[w] <= target * 3]
        word = r.choice(near or sorted(words, key=lambda w: (abs(math.log(frequency[w] / target)), w))[:8])
        return word[1:-1] if inside else word

    def window(r):
        """Half of the corpus's time span, at a random place."""
        width = (span_s // 2 + 1) * NS
        begin = (lo + r.randrange(max(1, hi - lo - width + NS))) // NS * NS - NS // 2
        return begin, begin + width

    def matching(words, begin=start, stop=end):
        """Rows in the window whose line has one of `words`."""
        if len(words) == 1:
            return [(ts, line) for ts, line in pairs if words[0] in line and begin <= ts < stop]
        return [(ts, line) for ts, line in pairs if begin <= ts < stop and any(word in line for word in words)]

    def stream_of(r):
        return r.choice(rows)[1]

    def in_stream(labels, begin=start, stop=end):
        return [(ts, line) for ts, line in streams[tuple(sorted(labels.items()))] if begin <= ts < stop]

    def buckets(r, selected, label):
        """Counts of (label value of a row, row) pairs per step, as LogQL counts them: the
        rows in (t - step, t] at each step t. Steps are multiples of the step length,
        where Loki puts them whatever start is asked for."""
        step_s = max(1, math.ceil(span_s / r.randrange(8, 25)))
        cells = Counter()
        for ts, value in selected:
            cells[(value, -(-ts // (step_s * NS)) * step_s)] += 1
        times = [t for _, t in cells]
        return dict(by=label, start_s=min(times), end_s=max(times), step_s=step_s, range_s=step_s), dict(cells)

    def newest(r):
        labels = stream_of(r)
        return _newest(dict(labels=labels, start=start, end=end), in_stream(labels))

    def time_window(r):
        labels = stream_of(r)
        width = max(NS, (hi - lo) // 50)
        begin = r.randrange(lo, max(lo + 1, hi - width)) // NS * NS + NS // 2
        return _exact(dict(labels=labels, start=begin, end=begin + width), in_stream(labels, begin, begin + width))

    def term_newest(r):
        word = needle(r, 0.02)
        return _newest(dict(whole, contains=[word]), matching([word]))

    def term(r, inside=False):
        word, (begin, stop) = needle(r, 0.001, inside), window(r)
        return _exact(dict(everything, contains=[word], start=begin, end=stop), matching([word], begin, stop))

    def miss(r):
        for _ in range(100):
            word = r.choice(words)[::-1] + r.choice(words)[:3]
            if not any(word in row[2] for row in rows):
                return _exact(dict(whole, contains=[word]), [])

    def any_of(r):
        pair, (begin, stop) = sorted({needle(r, 0.0005), needle(r, 0.0005)}), window(r)
        return _exact(dict(everything, any_of=pair, start=begin, end=stop), matching(pair, begin, stop))

    def identifier(r):
        """A lookup of one thing. A draw found in more than `IDENTIFIER_SHARE` of rows is a
        constant or one dominant source, not an identifier, and is drawn again."""
        field = spec.get("identifier")
        if field:  # one value of a high-cardinality field
            value = next(v for v in (r.choice(rows)[3][field] for _ in range(1000)) if isinstance(v, str) and v)
            query, found = dict(whole, field=(field, value)), [(ts, line) for ts, _, line, fields in rows if fields[field] == value]
        else:
            tokens = [t for t in re.findall(r"[A-Za-z0-9_-]{8,}", r.choice(rows)[2]) if any(c.isdigit() for c in t)]
            if not tokens:
                return identifier(r)
            token = r.choice(tokens)
            query, found = dict(whole, contains=[token]), matching([token])
        return _exact(query, found) if len(found) <= max(1, IDENTIFIER_SHARE * len(rows)) else None

    def count_over_time(r):
        label = r.choice(label_names)
        return _counts(*_merge(everything, buckets(r, ((ts, labels[label]) for ts, labels, _, _ in rows), label)))

    def filtered_count(r):
        word, label = needle(r, 0.01), r.choice(label_names)
        selected = [(ts, labels[label]) for ts, labels, line, _ in rows if word in line]
        if not selected:
            return filtered_count(r)
        return _counts(*_merge(dict(everything, contains=[word]), buckets(r, selected, label)))

    def instant(r, base, selected, label, by_field=False):
        """One count per group over a late part of the corpus, asked at the last multiple
        of its length that the corpus reaches."""
        range_s = int((span_s + 1) / r.choice((2, 3, 4, 6))) + 1
        at = hi // (range_s * NS) * range_s
        cells = Counter((value, at) for ts, value in selected if (at - range_s) * NS < ts <= at * NS)
        return _counts(dict(base, by=label, by_field=by_field, start_s=at, end_s=at, step_s=range_s, range_s=range_s),
                       dict(cells))

    def group_low(r):
        label = r.choice(label_names)
        return instant(r, everything, ((ts, labels[label]) for ts, labels, _, _ in rows), label)

    def group_high(r):
        field = spec.get("group")
        if not field:
            return None
        labels = stream_of(r)
        selected = [(ts, _text(fields[field])) for ts, row_labels, _, fields in rows if row_labels == labels]
        return instant(r, dict(labels=labels), selected, field, by_field=True)

    classes = [("newest", newest), ("time_window", time_window), ("term_newest", term_newest), ("term", term),
               ("substring", lambda r: term(r, inside=True)), ("miss", miss), ("any_of", any_of),
               ("identifier", identifier), ("count_over_time", count_over_time), ("filtered_count", filtered_count),
               ("group_low", group_low), ("group_high", group_high)]
    return [(name, queries) for name, queries in ((name, draws(seed, corpus_id, name, build)) for name, build in classes)
            if queries]


def _merge(base, pair):
    spec, expected = pair
    return dict(base, **spec), expected


def restamped(rows, begin, seconds):
    """`rows` in time order, their times scaled to span `seconds` from `begin` (ns)."""
    first, span = rows[0][0], max(rows[-1][0] - rows[0][0], 1)
    return [(begin + (ts - first) * seconds * NS // span, *rest) for ts, *rest in rows]


def seconds_of(rows, begin, seconds):
    """`rows` in time order cut into the `seconds` whole seconds after `begin`: the rows
    stamped within each, the last second taking those on its far edge."""
    at = 0
    for second in range(1, seconds + 1):
        edge, start = begin + second * NS, at
        while at < len(rows) and (rows[at][0] < edge or second == seconds):
            at += 1
        yield edge, rows[start:at]


def run(engine, store, manifest, seed, paced=False, stream=False):
    """Runs the workload; returns {phase name: {metrics..., checks, status}}. `paced` is
    the write path of a running server: rows arrive in time order, flushed and maintained
    on their own clock, and no query class is asked of the settled store. `stream` is
    that path on the wall clock, for any engine: the corpus restamped to span `STREAM_S`
    from now, each second's rows sent as it passes."""
    rows = list(corpus.log_rows(manifest))
    run = Run(engine, store)
    if stream:
        engine.stream = True
        begin = time.time_ns() + STREAM_LEAD_S * NS
        rows = restamped(sorted(rows, key=lambda r: r[0]), begin, STREAM_S)

    # Engines differ on rows equal in stream, timestamp and line (one keeps all, one
    # some, one none), so each is sent once and no answer turns on it.
    seen, distinct = set(), []
    for row in rows:
        key = (row[0], tuple(sorted(row[1].items())), row[2])
        if key not in seen:
            seen.add(key)
            distinct.append(row)
    duplicates, rows = len(rows) - len(distinct), distinct
    del seen
    classes = [] if stream else build_queries(rows, manifest["rows"], seed, manifest["id"])

    def batches(rows):
        """Push bodies of a shipper's size, each grouped by stream."""
        bodies, batch, size = [], [], 0
        for row in rows:
            batch.append(row)
            size += len(row[2])
            if size >= BATCH_BYTES:
                bodies.append(engine.log_batch(batch))
                batch, size = [], 0
        return bodies + ([engine.log_batch(batch)] if batch else [])

    bodies, parts = [], {}
    if stream:
        pass  # built a second at a time while the corpus is sent
    elif paced:
        for part, raw, maintain in cut(sorted(rows, key=lambda r: r[0]), lambda r: len(r[2])):
            bodies += batches(part)
            parts[len(bodies)] = raw, maintain
        parts.popitem()  # the newest rows stay in memory
    else:
        bodies = batches(rows)

    # Everything is read back in bounded time slices that meet between row timestamps.
    cuts, size, last = [min(r[0] for r in rows) - 1], 0, None
    for ts, _, line, _ in sorted(rows, key=lambda r: r[0]):
        if size >= VERIFY_SLICE_BYTES and ts - last >= 2:
            cuts.append(last + 1)
            size = 0
        size += len(line)
        last = ts
    cuts.append(last + 1)
    dialect = engine.dialects["logs"]
    slices = [dict(labels=None, any_label=sorted(rows[0][1])[0], start=a, end=b, limit=len(rows) + 1000)
              for a, b in zip(cuts, cuts[1:])]
    want = hashlib.sha256()
    _hash_rows(want, ((ts, line) for ts, _, line, _ in rows))
    expected = want.digest(), len(rows)

    def read_back():
        digest, count, seconds = hashlib.sha256(), 0, 0.0
        for piece in slices:
            status, body, took = engine.request(*dialects.request(dialect, piece))
            seconds += took
            if status != 200:
                return status, (digest.digest(), count), seconds
            found = dialect.answer(piece, body)
            count += len(found)
            _hash_rows(digest, found)
        return 200, (digest.digest(), count), seconds

    if stream:
        run.stream("logs", ((edge / NS, batches(part)) for edge, part in seconds_of(rows, begin, STREAM_S)), wire.PROTOBUF)
    else:
        run.ingest("logs", bodies, wire.PROTOBUF, parts)
    del bodies, rows, distinct
    run.after_ingest("logs", read_back, lambda got: (got == expected, f"{got[1]} of {expected[1]} rows in {len(slices)} slices"),
                     live=[c for c in classes if c[0] in LIVE])
    run.phases["settle"]["duplicate_rows"] = duplicates
    if not paced and not stream:
        run.queries("logs", classes)
    engine.stop()
    return run.phases
