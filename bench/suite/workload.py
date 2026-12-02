"""Shared phase bookkeeping for signal workloads."""
import os
import random
import time

from .dialects import Unsupported, request

PARTS = 4  # the corpus goes in as this many parts, each but the last flushed to the store
FLUSH_S, MAINTAIN_S = 120, 60  # how often a running server flushes and maintains: pikatel's defaults on a bucket
STREAM_S = int(os.environ.get("BENCH_STREAM_S", 600))  # wall-clock seconds a streamed corpus takes; shorter only to try one out
DRAWS = 4  # parameter draws per query class: one asked cold, the rest of the warm process
MEMORY_LIMIT = 512 << 20  # peak RSS a phase may reach


class Query:
    """One query as an engine-neutral spec (see dialects.py) and the check of its
    canonical answer: `check(answer)` returns (ok, detail, rows)."""

    def __init__(self, spec, check):
        self.spec, self.check = spec, check


def draws(seed, corpus_id, name, build):
    """Up to `DRAWS` queries of one class, each from its own generator, distinct where the
    data allows. `build(rng)` returns a Query, or None when that draw found no such query."""
    out, seen = [], set()
    for attempt in range(DRAWS * 8):
        query = build(random.Random(f"{seed}:{corpus_id}:{name}:{attempt}"))
        if query is None:
            continue
        if repr(query.spec) not in seen or attempt >= DRAWS * 7:
            seen.add(repr(query.spec))
            out.append(query)
        if len(out) == DRAWS:
            break
    return out


def paced(rows, size):
    """`rows`, in time order with the time in nanoseconds first, cut where a server
    flushing every `FLUSH_S` cuts them: [(rows, raw bytes so far, maintain)]. `maintain`
    is the time on the rows' clock of the maintenance pass due after that part, or None."""
    step, parts, part, raw = FLUSH_S * 10**9, [], [], 0
    edge = rows[0][0] + step
    due = rows[0][0] + MAINTAIN_S * 10**9
    for row in rows:
        if row[0] >= edge:
            parts.append((part, raw, edge if edge >= due else None))
            if edge >= due:
                due = edge + MAINTAIN_S * 10**9
            part = []
            edge += ((row[0] - edge) // step + 1) * step  # a span without rows flushes nothing
        part.append(row)
        raw += size(row)
    return parts + [(part, raw, None)]


class Run:
    """Collects {phase name: {metrics..., checks, status}} for one benchmark run."""

    def __init__(self, engine, store):
        self.engine, self.store, self.phases = engine, store, {}

    def measure(self, action, cold=False):
        """Runs `action` (returning (status, body, seconds)) under the instruments. `cold`
        runs it on a fresh process with no local state and counts time and store traffic
        from that process's spawn, so work done at start is part of the first answer."""
        started = 0.0
        timing = {}
        if cold:
            self.engine.wipe()
        self.store.reset()
        if cold:
            began = time.perf_counter()
            self.engine.start()
            started = time.perf_counter() - began
            timing = dict(startup_s=started, startup_read_s=min(started, self.store.read_time()))
        with self.engine.phase() as phase:
            status, body, seconds = action()
        if cold:
            timing["request_s"] = seconds
        return dict(phase.metrics, **self.store.snapshot(), **timing, wall_s=started + seconds), status, body

    def phase(self, name, metrics, checks):
        peak, limit = metrics.get("peak_rss_bytes", 0), self.engine.memory_limit
        if limit is not None:
            checks = checks + [{"name": "memory", "ok": peak <= limit,
                                "detail": f"peak RSS {peak >> 20} MiB, limit {limit >> 20}"}]
        status = "ok" if all(c["ok"] for c in checks) else "void"
        self.phases[name] = dict(metrics, checks=checks, status=status)

    def cold_start(self):
        """A fresh process with no local state: only what was stored survives."""
        self.engine.wipe()
        self.engine.start()

    def ingest(self, signal, bodies, headers, parts=None):
        """Pushes `bodies` in order over one connection, flushing after each part but the
        last, so the store holds several objects and the newest rows are still unflushed.
        `parts` is {bodies pushed when a part ends: (raw bytes pushed, maintain)} as `paced`
        cuts them, and maintenance runs where one is due; without it there are `PARTS`
        equal parts and no maintenance. `live_density` is the bucket after each
        maintenance pass over the raw bytes pushed by then: what is stored while data
        is still arriving."""
        parts = parts or dict.fromkeys((len(bodies) * part // PARTS for part in range(1, PARTS)), (0, None))
        live = [0, 0, 0]  # bucket bytes after each maintenance pass, raw bytes pushed by then, passes

        def push():
            seconds = 0.0
            for done, body in enumerate(bodies, 1):
                status, reply, took = self.engine.push(signal, body, headers, flush=done in parts)
                seconds += took
                if status not in (200, 204):
                    return status, reply, seconds
                raw, now = parts.get(done, (0, None))
                if now is not None:
                    began = time.perf_counter()
                    self.engine.maintain(now)
                    seconds += time.perf_counter() - began
                    live[:] = live[0] + self.store.stored()["stored_bytes"], live[1] + raw, live[2] + 1
            return 200, b"", seconds + self.engine.finish_ingest(self.store)
        self.cold_start()
        self.engine.initialize(signal)
        metrics, status, reply = self.measure(push)
        if live[2]:
            metrics.update(live_density=live[0] / live[1], maintenance_passes=live[2])
        self.phase("ingest", metrics, [{"name": "accepted", "ok": status == 200,
                                        "detail": f"status {status} {reply[:120]!r}, {len(bodies)} requests"}])

    def stream(self, signal, ticks, headers):
        """Pushes a corpus as a client sends it. `ticks` yields (the wall-clock time one
        second's rows are due, their bodies) and each goes when it is due, with no flush
        asked for: the engine flushes and maintains on its own timers. `late_s` is the
        furthest a push fell behind its time."""
        late = [0.0]

        def push():
            began = time.perf_counter()
            for due, bodies in ticks:
                wait = due - time.time()
                if wait > 0:
                    time.sleep(wait)
                late[0] = max(late[0], -wait)
                for body in bodies:
                    status, reply, _ = self.engine.push(signal, body, headers)
                    if status not in (200, 204):
                        return status, reply, time.perf_counter() - began
            return 200, b"", time.perf_counter() - began + self.engine.finish_ingest(self.store)
        self.cold_start()
        self.engine.initialize(signal)
        metrics, status, reply = self.measure(push)
        metrics.update(stream_s=STREAM_S, late_s=late[0])
        self.phase("ingest", metrics, [{"name": "accepted", "ok": status == 200, "detail": f"status {status} {reply[:120]!r}"}])

    def roundtrip(self, name, read_back, check, cold=False):
        """Reads everything back and compares it with the source. `read_back()` returns
        (status, value, seconds); `check(value)` returns (ok, detail)."""
        metrics, status, value = self.measure(read_back, cold)
        ok, detail = check(value) if status == 200 else (False, "")
        self.phase(name, metrics, [{"name": "roundtrip", "ok": ok, "detail": f"status {status}, {detail}"}])

    def settle(self):
        def action():
            begin = time.perf_counter()
            self.engine.settle(self.store)
            return 200, b"", time.perf_counter() - begin
        metrics, _, _ = self.measure(action)
        metrics.update(self.engine.stored(self.store))
        self.phase("settle", metrics, [])

    def lifecycle(self, signal, bodies, headers, read_back, check, live=()):
        """ingest, fresh (read back before anything settles), settle, verify (from cold).
        The `live` classes are also asked of the engine as ingest left it: several
        flushed objects and the newest rows still in memory."""
        self.ingest(signal, bodies, headers)
        self.after_ingest(signal, read_back, check, live)

    def after_ingest(self, signal, read_back, check, live):
        self.engine.await_visible()
        self.roundtrip("fresh", read_back, check)
        for name, queries in live:
            self.query(signal, f"{name}_live", queries, cold=False)
        self.settle()
        self.roundtrip("verify", read_back, check, cold=True)

    def queries(self, signal, classes):
        """Runs every class's warm draws (`queries[1:]`) against the hydrated process left by
        `verify` (local disk/object caches warm, result caches off, every draw unseen), then
        runs each class's cold draw (`queries[:1]`) from a wiped local directory."""
        self.engine.settle_cache(self.store)
        for name, queries in classes:
            self.query(signal, name, queries, mode="warm")
        if self.engine.object_store:
            for name, queries in classes:
                self.query(signal, name, queries, mode="cold")

    def query(self, signal, name, queries, cold=True, mode=None):
        """Runs one query class. With `mode="warm"`, asks `queries[1:]` of the running process;
        with `mode="cold"`, asks `queries[:1]` of a fresh wiped process. With `mode=None`,
        asks the first query cold (or primes local-disk engines) and the rest warm; without
        `cold`, every draw is asked of the running process. No query is asked twice."""
        if not queries:
            return
        dialect = self.engine.dialects[signal]
        try:
            requests = [request(dialect, query.spec) for query in queries]
        except Unsupported as reason:
            if mode == "warm" and self.engine.object_store:
                return  # recorded once under the cold pass, matching the single-pass shape
            temp = mode or ("cold" if cold and self.engine.object_store else "warm")
            self.phases[f"query.{name}.{temp}"] = {"status": "unsupported", "checks": [], "detail": str(reason)}
            return
        if mode == "warm":
            batches = [("warm", queries[1:])]
        elif mode == "cold":
            batches = [("cold", queries[:1])]
        else:
            batches = [("warm", queries)]
            if cold:
                batches = [("warm", queries[1:])]
                if self.engine.object_store:
                    batches.insert(0, ("cold", queries[:1]))
                else:
                    self.engine.request(*requests[0])  # prime the running process before the measured draws
        for temperature, batch in batches:
            total, oks, first_failure, detail = {}, [], None, ""
            for query in batch:
                args = requests[queries.index(query)]
                received = 0

                def send(*parts):
                    nonlocal received
                    status, body, took = self.engine.request(*parts)
                    received += len(body)
                    return status, body, took

                def ask():
                    if hasattr(dialect, "execute"):
                        return dialect.execute(send, query.spec, args)
                    return send(*args)

                metrics, status, body = self.measure(ask, temperature == "cold")
                if status == 200:
                    try:
                        answer = dialect.answer(query.spec, body)
                    except (KeyError, TypeError, ValueError) as error:
                        ok, detail, count = False, f"invalid query response: {error}", 0
                    else:
                        ok, detail, count = query.check(answer)
                else:
                    ok, detail, count = False, f"status {status}: {body[:200]!r}", 0
                if not ok and first_failure is None:
                    first_failure = detail
                oks.append(ok)
                metrics.update(response_bytes=received, rows=count, queries=1)
                for key, value in metrics.items():  # sums over the batch; the peak is a maximum
                    total[key] = max(total.get(key, 0), value) if key == "peak_rss_bytes" else total.get(key, 0) + value
            if batch:
                self.phase(f"query.{name}.{temperature}", total,
                           [{"name": "answer", "ok": all(oks), "detail": f"{sum(oks)} of {len(oks)} correct; {first_failure or detail}"}])
