"""Cross-engine comparison page from the maintained suite's bench-record/v1 files.

Every suite figure comes from a record passed in. Engines are compared only on identical
(benchmark, seed, corpus digest); time and CPU use comparable runners;
store traffic only between engines that use the object store.
"""
import html
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from suite import objectstore, record, score, workload

HERO = "pikatel"
HERO_ALIASES = frozenset({"pikatel", "tsdb-rs"})
SIGNALS = ("logs", "metrics", "traces")
# Display order only; a class not listed sorts after these.
CLASSES = ["newest", "time_window", "term_newest", "term", "substring", "miss", "any_of", "identifier",
           "count_over_time", "filtered_count", "group_low", "group_high", "point", "range", "rate_panel",
           "error_ratio", "quantile_panel", "gauge_panel", "over_time", "select_regex", "alert", "trace_by_id",
           "search_attribute", "search_span_attribute", "search_duration", "search_slow_service", "search_page", "trace_discovery"]
# Colour slots (dashboard.css --e1..--e13): each signal's engines validated as a set for colour-vision deficiency.
SLOTS = {"pikatel": 1, "tsdb-rs": 1, "prometheus": 2, "victoriametrics": 3, "tempo": 4, "loki": 5, "victorialogs": 6,
         "greptimedb": 7, "clickhouse": 8, "openobserve": 9, "victoriatraces": 10, "quickwit": 11,
         "mimir": 12, "elasticsearch": 13}
STATUS = {"void": "failed check", "memory": "over memory limit", "unsupported": "cannot express", "missing": "not run",
          "n/a": "n/a · local disk", "mismatch": "different corpus", "failed": "run failed",
          "unmeasured": "incomplete measurement"}
INGEST_METRICS = {"ingest_cpu", "ingest_rss", "write_bytes", "write_requests"}
CORE_METRICS = frozenset({"density", "ingest_cpu", "cold_time", "query_time", "cold_rounds", "ingest_rss"})


def normalize_record(rec):
    """Map legacy `tsdb-rs` records to `pikatel` so historical trends stay continuous."""
    eng = rec.get("engine")
    if isinstance(eng, dict) and eng.get("name") in HERO_ALIASES and eng.get("name") != HERO:
        return dict(rec, engine=dict(eng, name=HERO))
    return rec


def normalize_records(records):
    return [normalize_record(r) for r in records]


def metrics(unit, split_timing=False):
    """The compared metrics: id (score area or extra), section, title, unit and scale."""
    instr = unit == "instructions"
    m = [("density", "Storage", "Stored fraction", "stored / raw", 1),
         ("ingest_cpu", "Ingest", "Ingest CPU", "G instructions / raw GB" if instr else "CPU s / raw GB",
          1e-9 if instr else 1),
         ("write_bytes", "Ingest", "Object-store write traffic", "written / raw", 1),
         ("write_requests", "Ingest", "Ingest store requests", "requests / raw GB", 1),
         ("ingest_rss", "Ingest", "Ingest peak memory", "MiB", 2 ** -20),
         ("cold_time", "Cold queries", "Cold query" if split_timing else "Cold start + query", "ms", 1e3),
         ("read_bytes", "Cold queries", "Object-store read traffic", "read / raw", 1),
         ("cold_rounds", "Cold queries", "Round trips", "store round trips", 1),
         ("cold_rss", "Cold queries", "Cold query peak memory", "MiB", 2 ** -20),
         ("query_time", "Warm queries", "Warm query time", "ms / query", 1e3),
         ("query_cpu", "Warm queries", "Warm query CPU", "M instructions / query" if instr else "CPU ms / query",
          1e-6 if instr else 1e3)]
    if split_timing:
        m.insert(6, ("startup_time", "Cold queries", "Process init", "ms", 1e3))
    kinds = {"density": score.BYTES, "write_bytes": score.BYTES, "write_requests": score.COUNT, "read_bytes": score.BYTES,
             "cold_rounds": score.COUNT, "ingest_rss": score.BYTES, "cold_rss": score.BYTES}
    out = []
    for id, section, title, label, scale in m:
        kind = kinds.get(id, score.CPU if id.endswith("_cpu") else score.TIME)
        out.append(dict(id=id, section=section, title=title, unit=label, scale=scale,
                        query=section.endswith("queries"), temp="warm" if section == "Warm queries" else "cold",
                        timed=kind in (score.TIME, score.CPU), store=id in ("write_bytes", "write_requests", "read_bytes", "cold_rounds")))
    return out


def incomplete_ingest(rec):
    engine = rec["engine"]
    return engine["name"] == "quickwit" and not engine.get("config", {}).get("publication_in_ingest")


def has_split_timing(records):
    return any(name.endswith(".cold") and "startup_read_s" in phase
               for r in records for name, phase in r["phases"].items())


def values(rec, unit, split_timing=False):
    """{(metric, query class or None): value} from the record's usable phases."""
    out = {}
    for area, item, value, _ in score.items(rec, unit):
        _, _, query = item.partition(":")
        out[area.split(".")[0], query or None] = value
    phases = rec["phases"]
    if ("density", None) in out:
        out["ingest_rss", None] = max(phases[p].get("peak_rss_bytes", 0) for p in ("ingest", "settle"))
        for (metric, query) in [k for k in out if k[0] == "cold_time"]:
            phase = phases[f"query.{query}.cold"]
            if split_timing:
                if "startup_read_s" in phase:
                    read = phase["startup_read_s"]
                    out["cold_time", query] = phase["request_s"] + read
                    out["startup_time", query] = phase["startup_s"] - read
                else:
                    del out["cold_time", query]
            out["cold_rounds", query] = phase.get("rounds", 0)
            out["cold_rss", query] = phase.get("peak_rss_bytes", 0)
    if incomplete_ingest(rec):
        for metric in INGEST_METRICS:
            out.pop((metric, None), None)
    return out


def chart_values(rec, unit, split_timing=False):
    """Warm phases time a batch. Divide by the number of queries actually run."""
    measured = values(rec, unit, split_timing)
    for (metric, query), value in measured.copy().items():
        if metric in ("query_time", "query_cpu"):
            count = rec["phases"][f"query.{query}.warm"].get("queries", workload.DRAWS - 1)
            measured[metric, query] = value / count
    return measured


def failed(phase):
    return "; ".join(c.get("detail") or c["name"] for c in phase.get("checks", []) if not c["ok"]) or phase.get("detail", "")


def voided(phase):
    """A void phase failed only its memory check, or gave a wrong answer (or crashed)."""
    bad = [c["name"] for c in phase.get("checks", []) if not c["ok"]]
    return "memory" if bad and set(bad) == {"memory"} else phase["status"]


def status(rec, query=None, temp="cold"):
    """(status, detail) of the phases behind one cell: ok, void, memory, unsupported or missing."""
    phases = rec["phases"]
    for name in ("run", "ingest", "fresh", "settle", "verify"):
        phase = phases.get(name)
        if phase is None and name not in ("run", "fresh"):
            return "missing", f"no {name} phase"
        if phase is not None and phase["status"] != "ok":
            return ("failed" if name in ("run", "ingest") and voided(phase) != "memory" else voided(phase)), f"{name}: {failed(phase)}"
    if query is None:
        return "ok", ""
    cold = phases.get(f"query.{query}.cold")
    if cold and cold["status"] == "unsupported":
        return "unsupported", cold.get("detail", "")
    phase = phases.get(f"query.{query}.{temp}")
    if phase is None:
        return "missing", f"no {temp} phase"
    return (voided(phase), failed(phase)) if phase["status"] != "ok" else ("ok", "")


def version(engine):
    if engine.get("version"):
        return engine["version"]
    if engine.get("commit"):
        return engine["commit"][:8] + (" (uncommitted changes)" if engine.get("dirty") else "")
    return "binary " + engine.get("binary_sha256", "")[:8]


def bench_key(rec):
    return rec["benchmark"] + (f"@{rec['seed']}" if rec["seed"] != 1 else "")


def host_of(rec):
    return rec["host"].get("cpu"), rec["host"].get("cores")


def comparable_runners(a, b):
    if "sweep_group" in a or "sweep_group" in b:
        groups = [r.get("sweep_group", r["host"].get("comparison")) for r in (a, b)]
        if any(groups):
            return groups[0] == groups[1]
    return host_of(a) == host_of(b) and a["host"].get("comparison") == b["host"].get("comparison")


def uses_store(rec):
    return rec["engine"].get("config", {}).get("object_store", True) is not False


def choose(records):
    """Select the latest build per engine, or the per-dataset builds in an incremental sweep."""
    by_engine = defaultdict(list)
    for rec in records:
        by_engine[rec["engine"]["name"]].append(rec)
    chosen = {}
    for name, recs in by_engine.items():
        recs.sort(key=lambda r: r["time"])
        build = lambda r: r["engine"].get("version") or r["engine"].get("binary_sha256")
        any_overlay = any("sweep_group" in r for r in recs)
        pinned = build(recs[-1])
        chosen[name] = {bench_key(r): r for r in recs if any_overlay or build(r) == pinned}
    return chosen, by_engine.get(HERO, [])


def compared_items(table, engines):
    need = min(2, len(engines))
    return [i for i, cells in table.items()
            if sum(e in cells for e in engines) >= need and any(cells.get(e) is not None for e in engines)]


def views(table, eligible):
    """The overall chart for each subset of eligible engines, keyed by the shown engines."""
    out = {}
    for n in range(len(eligible) + 1):
        for shown in itertools.combinations(eligible, n):
            tests = [table[i] for i in compared_items(table, shown)]
            participating = [e for e in shown if any(cells.get(e) is not None for cells in tests)]
            shared = [cells for cells in tests if all(cells.get(e) is not None for e in participating)]
            rows = []
            if shared:
                rows = [dict(engine=e, value=statistics.fmean(cells[e] for cells in shared)) for e in participating]
                rows.sort(key=lambda r: (r["value"], r["engine"] != HERO))
            out[",".join(shown)] = dict(
                rows=rows, shared=len(shared), total=len(tests),
                unranked=[e for e in shown if e not in participating or not shared])
    return out


def build(records):
    """Reduces records to the page payload (plain JSON)."""
    # Streamed benchmarks run each engine under other settings; the cost page shows them.
    records = [normalize_record(r) for r in records if not r["benchmark"].split("/")[0].endswith("-stream")]
    if not records:
        return dict(hero=HERO, unit=None, engines={}, metrics=[], signals={}, items={}, groups={}, trend={}, records={},
                    coverage={})
    chosen, hero_records = choose(records)
    if HERO not in chosen:
        raise ValueError(f"no {HERO} records given: rankings need one")
    ranked = [r for recs in chosen.values() for r in recs.values()]
    unit = score.unit_for(ranked)
    split_timing = has_split_timing(ranked)
    specs = metrics(unit, split_timing)
    hero_by_corpus = chosen[HERO]
    engines = sorted(chosen, key=lambda e: (e != HERO, e not in SLOTS, e))
    info = {}
    for name in engines:
        newest = max(chosen[name].values(), key=lambda r: r["time"])
        config = newest["engine"].get("config", {})
        known = [r for r in chosen[name].values() if r["engine"].get("commit")] or [newest]
        on_host = any(key in hero_by_corpus and comparable_runners(rec, hero_by_corpus[key]) for key, rec in chosen[name].items())
        versions = dict.fromkeys(version(r["engine"]) for r in sorted(known, key=lambda r: r["time"], reverse=True))
        info[name] = dict(name=name, version=", ".join(versions), slot=SLOTS.get(name, 0),
                          host=newest["host"], same_host=on_host, cpus=config.get("cpus"),
                          flags=config.get("flags", []), object_store=uses_store(newest),
                          runs=sorted({r["run"] for r in chosen[name].values()}), time=newest["time"],
                          signals=sorted({r["benchmark"].split("/")[0] for r in chosen[name].values()}))
    hero_corpus = {k: r["corpus"].get("sha256") for k, r in chosen[HERO].items()}
    items, groups, signals = {}, {}, {}
    for signal in SIGNALS:
        present = [e for e in engines if signal in info[e]["signals"]]
        keys = sorted({k for e in present for k in chosen[e] if k.startswith(signal + "/")})
        if not keys:
            continue
        stores = {e for e in present if any(uses_store(r) for k, r in chosen[e].items() if k in keys)}
        signals[signal] = dict(engines=present, corpora=[k.split("/", 1)[1] for k in keys])
        for key in keys:
            classes = {p.split(".")[1] for e in present if key in chosen[e] for p in chosen[e][key]["phases"]
                       if p.startswith("query.")}
            for query in [None, *sorted(classes, key=lambda c: (CLASSES.index(c) if c in CLASSES else 99, c))]:
                cells = {}
                for e in present:
                    rec = chosen[e].get(key)
                    cell = cells[e] = {}
                    measured = chart_values(rec, unit, split_timing) if rec else {}
                    for m in specs:
                        if m["query"] != (query is not None):
                            continue
                        if rec is None:
                            state = "missing", "no record for this benchmark and seed"
                        elif key in hero_corpus and rec["corpus"].get("sha256") != hero_corpus[key]:
                            state = "mismatch", f"corpus digest differs from the ranked {HERO} record"
                        elif (m["store"] or (m["query"] and m["temp"] == "cold")) and not uses_store(rec):
                            state = "n/a", "keeps data on local disk"
                        else:
                            state = status(rec, query, m["temp"])
                        if state[0] == "ok" and m["id"] in INGEST_METRICS and incomplete_ingest(rec):
                            state = "unmeasured", "index publication happened outside the measured ingest phase"
                        if state[0] == "ok" and (m["id"], query) not in measured:
                            state = "missing", "metric not recorded"
                        cell[m["id"]] = measured[m["id"], query] if state[0] == "ok" else state[0]
                        if state[1]:
                            cell.setdefault("detail", {})[m["id"]] = state[1]
                    if rec and (key not in hero_by_corpus or not comparable_runners(rec, hero_by_corpus[key])):
                        cell["other_host"] = True
                    if rec is None or "mismatch" in cell.values():
                        cell["absent"] = True  # nothing comparable recorded: not in rankings
                item = key + (":" + query if query else "")
                items[item] = dict(signal=signal, bench=key, query=query, cells=cells)
        for m in specs:
            keys_m = [i for i, it in items.items() if it["signal"] == signal and (it["query"] is not None) == m["query"]]
            needs_store = m["store"] or (m["query"] and m["temp"] == "cold")
            excluded = {e: "local disk: n/a" for e in present if needs_store and e not in stores}
            if m["id"] in INGEST_METRICS:
                for e in present:
                    records = [r for k, r in chosen[e].items() if k in keys]
                    if records and all(incomplete_ingest(r) for r in records):
                        excluded[e] = STATUS["unmeasured"]
            if m["timed"]:
                excluded.update({e: "different host" for e in present
                                 if not info[e]["same_host"] and e not in excluded})
            eligible = [e for e in present if e not in excluded]

            def usable(cell):
                v = cell[m["id"]]
                return v if isinstance(v, (int, float)) and not (m["timed"] and cell.get("other_host")) else None
            table = {i: {e: usable(cell) for e, cell in items[i]["cells"].items()
                         if e in eligible and "absent" not in cell and cell[m["id"]] not in ("n/a", "unmeasured")}
                     for i in keys_m}
            groups[f"{signal}-{m['id']}"] = dict(signal=signal, metric=m["id"], items=keys_m, excluded=excluded,
                                                 eligible=eligible, views=views(table, eligible))
    trend = defaultdict(dict)
    hero_runs = defaultdict(list)
    for rec in hero_records:
        hero_runs[bench_key(rec)].append(rec)
    for key, recs in hero_runs.items():
        if len(recs) < 2:
            continue
        recs.sort(key=lambda r: r["time"])
        points = [(r, chart_values(r, unit, split_timing)) for r in recs
                  if key in hero_by_corpus and host_of(r) == host_of(hero_by_corpus[key])]
        for item, it in items.items():
            if it["bench"] != key:
                continue
            for m in specs:
                series = [[r["run"], version(r["engine"]), got[m["id"], it["query"]]]
                          for r, got in points if (m["id"], it["query"]) in got]
                if len(series) > 1:
                    trend[item][m["id"]] = series
    coverage = {e: {n: dict(ok=bool(p.get("pass")), checks=p.get("checks", [])) for n, p in recs["coverage/api"]["phases"].items()
                    if n.startswith("case.")} for e, recs in chosen.items() if "coverage/api" in recs}
    slim = {e: {k: dict({f: r[f] for f in ("run", "time", "seed", "corpus", "phases", "host")},
                         version=version(r["engine"]), object_store=uses_store(r))
                for k, r in recs.items()
                if k != "coverage/api"} for e, recs in chosen.items()}
    return dict(hero=HERO, unit=unit, engines=info, metrics=specs, signals=signals, items=items, groups=groups,
                trend=trend, records=slim, coverage=coverage, split_timing=split_timing)


# ---- HTML: the summaries, tables and methodology are complete without JavaScript ----

def esc(text):
    return html.escape(str(text), quote=True)


def measured_at(timestamp):
    if not timestamp:
        return ""
    utc = timestamp.removesuffix("Z").replace("T", " ")
    return f'<small class="muted">Last measured <time datetime="{esc(timestamp)}">{esc(utc)} UTC</time></small>'


def num(v):
    if v is None:
        return "—"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.3g}" if v else "0"


def swatch(slot):
    return f'<i class="sw" style="--c:var(--e{slot})"></i>'


def metric_info(id, title, content):
    return (f'<button class="metric-info" type="button" popovertarget="{esc(id)}" aria-label="About {esc(title)}">'
            '<svg viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-linecap="round">'
            '<circle cx="8" cy="8" r="6.75"/><path d="M8 7.25v4M8 4.75h.01"/></svg></button>'
            f'<div class="metric-popover" id="{esc(id)}" popover role="note" tabindex="-1" autofocus>{content}</div>')


def measured_html(data):
    out = ['<div id="measured" class="table-wrap"><table class="engine-table"><thead><tr>'
            '<th>Engine</th><th>Version</th><th>Signals</th><th>Data</th><th>CPUs</th><th>Host</th><th>Runs</th><th>Recorded (UTC)</th>'
            '</tr></thead><tbody>']
    for e, i in data["engines"].items():
        out.append(f'<tr data-engine="{esc(e)}"><td>{swatch(i["slot"])}{esc(e)}</td><td>{esc(i["version"])}</td>'
                   f'<td>{esc(", ".join(i["signals"]))}</td><td>{"object store" if i["object_store"] else "local disk"}</td>'
                   f'<td>{esc(i["cpus"] or "all")}</td><td>{esc(i["host"].get("cpu"))} · {i["host"].get("cores")}'
                   f'{"" if i["same_host"] else " · different host"}</td><td>{esc(", ".join(i["runs"]))}</td>'
                   f'<td>{esc(i["time"].replace("T", " ").rstrip("Z"))}</td></tr>')
    out.append("</tbody></table></div>")
    return "".join(out)


def page(data):
    hero = data["engines"].get(HERO)
    out = ['<div class="headline"><h1>Queries &amp; engine breakdown</h1></div>']
    if not hero:
        out.append('<p class="secondary">No suite records available.</p>')
        return "\n".join(out)
    out.append(f'<p class="muted">{esc(HERO)} · <code>{esc(hero["version"])}</code> · {measured_at(hero["time"])}</p>')
    specs = {m["id"]: m for m in data["metrics"]}
    descriptions = {
        "density": "Final stored bytes ÷ raw input bytes.",
        "write_bytes": "Bytes uploaded during ingest and settle ÷ raw input bytes. Compaction rewrites count again.",
    }
    if data["split_timing"]:
        descriptions["cold_time"] = "Time for the first request plus object-store reads before readiness."
        descriptions["startup_time"] = "Time from process spawn to readiness outside object-store reads."
    signals = list(data["signals"])
    if len(signals) > 1:
        tabs = "".join(f'<button type="button" data-sig-tab="{esc(s)}" aria-pressed="{str(i == 0).lower()}">{esc(s)}</button>'
                       for i, s in enumerate(signals))
        out.append(f'<nav class="sig-tabs" aria-label="Signal">{tabs}</nav>')
    for i, signal in enumerate(signals):
        hidden = " hidden" if i > 0 and len(signals) > 1 else ""
        out.append(f'<section id="{signal}" class="sig-panel" data-sig-panel="{esc(signal)}"{hidden}>')
        out.append('<div class="metric-groups">')
        for metric in specs.values():
            gid = f'{signal}-{metric["id"]}'
            description = descriptions.get(metric["id"])
            note = metric_info(f"{gid}-info", metric["title"],
                               (f"<p>{esc(description)}</p>" if description else "") + '<p class="shared-tests"></p>')
            label = f'Mean · {metric["unit"]}'
            extra = "" if metric["id"] in CORE_METRICS else ' data-extra="1" hidden'
            out.append(f'<article class="metric-group"{extra}><div class="metric-heading"><h4>{esc(metric["title"])}</h4>'
                       f'{note}<small class="muted">{esc(label)}</small></div><div class="overall-chart"></div>'
                       f'<details id="{gid}" data-group="{gid}"><summary>Individual {"queries" if metric["query"] else "tests"} '
                       f'<small class="muted">{esc(metric["unit"])}</small></summary><div class="charts"></div>'
                       '</details></article>')
        out.append("</div>")
        out.append(capability(data, signal) + "</section>")
    if data["coverage"]:
        out.append(coverage_html(data["coverage"]))
    return "\n".join(out + [methodology(data)])


def capability(data, signal):
    engines = data["signals"][signal]["engines"]
    by_class = defaultdict(lambda: defaultdict(list))
    for item in data["items"].values():
        if item["signal"] == signal and item["query"]:
            for e in engines:
                cell = item["cells"][e]
                states = [cell[k] for k in ("cold_time", "query_time")]
                state = next((s for s in ("failed", "void", "memory", "unsupported", "mismatch", "missing") if s in states), "ok")
                by_class[item["query"]][e].append((state, item["bench"], cell.get("detail", {}).get("cold_time", "")))
    rows = []
    for query, cells in by_class.items():
        tds = []
        for e in engines:
            states = cells[e]
            counts = Counter("missing" if s == "mismatch" else s for s, _, _ in states)
            words = [w.format(counts[s]) for s, w in (("ok", "✓ {} answered"), ("failed", "✕ {} failed"), ("void", "✕ {} failed checks"), ("memory", "✕ {} over memory"),
                                                      ("unsupported", "— cannot express"), ("missing", "· {} not compared")) if counts[s]]
            tip = "\n".join(f"{b}: {STATUS.get(s, s)} {d}" for s, b, d in states if s != "ok")
            cls = "bad" if counts["failed"] + counts["void"] + counts["memory"] else "muted" if not counts["ok"] else ""
            tds.append(f'<td data-engine="{esc(e)}" class="{cls}" title="{esc(tip)}">{esc(" · ".join(words))}</td>')
        rows.append(f"<tr><td>{esc(query)}</td>{''.join(tds)}</tr>")
    head = "".join(f'<th data-engine="{esc(e)}">{esc(e)}</th>' for e in engines)
    return (f'<details id="{signal}-capability"><summary>Query coverage</summary><div class="table-wrap">'
            f'<table class="cap-table"><thead><tr><th>Class</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>')


def coverage_html(coverage):
    cases = sorted({c for cases in coverage.values() for c in cases})
    rows = []
    for case in cases:
        tds = []
        for e in coverage:
            c = coverage[e].get(case)
            detail = "\n".join(x.get("detail", "") for x in c["checks"]) if c else ""
            tds.append(f'<td data-engine="{esc(e)}" class="{"" if c and c["ok"] else "bad"}" title="{esc(detail)}">'
                       f'{"—" if c is None else "✓ pass" if c["ok"] else "✕ fail"}</td>')
        rows.append(f"<tr><td>{esc(case.removeprefix('case.'))}</td>{''.join(tds)}</tr>")
    failing = {e: sum(1 for c in cases.values() if not c["ok"]) for e, cases in coverage.items()}
    head = "".join(f'<th data-engine="{esc(e)}">{esc(e)}</th>' for e in coverage)
    return (f'<section id="coverage"><h2>API cases</h2><details id="coverage-api"><summary><span class="g-name">coverage/api'
            f'<small>{len(cases)} cases</small></span><span class="g-words">'
            f'{esc(" · ".join(f"{e}: {n} failing" for e, n in failing.items()))}</span></summary><div class="table-wrap">'
            f'<table class="cap-table"><thead><tr><th>Case</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details></section>')


def methodology(data):
    unit = "retired instructions (perf counter)" if data["unit"] == "instructions" else "CPU seconds (some host lacks a perf counter)"
    cpus = sorted({str(i["cpus"] or "all") for i in data["engines"].values()})
    timing = ("Cold query time is the first request plus time spent serving object-store reads before readiness. "
              "Overlapping reads count once. Process init is the rest of the time from spawn to readiness. "
              "Warm queries use fresh parameters on the same process." if data["split_timing"] else
              f"Each query class draws {workload.DRAWS} parameter sets. The first is asked of a fresh process with no local state. "
              f"Its time runs from process spawn to the answer. The other {workload.DRAWS - 1} go to that same process "
              "and are averaged per query.")
    points = [
        f"Each benchmark ingests its corpus in {workload.PARTS} parts over HTTP, flushing after each but the last, then reads "
        "everything back, settles, and reads everything back again from a fresh process. A record whose read-back differs "
        "from the source is void: none of its numbers are used.",
        timing,
        f"Engines run pinned to {', '.join(cpus)} processors. Phases over {workload.MEMORY_LIMIT >> 20} MiB peak RSS are void.",
        f"Object-store engines use the harness's store, which delays every request {objectstore.LATENCY_S * 1000:g} ms; requests, "
        "sequential round trips and bytes are counted outside the engine. Engines that keep data on local disk show n/a for "
        "store traffic.",
        f"CPU is {unit}. Incremental timings can span CPU models.",
        "Comparisons use the same benchmark, seed and corpus digest.",
        "Lower is better. Each overall bar is an arithmetic mean over the same checked tests for its engines. "
        "Changing the engine filters recomputes which tests they have in common.",
    ]
    return ('<details class="about" id="method"><summary>Methodology</summary><ul class="method">'
            + "".join(f"<li>{esc(p)}</li>" for p in points) + f"</ul>{measured_html(data)}</details>")


def render(data):
    here = Path(__file__).parent
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Queries · pikatel</title><style>{(here / "dashboard.css").read_text()}</style></head>
<body class="engines-page"><header><div class="frame mast"><strong>pikatel</strong><span>/</span> benchmarks
<a href="index.html">Overview</a><a href="cost.html">Cost</a><a href="engines.html" aria-current="page">Queries</a><a href="ci.html">CI history</a></div></header>
<div class="controls"><div class="frame"><button id="more-metrics" type="button" aria-pressed="false">More metrics</button><button id="expand" type="button">Expand all</button><button id="collapse" type="button">Collapse all</button>
<div id="filters" role="group" aria-label="Engines"></div><label>Scale <select id="scale"><option value="linear">Linear</option>
<option value="log">Log</option></select></label></div></div>
<main class="frame">{page(data)}</main>
<dialog id="detail" aria-labelledby="detail-title"><div class="dialog-head"><h2 id="detail-title"></h2><button id="close">Close</button></div>
<div id="detail-content"></div></dialog>
<script type="application/json" id="engines-data">{payload}</script>
<script>{(here / "plot.js").read_text()}
{(here / "engines.js").read_text()}</script></body></html>"""


def read(paths):
    """Records from run directories, records.jsonl files, or folders of run directories one level down."""
    records = []
    for path in paths:
        runs = [path] if not path.is_dir() or (path / "records.jsonl").exists() else sorted(path.glob("*/records.jsonl"))
        for run in runs:
            records += [r for r in record.load(run) if r.get("schema") == "bench-record/v1"]
    return records


def command(args):
    try:
        args.output.write_text(render(build(read(args.runs))))
    except (OSError, ValueError) as error:
        raise SystemExit(f"engines page: {error}")
    print(args.output)


def register(sub):
    parser = sub.add_parser("engines", help="build the cross-engine comparison page from suite records")
    parser.add_argument("runs", nargs="*", type=Path, help="run directories, records.jsonl files, or folders of runs")
    parser.add_argument("--output", type=Path, default=Path.home() / ".cache/pikatel-bench/engines.html")
    parser.set_defaults(handler=command)
