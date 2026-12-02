"""Observability engine benchmarks and per-signal overview from suite bench-record/v1 archives."""
import calendar
import json
import math
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from suite import catalog, corpus, workload
from . import cost as cost_mod, engines
from .engines import HERO, SIGNALS, esc, normalize_records, num, uses_store

REPO = Path(__file__).resolve().parents[2]
CARDS = (("cold", "Cold query", "ms", ""), ("warm", "Warm query", "ms", ""),
         ("size", "Storage ratio", "%", ""), ("ingest", "Ingest CPU", "s/GB", ""))
QUERY_METRICS = {"cold": "cold_time", "warm": "query_time"}
ENGINE_LABELS = {"pikatel": "pikatel", "tsdb-rs": "pikatel", "victorialogs": "VictoriaLogs",
                 "victoriametrics": "VictoriaMetrics", "victoriatraces": "VictoriaTraces",
                 "openobserve": "OpenObserve", "clickhouse": "ClickHouse", "greptimedb": "GreptimeDB",
                 "loki": "Loki", "mimir": "Mimir", "tempo": "Tempo", "quickwit": "Quickwit",
                 "elasticsearch": "Elasticsearch", "prometheus": "Prometheus"}
LIFECYCLE_CHECKS = {"verify": "post-restart read-back failed", "fresh": "fresh read-back failed",
                    "run": "run failed", "ingest": "ingest failed", "settle": "settle failed"}


def engine_label(name):
    return ENGINE_LABELS.get(name, name)


def commits():
    """{commit: unix time} of the checkout's history; empty where git has none."""
    run = subprocess.run(["git", "-C", str(REPO), "log", "--all", "-n", "5000", "--format=%H %ct"], capture_output=True, text=True)
    return {sha: int(when) for sha, when in map(str.split, run.stdout.splitlines())}


def epoch(rec):
    return calendar.timegm(time.strptime(rec["time"], "%Y-%m-%dT%H:%M:%SZ"))


def classes(rec):
    """Query classes of a record, in display order."""
    found = {p.split(".")[1] for p in rec["phases"] if p.startswith("query.") and p.endswith(".cold")}
    return sorted(found, key=lambda c: (engines.CLASSES.index(c) if c in engines.CLASSES else 99, c))


def figures(rec, shared, split_timing=False):
    """{card: value} for the checked measurements of one record."""
    if engines.status(rec)[0] != "ok":
        return {}
    got, out = engines.values(rec, "cpu_s", split_timing), {}
    for card, metric in (("size", "density"), ("ingest", "ingest_cpu")):
        if (metric, None) in got:
            out[card] = got[metric, None]
    for temp, metric in QUERY_METRICS.items():
        if temp == "cold" and not uses_store(rec):
            continue
        times = [got.get((metric, c)) for c in shared[temp]]
        if times and None not in times:
            default = 1 if temp == "cold" else workload.DRAWS - 1
            count = sum(rec["phases"][f"query.{c}.{temp}"].get("queries", default) for c in shared[temp])
            out[temp] = 1000 * sum(times) / count
    return out


def describe(key):
    """Title and provenance of a dataset."""
    path = corpus.MANIFESTS / f"{key.split('/')[1]}.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    alias = key.split("/")[1]
    title = manifest.get("title") or ("Held-out corpus " + alias[9:] if alias.startswith("held-out-") else alias)
    about = [manifest.get("transform", "Kept outside the repository, so that the engine cannot be fitted to it."),
             *([f"License: {manifest['license']}."] if manifest.get("license") else [])]
    return dict(title=title, about=about, sources=manifest.get("sources", []))


def mean_complete(values):
    return statistics.fmean(values) if values and None not in values else None


def rollup(corpora, split_timing=False):
    """Each dataset contributes once. A historical point needs the same commit on every dataset."""
    indexes = [{p["commit"]: i for i, p in enumerate(c["x"])} for c in corpora]
    points = [p for p in corpora[0]["x"] if all(p["commit"] in index for index in indexes)]
    cards = []
    for id, title, unit, what in CARDS:
        measures = [c["cards"][id] for c in corpora]
        roster = dict.fromkeys(e for m in measures for e in m["latest"])
        latest, coverage, series = {}, {}, {}
        for e in roster:
            available = [(m, index) for m, index in zip(measures, indexes) if m["latest"].get(e) is not None]
            values = [m["latest"][e] for m, _ in available]
            latest[e] = mean_complete(values)
            coverage[e] = len(available)
            series[e] = [mean_complete([m["series"][e][index[p["commit"]]] for m, index in available])
                         for p in points]
        axis = None
        if id in QUERY_METRICS:
            positive = [v for v in [*latest.values(), *(v for line in series.values() for v in line)] if v is not None and v > 0]
            if positive:
                lo, hi = math.floor(math.log10(min(positive))), math.ceil(math.log10(max(positive)))
                axis = [lo, max(lo + 1, hi)]
        measured = max((m["measured"] for m in measures if m["measured"]), default=None)
        cards.append(dict(id=id, title=title, unit=unit, what=what, latest=latest, coverage=coverage,
                          series=series, axis=axis, measured=measured))
    local = [e for e in dict.fromkeys(e for c in corpora for e in c["local"])
             if all(e in c["local"] for c in corpora if e in c["engines"])]
    return dict(x=points, cards=cards, local=local)


def build(records, history=None, current=None):
    """The page payload (plain JSON) from bench-record/v1 records of any engines and hosts."""
    records = normalize_records(records)
    if current is not None:
        current = normalize_records(current)
    history = commits() if history is None else history
    records = [r for r in records if r["seed"] == 1 and r["benchmark"].split("/")[0] in SIGNALS]
    hero = [r for r in records if r["engine"]["name"] == HERO and r["engine"].get("commit") and not r["engine"].get("dirty")]
    if not hero:
        return dict(signals=[], engines=[], host=None, updated=None)
    host = engines.host_of(max(hero, key=epoch))
    runner_groups = any(r["host"].get("comparison") for r in hero)
    if not runner_groups:
        records = [r for r in records if engines.host_of(r) == host]
    active = {}
    current_peers = defaultdict(dict)
    if current is not None:
        for r in sorted(current, key=epoch):
            if r["engine"]["name"] != HERO:
                current_peers[r["benchmark"], r["seed"]][r["engine"]["name"]] = r
            elif r["engine"].get("commit") and not r["engine"].get("dirty"):
                active[r["benchmark"]] = r
    split_timing = engines.has_split_timing(records if current is None else current)
    order = [b.id for b in catalog.BENCHMARKS]
    by_bench = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_bench[r["benchmark"]][r["engine"]["name"]].append(r)
    signals, seen, updated = defaultdict(list), {}, None
    for key in sorted(by_bench, key=lambda k: (order.index(k) if k in order else len(order), k)):
        if active and runner_groups and key not in active:
            continue
        runs = by_bench[key]
        newest = {}
        for r in sorted(runs.get(HERO, []), key=epoch):
            if r["engine"].get("commit") and not r["engine"].get("dirty"):
                newest[r["engine"]["commit"]] = r
        if not newest:
            continue
        if key in active:
            latest = active[key]
            newest[latest["engine"]["commit"]] = latest
        point_order = lambda r: (history.get(r["engine"]["commit"], epoch(r)), epoch(r))
        points = sorted(newest.values(), key=point_order)
        latest = active.get(key, points[-1])
        def comparable_point(r):
            if latest.get("sweep_group") and engines.comparable_runners(r, latest):
                return True
            return engines.host_of(r) == engines.host_of(latest) and classes(r) == classes(latest)

        points = [r for r in points if point_order(r) <= point_order(latest) and comparable_point(r)
                  and r["corpus"]["sha256"] == latest["corpus"]["sha256"]]
        others = {e: sorted((r for r in rs if r["corpus"]["sha256"] == latest["corpus"]["sha256"]), key=epoch)
                  for e, rs in runs.items() if e != HERO}
        others = {e: rs for e, rs in sorted(others.items(), key=lambda kv: engines.SLOTS.get(kv[0], 99)) if rs}

        def beside(point):
            paired = {HERO: point}
            if point is latest and runner_groups and current is not None:
                return dict(paired, **{e: r for e, r in current_peers[key, point["seed"]].items()
                                       if r["corpus"]["sha256"] == point["corpus"]["sha256"]
                                       and engines.comparable_runners(r, point)})
            for e, rs in others.items():
                match = min((r for r in rs if engines.comparable_runners(r, point)),
                            key=lambda r: abs(epoch(r) - epoch(point)), default=None)
                if match:
                    paired[e] = match
            return paired

        now = beside(latest)
        query_classes = classes(latest)
        participants, shared = {}, {}
        for temp in ("cold", "warm"):
            participants[temp] = {e: r for e, r in now.items() if temp == "warm" or uses_store(r)}
            checked = {e: {c for c in query_classes if engines.status(r, c, temp)[0] == "ok"}
                       for e, r in participants[temp].items()}
            shared[temp] = [c for c in query_classes if any(checked.values()) and all(c in used for used in checked.values() if used)]
        local = [e for e, r in now.items() if not uses_store(r)]
        columns = [{e: figures(r, shared, split_timing) for e, r in beside(p).items()
                    if e in now and uses_store(r) == uses_store(now[e])} for p in points]
        cards = {}
        for card, _, _, _ in CARDS:
            shown = participants.get(card, now)
            measured = max((r["time"] for e, r in shown.items() if columns[-1][e].get(card) is not None), default=None)
            cards[card] = dict(latest={e: columns[-1][e].get(card) for e in shown}, measured=measured,
                               series={e: [col.get(e, {}).get(card) for col in columns] for e in shown})
        for e, r in now.items():
            if e not in seen or seen[e]["time"] < r["time"]:
                seen[e] = r
            if r.get("time") and (updated is None or r["time"] > updated):
                updated = r["time"]
        x = []
        for p in points:
            sha = p["engine"]["commit"]
            when = history.get(sha, epoch(p))
            x.append(dict(commit=sha, date=time.strftime("%b %-d", time.gmtime(when))))
        failures = {e: reason for e, r in now.items()
                    if (reason := next((why for phase, why in LIFECYCLE_CHECKS.items()
                                       if r["phases"].get(phase, {}).get("status") == "void"), None))}
        signals[key.split("/")[0]].append(dict(id=key, **describe(key), x=x, cards=cards, queries=shared,
                                               query_total=len(query_classes), engines=list(now), local=local, failures=failures))
    info = [dict(name=e, label=engine_label(e), slot=engines.SLOTS.get(e, 0), version=engines.version(r["engine"]), time=r["time"][:10],
                 store=uses_store(r)) for e, r in seen.items()]
    return dict(signals=[dict(id=s, corpora=signals[s], rollup=rollup(signals[s], split_timing),
                              split_timing=split_timing) for s in SIGNALS if s in signals], engines=info,
                host=None if runner_groups else dict(cpu=host[0], cores=host[1]), updated=updated)


# ---- Stack scorecard + compact visual bars ----

def _fmt_ms(v):
    if v is None:
        return "—"
    return f"{v:,.0f} ms" if v >= 100 else f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms"


def _fmt_pct(v):
    if v is None:
        return "—"
    pct = v * 100
    return f"{pct:,.0f}%" if pct >= 100 else f"{pct:.1f}%"


def _fmt_mib(v):
    return f"{v:,.0f} MiB" if v >= 20 else f"{v:.1f} MiB"


def _fmt_updated(ts):
    if not ts:
        return ""
    if "T" in ts and ts.endswith("Z"):
        date, clock = ts[:-1].split("T", 1)
        return f"{date} {clock[:5]} UTC"
    return ts


def _simple_bars(items, fmt, hero_id="pikatel", unit_mult=True):
    """Single-metric horizontal bar chart with exact 80%-boundary outlier fade and (1x) multipliers.
    `items` is a list of dicts: {id, label, slot, store, value, badge?}."""
    valid = [it for it in items if it["value"] is not None]
    if not valid:
        return '<p class="muted">No comparable results</p>'
    top = cost_mod.scale([it["value"] for it in valid])
    hero_it = next((it for it in valid if it["id"] == hero_id), None)
    hero_val = hero_it["value"] if hero_it else None
    has_over = any(it["value"] > top for it in valid)
    rows = []
    for it in sorted(valid, key=lambda x: (x["value"], x["id"] != hero_id)):
        v = it["value"]
        is_hero = it["id"] == hero_id
        over = v > top
        w = 100.0 if over else max(cost_mod.CAP_PCT * v / top, 0.8)
        hollow = "" if it["store"] else " hollow"
        cls = (hollow + (" over" if over else "")).strip()
        style = f'--c:var(--e{it["slot"]})'
        m = f' <small class="mult">({cost_mod.mult(v, hero_val)})</small>' if unit_mult and hero_val else ""
        badge = f' <small class="muted">{esc(it["badge"])}</small>' if it.get("badge") else ""
        rows.append(
            f'<div class="ov-row{" hero" if is_hero else ""}">'
            f'<span class="who">{esc(it["label"])}{badge}</span>'
            f'<span class="track"><b class="{cls}" style="width:{w:.2f}%;{style}"></b></span>'
            f'<div class="val">{esc(fmt(v))}{m}</div></div>'
        )
    cls = "ov-rows has-over" if has_over else "ov-rows"
    return f'<div class="{cls}">{"".join(rows)}</div>'


def _stack_scorecard_html(data, cost_data):
    """Top-of-page Stack Scorecard: 3-mo cost/TB hero bar -> Cold/Warm/Stored/Binary cards -> compact table."""
    by_sig = {s["id"]: {c["id"]: c["latest"] for c in s["rollup"]["cards"]} for s in data["signals"]}
    active_sigs = [s["id"] for s in data["signals"]]
    summary = cost_mod.stack_summary(cost_data) if cost_data and cost_data.get("signals") else None
    cost_by_id = {r["id"]: r for r in summary["rows"]} if summary else {}

    stacks = []
    for st in cost_mod.STACKS:
        sid = st["id"]
        colds = [by_sig[s]["cold"].get(st["engines"][s]) for s in active_sigs if "cold" in by_sig[s] and by_sig[s]["cold"].get(st["engines"][s]) is not None]
        warms = [by_sig[s]["warm"].get(st["engines"][s]) for s in active_sigs if "warm" in by_sig[s] and by_sig[s]["warm"].get(st["engines"][s]) is not None]
        sizes = [by_sig[s]["size"].get(st["engines"][s]) for s in active_sigs if "size" in by_sig[s] and by_sig[s]["size"].get(st["engines"][s]) is not None]
        if not (warms or sizes):
            continue
        cr = cost_by_id.get(sid)
        n_sigs = len(sizes)
        badge = f"{n_sigs}/{len(active_sigs)}" if n_sigs < len(active_sigs) else ""
        stacks.append(dict(
            id=sid, label=st["label"], slot=st["slot"], store=st["store"], binary_mib=st["binary_mib"],
            cold=statistics.fmean(colds) if colds else None,
            warm=statistics.fmean(warms) if warms else None,
            size=statistics.fmean(sizes) if sizes else None,
            cost=cr, badge=badge,
        ))
    if not stacks:
        return ""

    months = cost_data["months"] if cost_data else cost_mod.KEPT
    updated = data.get("updated") or max((e.get("time") for e in data.get("engines", []) if e.get("time")), default=None)
    stamp = (f'<span class="updated">last updated <time datetime="{esc(updated)}">{esc(_fmt_updated(updated))}</time></span>'
             if updated else "")
    out = [f'<section class="scorecard"><div class="headline"><div class="headline-title">'
           f'<h1>Observability engine benchmarks</h1>{stamp}</div>{cost_mod.months_bar(months)}</div>',
           '<p class="lead">Full observability stacks averaged equally across logs, metrics, and traces on identical public corpora and checked query oracles. Lower is better.</p>',
           cost_mod.cost_legend()]

    # 1. Featured hero chart: 3-mo cost / raw TB (stacked bars + managed cloud + 80% outlier fade)
    if summary and summary["rows"]:
        slabels = {r["engine"]: r["label"] for r in summary["rows"]}
        sslots = {r["engine"]: r["slot"] for r in summary["rows"]}
        cost_bars = cost_mod.bars(summary["rows"], slabels, sslots,
                                  lambda r: cost_mod.total(r, months), cost_mod.money, cost_mod.PARTS,
                                  summary["rates"], months=months, hero_id="pikatel")
        out.append(
            f'<article class="ov-card cost-card hero-card">'
            f'<div class="metric-heading"><h2 class="kept stack-title" data-prefix="Stack cost">'
            f'Stack cost ({months}-month retention)</h2>'
            f'<small class="muted">$/raw TB · storage + ingest compute + store requests</small></div>'
            f'{cost_bars}</article>'
        )

    # 2. Four compact visual cards: Cold query -> Warm query -> Storage ratio -> Binary size
    cards_html = [
        ('<article class="ov-card"><div class="metric-heading"><h3>Cold query</h3>'
         '<small class="muted">ms · S3 engines</small></div>'
         + _simple_bars([dict(s, value=s["cold"]) for s in stacks if s["cold"] is not None], _fmt_ms)
         + '</article>'),
        ('<article class="ov-card"><div class="metric-heading"><h3>Warm query</h3>'
         '<small class="muted">ms · all engines</small></div>'
         + _simple_bars([dict(s, value=s["warm"]) for s in stacks], _fmt_ms)
         + '</article>'),
        ('<article class="ov-card"><div class="metric-heading"><h3>Storage ratio</h3>'
         '<small class="muted">% of raw input</small></div>'
         + _simple_bars([dict(s, value=s["size"]) for s in stacks], _fmt_pct)
         + '</article>'),
        ('<article class="ov-card"><div class="metric-heading"><h3>Binary size</h3>'
         '<small class="muted">total across stack</small></div>'
         + _simple_bars([dict(s, value=s["binary_mib"]) for s in stacks], _fmt_mib)
         + '</article>'),
    ]
    out.append(f'<div class="score-grid">{"".join(cards_html)}</div>')

    # 3. Compact summary table
    hero_st = next((s for s in stacks if s["id"] == "pikatel"), None)
    hero_cost = cost_mod.total(hero_st["cost"], months) if hero_st and hero_st["cost"] else None
    trows = []
    ordered = sorted(stacks, key=lambda s: cost_mod.total(s["cost"], months) if s["cost"] else float("inf"))
    for s in ordered:
        is_hero = s["id"] == "pikatel"
        def cell(v, hv, fmt):
            if v is None:
                return "—"
            m = f' <small class="mult">({cost_mod.mult(v, hv)})</small>' if hv else ""
            return f"{esc(fmt(v))}{m}"
        c_td = "<td>—</td>"
        if s["cost"]:
            cv = cost_mod.total(s["cost"], months)
            m = f' <small class="mult">({cost_mod.mult(cv, hero_cost)})</small>' if hero_cost else ""
            c_td = (f'<td data-cost-cell data-storage="{s["cost"]["storage"]:.6g}" '
                    f'data-compute="{s["cost"]["compute"]:.6g}" data-requests="{s["cost"]["requests"]:.6g}">'
                    f'<strong>{cost_mod.money(cv)}</strong>{m}</td>')
        badge = f' <small class="muted">{esc(s["badge"])}</small>' if s["badge"] else ""
        trows.append(
            f'<tr class="{"hero-row" if is_hero else ""}">'
            f'<td><i class="sw" style="--c:var(--e{s["slot"]})"></i>{esc(s["label"])}{badge}</td>'
            f'<td>{cell(s["binary_mib"], hero_st["binary_mib"] if hero_st else None, _fmt_mib)}</td>'
            f'<td>{cell(s["size"], hero_st["size"] if hero_st else None, _fmt_pct)}</td>'
            f'<td>{cell(s["cold"], hero_st["cold"] if hero_st else None, _fmt_ms)}</td>'
            f'<td>{cell(s["warm"], hero_st["warm"] if hero_st else None, _fmt_ms)}</td>'
            f'{c_td}</tr>'
        )
    if summary:
        for name, prices, note, url in summary["rates"]:
            rate = prices.get(months)
            attrs = " ".join(f'data-rate-{m}="{p:.6g}"' for m, p in prices.items())
            m = f' <small class="mult">({cost_mod.mult(rate, hero_cost)})</small>' if (rate is not None and hero_cost) else ""
            val = f'<strong>{cost_mod.money(rate)}</strong>{m}' if rate is not None else "—"
            trows.append(
                f'<tr class="managed-row" title="{esc(note)}">'
                f'<td><a href="{esc(url)}" target="_blank" rel="noopener">{esc(name)}</a></td>'
                f'<td>—</td><td>—</td><td>—</td><td>—</td>'
                f'<td data-cost-cell data-managed {attrs}>{val}</td></tr>'
            )
    out.append(
        '<div class="table-wrap score-table-wrap"><table class="score-table" data-score-table>'
        f'<thead><tr><th>Stack</th><th>Binary size</th><th>Storage ratio</th><th>Cold query</th><th>Warm query</th>'
        f'<th data-cost-head>{months}-mo cost / TB</th></tr></thead><tbody>{"".join(trows)}</tbody></table></div></section>'
    )
    return "\n".join(out)


def card_info(card, signal):
    id = card["id"]
    datasets = signal["corpora"]
    if id == "size":
        intro = "Stored bytes after compaction as a percentage of raw input bytes (lower is smaller)."
    elif id == "ingest":
        intro = "CPU seconds to ingest and settle one raw GB."
    elif id == "cold":
        intro = ("Mean first-request latency plus object-store reads before readiness." if signal["split_timing"] else
                 "Mean time from process start to the first answer in each shared query class. Object storage only.")
    else:
        intro = "Mean latency of follow-up queries with fresh parameters on the running process."
    content = f"<p>{esc(intro)}</p>"
    if id in QUERY_METRICS:
        shared = sum(len(c["queries"][id]) for c in datasets)
        total = sum(c["query_total"] for c in datasets)
        content += f"<p>{shared}/{total} query classes · {len(datasets)} datasets</p>"
        group = f'{signal["id"]}-{QUERY_METRICS[id]}'
        content += f'<a href="engines.html#{group}">View individual {id} queries</a>'
    return engines.metric_info(f'{signal["id"]}-{id}-info', card["title"], content)


def signal_card_html(card, signal, slots):
    local = set(signal["rollup"]["local"])
    fmt = _fmt_ms if card["id"] in QUERY_METRICS else (_fmt_pct if card["id"] == "size" else lambda v: f"{num(v)} s/GB")
    items = []
    for e, v in card["latest"].items():
        if v is None:
            continue
        cov = card["coverage"][e]
        badge = f"{cov}/{len(signal['corpora'])}" if cov < len(signal["corpora"]) else ""
        items.append(dict(id=e, label=engine_label(e), slot=slots.get(e, 0), store=e not in local, value=v, badge=badge))
    bars_html = _simple_bars(items, fmt, hero_id=HERO)
    return (f'<article class="ov-card" data-card="{card["id"]}"><div class="metric-heading">'
            f'<h3>{esc(card["title"])}</h3>{card_info(card, signal)}</div>'
            f'{bars_html}</article>')


def page(data, cost_data=None):
    if not data["signals"]:
        return '<div class="headline"><h1>Benchmarks</h1></div><p class="secondary">No suite records available.</p>'
    slots = {e["name"]: e["slot"] for e in data["engines"]}
    labels = {e["name"]: e["label"] for e in data["engines"]}
    out = []
    if cost_data is None or isinstance(cost_data, str):
        cost_data = None
    out.append(_stack_scorecard_html(data, cost_data))

    # Tabbed By-signal drilldown (1 signal visible at a time — compact, zero vertical sprawl!)
    sig_costs = cost_mod.signal_rollups(cost_data) if cost_data else {}
    months = cost_data["months"] if cost_data else cost_mod.KEPT
    tabs = "".join(f'<button type="button" data-sig-tab="{esc(s["id"])}" aria-pressed="{str(i == 0).lower()}">'
                   f'{esc(s["id"])}</button>' for i, s in enumerate(data["signals"]))
    out.append(f'<section class="signal"><div class="sig-head"><h2>By signal</h2>'
               f'<nav class="sig-tabs" aria-label="Signal">{tabs}</nav></div>')
    corpus_notes = []
    for i, signal in enumerate(data["signals"]):
        sid = signal["id"]
        hidden = " hidden" if i > 0 else ""
        cards = []
        if sid in sig_costs:
            sc = sig_costs[sid]
            how = "streamed" if sc["streamed"] else "burst"
            cards.append(
                f'<article class="ov-card cost-card"><div class="metric-heading">'
                f'<h3 class="kept" data-prefix="{esc(sid.capitalize())} cost">{esc(sid.capitalize())} cost ({months}-month retention)</h3>'
                f'<small class="muted">$/raw TB · {sc["datasets"]} datasets ({how})</small></div>'
                + cost_mod.bars(sc["rows"], labels, slots, lambda r: cost_mod.total(r, months),
                                cost_mod.money, cost_mod.PARTS, sc["rates"], months=months, hero_id=HERO)
                + '</article>'
            )
        for card in signal["rollup"]["cards"]:
            if card["id"] in ("cold", "warm", "size"):
                cards.append(signal_card_html(card, signal, slots))
        out.append(f'<div class="sig-panel sig-grid" id="{sid}" data-sig-panel="{sid}"{hidden}>{"".join(cards)}</div>')
        for c in signal["corpora"]:
            sources = "".join(f'<li><a href="{esc(s)}">{esc(s)}</a></li>' for s in c["sources"])
            about = "".join(f"<li>{esc(note)}</li>" for note in c["about"])
            corpus_notes.append(f'<details class="corpus-method"><summary>{esc(c["title"])}</summary>'
                                f'<ul class="method">{about}{sources}</ul></details>')
    out.append("</section>")

    rows = "".join(f'<tr><td><i class="sw" style="--c:var(--e{e["slot"]})"></i>{esc(e["label"])}</td><td>{esc(e["version"])}</td>'
                   f'<td>{"object store" if e["store"] else "local disk"}</td><td>{esc(e["time"])}</td></tr>' for e in data["engines"])
    host = data["host"]
    points = [
        "Lower is better on every chart. Closed bars end at 80% of the track; outliers fill past 80% and fade out so leading engines stay readable.",
        (f"All engines run on {host['cpu']} ({host['cores']} threads), pinned to four processors. " if host else
         "Engines use four processors. Incremental timings can span CPU models. ") +
        "Simulated 10 ms S3 RTT; 512 MiB peak RSS cap for pikatel.",
        "Stack costs bytes-weight datasets within each signal and average logs, metrics, and traces equally. Managed list prices keep all ingested data searchable using each corpus's measured event, span, and active-series densities.",
    ]
    out.append('<details class="about" id="method"><summary>Methodology &amp; pricing</summary><ul class="method">'
               + "".join(f"<li>{esc(p)}</li>" for p in points) +
               '</ul><div class="table-wrap"><table class="engine-table"><thead><tr>'
               f'<th>Engine</th><th>Version</th><th>Data</th><th>Measured</th></tr></thead><tbody>{rows}</tbody></table></div>'
               f'{"".join(corpus_notes)}</details>')
    return "\n".join(out)


def render(data, cost_data=None):
    here = Path(__file__).parent
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>pikatel · observability engine benchmarks</title><style>{(here / "dashboard.css").read_text()}</style></head>
<body class="overview-page"><header><div class="frame mast"><strong>pikatel</strong><span>/</span> benchmarks
<a href="index.html" aria-current="page">Overview</a><a href="cost.html">Cost</a><a href="engines.html">Queries</a><a href="ci.html">CI history</a></div></header>
<main class="frame">{page(data, cost_data)}</main>
<script>const OUTLIER = {cost_mod.OUTLIER}, CAP_PCT = {cost_mod.CAP_PCT}, DEFAULT_MONTHS = {cost_mod.KEPT};
{(here / "cost.js").read_text()}</script></body></html>"""
