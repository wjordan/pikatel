"""What a terabyte costs to ingest and keep on each engine and full stack, at cloud list prices."""
import statistics
from pathlib import Path

from suite import catalog, cost as pricing, score
from . import engines, overview
from .engines import HERO, SIGNALS, esc, normalize_records, num, uses_store

# AWS us-east-1 list prices in dollars, read 2026-11-20.
PRICES = (("vcpu_hour", pricing.VCPU_H, "Fargate Linux/x86, a vCPU for an hour"),
          ("bucket_gb_month", pricing.S3_GB_MO, "S3 Standard, a GB for a month"),
          ("disk_gb_month", 0.08, "EBS gp3, a GB for a month"),
          ("write_1k", pricing.S3_PUT_1K, "S3 PUT, COPY, POST or LIST, a thousand requests"),
          ("read_1k", pricing.S3_GET_1K, "S3 GET or HEAD, a thousand requests"))
PRICE = {name: dollars for name, dollars, _ in PRICES}
MONTHS, KEPT = (0, 1, 3, 6, 12), 3
OUTLIER = 4
CAP_PCT = 80.0  # Closed bars end at 80%; outliers extend solidly to 80% and fade from 80% to 100%.
TB = 1000  # GB

STACKS = (
    dict(id="pikatel", label="pikatel", engines=dict(logs="pikatel", metrics="pikatel", traces="pikatel"),
         binary_mib=8.2, slot=1, store=True),
    dict(id="grafana", label="Grafana OSS", engines=dict(logs="loki", metrics="mimir", traces="tempo"),
         binary_mib=377.0, slot=5, store=True),
    dict(id="victoria", label="Victoria", engines=dict(logs="victorialogs", metrics="victoriametrics", traces="victoriatraces"),
         binary_mib=77.0, slot=6, store=False),
    dict(id="greptimedb", label="GreptimeDB", engines=dict(logs="greptimedb", metrics="greptimedb", traces="greptimedb"),
         binary_mib=605.0, slot=7, store=True),
    dict(id="openobserve", label="OpenObserve", engines=dict(logs="openobserve", metrics="openobserve", traces="openobserve"),
         binary_mib=195.0, slot=9, store=True),
    dict(id="clickhouse", label="ClickHouse", engines=dict(logs="clickhouse", metrics="clickhouse", traces="clickhouse"),
         binary_mib=852.0, slot=8, store=True),
)

# Measured corpus densities (used to price Datadog/Grafana Cloud consistently when records omit span/step counts).
SPANS_PER_GB = {
    "crisp-2611-400req": 3_803_931.0,
    "rcaeval-re2ob-100req": 2_019_346.0,
}
SERIES_PER_TB_MO = {
    "node-exporter-1638x60": 361_690.0,
    "tsbs-devops-2020x360": 241_127.0,
    "synthetic-fleet-3300x480": 397_942.0,
    "synthetic-fleet-16500x480": 397_942.0,
}
GRAFANA_DPM_SERIES_PER_TB = (1e12 / 16.0) / (30 * 24 * 60)  # 62.5B samples/TB at 16 B/sample / 43,200 samples/series/mo


def cost(rec):
    """Dollars for one raw TB: `compute` and `requests` to ingest and settle it, and
    `storage` for each month it is kept. None unless the record's lifecycle checked out."""
    if engines.status(rec)[0] != "ok" or engines.incomplete_ingest(rec):
        return None
    phases = [rec["phases"]["ingest"], rec["phases"]["settle"]]
    raw_gb = rec["corpus"]["raw_bytes"] / score.GB
    if not raw_gb:
        return None
    per_tb = lambda total: total / raw_gb * TB
    store = uses_store(rec)
    write_units = sum(pricing.priced_write_requests(p) for p in phases)
    return dict(
        cpu=sum(p["cpu_s"] for p in phases) / raw_gb,
        density=phases[1]["stored_bytes"] / rec["corpus"]["raw_bytes"],
        compute=per_tb(sum(p["cpu_s"] for p in phases)) / 3600 * PRICE["vcpu_hour"],
        requests=per_tb(write_units) * PRICE["write_1k"] / 1000 if store else 0.0,
        storage=phases[1]["stored_bytes"] / rec["corpus"]["raw_bytes"] * TB * PRICE["bucket_gb_month" if store else "disk_gb_month"],
    )


def managed_rates(signal, events_per_gb=None, spans_per_gb=None, series_per_tb=None):
    """Published list prices per raw TB for Grafana Cloud Pro and Datadog across `MONTHS`."""
    ingest = TB * 0.10
    grafana_url = "https://grafana.com/pricing/"
    datadog_url = "https://www.datadoghq.com/pricing/list/"

    if signal == "logs":
        grafana = ("Grafana Cloud Pro",
                   {m: TB * 0.45 + max(0, m - 1) * TB * 0.10 for m in MONTHS},
                   "$0.05/GB processed + $0.40/GB written (first 30d included), +$0.10/GB per extra 30d.",
                   grafana_url)
        dd_prices = {0: ingest}
        dd_note = "$0.10/GB ingested"
        if events_per_gb:
            m_events = events_per_gb * TB / 1e6
            dd_prices[1] = ingest + 2.50 * m_events
            for m in (3, 6, 12):
                dd_prices[m] = ingest + 0.60 * m * m_events
            dd_note = (f"{events_per_gb:,.0f} events/GB: $100/TB ingest; Standard $2.50/M (1 mo); "
                       "Flex Starter $0.60/M/mo (3–12 mo).")
        return [grafana, ("Datadog", dd_prices, dd_note, datadog_url)]

    if signal == "traces":
        grafana = ("Grafana Cloud Pro",
                   {m: TB * 0.45 + max(0, m - 1) * TB * 0.10 for m in MONTHS},
                   "$0.05/GB processed + $0.40/GB written (first 30d included), +$0.10/GB per extra 30d.",
                   grafana_url)
        dd_prices = {0: ingest}
        dd_note = "$0.10/GB ingested above APM host allowance."
        if spans_per_gb:
            m_spans = spans_per_gb * TB / 1e6
            for m in (1, 3, 6, 12):
                dd_prices[m] = ingest + 1.70 * m_spans
            dd_note = f"{spans_per_gb:,.0f} spans/GB: $100/TB ingest + $1.70/M indexed spans (15d standard retention)."
        return [grafana, ("Datadog", dd_prices, dd_note,
                          "https://docs.datadoghq.com/account_management/billing/apm_tracing_profiler/")]

    if signal == "metrics":
        gc_price = GRAFANA_DPM_SERIES_PER_TB / 1000.0 * 6.50
        grafana = ("Grafana Cloud Pro",
                   {m: gc_price for m in MONTHS},
                   "$6.50 per 1,000 DPM-normalized active series (13-month retention included; 62.5B samples/TB at 16 B/sample).",
                   grafana_url)
        rates = [grafana]
        if series_per_tb:
            dd_price = series_per_tb * 0.05
            rates.append(("Datadog",
                          {m: dd_price for m in MONTHS},
                          f"{series_per_tb:,.0f} active series per raw TB/mo at $0.05/series/mo (15-month retention included).",
                          datadog_url))
        return rates

    return []


def build(records):
    """The page payload (plain JSON). A signal shows its streamed benchmarks where pikatel
    has them, and otherwise the ones loaded in one burst."""
    records = normalize_records(records)
    newest = {}
    for r in sorted((r for r in records if r.get("seed") == 1), key=overview.epoch):
        newest[r["benchmark"], r["engine"]["name"]] = r
    order = [b.id for b in catalog.BENCHMARKS]
    hero = sorted((key for key, engine in newest if engine == HERO),
                  key=lambda k: (order.index(k) if k in order else len(order), k))
    signals, seen = [], {}
    for signal in SIGNALS:
        streamed = [k for k in hero if k.startswith(signal + "-stream/")]
        datasets = []
        for key in streamed or [k for k in hero if k.startswith(signal + "/")]:
            rows = []
            hero_rec = newest[key, HERO]
            for (bench, engine), rec in newest.items():
                if bench == key and rec["corpus"]["sha256"] == hero_rec["corpus"]["sha256"]:
                    seen.setdefault(engine, rec)
                    rows.append(dict(engine=engine, time=rec["time"], store=uses_store(rec),
                                     why=engines.STATUS.get(engines.status(rec)[0]),
                                     **(cost(rec) or {})))
            corpus = hero_rec["corpus"]
            cid = key.split("/", 1)[1]
            ingest = hero_rec["phases"].get("ingest", {})
            raw_bytes = corpus["raw_bytes"]
            raw_gb = raw_bytes / score.GB
            rate = raw_gb / ingest["stream_s"] * 86400 if ingest.get("stream_s") else None
            events_per_gb = corpus["rows"] / raw_gb if signal == "logs" and corpus.get("rows") and raw_gb else None
            spans_per_gb = SPANS_PER_GB.get(cid) if signal == "traces" else None
            series_per_tb = SERIES_PER_TB_MO.get(cid) if signal == "metrics" else None
            datasets.append(dict(
                id=key, title=overview.describe(key)["title"], raw_bytes=raw_bytes, rate=rate,
                events_per_gb=events_per_gb, spans_per_gb=spans_per_gb, series_per_tb=series_per_tb,
                minutes=ingest.get("stream_s", 0) / 60, rows=rows,
            ))
        if datasets:
            signals.append(dict(id=signal, streamed=bool(streamed), datasets=datasets))
    info = [dict(name=e, label=overview.engine_label(e), slot=engines.SLOTS.get(e, 0), version=engines.version(r["engine"]),
                 time=r["time"][:10], store=uses_store(r))
            for e, r in sorted(seen.items(), key=lambda kv: (kv[0] != HERO, engines.SLOTS.get(kv[0], 99)))]
    return dict(signals=signals, engines=info, months=KEPT)


def signal_rollups(data):
    """Bytes-weighted per-engine cost and managed rates for each signal."""
    out = {}
    for sig in data["signals"]:
        sid = sig["id"]
        by_eng = {}
        for d in sig["datasets"]:
            rb = d.get("raw_bytes") or 1
            for r in d["rows"]:
                if "storage" not in r:
                    continue
                acc = by_eng.setdefault(r["engine"], dict(w=0.0, compute=0.0, requests=0.0, storage=0.0,
                                                          density=0.0, cpu=0.0, store=r["store"], count=0, time=""))
                acc["w"] += rb
                acc["compute"] += r["compute"] * rb
                acc["requests"] += r["requests"] * rb
                acc["storage"] += r["storage"] * rb
                acc["density"] += r["density"] * rb
                acc["cpu"] += r["cpu"] * rb
                acc["count"] += 1
                acc["time"] = max(acc["time"], r["time"])
        rows = []
        for eng, acc in by_eng.items():
            w = acc["w"] or 1.0
            rows.append(dict(engine=eng, store=acc["store"], count=acc["count"], total_ds=len(sig["datasets"]),
                             time=acc["time"], compute=acc["compute"] / w, requests=acc["requests"] / w,
                             storage=acc["storage"] / w, density=acc["density"] / w, cpu=acc["cpu"] / w))
        # Bytes-weighted managed densities for this signal
        ev_w = [(d["raw_bytes"], d["events_per_gb"]) for d in sig["datasets"] if d.get("events_per_gb")]
        sp_w = [(d["raw_bytes"], d["spans_per_gb"]) for d in sig["datasets"] if d.get("spans_per_gb")]
        sr_w = [(d["raw_bytes"], d["series_per_tb"]) for d in sig["datasets"] if d.get("series_per_tb")]
        wmean = lambda pairs: sum(w * v for w, v in pairs) / sum(w for w, _ in pairs) if pairs else None
        rates = managed_rates(sid, events_per_gb=wmean(ev_w), spans_per_gb=wmean(sp_w), series_per_tb=wmean(sr_w))
        out[sid] = dict(id=sid, streamed=sig["streamed"], rows=rows, rates=rates, datasets=len(sig["datasets"]))
    return out


def stack_summary(data):
    """Equal-weight rollup across logs, metrics, and traces for each full stack + managed providers."""
    by_sig = signal_rollups(data)
    active_sigs = [s for s in SIGNALS if s in by_sig]
    rows = []
    for stack in STACKS:
        per_sig = {}
        for sid in active_sigs:
            target = stack["engines"][sid]
            match = next((r for r in by_sig[sid]["rows"] if r["engine"] == target), None)
            if match:
                per_sig[sid] = match
        if not per_sig:
            continue
        vals = list(per_sig.values())
        rows.append(dict(
            id=stack["id"], engine=stack["id"], label=stack["label"], slot=stack["slot"],
            store=stack["store"], binary_mib=stack["binary_mib"],
            signals=len(per_sig), total_signals=len(active_sigs), per_signal=per_sig,
            compute=statistics.fmean(v["compute"] for v in vals),
            requests=statistics.fmean(v["requests"] for v in vals),
            storage=statistics.fmean(v["storage"] for v in vals),
            density=statistics.fmean(v["density"] for v in vals),
            cpu=statistics.fmean(v["cpu"] for v in vals),
            time=max(v["time"] for v in vals),
        ))
    managed = []
    for name in ("Grafana Cloud Pro", "Datadog"):
        by_m = {m: [] for m in MONTHS}
        notes, url = [], ""
        for sid in active_sigs:
            for rname, prices, note, rurl in by_sig[sid]["rates"]:
                if rname == name:
                    url = url or rurl
                    notes.append(f"{sid}: {note}")
                    for m in MONTHS:
                        if m in prices:
                            by_m[m].append(prices[m])
        prices = {m: statistics.fmean(vs) for m, vs in by_m.items() if vs}
        if prices:
            managed.append((name, prices, " ".join(notes), url))
    return dict(rows=rows, rates=managed, signals=active_sigs, by_signal=by_sig)


# ---- HTML: complete without JavaScript at `KEPT` months; the month buttons need it ----

def money(v):
    return f"${v:,.0f}" if v >= 100 else f"${v:.1f}" if v >= 10 else f"${v:.2f}"


def mult(v, hero_v):
    if not hero_v or v is None:
        return ""
    r = v / hero_v
    if r <= 1.005:
        return "1x"
    if r >= 100:
        return f"{r:,.0f}x"
    if r >= 10:
        return f"{r:.0f}x"
    return f"{r:.1f}x"


def total(row, months):
    return row["compute"] + row["requests"] + months * row["storage"]


def scale(values):
    """The value `CAP_PCT` (80%) stands for: the largest within `OUTLIER` medians.
    Closed bars end at or before 80%; outliers extend solidly to 80% and fade from 80% to 100%."""
    pos = [v for v in values if v > 0]
    if not pos:
        return 1.0
    med = statistics.median(pos)
    return max((v for v in pos if v <= OUTLIER * med), default=min(pos)) or 1.0


PARTS = (("storage", "Storage"), ("compute", "Ingest compute"), ("requests", "Store requests"))


def bars(rows, labels, slots, value, text, parts=None, rates=(), months=KEPT, hero_id=HERO, show_mult=True):
    """One row per engine/stack, smallest first. Closed bars end at `CAP_PCT` (80%); outliers fade 80%->100%."""
    all_vals = [value(r) for r in rows if "storage" in r] + [prices[months] for _, prices, _, _ in rates if months in prices]
    top = scale(all_vals)
    hero_row = next((r for r in rows if r["engine"] == hero_id and "storage" in r), None)
    hero_val = value(hero_row) if hero_row else None
    has_over = any(v > top for v in all_vals)
    out = []
    for r in rows:
        style = f'--c:var(--e{slots.get(r["engine"], 0)})'
        hollow = "" if r["store"] else " hollow"
        is_hero = r["engine"] == hero_id
        data_attrs = ""
        if "storage" not in r:
            track, val = "", f'<span title="{esc(r.get("why") or "no checked measurement")}">—</span>'
            sort_v = float("inf")
        elif parts:
            v = value(r)
            sort_v = v
            data_attrs = "".join(f' data-{name}="{r[name]:.6g}"' for name, _ in parts)
            over = " over" if v > top else ""
            pieces = "".join(
                f'<i data-part="{name}" style="width:{CAP_PCT * amount(r) / top:.2f}%" title="{esc(label)} {money(amount(r))}"></i>'
                for (name, label), amount in zip(parts, (lambda r: r["storage"] * months, lambda r: r["compute"], lambda r: r["requests"]))
                if r[name] > 0
            )
            track = f'<span class="stack{hollow}{over}" style="{style}">{pieces}</span>'
            m = f' <small class="mult">({mult(v, hero_val)})</small>' if show_mult and hero_val else ""
            val = f"{text(v)}{m}"
        else:
            v = value(r)
            sort_v = v
            over = " over" if v > top else ""
            w = min(max(CAP_PCT * v / top, 0.6), 100.0) if not over else 100.0
            track = f'<b class="{(hollow + over).strip()}" style="width:{w:.2f}%;{style}"></b>'
            m = f' <small class="mult">({mult(v, hero_val)})</small>' if show_mult and hero_val else ""
            val = f"{text(v)}{m}"
        badge = ""
        if r.get("signals") and r.get("total_signals") and r["signals"] < r["total_signals"]:
            badge = f' <small class="muted">{r["signals"]}/{r["total_signals"]}</small>'
        html = (f'<div class="ov-row{" hero" if is_hero else ""}"{data_attrs}><span class="who">{esc(labels[r["engine"]])}{badge}</span>'
                f'<span class="track">{track}</span><div class="val">{val}</div></div>')
        out.append((sort_v, not is_hero, html))
    for name, prices, note, url in rates:
        rate = prices.get(months)
        attrs = " ".join(f'data-rate-{m}="{price:.6g}"' for m, price in prices.items())
        hidden = "" if rate is not None else " hidden"
        over = " over" if (rate is not None and rate > top) else ""
        w = (100.0 if over else CAP_PCT * rate / top) if rate is not None else 0.0
        m = f' <small class="mult">({mult(rate, hero_val)})</small>' if show_mult and hero_val and rate is not None else ""
        val = f"{money(rate)}{m}" if rate is not None else "—"
        html = (f'<div class="ov-row" data-managed {attrs}{hidden} title="{esc(note)}">'
                f'<a class="who" href="{esc(url)}" target="_blank" rel="noopener">{esc(name)}</a>'
                f'<span class="track"><span class="stack{over}" style="--c:var(--muted)">'
                f'<i data-part="rate" style="width:{w:.2f}%"></i></span></span>'
                f'<div class="val">{val}</div></div>')
        out.append((rate if rate is not None else float("inf"), True, html))
    cls = "ov-rows has-over" if has_over else "ov-rows"
    return f'<div class="{cls}">' + "".join(h for _, _, h in sorted(out, key=lambda item: item[:2])) + "</div>"


def months_bar(selected=KEPT):
    choices = "".join(f'<button type="button" data-months="{m}" aria-pressed="{str(m == selected).lower()}">'
                      f'{str(m) + " mo" if m else "Ingest only"}</button>'
                      for m in MONTHS)
    return f'<div class="months" role="group" aria-label="Storage retention">{choices}</div>'


def cost_legend():
    return ('<p class="storage">'
            '<span><b class="solid"></b>Storage</span>'
            '<span><b class="solid" data-part="compute"></b>Ingest compute</span>'
            '<span><b class="solid" data-part="requests"></b>Store requests</span>'
            '<span><b class="hollow"></b>Local disk (EBS)</span></p>')


def headline(data):
    """Kept for backward compatibility; overview.py renders the full Stack Scorecard directly."""
    return ""


def page(data):
    out = [f'<div class="headline"><h1>Cost per raw TB</h1>{months_bar(data["months"])}</div>']
    if not data["signals"]:
        return "\n".join(out + ['<p class="secondary">No suite records available.</p>'])
    labels = {e["name"]: e["label"] for e in data["engines"]}
    slots = {e["name"]: e["slot"] for e in data["engines"]}
    out.append(cost_legend())

    # Top: Full-stack cost rollup
    summary = stack_summary(data)
    stack_labels = {r["engine"]: r["label"] for r in summary["rows"]}
    stack_slots = {r["engine"]: r["slot"] for r in summary["rows"]}
    if summary["rows"]:
        stack_bars = bars(summary["rows"], stack_labels, stack_slots,
                          lambda r: total(r, data["months"]), money, PARTS, summary["rates"],
                          months=data["months"], hero_id="pikatel")
        trows = []
        hero_r = next((r for r in summary["rows"] if r["engine"] == "pikatel"), None)
        hero_tot = total(hero_r, data["months"]) if hero_r else None
        for r in sorted(summary["rows"], key=lambda x: total(x, data["months"])):
            t = total(r, data["months"])
            cells = "".join(
                f'<td>{money(total(r["per_signal"][s], data["months"])) if s in r["per_signal"] else "—"}</td>'
                for s in summary["signals"]
            )
            m = f' <small class="muted">({mult(t, hero_tot)})</small>' if hero_tot else ""
            trows.append(f'<tr class="{"hero-row" if r["engine"] == "pikatel" else ""}">'
                         f'<td>{esc(r["label"])}</td>{cells}<td><strong>{money(t)}</strong>{m}</td></tr>')
        sig_heads = "".join(f'<th class="cap">{esc(s)}</th>' for s in summary["signals"])
        out.append(
            '<section class="stack-cost-grid">'
            f'<article class="ov-card cost-card hero-card"><div class="metric-heading"><h2 class="kept">'
            f'Stack cost ({data["months"]}-month retention)</h2><small class="muted">$/raw TB · equal weight across signals</small></div>'
            f'{stack_bars}</article>'
            f'<article class="ov-card"><div class="metric-heading"><h3>Per-signal 3-mo cost / TB</h3></div>'
            f'<div class="table-wrap"><table class="score-table"><thead><tr><th>Stack</th>{sig_heads}<th>Average</th></tr></thead>'
            f'<tbody>{"".join(trows)}</tbody></table></div></article></section>'
        )

    # Below: Tabbed per-signal dataset breakdown (1 focused card per dataset instead of 3!)
    tabs = "".join(f'<button type="button" data-sig-tab="{esc(s["id"])}" aria-pressed="{str(i == 0).lower()}">'
                   f'{esc(s["id"])} <small class="muted">({len(s["datasets"])})</small></button>'
                   for i, s in enumerate(data["signals"]))
    out.append(f'<section class="signal"><div class="sig-head"><h2>By dataset</h2>'
               f'<nav class="sig-tabs" aria-label="Signal">{tabs}</nav></div>')
    for i, sig in enumerate(data["signals"]):
        hidden = " hidden" if i > 0 else ""
        how = "Streamed on wall clock" if sig["streamed"] else "Burst ingest"
        cards = []
        for d in sig["datasets"]:
            pace = f' · {num(d["rate"])} GB/day' if d["rate"] else ""
            rates = managed_rates(sig["id"], d.get("events_per_gb"), d.get("spans_per_gb"), d.get("series_per_tb"))
            card = (f'<article class="ov-card cost-card"><div class="metric-heading">'
                    f'<h3>{esc(d["title"])}</h3><small class="muted">{esc(how + pace)}</small></div>'
                    + bars(d["rows"], labels, slots, lambda r: total(r, data["months"]), money, PARTS, rates,
                           months=data["months"])
                    + '</article>')
            cards.append(card)
        out.append(f'<div class="sig-panel cost-datasets" data-sig-panel="{esc(sig["id"])}"{hidden}>{"".join(cards)}</div>')
    out.append("</section>")

    prices = "".join(f"<tr><td>{esc(what)}</td><td>${dollars:g}</td></tr>" for _, dollars, what in PRICES)
    erows = "".join(f'<tr><td><i class="sw" style="--c:var(--e{e["slot"]})"></i>{esc(e["label"])}</td><td>{esc(e["version"])}</td>'
                    f'<td>{"object store" if e["store"] else "local disk"}</td><td>{esc(e["time"])}</td></tr>' for e in data["engines"])
    points = [
        "Cost per raw TB ingested: Fargate vCPU time for ingest + settle, S3 PUT/LIST/GET requests, and S3 Standard (or EBS gp3 for local-disk engines) storage for the selected retention.",
        "Stack cost bytes-weights datasets within each signal (so small fixtures do not distort S3 request scaling) and averages logs, metrics, and traces equally.",
        "Closed bars end at 80% of the track (the largest non-outlier). Outliers fill solidly past 80% and fade out to 100%.",
        "Excluded: query compute, memory, idle cluster headroom, EBS replication/free space, and network egress.",
    ]
    out.append('<details class="about" id="method"><summary>Methodology and prices</summary><ul class="method">'
               + "".join(f"<li>{esc(p)}</li>" for p in points) + '</ul><div class="table-wrap"><table class="engine-table">'
               f'<thead><tr><th>AWS us-east-1 list price</th><th></th></tr></thead><tbody>{prices}</tbody></table></div>'
               '<div class="table-wrap"><table class="engine-table"><thead><tr><th>Engine</th><th>Version</th><th>Data</th>'
               f'<th>Measured</th></tr></thead><tbody>{erows}</tbody></table></div></details>')
    return "\n".join(out)


def render(data):
    here = Path(__file__).parent
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cost · pikatel</title><style>{(here / "dashboard.css").read_text()}</style></head>
<body class="overview-page cost-page"><header><div class="frame mast"><strong>pikatel</strong><span>/</span> benchmarks
<a href="index.html">Overview</a><a href="cost.html" aria-current="page">Cost</a><a href="engines.html">Queries</a><a href="ci.html">CI history</a></div></header>
<main class="frame">{page(data)}</main>
<script>const OUTLIER = {OUTLIER}, CAP_PCT = {CAP_PCT}, DEFAULT_MONTHS = {KEPT};
{(here / "cost.js").read_text()}</script></body></html>"""
