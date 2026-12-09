"""Areas, headline values and the acceptance rule (see SPEC.md)."""
import math
import statistics

from . import cost

GB = 1e9
# How far an area may move between runs of one binary before it counts as a change:
# about twice the widest movement seen over repeated runs on the development host
# (time 4.1%, instructions 0.29%, bytes 0.02%). If comparing a binary with itself is not
# neutral, widen the band here. Most counts repeat exactly. Elapsed time is trusted less
# on a host without a performance counter: such hosts are shared virtual machines.
COUNT, BYTES, CPU, TIME, ROUNDS, RSS = "count", "bytes", "cpu", "time", "rounds", "rss"
BAND = {COUNT: 0.0, BYTES: 0.001, "instructions": 0.005, "cpu_s": 0.30, TIME: 0.08, ROUNDS: 0.04, RSS: 0.05}
SHARED_HOST_TIME_BAND = 0.30
# The bytes whose transfer takes as long as one round trip. A request to S3 sees its first
# byte after about 30 ms and then about 55 MiB/s (Durner, Leis and Neumann, VLDB 2023).
ROUND_BYTES = 1.5 * (1 << 20)

# Maximum per-area regression allowed when a write/storage/memory tradeoff achieves a net TCO win.
# Query areas are never included here: queries are strictly guarded against regressions.
COST_TRADE_CAPS = {
    "density": 1.05,
    "live_density": 1.05,
    "ingest_cpu": 1.15,
    "write_requests": 1.15,
    "peak_rss": 1.15,
}
QUERY_PREFIXES = ("query_time.", "query_cpu.", "cold_time.", "read_rounds.", "read_requests.", "read_bytes.")
COST_IMPROVE_THRESHOLD = 0.98   # require at least 2% net TCO reduction to accept a cost trade
COST_MAX_PROFILE_REGRESS = 1.01  # no applicable TCO profile for that signal may worsen > 1%


def items(record, unit):
    """Yields (area, item, value, kind) for one record. `unit` is `instructions` or `cpu_s`."""
    signal, _, name = record["benchmark"].partition("/")
    phases = record["phases"]
    if signal == "coverage":
        yield signal, "failing", sum(1 for n, p in phases.items() if n.startswith("case.") and not p["pass"]), COUNT
        return
    usable = {n: p for n, p in phases.items() if p["status"] == "ok"}
    raw = record["corpus"]["raw_bytes"]
    if "ingest" in usable and "settle" in usable and usable.get("verify"):
        ingest, settle = usable["ingest"], usable["settle"]
        # Sizes are per raw byte, never per stored byte: storing less must not count against another area.
        yield f"density.{signal}", name, settle["stored_bytes"] / raw, BYTES
        yield f"ingest_cpu.{signal}", name, (ingest[unit] + settle[unit]) / (raw / GB), CPU
        if "live_density" in ingest:
            yield f"live_density.{signal}", name, ingest["live_density"], BYTES
        rss = cost.peak_rss_bytes(usable)
        if rss > 0:
            yield f"peak_rss.{signal}", name, rss, RSS
        store = record.get("engine", {}).get("config", {}).get("object_store", True)  # False: the engine keeps its data on local disk
        if store:
            write_reqs = cost.priced_write_requests(ingest) + cost.priced_write_requests(settle)
            yield f"write_requests.{signal}", name, write_reqs / (raw / GB), COUNT
            yield f"write_bytes.{signal}", name, (ingest["bytes_in"] + settle["bytes_in"]) / raw, BYTES
        for phase_name, phase in usable.items():
            if not phase_name.startswith("query."):
                continue
            query, temperature = phase_name[len("query."):].rsplit(".", 1)
            item = f"{name}:{query}"
            if temperature == "cold":
                if store:
                    yield f"read_bytes.{signal}", item, phase["bytes_out"] / raw, BYTES
                    yield f"read_requests.{signal}", item, cost.priced_read_requests(phase), COUNT
                if store and "rounds" in phase:
                    yield f"read_rounds.{signal}", item, phase["rounds"] + phase["bytes_out"] / ROUND_BYTES, ROUNDS
                yield f"cold_time.{signal}", item, phase["wall_s"], TIME
            else:
                yield f"query_time.{signal}", item, phase["wall_s"], TIME
                yield f"query_cpu.{signal}", item, phase[unit], CPU


# Added to each item before the mean: keeps zeros usable and near-empty queries from
# dominating an area. A few milliseconds of time or of CPU is mostly process jitter: one
# binary's instruction count for a query moves by up to a million with thread scheduling.
FLOOR = {
    "read_bytes": 1e-5,
    "read_rounds": 0.1,
    "read_requests": 1.0,
    "write_bytes": 1e-5,
    "write_requests": 1.0,
    "peak_rss": float(1 << 20),
    "coverage": 1.0,
    "cold_time": 5e-3,
    "query_time": 5e-3,
    "instructions": 1e7,
    "cpu_s": 3e-3,
}


def floor(area, kind, unit):
    return FLOOR.get(unit if kind == CPU else area.split(".")[0], 0.0)


def unit_for(*record_sets):
    """Instruction counts only when every record has them."""
    for records in record_sets:
        for r in records:
            if any("cpu_s" in p and "instructions" not in p for p in r["phases"].values()):
                return "cpu_s"
    return "instructions"


def band(area, kind, unit):
    if area == "read_requests.logs":
        return 0.006  # Unchanged engines varied by up to 0.29% across archived CI comparisons.
    if kind == TIME:
        return BAND[TIME] if unit == "instructions" else SHARED_HOST_TIME_BAND
    return BAND[unit if kind == CPU else kind]


def areas(records, unit):
    """{area: {"kind", "floor", "items": {item: value}}} for the records of one run."""
    out = {}
    for record in records:
        for area, item, value, kind in items(record, unit):
            entry = out.setdefault(area, {"kind": kind, "floor": floor(area, kind, unit), "items": {}})
            entry["items"][item] = value
    return out


def headline(entry):
    values = [v + entry["floor"] for v in entry["items"].values()]
    return math.exp(statistics.fmean(math.log(v) for v in values))


def ratio(a, b):
    """Geometric mean over shared items of (b + floor) / (a + floor)."""
    shared = sorted(a["items"].keys() & b["items"].keys())
    if not shared:
        return None
    floor = a["floor"]
    return math.exp(statistics.fmean(math.log((b["items"][i] + floor) / (a["items"][i] + floor)) for i in shared))


def compare(a_records, b_records):
    """Rows of (area, ratio, band, verdict), derived TCO profiles, and overall verdict for B against A."""
    unit = unit_for(a_records, b_records)
    a, b = areas(a_records, unit), areas(b_records, unit)
    rows, incorrect = {}, [r["benchmark"] for r in b_records if not r["correct"]]
    for area in sorted(a.keys() | b.keys()):
        if area not in a or area not in b:  # an area only B has is new, not a result
            rows[area] = (None, None, "new" if area in b else "missing")
            continue
        r, width = ratio(a[area], b[area]), band(area, a[area]["kind"], unit)
        if r is None or a[area]["items"].keys() - b[area]["items"].keys():
            verdict = "missing"
        else:
            verdict = "worse" if r > 1 + width else "better" if r < 1 - width else "same"
        rows[area] = (r, width, verdict)
    # 1. Query-local trades (strict):
    # - Running a query on more threads spends CPU to save a larger factor of time.
    # - Bytes read cost the time they take to arrive (`read_rounds`).
    # - Parallel range GETs (`read_requests`) may grow only if they reduce `read_rounds`
    #   by a larger factor without regressing `cold_time`.
    # - S3 PUT ingress (`write_bytes`) is $0/GB; its real costs are priced in `ingest_cpu` and
    #   `write_requests`, so `write_bytes` increases are reported as `priced`.
    for area, (r, width, verdict) in list(rows.items()):
        if verdict != "worse":
            continue
        if area.startswith("query_cpu."):
            time_row = rows.get(area.replace("query_cpu.", "query_time."))
            if time_row and time_row[2] == "better" and r * time_row[0] < 1:
                rows[area] = (r, width, "traded")
        elif area.startswith("read_bytes."):
            rounds_row = rows.get(area.replace("read_bytes.", "read_rounds."))
            if rounds_row and rounds_row[2] in ("better", "same"):
                rows[area] = (r, width, "priced")
        elif area.startswith("read_requests."):
            rounds_row = rows.get(area.replace("read_requests.", "read_rounds."))
            cold_row = rows.get(area.replace("read_requests.", "cold_time."))
            if (
                rounds_row
                and rounds_row[2] == "better"
                and (not cold_row or cold_row[2] != "worse")
                and r * rounds_row[0] < 1
            ):
                rows[area] = (r, width, "traded")
        elif area.startswith("write_bytes."):
            rows[area] = (r, width, "priced")

    # 2. TCO-aware write/storage/memory tradeoffs:
    # A bounded regression on density/live_density/ingest_cpu/write_requests/peak_rss for a signal
    # is accepted as `cost-traded` when net monthly TCO improves meaningfully (<= 0.98) without
    # hurting any other TCO profile for that signal (> 1.01) AND with zero query regressions.
    costs = cost.compare_costs(a_records, b_records, unit=unit)
    signals = {area.split(".", 1)[1] for area in rows if "." in area}
    for sig in sorted(signals):
        sig_cost_areas = [
            (area, area.split(".", 1)[0], rows[area])
            for area in rows
            if area.endswith(f".{sig}") and area.split(".", 1)[0] in COST_TRADE_CAPS
        ]
        worse_cost = [(area, prefix, row) for area, prefix, row in sig_cost_areas if row[2] == "worse"]
        if not worse_cost:
            continue
        has_better_cost = any(row[2] == "better" for _, _, row in sig_cost_areas)
        query_bad = any(
            rows[area][2] in ("worse", "missing")
            for area in rows
            if area.endswith(f".{sig}") and area.startswith(QUERY_PREFIXES)
        )
        within_caps = all(row[0] is not None and row[0] <= COST_TRADE_CAPS[prefix] for _, prefix, row in worse_cost)
        sig_profiles = [p for p in costs.values() if p["signal"] == sig]
        if (
            not incorrect
            and not query_bad
            and has_better_cost
            and within_caps
            and sig_profiles
            and min(p["ratio"] for p in sig_profiles) <= COST_IMPROVE_THRESHOLD
            and max(p["ratio"] for p in sig_profiles) <= COST_MAX_PROFILE_REGRESS
        ):
            for area, _, (r, width, _) in worse_cost:
                rows[area] = (r, width, "cost-traded")

    verdicts = {v for *_, v in rows.values()}
    if incorrect or verdicts & {"worse", "missing"}:
        overall = "reject"
    else:
        overall = "accept" if "better" in verdicts else "neutral"
    return {
        "unit": unit,
        "rows": [(area, *row) for area, row in rows.items()],
        "costs": costs,
        "incorrect": incorrect,
        "verdict": overall,
    }
