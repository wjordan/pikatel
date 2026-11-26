"""Derived monthly observability TCO ($/raw-TB/month) from benchmark suite records.

Uses the AWS us-east-1 list rates from bench/cost/model.py so engine tradeoffs across
storage density, ingest CPU, S3 request classes, working-set RAM, and cold retrieval can
be judged by total cost rather than any single isolated metric.
"""
import math
import statistics

GB = 1e9
TB_IN_GB = 1000.0
HOURS = 730.0
DAYS = HOURS / 24.0

# AWS us-east-1 list rates (see bench/cost/model.py and bench/cost/README.md).
S3_GB_MO = 0.023
S3_PUT_1K = 0.005       # Class A: PUT, LIST, COPY, POST (multipart)
S3_GET_1K = 0.0004      # Class B: GET, HEAD; DELETE is $0
CLASS_B_WEIGHT = S3_GET_1K / S3_PUT_1K  # 0.08 Class-A equivalents per GET/HEAD
S3_TIERS = (
    ("Standard", 0.023, 0.0, 0.0004),
    ("Standard-IA", 0.0125, 0.01, 0.001),
    ("Glacier IR", 0.004, 0.03, 0.01),
)
VCPU_H = 0.04048        # Fargate Linux/x86 per vCPU-hour
GB_H = 0.004445         # Fargate Linux/x86 per GB-hour
REF_IPS = 3.0e9         # Fallback instructions/vCPU-s when cpu_s is absent

CLASS_A_OPS = ("put", "list", "copy", "multipart")
CLASS_B_OPS = ("get", "range_get", "head")


def priced_write_requests(phase):
    """S3-billed requests in Class-A (PUT) equivalents. Free DELETEs are excluded."""
    if any(op in phase for op in CLASS_A_OPS) or any(op in phase for op in CLASS_B_OPS):
        class_a = sum(phase.get(op, 0) for op in CLASS_A_OPS)
        class_b = sum(phase.get(op, 0) for op in CLASS_B_OPS)
        return class_a + CLASS_B_WEIGHT * class_b
    return float(phase.get("requests", 0))


def priced_read_requests(phase):
    """S3-billed read requests (GET, Range GET, HEAD, LIST) in a query phase."""
    if any(op in phase for op in ("get", "range_get", "head", "list")):
        return float(
            phase.get("get", 0)
            + phase.get("range_get", 0)
            + phase.get("head", 0)
            + phase.get("list", 0)
        )
    return float(phase.get("requests", 0))


def peak_rss_bytes(phases):
    """Peak RSS across all usable phases of a benchmark record."""
    peaks = [p["peak_rss_bytes"] for p in phases.values() if "peak_rss_bytes" in p]
    return max(peaks) if peaks else 0


def reference_ips(records):
    """Mean instructions/cpu_s per signal from a baseline run, so B/A cost comparisons
    use deterministic instruction counts rather than noisy cpu_s clocks."""
    by_signal = {}
    for rec in records:
        sig = rec["benchmark"].split("/")[0]
        for p in rec["phases"].values():
            if p.get("status") != "ok":
                continue
            ins, cpu = p.get("instructions"), p.get("cpu_s")
            if ins and cpu and cpu > 0:
                by_signal.setdefault(sig, [0.0, 0.0])
                by_signal[sig][0] += ins
                by_signal[sig][1] += cpu
    return {sig: tot_ins / tot_cpu for sig, (tot_ins, tot_cpu) in by_signal.items() if tot_cpu > 0}


def _cpu_seconds(phase, unit, ips):
    if unit == "instructions" and "instructions" in phase:
        return phase["instructions"] / ips
    return float(phase.get("cpu_s", 0.0))


def _signal_stats(records, unit, ips_map=None):
    """Aggregates per-signal geometric means of cost inputs from usable records."""
    buckets = {}
    for rec in records:
        sig = rec["benchmark"].split("/")[0]
        if sig == "coverage":
            continue
        usable = {n: p for n, p in rec["phases"].items() if p.get("status") == "ok"}
        if not ("ingest" in usable and "settle" in usable and usable.get("verify")):
            continue
        raw = rec["corpus"]["raw_bytes"]
        if raw <= 0:
            continue
        ips = (ips_map or {}).get(sig, REF_IPS)
        ingest, settle = usable["ingest"], usable["settle"]
        store = rec.get("engine", {}).get("config", {}).get("object_store", True)
        b = buckets.setdefault(
            sig,
            {
                "density": [],
                "live_density": [],
                "ingest_cpu_s_per_gb": [],
                "write_reqs_per_gb": [],
                "peak_rss_gb": [],
                "warm_q_cpu_s": [],
                "cold_read_frac": [],
                "cold_read_reqs": [],
                "store": store,
            },
        )
        b["density"].append(settle["stored_bytes"] / raw)
        if "live_density" in ingest:
            b["live_density"].append(ingest["live_density"])
        cpu_s = _cpu_seconds(ingest, unit, ips) + _cpu_seconds(settle, unit, ips)
        b["ingest_cpu_s_per_gb"].append(cpu_s / (raw / GB))
        if store:
            reqs = priced_write_requests(ingest) + priced_write_requests(settle)
            b["write_reqs_per_gb"].append(reqs / (raw / GB))
        rss = peak_rss_bytes(usable)
        if rss > 0:
            b["peak_rss_gb"].append(rss / (1 << 30))
        for pname, phase in usable.items():
            if not pname.startswith("query."):
                continue
            if pname.endswith(".warm"):
                b["warm_q_cpu_s"].append(_cpu_seconds(phase, unit, ips))
            elif pname.endswith(".cold") and store:
                b["cold_read_frac"].append(phase.get("bytes_out", 0) / raw)
                b["cold_read_reqs"].append(priced_read_requests(phase))

    def gmean(vals, floor=1e-9):
        if not vals:
            return 0.0
        return math.exp(statistics.fmean(math.log(max(v, 0.0) + floor) for v in vals))

    out = {}
    for sig, b in buckets.items():
        out[sig] = {
            "density": gmean(b["density"], 1e-6),
            "live_density": gmean(b["live_density"], 1e-6) if b["live_density"] else None,
            "ingest_cpu_s_per_gb": gmean(b["ingest_cpu_s_per_gb"], 1e-6),
            "write_reqs_per_gb": gmean(b["write_reqs_per_gb"], 1e-6) if b["write_reqs_per_gb"] else 0.0,
            "peak_rss_gb": gmean(b["peak_rss_gb"], 1e-4) if b["peak_rss_gb"] else 0.0,
            "warm_q_cpu_s": gmean(b["warm_q_cpu_s"], 1e-5) if b["warm_q_cpu_s"] else 0.0,
            "cold_read_frac": gmean(b["cold_read_frac"], 1e-6) if b["cold_read_frac"] else 0.0,
            "cold_read_reqs": gmean(b["cold_read_reqs"], 1e-3) if b["cold_read_reqs"] else 0.0,
            "store": b["store"],
        }
    return out


def _profile_row(name, signal, storage, ingest_cpu, requests, ram, query_cpu, retrieval=0.0, tier="Standard"):
    total = storage + ingest_cpu + requests + ram + query_cpu + retrieval
    return {
        "profile": name,
        "signal": signal,
        "tier": tier,
        "storage": storage,
        "ingest_cpu": ingest_cpu,
        "requests": requests,
        "ram": ram,
        "query_cpu": query_cpu,
        "retrieval": retrieval,
        "total": total,
    }


def evaluate(records, unit="cpu_s", ips_map=None):
    """Returns {profile_name: cost_breakdown_usd_per_raw_tb_month} for all signals in `records`.

    Each profile prices 1 raw TB/month of ingested telemetry at steady-state retention,
    amortizing working-set RAM over realistic reference deployment sizes (bench/cost/model.py).
    """
    stats = _signal_stats(records, unit, ips_map)
    profiles = {}

    for sig in ("logs", "logs-paced"):
        if sig not in stats:
            continue
        s = stats[sig]
        # 1. Operational logs (30d S3 Standard, 2 TB/mo deployment, 1k warm queries/day/TB)
        eff_density = s["density"]
        if s["live_density"] is not None:
            # 1 day live + 29 days settled out of 30 days
            eff_density = (s["live_density"] + 29.0 * s["density"]) / 30.0
        storage_30 = TB_IN_GB * eff_density * S3_GB_MO * (30.0 / 30.4)
        ingest_cpu = (s["ingest_cpu_s_per_gb"] * TB_IN_GB / 3600.0) * VCPU_H
        write_reqs = (s["write_reqs_per_gb"] * TB_IN_GB / 1000.0) * S3_PUT_1K
        ram_ops = (s["peak_rss_gb"] / 2.0) * HOURS * GB_H
        query_cpu_ops = (s["warm_q_cpu_s"] * 1000.0 * DAYS / 3600.0) * VCPU_H
        suffix = "" if sig == "logs" else "-paced"
        profiles[f"ops-logs-30d{suffix}"] = _profile_row(
            f"ops-logs-30d{suffix}", sig, storage_30, ingest_cpu, write_reqs, ram_ops, query_cpu_ops
        )

        # 2. Compliance / audit logs (365d: 30d Standard + 335d cheapest tier, 5 TB/mo deployment,
        # 3.6 cold lookups/day/TB across the 11 cold months, scaled from bench/cost/model.py)
        months = 365.0 / 30.4
        hot_gb = TB_IN_GB * eff_density
        cold_gb = TB_IN_GB * s["density"] * (months - 1.0)
        cold_lookups_mo = 3.6 * DAYS
        cold_read_gb = cold_lookups_mo * TB_IN_GB * (months - 1.0) * s["cold_read_frac"]
        cold_gets_k = (cold_lookups_mo * (months - 1.0) * s["cold_read_reqs"]) / 1000.0
        best_tier = min(
            S3_TIERS,
            key=lambda t: cold_gb * t[1] + cold_read_gb * t[2] + cold_gets_k * t[3],
        )
        storage_365 = hot_gb * S3_GB_MO + cold_gb * best_tier[1]
        retrieval_365 = cold_read_gb * best_tier[2]
        reqs_365 = write_reqs + cold_gets_k * best_tier[3]
        ram_audit = (s["peak_rss_gb"] / 5.0) * HOURS * GB_H
        query_cpu_audit = (s["warm_q_cpu_s"] * 20.0 * DAYS / 3600.0) * VCPU_H
        profiles[f"audit-logs-365d{suffix}"] = _profile_row(
            f"audit-logs-365d{suffix}",
            sig,
            storage_365,
            ingest_cpu,
            reqs_365,
            ram_audit,
            query_cpu_audit,
            retrieval=retrieval_365,
            tier=best_tier[0],
        )

    if "metrics" in stats:
        s = stats["metrics"]
        # 13-month Prometheus/TSBS retention, 0.5 raw TB/mo reference deployment, 40k queries/day/TB
        storage = TB_IN_GB * s["density"] * S3_GB_MO * 13.0
        ingest_cpu = (s["ingest_cpu_s_per_gb"] * TB_IN_GB / 3600.0) * VCPU_H
        reqs = (s["write_reqs_per_gb"] * TB_IN_GB / 1000.0) * S3_PUT_1K
        ram = (s["peak_rss_gb"] / 0.5) * HOURS * GB_H
        query_cpu = (s["warm_q_cpu_s"] * 40_000.0 * DAYS / 3600.0) * VCPU_H
        profiles["metrics-13m"] = _profile_row(
            "metrics-13m", "metrics", storage, ingest_cpu, reqs, ram, query_cpu
        )

    if "traces" in stats:
        s = stats["traces"]
        # 30-day OTLP traces, 0.3 raw TB/mo reference deployment, 8k queries/day/TB
        storage = TB_IN_GB * s["density"] * S3_GB_MO * (30.0 / 30.4)
        ingest_cpu = (s["ingest_cpu_s_per_gb"] * TB_IN_GB / 3600.0) * VCPU_H
        reqs = (s["write_reqs_per_gb"] * TB_IN_GB / 1000.0) * S3_PUT_1K
        ram = (s["peak_rss_gb"] / 0.3) * HOURS * GB_H
        query_cpu = (s["warm_q_cpu_s"] * 8_000.0 * DAYS / 3600.0) * VCPU_H
        profiles["traces-30d"] = _profile_row(
            "traces-30d", "traces", storage, ingest_cpu, reqs, ram, query_cpu
        )

    return profiles


def compare_costs(a_records, b_records, unit="instructions"):
    """Compares derived TCO profiles between A and B using shared IPC from A for determinism.

    Returns {profile_name: {"signal", "a", "b", "ratio", "a_parts", "b_parts"}}.
    """
    ips = reference_ips(a_records) if unit == "instructions" else None
    pa = evaluate(a_records, unit=unit, ips_map=ips)
    pb = evaluate(b_records, unit=unit, ips_map=ips)
    out = {}
    for name in sorted(pa.keys() & pb.keys()):
        ta, tb = pa[name]["total"], pb[name]["total"]
        ratio = tb / ta if ta > 0 else 1.0
        out[name] = {
            "signal": pa[name]["signal"],
            "a": ta,
            "b": tb,
            "ratio": ratio,
            "a_parts": pa[name],
            "b_parts": pb[name],
        }
    return out
