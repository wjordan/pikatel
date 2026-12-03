"""Compare timings for the same requests, engines and returned evidence."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def _manifest(root):
    path = root / "manifest.json"
    try:
        data = json.loads(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"{path}: invalid manifest JSON") from exc
    if not isinstance(data, dict) or data.get("schema") != "pikatel-agent-memory/v1":
        raise ValueError(f"{path}: unsupported manifest schema")
    for name in ("workload", "environment"):
        if not isinstance(data.get(name), dict):
            raise TypeError(f"{path}: missing or invalid {name}")
    return data


def _measurements(root):
    path = root / "measurements.jsonl"
    cases = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            where = f"{path}:{number}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{where}: invalid measurement JSON") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{where}: expected a measurement object")
            key = tuple(
                row.get(field) for field in ("scenario", "engine", "operation", "id")
            )
            if not all(isinstance(item, str) and item for item in key):
                raise ValueError(
                    f"{where}: expected nonempty scenario, engine, operation and id"
                )
            if key in cases:
                raise ValueError(f"{where}: duplicate case {key}")
            digest = row.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"{where}: invalid evidence sha256 for {key}")
            ms = row.get("ms")
            if type(ms) not in (int, float) or ms < 0 or not math.isfinite(ms):
                raise ValueError(f"{where}: invalid latency ms for {key}")
            cases[key] = (digest, ms)
    if not cases:
        raise ValueError(f"{path}: empty measurements")
    return cases


def _stats(values):
    times = sorted(values)
    return {"mean_ms": fmean(times), "p95_ms": times[math.ceil(len(times) * 0.95) - 1]}


def _delta(before, after):
    if before == 0:
        return 0.0 if after == 0 else None
    return (after - before) / before * 100


def compare(before: Path, after: Path) -> dict:
    base, candidate = _manifest(before), _manifest(after)
    if base["workload"] != candidate["workload"]:
        raise ValueError(f"{before} and {after}: workload manifests differ")
    baseline = _measurements(before)
    current = _measurements(after)
    if baseline.keys() != current.keys():
        missing = sorted(baseline.keys() - current.keys())
        extra = sorted(current.keys() - baseline.keys())
        raise ValueError(
            f"{after}: different case set, missing {len(missing)} {missing[:1]}, "
            f"extra {len(extra)} {extra[:1]}"
        )
    grouped = defaultdict(list)
    for key, (digest, ms) in baseline.items():
        other_digest, other_ms = current[key]
        if digest != other_digest:
            raise ValueError(
                f"{after}: evidence sha256 differs for {key}: {digest} vs {other_digest}"
            )
        grouped[key[:3]].append((ms, other_ms))
    groups = []
    for (scenario, engine, operation), pairs in sorted(grouped.items()):
        old_times, new_times = zip(*pairs)
        old = _stats(old_times)
        new = _stats(new_times)
        groups.append(
            {
                "scenario": scenario,
                "engine": engine,
                "operation": operation,
                "n": len(pairs),
                "before": old,
                "after": new,
                "delta_pct": {
                    "mean": _delta(old["mean_ms"], new["mean_ms"]),
                    "p95": _delta(old["p95_ms"], new["p95_ms"]),
                },
            }
        )
    return {
        "environment": {
            "before": base["environment"],
            "after": candidate["environment"],
        },
        "groups": groups,
    }
