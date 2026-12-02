"""Result records (`bench-record/v1`): one JSON object per benchmark run."""
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

from . import corpus
from .process import counter_available

REPO = Path(__file__).resolve().parents[2]


def _git(repo, *args):
    run = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else ""


def source_state(repo, *paths):
    """Commit and whether the given paths have uncommitted changes."""
    return {"commit": _git(repo, "rev-parse", "HEAD"),
            "dirty": bool(_git(repo, "status", "--porcelain", "--", *paths))}


def host():
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    memory = int(Path("/proc/meminfo").read_text().split()[1]) * 1024
    host = {"cpu": cpu, "cores": os.cpu_count(), "memory_bytes": memory, "kernel": platform.release(),
            "counter": counter_available()}
    if group := os.environ.get("BENCH_HOST_GROUP"):
        host["comparison"] = group
    return host


def rustc():
    return subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()


def working_source():
    metadata = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--locked"],
                                                  cwd=REPO))
    codec = next(pkg for pkg in metadata["packages"] if pkg["name"] == "zform")
    if codec["source"]:
        zform = {"commit": codec["source"].split("#")[-1], "dirty": False}
    else:
        zform = source_state(Path(codec["manifest_path"]).parent)
    return dict(source_state(REPO, "src", "crates", "Cargo.toml", "Cargo.lock", "build.rs"),
                zform_commit=zform["commit"], zform_dirty=zform["dirty"])


def engine_identity(engine, source=None):
    """`source` overrides the working-tree identity for binaries built elsewhere."""
    binary = Path(engine.binary)
    identity = {"name": engine.name, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "config": engine.config(), "rustc": rustc()}
    identity.update(source or working_source())
    return identity


def make(benchmark, seed, manifest, engine, phases, run_id, host_info, source=None):
    return {
        "schema": "bench-record/v1", "run": run_id, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": benchmark, "seed": seed,
        "corpus": {"id": manifest["id"], "sha256": corpus.digest(manifest), **manifest["expected"]},
        "engine": engine_identity(engine, source),
        "harness": source_state(REPO, "bench/suite", "bench/corpora"),
        "host": host_info,
        "correct": all(p["status"] != "void" for p in phases.values()),
        "phases": phases,
    }


def load(path):
    """Records from a run directory or a JSON-lines file."""
    path = Path(path)
    if path.is_dir():
        path = path / "records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
