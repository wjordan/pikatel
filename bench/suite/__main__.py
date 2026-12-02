"""bench: the benchmark suite's entrypoint. See bench/SPEC.md."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import catalog, claims, corpus, cost, record, score
from .engines import ENGINES, SWEEP_ENGINES
from .objectstore import CountingStore

REPO = record.REPO
ENGINE_CPUS = 4  # processors an engine may use; the harness runs on others


def out_root():
    return Path(os.environ.get("BENCH_OUT", "~/.cache/pikatel-bench")).expanduser()


def load_run(name):
    """Records of a run, given its id, its directory or a records file."""
    path = Path(name)
    return record.load(path if path.exists() else out_root() / "runs" / name)


def cmd_list(args):
    if args.json:  # the ids a run would cover, for a CI matrix
        print(json.dumps([b.id for b in catalog.select(args.all, sweep=args.sweep)]))
        return
    for b in catalog.select(sweep=True):
        print(f"{b.id}{'  (sweep)' if b.sweep else '  (slow)' if b.slow else ''}")


def cmd_build(args):
    print(build(args.commit)[0])


def cmd_corpus(args):
    ids = args.ids or sorted({b.corpus for b in catalog.select(args.all) if b.corpus})
    for corpus_id in ids:
        if args.action == "prepare":
            corpus.prepare(corpus_id)
        corpus.verify(corpus.load(corpus_id))
        print(f"{corpus_id}: ok")


def cmd_run(args):
    kind = ENGINES[args.engine]
    selected = [b for b in catalog.select(args.all, args.select, args.sweep)
                if b.id.split("/")[0].removesuffix("-stream") in kind.signals]  # a streamed corpus needs only the signal
    if not selected:
        sys.exit("no benchmark matches")
    source = None
    if kind.version:  # a released engine, identified by its version
        binary = kind.prepare(out_root() / "engines")
        source = {"commit": "", "dirty": False, "zform_commit": "", "version": kind.version, "rustc": ""}
    elif args.commit:
        binary, commit, zform_commit = build(args.commit)
        source = {"commit": commit, "dirty": False, "zform_commit": zform_commit}
    elif args.binary:  # source unknown: only the binary's hash identifies it
        binary = Path(args.binary).resolve()
        source = {"commit": "", "dirty": True, "zform_commit": "", "rustc": ""}
    else:  # the working tree, built first so the binary is what the tree describes
        subprocess.run(["cargo", "build", "--release", "--bin", "pikatel"], cwd=REPO,
                       check=True, stdout=sys.stderr)
        source = record.working_source()
        binary = REPO / "target/release/pikatel"
    host = record.host()
    commit = (source or record.source_state(REPO, "src", "crates", "Cargo.toml"))["commit"][:8]
    run_id = args.run_id or f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{commit}"
    run_dir = out_root() / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    # Benchmarks run side by side, each on its own processors: benchmark i always gets
    # set i, so a benchmark meets the same processors in every run of the same selection.
    sets = slots()[:args.jobs] or [None]
    pools = [ProcessPoolExecutor(1) for _ in sets]
    futures = [pools[i % len(sets)].submit(run_one, b.id, args.engine, binary, args.seed, run_id, run_dir, host, source,
                                           sets[i % len(sets)], args.keep) for i, b in enumerate(selected)]
    records = []
    with open(run_dir / "records.jsonl", "a") as out:
        for future in as_completed(futures):
            rec, seconds = future.result()
            out.write(json.dumps(rec, sort_keys=True) + "\n")
            out.flush()
            records.append(rec)
            print(f"{'ok  ' if rec['correct'] else 'FAIL'} {rec['benchmark']}  {seconds:.1f}s")
            for name, phase in rec["phases"].items():
                for check in phase["checks"]:
                    if not check["ok"]:
                        print(f"     {name}: {check['detail']}")
    for pool in pools:
        pool.shutdown()
    show(records)
    print(f"\nrecords: {run_dir / 'records.jsonl'}")
    if not all(r["correct"] for r in records):
        sys.exit(1)


def slots():
    """Disjoint processor sets, one per concurrent benchmark: `ENGINE_CPUS` for the engine
    and a core for the harness, cut along physical cores so no two sets share one."""
    by_core = defaultdict(list)
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            core = (topology / "physical_package_id").read_text(), (topology / "core_id").read_text()
        except OSError:
            core = cpu
        by_core[core].append(cpu)
    cores = list(by_core.values())
    need = -(-ENGINE_CPUS // len(cores[0])) + 1
    return [(sum(cores[i:i + need - 1], [])[:ENGINE_CPUS], cores[i + need - 1])
            for i in range(0, len(cores) - need + 1, need)]


def run_one(benchmark_id, engine_name, binary, seed, run_id, run_dir, host, source, cpus, keep):
    """Runs one benchmark in this process; returns (record, seconds)."""
    b = next(b for b in catalog.select(sweep=True) if b.id == benchmark_id)
    engine_cpus, harness_cpus = cpus or (None, None)
    if harness_cpus:
        os.sched_setaffinity(0, harness_cpus)
    began = time.monotonic()
    manifest = corpus.load(b.corpus) if b.corpus else {"id": "", "files": [], "expected": {"raw_bytes": 0}}
    if seed != 1:  # another seed also moves sliced corpora to another part of their source
        manifest = corpus.reslice(manifest, seed, run_dir / "slices")
    corpus.verify(manifest)
    store = CountingStore()
    server, endpoint = store.serve()
    # The engine's scratch directory is in memory where the corpus is small enough, so
    # the drive's speed and other benchmarks' writes stay out of the measurements.
    kept = run_dir / "work" / b.id.replace("/", "-")
    memory = Path(os.environ.get("BENCH_SCRATCH", "/dev/shm"))
    work = memory / f"bench-{run_id}-{kept.name}" if memory.is_dir() and not b.slow else kept
    engine = ENGINES[engine_name](binary, work, endpoint, counter=host["counter"], cores=engine_cpus)
    try:
        phases = b.workload.run(engine, store, manifest, seed)
    except Exception as error:  # a crashed benchmark fails; the rest still run
        phases = {"run": {"status": "void", "checks": [{"name": "completed", "ok": False, "detail": repr(error)[:300]}]}}
    finally:
        engine.stop()
        server.shutdown()
    rec = record.make(b.id, seed, manifest, engine, phases, run_id, host, source)
    if rec["correct"] and not keep:
        shutil.rmtree(work, ignore_errors=True)
    elif work != kept and work.exists():  # an engine that never started left nothing
        shutil.rmtree(kept, ignore_errors=True)
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work, kept)
    return rec, time.monotonic() - began


def show(records):
    unit = score.unit_for(records)
    print(f"\n{'area':34} {'value':>14}  items   (CPU unit: {unit})")
    for area, entry in sorted(score.areas(records, unit).items()):
        print(f"{area:34} {score.headline(entry):14.6g}  {len(entry['items'])}")


def cmd_show(args):
    records = load_run(args.run)
    if args.phases:
        for rec in records:
            print(rec["benchmark"])
            for name, p in rec["phases"].items():
                keys = ("instructions", "cpu_s", "peak_rss_bytes", "requests", "bytes_in", "bytes_out",
                        "stored_bytes", "rows", "wall_s")
                shown = "  ".join(f"{k}={p[k]:.6g}" for k in keys if k in p)
                print(f"  {p['status']:5} {name:28} {shown}")
    show(records)


def cmd_compare(args):
    a, b = load_run(args.a), load_run(args.b)
    if {r["seed"] for r in a} != {r["seed"] for r in b}:
        sys.exit("the runs used different seeds")
    if {r["benchmark"] for r in a} != {r["benchmark"] for r in b}:
        # benchmarks run side by side and share the machine's memory, so one's times depend on its neighbours
        sys.exit("the runs measured different benchmarks")
    if {r["engine"].get("rustc") for r in a} != {r["engine"].get("rustc") for r in b}:
        print("note: the runs were built by different compilers")
    result = score.compare(a, b)
    print(f"{'area':34} {'B/A':>9} {'band':>7}  verdict   (CPU unit: {result['unit']})")
    for area, r, width, verdict in result["rows"]:
        if r is None:
            print(f"{area:34} {'':>9} {'':>7}  {verdict}")
        else:
            print(f"{area:34} {r:9.4f} {width:7.2%}  {verdict}")
    for benchmark in result["incorrect"]:
        print(f"incorrect: {benchmark}")
    if result.get("costs"):
        print(f"\n{'cost profile ($/raw-TB/mo)':34} {'A':>9} {'B':>9} {'B/A':>8}")
        for name, c in result["costs"].items():
            print(f"{name:34} {c['a']:9.2f} {c['b']:9.2f} {c['ratio']:8.4f}")
    print(f"\nverdict: {result['verdict']}")
    if result["verdict"] == "reject":
        sys.exit(1)


def cmd_cost(args):
    a = load_run(args.a)
    if args.b:
        b = load_run(args.b)
        unit = score.unit_for(a, b)
        costs = cost.compare_costs(a, b, unit=unit)
        print(f"{'profile ($/raw-TB/mo)':26} {'A':>8} {'B':>8} {'B/A':>8}  B breakdown (tier)")
        for name, c in costs.items():
            p = c["b_parts"]
            parts = f"stor={p['storage']:.2f} cpu={p['ingest_cpu']:.2f} req={p['requests']:.2f} ram={p['ram']:.2f} q={p['query_cpu']:.2f}"
            if p["retrieval"] > 0:
                parts += f" ret={p['retrieval']:.2f}"
            print(f"{name:26} {c['a']:8.2f} {c['b']:8.2f} {c['ratio']:8.4f}  {parts} ({p['tier']})")
    else:
        profiles = cost.evaluate(a, unit="cpu_s")
        print(f"{'profile ($/raw-TB/mo)':26} {'total':>8} {'storage':>8} {'ing_cpu':>8} {'reqs':>7} {'ram':>7} {'q_cpu':>7} {'retr':>7}  tier")
        for name, p in sorted(profiles.items()):
            print(
                f"{name:26} {p['total']:8.2f} {p['storage']:8.2f} {p['ingest_cpu']:8.2f} "
                f"{p['requests']:7.2f} {p['ram']:7.2f} {p['query_cpu']:7.2f} {p['retrieval']:7.2f}  {p['tier']}"
            )


def cmd_claims(args):
    if args.action == "update":
        if not args.run:
            sys.exit("claims update needs a run")
        for doc in claims.update(load_run(args.run)):
            print(f"rewrote {doc}")
    problems = claims.check()
    for problem in problems:
        print(problem)
    for benchmark, rec in claims.committed().items():
        print(f"{rec['time'][:10]}  {rec['engine']['commit'][:8]}  {benchmark}")
    print(f"claims: {'ok' if not problems else f'{len(problems)} problems'}")
    if problems:
        sys.exit(1)


def build(rev):
    """Builds the engine at a commit, with its pinned codec revision, from clean
    exports in a cache directory. Returns (binary, engine commit, zform commit)."""
    commit = record._git(REPO, "rev-parse", "--verify", f"{rev}^{{commit}}")
    if not commit:
        sys.exit(f"unknown engine revision {rev}")
    deps = tomllib.loads(record._git(REPO, "show", f"{commit}:Cargo.toml"))["workspace"]["dependencies"]
    codec = deps["zform"]
    # Historical path-based manifests stored their dependency revision separately.
    zcommit = codec.get("rev") or record._git(REPO, "show", f"{commit}:zform-commit")
    if not zcommit:
        sys.exit(f"missing zform revision for {commit}")
    compiler = record.rustc().split()[1]
    root = (out_root() / "build" / f"{commit[:12]}-{zcommit[:12]}-{compiler}").resolve()
    project = root / "pikatel"
    binary = project / "target/release/pikatel"
    if not binary.exists():
        if "path" in codec:
            legacy = root / "zform"
            subprocess.run(["git", "init", "--quiet", str(legacy)], check=True)
            subprocess.run(["git", "fetch", "--depth=1", "https://github.com/wjordan/zform", zcommit],
                           cwd=legacy, check=True)
            subprocess.run(["git", "checkout", "--quiet", "--detach", zcommit], cwd=legacy, check=True)
        project.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(REPO), "archive", commit, "Cargo.toml", "Cargo.lock",
                                  "build.rs", "src", "crates"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(project)], input=archive.stdout, check=True)
        subprocess.run(["cargo", "build", "--locked", "--release", "--bin", "pikatel"],
                       cwd=project, check=True, stdout=sys.stderr)
    return binary, commit, zcommit


def main():
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="the benchmarks")
    p.add_argument("--json", action="store_true", help="ids as a JSON array: the default set, or every benchmark with --all")
    p.add_argument("--all", action="store_true")
    p.add_argument("--sweep", action="store_true", help="every benchmark of the cross-engine sweep")
    p.set_defaults(handler=cmd_list)
    p = sub.add_parser("engines-for", help="the engines in the full cross-engine benchmark for a signal or benchmark")
    p.add_argument("benchmark")
    p.set_defaults(handler=lambda args: print(*SWEEP_ENGINES[args.benchmark.split("/")[0]]))
    p = sub.add_parser("build", help="build the engine at a commit and print the binary's path")
    p.add_argument("commit")
    p.set_defaults(handler=cmd_build)
    p = sub.add_parser("corpus", help="prepare or verify corpora")
    p.add_argument("action", choices=["prepare", "verify"])
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true", help="include the slow benchmarks' corpora when no id is given")
    p.set_defaults(handler=cmd_corpus)
    p = sub.add_parser("run", help="run benchmarks and write records")
    p.add_argument("--all", action="store_true", help="include the slow benchmarks")
    p.add_argument("--sweep", action="store_true", help="include the sweep's own benchmarks")
    p.add_argument("--select", help="a benchmark id, or a substring of ids")
    p.add_argument("--binary", help="measure this binary instead of building the working tree")
    p.add_argument("--seed", type=int, default=1, help="picks query parameters and, other than 1, corpus slices")
    p.add_argument("--run-id")
    p.add_argument("--commit", help="measure a clean build of this engine commit")
    p.add_argument("--keep", action="store_true", help="keep engine directories of passing benchmarks")
    p.add_argument("--engine", default="pikatel", choices=sorted(ENGINES), help="the engine to measure")
    p.add_argument("--jobs", type=int, default=os.cpu_count(), help="benchmarks to run side by side, at most")
    p.set_defaults(handler=cmd_run)
    p = sub.add_parser("show", help="print a run's areas")
    p.add_argument("run")
    p.add_argument("--phases", action="store_true")
    p.set_defaults(handler=cmd_show)
    p = sub.add_parser("compare", help="judge run B against run A")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(handler=cmd_compare)
    p = sub.add_parser("cost", help="derived monthly observability TCO ($/raw-TB/mo) for a run or pair")
    p.add_argument("a")
    p.add_argument("b", nargs="?")
    p.set_defaults(handler=cmd_cost)
    p = sub.add_parser("claims", help="check or update published numbers")
    p.add_argument("action", choices=["check", "update"])
    p.add_argument("run", nargs="?")
    p.set_defaults(handler=cmd_claims)
    from dashboard import history
    history.register(sub)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
