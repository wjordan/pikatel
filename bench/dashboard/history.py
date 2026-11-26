"""Build the private benchmark dashboard from CI's comparison archives."""
import functools
import html
import http.server
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
from pathlib import Path

from suite import score
from . import cost, engines, overview

TEMPLATE = Path(__file__).with_name("ci.html")
ARCHIVE = re.compile(r"([0-9a-f]{40})/(\d+)-(\d+)\.tar\.gz$")
ENGINE_RECORDS = re.compile(r"engines/[^/]+/[^/]+/records\.jsonl$")


def member(archive, name):
    try:
        info = archive.getmember(name)
    except KeyError:
        return b""
    if not info.isfile():
        raise ValueError(f"{name} is not a regular file")
    return archive.extractfile(info).read()


def verdict(archive, name):
    match = re.search(rb"^verdict: (accept|reject|neutral)$", member(archive, name), re.M)
    return match[1].decode() if match else None


def read_run(path, match):
    commit, run, attempt = match.groups()
    with tarfile.open(path, "r:gz") as archive:
        if member(archive, "sweep.txt"):
            return None
        sides = {}
        for side in ("before", "after"):
            raw = member(archive, f"runs/{side}/records.jsonl")
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if len({r["benchmark"] for r in rows}) != len(rows):
                raise ValueError(f"duplicate benchmarks in {side}")
            if any(r["seed"] != 1 or r["schema"] != "bench-record/v1" for r in rows):
                raise ValueError("unexpected seed or record schema")
            sides[side] = rows
        before, after = sides["before"], sides["after"]
        if any(r["engine"]["commit"] != commit for r in after):
            raise ValueError("archive and measured commit disagree")
        unit = score.unit_for(before, after)
        branch = member(archive, "ref.txt").decode().strip()
        data = dict(id=run, attempt=attempt, commit=commit, branch=branch,
                    time=max((r["time"] for r in after or before), default=None),
                    verdict=verdict(archive, "compare.txt") or "incomplete",
                    seeded=verdict(archive, "compare-seed.txt"), unit=unit,
                    failed=[r["benchmark"] for r in after if not r["correct"]])
        for side, rows in sides.items():
            areas = score.areas([r for r in rows if r["correct"]], unit)
            data[side] = {name: area["items"] for name, area in areas.items()}
        data["comparison"] = member(archive, "compare.txt").decode().strip()
        data["base"] = before[0]["engine"]["commit"] if before else None
        return data


def history(folder):
    runs, errors = [], []
    for path in folder.glob("*/*.tar.gz"):
        match = ARCHIVE.fullmatch(path.relative_to(folder).as_posix())
        if match:
            try:
                if run := read_run(path, match):
                    runs.append(run)
            except (OSError, EOFError, tarfile.TarError, KeyError, TypeError, ValueError) as error:
                errors.append(f"{path.name}: {error}")
    return {"runs": sorted(runs, key=lambda r: (r["time"] or "", int(r["id"]), int(r["attempt"]))),
            "errors": errors}


def render(data):
    # JSON lives in a script element even when a corpus or branch contains HTML.
    page = TEMPLATE.read_text()
    for filename in ("dashboard.css", "plot.js", "dashboard.js"):
        page = page.replace(f"/* {filename} */", TEMPLATE.with_name(filename).read_text())
    return page.replace('"__TSDB_BENCH_HISTORY__"', json.dumps(data, allow_nan=False).replace("<", "\\u003c"))


def update(args, folder):
    if args.bucket and not args.archives:
        subprocess.run(["aws", "s3", "sync", f"s3://{args.bucket}/comparisons/", str(folder),
                        "--exclude", "*", "--include", "*.tar.gz", "--only-show-errors"], check=True, timeout=120)
    return history(folder)


def _compatible_hero(candidate, base):
    """True when a newer `main` tsdb-rs record matches a sweep's tsdb-rs baseline closely
    enough to update the comparison charts without re-running the other engines."""
    if candidate.get("schema") != "bench-record/v1":
        return False
    eng = candidate.get("engine", {})
    if eng.get("name") != engines.HERO or not eng.get("commit") or eng.get("dirty"):
        return False
    if candidate.get("seed") != base.get("seed", 1):
        return False
    if candidate.get("corpus", {}).get("sha256") != base.get("corpus", {}).get("sha256"):
        return False
    if engines.host_of(candidate) != engines.host_of(base):
        return False
    if overview.classes(candidate) != overview.classes(base):
        return False
    if eng.get("config", {}).get("disk_cache", False) != base.get("engine", {}).get("config", {}).get("disk_cache", False):
        return False
    if engines.has_split_timing([base]) and not engines.has_split_timing([candidate]):
        return False
    return True


def _bind_comparison(rec, base):
    """Pairs an overlaid tsdb-rs record with the sweep's per-benchmark runner group."""
    group = base.get("host", {}).get("comparison")
    if not group:
        return rec
    return dict(rec, host=dict(rec["host"], comparison=group))


def comparison_records(folder):
    """Current engine comparison and older measurements for overview trends.

    When a full sweep exists, compatible `main` pushes newer than that sweep overlay their
    `tsdb-rs` records (from `runs/after/records.jsonl`) onto the sweep's reference engines
    so comparison charts and trends stay current without requiring a full sweep per commit.
    """
    records, sweeps, main_after = [], {}, {}
    for path in sorted(folder.glob("*/*.tar.gz")):
        try:
            with tarfile.open(path, "r:gz") as archive:
                sweep = member(archive, "sweep.txt")
                if not sweep and member(archive, "ref.txt").decode().strip() != "main":
                    continue
                match = ARCHIVE.fullmatch(path.relative_to(folder).as_posix())
                if sweep:
                    if not match:
                        continue
                    destination = []
                    sweeps[tuple(map(int, match.groups()[1:]))] = destination
                else:
                    destination = records
                    if match and (raw := member(archive, "runs/after/records.jsonl")):
                        main_after[tuple(map(int, match.groups()[1:]))] = [
                            json.loads(line) for line in raw.splitlines() if line.strip()
                        ]
                for name in archive.getnames():
                    if ENGINE_RECORDS.fullmatch(name):
                        destination += [json.loads(line) for line in member(archive, name).splitlines() if line.strip()]
        except (OSError, EOFError, tarfile.TarError, ValueError):
            continue  # history() reports unreadable archives
    def valid(rows):
        return [engines.normalize_record(r) for r in rows if r.get("schema") == "bench-record/v1"]

    if not sweeps:
        return valid(records), []
    newest = max(sweeps)
    for key in sweeps.keys() - {newest}:
        records.extend(sweeps[key])
    current = valid(sweeps[newest])
    sweep_hero = {r["benchmark"]: r for r in current
                  if r["engine"]["name"] == engines.HERO and r.get("seed") == 1
                  and r["benchmark"].split("/")[0] in overview.SIGNALS}
    overlays = []
    if sweep_hero:
        for key in sorted(k for k in main_after if k > newest):
            by_bench = {r["benchmark"]: r for r in valid(main_after[key])
                        if r["engine"]["name"] == engines.HERO and r.get("seed") == 1}
            if all(b in by_bench and _compatible_hero(by_bench[b], base) for b, base in sweep_hero.items()):
                overlays.append([_bind_comparison(by_bench[b], base) for b, base in sweep_hero.items()])
    if overlays:
        records.extend(sweep_hero.values())
        for rows in overlays[:-1]:
            records.extend(rows)
        others = [r for r in current if not (r["engine"]["name"] == engines.HERO and r["benchmark"] in sweep_hero)]
        current = others + overlays[-1]
    return current, valid(records)


def pages(args, folder, *, strict=False):
    """{file name: HTML} of the site: the overview, costs, every query per engine, and CI's comparisons."""
    data = dict(update(args, folder), engines=True)
    out = {"ci.html": render(data)}
    records, earlier = comparison_records(folder)
    if not any(r["host"].get("comparison") for r in records):
        records = engines.read(args.runs or []) + records
    elif args.runs:
        # Overlay explicitly supplied passing runs onto failed/missing sweep cells.
        extra = engines.normalize_records(engines.read(args.runs))
        hero_by_bench = {r["benchmark"]: r for r in records if r["engine"]["name"] == engines.HERO and r.get("seed") == 1}
        replace = {}
        for r in extra:
            if r.get("correct") and r.get("seed") == 1 and r["benchmark"] in hero_by_bench:
                base = hero_by_bench[r["benchmark"]]
                r = dict(r, host=dict(r["host"], cpu=base["host"].get("cpu"), cores=base["host"].get("cores"),
                                      comparison=base["host"].get("comparison")))
                replace[r["benchmark"], r["engine"]["name"]] = r
        if replace:
            records = [r for r in records if (r["benchmark"], r["engine"]["name"]) not in replace] + list(replace.values())
    @functools.cache
    def costs():
        return cost.build(records)

    for name, build in (("index.html", lambda: overview.render(overview.build(earlier + records, current=records),
                                                               costs())),
                        ("cost.html", lambda: cost.render(costs())),
                        ("engines.html", lambda: engines.render(engines.build(records)))):
        try:  # a bad run directory must not take the other pages down with it
            out[name] = build()
        except Exception as error:
            if strict:
                raise
            why = f"{type(error).__name__}: {error}"
            print(f"{name} build failed: {why}", file=sys.stderr)
            out[name] = f"<!doctype html><title>Benchmarks</title><p>Build failed: {html.escape(why)}</p>"
    return out


def serve(args):
    if not args.archives and not args.bucket:
        args.bucket = subprocess.check_output(
            ["gh", "variable", "get", "BENCH_REPORTS_BUCKET"], text=True).strip()
    if args.archives and not args.archives.is_dir():
        raise SystemExit(f"Archive directory does not exist: {args.archives}")
    folder = args.archives or Path.home() / ".cache/pikatel-bench/dashboard" / args.bucket
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, text in pages(args, folder, strict=True).items():
            (args.output / name).write_text(text)
        print(args.output / "index.html")
        return
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)

        def publish():
            for name, text in pages(args, folder).items():
                draft = root / (name + ".tmp")
                draft.write_text(text)
                draft.replace(root / name)

        def refresh():
            while not stopped.wait(60):
                try:
                    publish()
                except (OSError, subprocess.SubprocessError) as error:  # keep serving the last pages
                    print(f"Dashboard refresh failed: {error}", file=sys.stderr)

        publish()
        stopped = threading.Event()
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
        with http.server.ThreadingHTTPServer((args.bind, args.port), handler) as server:
            print(f"http://{args.bind}:{server.server_port}/", flush=True)
            thread = threading.Thread(target=refresh, daemon=True)
            thread.start()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                stopped.set()
                thread.join()


def register(sub):
    parser = sub.add_parser("dashboard", help="browse private CI benchmark history")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--bucket", default=os.environ.get("BENCH_REPORTS_BUCKET"), help="S3 reports bucket")
    source.add_argument("--archives", type=Path, help="local copy of comparisons/ (offline)")
    parser.add_argument("--bind", default="127.0.0.1", help="IPv4 address to listen on (default: loopback)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, help="write the pages to this folder and exit")
    parser.add_argument("--runs", type=Path, nargs="+", help="run directories or folders of runs to show beside CI's, re-read on refresh")
    parser.set_defaults(handler=serve)
    engines.register(sub)
