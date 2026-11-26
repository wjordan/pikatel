"""Corpus manifests: locating, preparing and reading pinned benchmark inputs."""
import calendar
import gzip
import hashlib
import http.client
import io
import json
import os
import random
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

from benchkit import generate_metrics, read_fixture, write_fixture
from benchkit.synthetic import generate_fleet
from benchkit.corpus import load_manifest, sha256_file

MANIFESTS = Path(__file__).resolve().parents[1] / "corpora"


def data_root():
    return Path(os.environ.get("BENCH_DATA", "~/.cache/pikatel-bench/data")).expanduser()


def held_out():
    """{alias: manifest} of corpora kept outside the repository, so that an engine cannot
    be fitted to them. `BENCH_HELD_OUT` is a JSON array of manifests or a file holding
    one; logs and records name such a corpus only by its alias."""
    text = os.environ.get("BENCH_HELD_OUT", "")
    if not text:
        return {}
    manifests = json.loads(text if text.lstrip().startswith("[") else Path(text).expanduser().read_text())
    return {f"held-out-{n}": dict(m, id=f"held-out-{n}") for n, m in enumerate(manifests, 1)}


def _manifest_path(corpus_id):
    """Where a corpus's pinned manifest lives: in the repository, or for a held-out corpus
    beside its data."""
    return (data_root() if corpus_id.startswith("held-out-") else MANIFESTS) / f"{corpus_id}.json"


def load(corpus_id):
    if not corpus_id.startswith("held-out-"):
        return load_manifest(MANIFESTS / f"{corpus_id}.json")
    manifest, pinned = held_out()[corpus_id], _manifest_path(corpus_id)
    if pinned.exists() and json.loads(pinned.read_text()).get("prepare") == manifest.get("prepare"):
        return json.loads(pinned.read_text())
    return manifest


def _root(manifest):
    """Committed corpora live under bench/; the rest under the data root."""
    return MANIFESTS.parent if manifest.get("root") == "repo" else data_root()


def file_path(manifest, index=0):
    return _root(manifest) / manifest["files"][index]["path"]


def verify(manifest):
    for entry in manifest["files"]:
        path = _root(manifest) / entry["path"]
        if not path.exists():
            raise FileNotFoundError(f"{path}: run `bench corpus prepare {manifest['id']}`")
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"corpus mismatch: {entry['path']}")


def digest(manifest):
    """One identity for the corpus contents: the hash of its file hashes."""
    return hashlib.sha256("".join(e["sha256"] for e in manifest["files"]).encode()).hexdigest()


def _source(spec):
    """Path of a source file in the local cache, downloading it if absent."""
    path = data_root() / "sources" / spec["file"]
    if not path.exists() and "url" not in spec:  # built by a fetcher in this repository
        subprocess.run(spec["built_by"].replace("OUT", str(path.parent)).split(), cwd=MANIFESTS.parents[1], check=True)
    if not path.exists():
        _download(spec, path)
    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"source mismatch: {path}")
    return path


def _download(spec, path, tries=8):
    """Fetches the source, or the byte range of a larger archive it names, resuming from
    the bytes already written when a connection drops."""
    start, length = spec.get("range", (0, None))
    end = "" if length is None else start + length - 1
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.unlink(missing_ok=True)
    for attempt in range(tries):
        have = partial.stat().st_size if partial.exists() else 0
        # GH Archive refuses urllib's default client name
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "corpus-fetch/1",
                                                               "Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                with open(partial, "ab" if response.status == 206 else "wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                if not response.length:  # nothing left unread: the body was complete
                    return partial.rename(path)
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(min(2 ** attempt, 20))
    raise OSError(f"download kept failing: {spec['url']}")


def _source_lines(spec):
    """Yields the source's records as byte lines without a terminator."""
    if isinstance(spec["source"], list):  # several files, concatenated in order
        for source in spec["source"]:
            yield from _source_lines(dict(spec, source=source))
        return
    path = _source(spec["source"])
    if "member" in spec:
        stream = zipfile.ZipFile(path).open(spec["member"])
    elif path.suffix == ".gz":
        stream = gzip.open(path, "rb")
    else:
        stream = open(path, "rb")
    if "records" in spec:  # one JSON document holding an array of records
        for record in json.load(stream)[spec["records"]]:
            yield json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode()
    else:
        for line in stream:
            yield line.rstrip(b"\r\n")


def prepare(corpus_id):
    """Builds the corpus file from its source and fills in the manifest's hashes and facts.

    The transform is deterministic, so preparing an already-pinned corpus reproduces
    its recorded hash or fails.
    """
    manifest_path = _manifest_path(corpus_id)
    manifest = held_out()[corpus_id] if corpus_id.startswith("held-out-") else json.loads(manifest_path.read_text())
    spec = manifest.get("prepare")
    if spec is None:  # committed data: nothing to build
        return manifest
    if "generate" in spec:
        return _generate(manifest_path, manifest, spec["generate"])
    entry, facts = _slice(spec, spec.get("skip", 0), data_root() / f"{manifest['id']}.gz")
    return _pin(manifest_path, manifest, entry, facts)


def _slice(spec, skip, out, zstd=True):
    """Writes `take` source rows after `skip` (every row without `take`) to `out`."""
    take = spec.get("take")
    raw = io.BytesIO()
    rows = 0
    for index, line in enumerate(_source_lines(spec)):
        if index < skip or not line:
            continue
        if rows == take:
            break
        raw.write(line + b"\n")
        rows += 1
    if take is not None and rows != take:
        raise ValueError(f"source has only {rows} rows after skipping {skip}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, compresslevel=6) as gz:
        gz.write(raw.getvalue())
    entry = {"path": out.name, "bytes": out.stat().st_size, "sha256": sha256_file(out)}
    facts = {"rows": rows, "raw_bytes": raw.tell()}
    for level in (3, 19) if zstd else ():
        run = subprocess.run(["zstd", f"-{level}", "-T1", "-c"], input=raw.getvalue(), capture_output=True, check=True)
        facts[f"zstd{level}_bytes"] = len(run.stdout)
    return entry, facts


def reslice(manifest, seed, directory):
    """Another slice of the corpus's source, placed by `seed`. Returns its manifest, or
    the corpus itself when its source has no other slice."""
    spec = manifest.get("prepare", {})
    spare = spec.get("source_rows", 0) - spec.get("take", 0)
    if "take" not in spec or spare <= 0:
        return manifest
    out = Path(directory) / f"{manifest['id']}.gz"
    entry, facts = _slice(spec, random.Random(f"{seed}:{manifest['id']}").randrange(spare + 1), out, zstd=False)
    return dict(manifest, files=[dict(entry, path=str(out))], expected=facts)


def _pin(manifest_path, manifest, entry, facts):
    pinned = manifest.get("files")
    if pinned and pinned != [entry]:
        raise ValueError(f"{manifest['id']}: prepared file differs from the pinned manifest")
    manifest["files"], manifest["expected"] = [entry], facts
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _generate(manifest_path, manifest, spec):
    if spec["kind"] == "fleet":
        series = generate_fleet(spec["instances"], spec["points"])
    else:
        series = generate_metrics(spec["kind"], spec["series"], spec["points"])
    out = data_root() / f"{manifest['id']}.mtb"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_fixture(out, series)
    entry = {"path": out.name, "bytes": out.stat().st_size, "sha256": sha256_file(out)}
    return _pin(manifest_path, manifest, entry, _metric_facts(series))


def _metric_facts(series):
    samples = sum(len(points) for _, points in series)
    # Raw size of a sample is its timestamp and value: 16 bytes.
    return {"series": len(series), "samples": samples, "raw_bytes": samples * 16}


def metric_series(manifest):
    """[(label pairs sorted by name, [(timestamp_ms, value)])] for a metrics corpus."""
    spec = manifest["rows"]
    if spec["kind"] == "mtb":
        return [(sorted(labels), points) for labels, points in read_fixture(file_path(manifest))]
    out = []  # one JSON object per series: labels and evenly spaced values
    with gzip.open(file_path(manifest), "rt") as source:
        for line in source:
            row = json.loads(line)
            out.append((sorted(row["l"].items()),
                        [(spec["start_ms"] + i * spec["interval_ms"], float(v)) for i, v in enumerate(row["v"])]))
    return out


def _epoch_ns(text, fmt):
    return calendar.timegm(time.strptime(text, fmt)) * 1_000_000_000


def _dig(value, path):
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def log_rows(manifest):
    """Yields (timestamp_ns, labels, line, fields) for a log corpus.

    `fields` holds the values of the manifest's query fields for that row, taken
    from the source, for building oracles.
    """
    spec = manifest["rows"]
    wanted = [f for f in (spec.get("identifier"), spec.get("group")) if f]
    pattern = re.compile(spec["pattern"]) if spec["kind"] == "text" else None
    last = 0
    with gzip.open(file_path(manifest), "rt", encoding="utf-8", newline="\n") as source:
        for line in source:
            line = line.rstrip("\n")
            if pattern:
                match = pattern.match(line)
                if match:
                    last = _epoch_ns(match["time"], spec["time_format"])
                    labels = {name: match[name] for name in spec["labels"]}
                else:  # continuation line: keep the previous time
                    labels = {name: "none" for name in spec["labels"]}
                yield last, labels, line, {}
            else:
                row = json.loads(line)
                labels = {name: str(_dig(row, path)) for name, path in spec["labels"].items()}
                fields = {path: _dig(row, path) for path in wanted}
                yield _epoch_ns(_dig(row, spec["time"]), spec["time_format"]), labels, line, fields


def _attribute_text(value):
    """An OTLP AnyValue scalar as text, the form span attributes are stored in."""
    for kind in ("stringValue", "intValue", "doubleValue"):
        if kind in value:
            return str(value[kind])
    return str(value["boolValue"]).lower() if "boolValue" in value else None


def _attribute_kind(value):
    """The TraceQL type of an OTLP AnyValue scalar: string, int, float or bool."""
    for kind, name in (("stringValue", "string"), ("intValue", "int"), ("doubleValue", "float"), ("boolValue", "bool")):
        if kind in value:
            return name
    return None


def otlp_spans(request):
    """Yields each span of an OTLP/JSON trace request as a flat dict."""
    for resource_spans in request.get("resourceSpans", request.get("batches", [])):
        resource = {a["key"]: _attribute_text(a["value"]) for a in resource_spans.get("resource", {}).get("attributes", [])}
        for scope_spans in resource_spans.get("scopeSpans", []):
            for span in scope_spans.get("spans", []):
                yield {"trace": span["traceId"], "span": span["spanId"], "parent": span.get("parentSpanId", ""),
                       "name": span["name"], "start": int(span["startTimeUnixNano"]), "end": int(span["endTimeUnixNano"]),
                       "service": resource.get("service.name", ""),
                       "attributes": {a["key"]: _attribute_text(a["value"]) for a in span.get("attributes", [])},
                       "types": {a["key"]: _attribute_kind(a["value"]) for a in span.get("attributes", [])}}


def trace_requests(manifest):
    """The corpus's OTLP/JSON requests as byte lines."""
    with gzip.open(file_path(manifest), "rb") as source:
        return [line.rstrip(b"\n") for line in source]
