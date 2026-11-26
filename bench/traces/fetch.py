"""Fetch bounded, pinned public trace corpora; never runs on the unit-test path."""
import argparse
import concurrent.futures
import gzip
import hashlib
import http.client
import io
import json
from pathlib import Path
import struct
import tarfile
import time
import urllib.request
import zlib

import pyarrow.parquet as pq

RCA_REV = "afeacb11bcc94dadfd1c8f483ee4377b2b8b614e"
# Zenodo withdrew the original CRISP record (13956078) on 2026-11-09; 24065087 re-packs it in name order with ZIP64 offsets.
CRISP_URL = "https://zenodo.org/api/records/24065087/files/CRISP-main.zip/content"
CRISP_SIZE = 2404750139
SAMPLE_URL = "https://storage.googleapis.com/hyperdx/sample.tar.gz?generation=1792769529451107"
SAMPLE_SHA = "833fe6c5787bb9a72ea6637592932ee286c726eead0194d546b59e931b2e6c4c"
RCA_SHA = "a86818c7ab72aa360c3d81aafd9c4dc6a4da0ef75204cbf3a0c70d07a1fd44da"
LOCK_PATH = Path(__file__).with_name("sources.lock.json")


def gzip_output(path):
    return gzip.GzipFile(filename=str(path), mode="wb", mtime=0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def request(url, first=None, last=None, tries=8):
    """Fetches a URL or one byte range of it. A connection dropped part way through a
    range is resumed from the bytes already received."""
    data = b""
    for attempt in range(tries):
        try:
            return data + request_once(url, None if first is None else first + len(data), last)
        except http.client.IncompleteRead as cut:
            data += cut.partial if first is not None else b""
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(min(2 ** attempt, 20))
    raise OSError(f"download kept failing: {url}")


def request_once(url, first=None, last=None):
    headers = {} if first is None else {"Range": f"bytes={first}-{last}"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as response:
        if first is not None:
            expected = f"bytes {first}-{last}/{CRISP_SIZE}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("server did not honor the exact archive byte range")
        data = response.read()
    if first is not None and len(data) != last - first + 1:
        raise ValueError("truncated archive range")
    return data


def cached(path, url, expected=None, first=None, last=None):
    if not path.exists():
        data = request(url, first, last)
        path.write_bytes(data)
    data = path.read_bytes()
    if expected and sha(data) != expected:
        raise ValueError(f"checksum mismatch: {path}")
    return data


def kv(key, value):
    if isinstance(value, bool):
        v = {"boolValue": value}
    elif isinstance(value, int):
        v = {"intValue": str(value)}
    elif isinstance(value, float):
        v = {"doubleValue": value}
    else:
        v = {"stringValue": str(value)}
    return {"key": key, "value": v}


def ident(value, width):
    s = str(value or "").lower()
    if not s or s == "0":
        return ""
    if len(s) > width or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"invalid source identifier: {s}")
    return s.zfill(width)


def dump(out, obj):
    out.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode() + b"\n")


def export(spans_by_resource):
    return {"resourceSpans": [
        {"resource": {"attributes": attrs}, "scopeSpans": [{"scope": {}, "spans": spans}]}
        for attrs, spans in spans_by_resource
    ]}


def sample(root):
    raw = cached(root / "sample.tar.gz", SAMPLE_URL, SAMPLE_SHA)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        with archive.extractfile("traces.json") as src, gzip_output(root / "demo.otlp.jsonl.gz") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    return {"url": SAMPLE_URL, "sha256": sha(raw), "bytes": len(raw), "license": "not specified in sample guide", "source": "OpenTelemetry demo capture"}


def rca(root):
    case = "re2ob_checkoutservice_delay_1"
    url = f"https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/{RCA_REV}/{case}/traces.parquet"
    raw = cached(root / "rcaeval-ob.parquet", url, RCA_SHA)
    count = 0
    with gzip_output(root / "rcaeval.otlp.jsonl.gz") as out:
        for batch in pq.ParquetFile(root / "rcaeval-ob.parquet").iter_batches(batch_size=512):
            groups = {}
            for row in batch.to_pylist():
                # The source's Jaeger-style start/duration units are microseconds.
                if row["startTime"] // 1000 != row["startTimeMillis"]:
                    raise ValueError("source timestamp units changed")
                attrs = [kv("source." + k, row[k]) for k in ("time", "methodName", "startTimeMillis", "statusCode") if row[k] is not None]
                span = {"traceId": ident(row["traceID"], 32), "spanId": ident(row["spanID"], 16),
                        "parentSpanId": ident(row["parentSpanID"], 16), "name": row["operationName"],
                        "startTimeUnixNano": str(row["startTime"] * 1000),
                        "endTimeUnixNano": str((row["startTime"] + row["duration"]) * 1000), "attributes": attrs}
                # Keep source statusCode as data; do not infer OTLP status from it.
                groups.setdefault(row["serviceName"], []).append(span)
                count += 1
            dump(out, export([([kv("service.name", service)], spans) for service, spans in groups.items()]))
    return {"url": url, "sha256": sha(raw), "bytes": len(raw), "source_rows": count, "license": "MIT", "case": case}


def directory(root):
    path = root / "crisp2611-directory.json"
    if path.exists():
        return json.loads(path.read_text())
    tail = request(CRISP_URL, CRISP_SIZE - 65536, CRISP_SIZE - 1)
    end = struct.unpack_from("<4s4H2IH", tail, tail.rfind(b"PK\x05\x06"))
    length, offset = end[5:7]
    data = request(CRISP_URL, offset, offset + length - 1)
    entries, pos = [], 0
    while pos < len(data):
        entry = struct.unpack_from("<4s6H3I5H2I", data, pos)
        if entry[0] != b"PK\x01\x02":
            raise ValueError("bad central directory")
        n, x, c = entry[10:13]
        name = data[pos + 46:pos + 46 + n].decode()
        size, compressed, offset = entry[9], entry[8], entry[16]
        extra, q = data[pos + 46 + n:pos + 46 + n + x], 0
        while q + 4 <= len(extra):  # ZIP64 extra: 8-byte values, in this order, for the fields saturated at 0xFFFFFFFF
            tag, ln = struct.unpack_from("<HH", extra, q)
            if tag == 1:
                wide = iter(struct.unpack_from(f"<{ln // 8}Q", extra, q + 4))
                size, compressed, offset = (next(wide) if v == 0xFFFFFFFF else v for v in (size, compressed, offset))
            q += 4 + ln
        entries.append(dict(name=name, compressed=compressed, size=size, offset=offset, method=entry[4], crc32=entry[7]))
        pos += 46 + n + x + c
    path.write_text(json.dumps(entries))
    return entries


def jaeger(obj):
    groups = {}
    for trace in obj["data"]:
        processes = trace["processes"]
        for s in trace["spans"]:
            process = processes[s["processID"]]
            resource = [kv("service.name", process["serviceName"])] + [kv(t["key"], t["value"]) for t in process.get("tags", [])]
            attrs = [kv(t["key"], t["value"]) for t in s.get("tags", [])]
            refs = s.get("references", [])
            parents = [r for r in refs if r["refType"] == "CHILD_OF" and r["traceID"] == s["traceID"]]
            if len(parents) > 1:
                raise ValueError("multiple CHILD_OF parents need an explicit conversion policy")
            parent = parents[0] if parents else None
            links = [{"traceId": ident(r["traceID"], 32), "spanId": ident(r["spanID"], 16),
                      "attributes": [kv("source.refType", r["refType"])]} for r in refs if r is not parent]
            span = {"traceId": ident(s["traceID"], 32), "spanId": ident(s["spanID"], 16),
                    "parentSpanId": ident(parent["spanID"], 16) if parent else "", "name": s["operationName"],
                    "startTimeUnixNano": str(s["startTime"] * 1000), "endTimeUnixNano": str((s["startTime"] + s["duration"]) * 1000),
                    "attributes": attrs, "links": links,
                    "events": [{"timeUnixNano": str(e["timestamp"] * 1000), "name": "", "attributes": [kv(t["key"], t["value"]) for t in e.get("fields", [])]} for e in s.get("logs", [])]}
            key = json.dumps(resource, sort_keys=True)
            groups.setdefault(key, (resource, []))[1].append(span)
    return export(list(groups.values()))


def crisp(root):
    entries = sorted((e for e in directory(root) if e["name"].startswith("CRISP-main/data/bottom-up-trace/") and e["name"].endswith(".json")), key=lambda e: e["offset"])
    # Systematic, stratified archive-order sample: 256 complete trace files in each
    # of 16 equal strata. No span truncation, repetition, or error synthesis.
    windows = [entries[i * len(entries) // 16:i * len(entries) // 16 + 256] for i in range(16)]
    locked = json.loads(LOCK_PATH.read_text())["crisp2611"]["ranges"] if LOCK_PATH.exists() else None
    def fetch_window(pair):
        index, selected = pair
        first = selected[0]["offset"]
        end = selected[-1]
        last = end["offset"] + 30 + len(end["name"].encode()) + end["compressed"] + 256
        path = root / f"crisp-range-{index:02}.bin"
        if locked and (first != locked[index]["first"] or last != locked[index]["last"]):
            raise ValueError("archive sample boundaries differ from the source lock")
        raw = cached(path, CRISP_URL, expected=locked[index]["sha256"] if locked else None, first=first, last=last)
        return selected, first, last, raw
    manifests = []
    with gzip_output(root / "crisp2611.otlp.jsonl.gz") as out, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for selected, first, last, raw in pool.map(fetch_window, enumerate(windows)):
            for e in selected:
                offset = e["offset"] - first
                header = struct.unpack_from("<4s5H3I2H", raw, offset)
                if header[0] != b"PK\x03\x04" or header[3] != 8:
                    raise ValueError("unsupported ZIP member")
                start = offset + 30 + header[-2] + header[-1]
                content = zlib.decompress(raw[start:start + e["compressed"]], -15)
                if len(content) != e["size"] or zlib.crc32(content) != e["crc32"]:
                    raise ValueError("ZIP member CRC/length mismatch")
                dump(out, jaeger(json.loads(content)))
            manifests.append({"first": first, "last": last, "sha256": sha(raw), "first_member": selected[0]["name"], "last_member": selected[-1]["name"]})
    return {"url": CRISP_URL, "archive_bytes": CRISP_SIZE, "published_archive_md5": "be5f2443b604e8ec9035ad35c5ea0cb1",
            "license": "CC-BY-4.0", "sample": "16 archive-order strata x 256 complete trace files", "trace_files": 4096,
            "verification": "downloaded range SHA-256 and every selected ZIP member CRC; whole archive MD5 not verified", "ranges": manifests}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=["demo", "rcaeval", "crisp2611"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name, fn in [("demo", sample), ("rcaeval", rca), ("crisp2611", crisp)]:
        if args.only and name != args.only:
            continue
        metadata[name] = fn(args.out)
        output = args.out / f"{name}.otlp.jsonl.gz"
        metadata[name]["otlp_sha256"] = sha(output.read_bytes())
        (args.out / f"{name}-source.json").write_text(json.dumps(metadata[name], indent=2) + "\n")
        print(name, json.dumps(metadata[name]), flush=True)


if __name__ == "__main__":
    main()
