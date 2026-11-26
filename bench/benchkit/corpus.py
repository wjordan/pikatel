"""Versioned corpus identities. Verification never downloads or transforms data."""
import hashlib
import json
from pathlib import Path
import re


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != "telemetry-corpus/v1":
        raise ValueError("unsupported corpus manifest schema")
    for name in ("id", "signal", "format", "license", "transform"):
        if not isinstance(manifest.get(name), str) or not manifest[name]:
            raise ValueError(f"corpus requires {name}")
    if manifest["signal"] not in ("metrics", "logs", "traces", "text"):
        raise ValueError("unknown corpus signal")
    if not isinstance(manifest.get("sources"), list) or not isinstance(manifest.get("expected"), dict):
        raise ValueError("corpus requires sources and expected answers")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("corpus requires files")
    seen = set()
    for entry in files:
        name = entry.get("path", "")
        relative = Path(name)
        if not name or relative.is_absolute() or ".." in relative.parts or name in seen:
            raise ValueError("corpus paths must be unique relative paths without traversal")
        seen.add(name)
        if type(entry.get("bytes")) is not int or entry["bytes"] < 0:
            raise ValueError("corpus requires a nonnegative file size")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            raise ValueError("corpus requires SHA-256 for every file")
    return manifest


def verify_manifest(path, data_root):
    manifest = load_manifest(path)
    root = Path(data_root).resolve()
    for entry in manifest["files"]:
        source = (root / entry["path"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError("corpus file resolves outside the data root")
        if source.stat().st_size != entry["bytes"] or sha256_file(source) != entry["sha256"]:
            raise ValueError(f"corpus mismatch: {entry['path']}")
    return manifest
