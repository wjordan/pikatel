"""Pinned public memory workloads. Only source events enter the replay stores."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

CHAT_REV = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
CHAT_NAME = "longmemeval_s_cleaned.json"
CHAT_URL = f"https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/{CHAT_REV}/{CHAT_NAME}"
CHAT_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
TOOL_REV = "81cb6f8405b40a9e76089cef650806a80af06ea2"
TOOL_ROOT = f"https://raw.githubusercontent.com/mem0ai/dolphinbench/{TOOL_REV}/results/claude-code/claude-sonnet-5/builtin"
TOOL_SHA = {
    "alex": "edb3a456dff41e8ced7436efe78d17e5de7f134225509a208c3818c37521e116",
    "morgan": "f17446f462abcbe64df9e4d03ac44295693a6d7d234a7d71c707255ebd33ce01",
    "riley": "75417fc4d43805088139d51e3b522e0037edc9b6f9c9178d9dd648f950f2400b",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(path, url, expected):
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f"{path}: SHA-256 differs from the pinned release")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        dest = Path(tmp.name)
    try:
        with urlopen(url, timeout=90) as response, dest.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        if sha256(dest) != expected:
            raise ValueError(f"{url}: SHA-256 differs from the pinned release")
        dest.replace(path)
    finally:
        dest.unlink(missing_ok=True)
    return path


def write_row(out, row):
    out.write(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    )


def prepare_tools(cache, target):
    target.mkdir()
    counts = {"episodes": 0, "tool_calls": 0, "events": 0, "requests": 0}
    with (
        (target / "events.jsonl").open("w") as events,
        (target / "replay.jsonl").open("w") as replay,
    ):
        for tenant, expected in TOOL_SHA.items():
            path = source_file(
                cache / f"dolphin-{tenant}.json",
                f"{TOOL_ROOT}/{tenant}/tests.json",
                expected,
            )
            source = json.loads(path.read_bytes())
            if source["persona"].lower() != tenant:
                raise ValueError(f"{path}: persona differs")
            anchors = []
            for index, task in enumerate(source["tests"]):
                episode = task["id"]
                calls = task.get("tool_calls", [])
                entries = [{"kind": "user", "text": task["request"]}]
                entries.extend({"kind": "tool", **call} for call in calls)
                entries.append({"kind": "assistant", "text": task["answer"]})
                for seq, payload in enumerate(entries):
                    # The release gives call order without event times. Stable synthetic times
                    # overlap across episodes so the replay must honor the session ID.
                    write_row(
                        events,
                        {
                            "tenant": tenant,
                            "trajectory": episode,
                            "seq": seq,
                            "time_ns": 1700000000000000000 + (index % 10) * 1000 + seq,
                            "payload": payload,
                        },
                    )
                counts["episodes"] += 1
                counts["tool_calls"] += len(calls)
                counts["events"] += len(entries)
                if calls:
                    anchors.append([episode, 1 + (index % len(calls))])
            # Sample evenly throughout each persona, independent of grades, call content or hits.
            fixed = anchors[::4]
            for number, anchor in enumerate(fixed):
                for operation, selected, radius in (
                    ("exact", [anchor], 0),
                    ("neighbors", [anchor], 1),
                    (
                        "multi_anchor",
                        [
                            anchor,
                            fixed[(number + 1) % len(fixed)],
                            fixed[(number + 2) % len(fixed)],
                        ],
                        1,
                    ),
                ):
                    write_row(
                        replay,
                        {
                            "id": f"{tenant}-{number}-{operation}",
                            "tenant": tenant,
                            "operation": operation,
                            "anchors": selected,
                            "radius": radius,
                        },
                    )
                    counts["requests"] += 1
    return counts
