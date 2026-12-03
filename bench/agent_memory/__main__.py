"""Replay agent memory operations against a local release build of Pikatel."""

import argparse
import json
import os
import platform
import sqlite3
from pathlib import Path

from inputs import (
    CHAT_NAME,
    CHAT_SHA,
    CHAT_URL,
    TOOL_SHA,
    prepare_tools,
    sha256,
    source_file,
    write_row,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def record(file, scenario, case, engine, operation, elapsed):
    write_row(
        file,
        {
            "scenario": scenario,
            "engine": engine,
            "operation": operation,
            "id": case.get("id", case.get("case_id")),
            "sha256": case["sha256"],
            "ms": elapsed,
        },
    )


def run(args):
    binary = args.pikatel.resolve(strict=True)
    out = args.out.resolve()
    if args.object_io and args.scenario == "tools":
        raise ValueError("--object-io needs the chat workload")
    if not 1 <= args.histories <= 470:
        raise ValueError("--histories must be between 1 and 470")
    out.mkdir(parents=True, exist_ok=False)
    work = {
        "scenarios": sorted(
            {"chat", "tools"} if args.scenario == "all" else {args.scenario}
        )
    }
    work["object_io"] = args.object_io
    runner_files = ["__main__.py", "inputs.py"]
    if "chat" in work["scenarios"]:
        runner_files.extend(["chat.py", "search.py"])
    if "tools" in work["scenarios"]:
        runner_files.append("history.py")
    if args.object_io:
        runner_files.append("object_io.py")
    work["runner_sha256"] = {name: sha256(HERE / name) for name in runner_files}
    summaries = {}
    with (out / "measurements.jsonl").open("w") as measurements:
        if "chat" in work["scenarios"]:
            import search

            data = source_file(args.cache / CHAT_NAME, CHAT_URL, CHAT_SHA)
            chatdir = out / "chat"
            import chat

            summary = chat.run(data, binary, chatdir, args.histories)
            work["chat"] = {
                "source": CHAT_SHA,
                "parameters": {
                    k: v
                    for k, v in summary["parameters"].items()
                    if k != "cpu_affinity"
                },
                "source_events_sha256": summary["correctness_sha256"],
            }
            summaries["chat"] = summary
            for case in rows(chatdir / "cases.jsonl"):
                for name in ("pikatel", "sqlite"):
                    record(
                        measurements,
                        "chat",
                        case,
                        name,
                        case["operation"],
                        case[name + "_ms"],
                    )
            summaries["search"] = search.run(binary, chatdir)
            for case in rows(chatdir / "search.jsonl"):
                for op in ("search", "read_hit_window", "search_and_read"):
                    if op != "read_hit_window" or case["references"]:
                        record(
                            measurements,
                            "chat_" + case["phase"],
                            case,
                            case["engine"],
                            op,
                            case[op + "_ms"],
                        )
            if args.object_io:
                import object_io

                dest = out / "object-io"
                summaries["object_io"] = object_io.run(binary, chatdir, dest)
                for case in rows(dest / "cases.jsonl"):
                    for op in ("search", "read_hit_window", "search_and_read"):
                        if op != "read_hit_window" or case["references"]:
                            record(
                                measurements,
                                "chat_object_" + case["phase"],
                                case,
                                case["engine"],
                                op,
                                case[op + "_ms"],
                            )
        if "tools" in work["scenarios"]:
            import history

            prepared = out / "tool-input"
            counts = prepare_tools(args.cache, prepared)
            events, replay = prepared / "events.jsonl", prepared / "replay.jsonl"
            work["tools"] = {
                "sources": TOOL_SHA,
                "events_sha256": sha256(events),
                "replay_sha256": sha256(replay),
            }
            summaries["tools"] = history.run(events, replay, out / "tools", binary)
            summaries["tool_corpus"] = counts
            for case in rows(out / "tools/queries.jsonl"):
                record(
                    measurements,
                    "tools",
                    case,
                    case["engine"],
                    case["operation"],
                    case["elapsed_ms"],
                )
    manifest = {
        "schema": "pikatel-agent-memory/v1",
        "workload": work,
        "environment": {
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "binary": str(binary),
            "binary_sha256": sha256(binary),
            "system": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        },
    }
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    # The completion manifest is written last. A partial run cannot enter a comparison.
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out / "summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    replay = sub.add_parser("run", help="measure one binary on fresh stores")
    replay.add_argument("--out", required=True, type=Path, help="new output directory")
    replay.add_argument("--pikatel", type=Path, default=REPO / "target/release/pikatel")
    replay.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/pikatel-bench/agent-memory"
    )
    replay.add_argument("--scenario", choices=("all", "chat", "tools"), default="all")
    replay.add_argument(
        "--object-io",
        action="store_true",
        help="replay chat discovery on a counted local S3 endpoint",
    )
    replay.add_argument(
        "--histories",
        type=int,
        default=24,
        help="number of complete conversation histories",
    )
    diff = sub.add_parser(
        "compare", help="compare two completed runs with identical evidence"
    )
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    args = p.parse_args()
    if args.action == "compare":
        from compare import compare

        print(json.dumps(compare(args.before, args.after), indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
