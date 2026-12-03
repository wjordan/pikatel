"""Run stock Pikatel and the published AgentMemory controls in the same retrieval harness."""

import argparse
import fcntl
import gzip
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from chat import PikatelChat
from inputs import CHAT_NAME, CHAT_SHA, CHAT_URL, sha256, source_file

REPOSITORY = "https://github.com/rohitg00/agentmemory"
REVISION = "3f8784d10c2e996873d4392b85226a5d042def0e"
RECEIPTS_REVISION = "da093fa47bc8d47e9f528a881c6a1b0485b842a8"
RECEIPTS = {
    "manifest.json": "8aac7243adab33c1f0c2ef541ee877cdd5aea6ee3cfa68ec059631248458369e",
    "scores.ndjson.gz": "5400e9eb9ee48f8ef272310fb167a638dcce20e5f3ae2bafc540cb314b51d6f3",
    "evidence.ndjson.gz": "e82ff717c2ea9a77ee4142880c0a8b7a6f56a95af1512ecc3b9b7786ad9ec7ba",
}
DEPENDENCIES = (
    "tsx@4.23.15",
    "zod@4.6.7",
    "@node-rs/jieba@2.0.4",
    "tiny-segmenter@0.2.0",
)
CONTROLS = ("grep", "agentmemory-bm25-component")
ADAPTER = Path(__file__).resolve().with_name("external_sessions.mts")


class RankedPikatel(PikatelChat):
    def command(self):
        return [*super().command(), "--log-term-index=ranked"]


def harness(cache, checkout):
    if checkout is None:
        directory = cache / ("agentmemory-" + REVISION)
        with (cache / "agentmemory-install.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not directory.exists():
                with TemporaryDirectory(dir=cache) as tmp:
                    stage = Path(tmp) / "stage"
                    src = stage / "checkout"
                    src.mkdir(parents=True)
                    subprocess.run(["git", "init", "-q", str(src)], check=True)
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(src),
                            "fetch",
                            "-q",
                            "--depth=1",
                            REPOSITORY,
                            REVISION,
                        ],
                        check=True,
                    )
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(src),
                            "checkout",
                            "-q",
                            "--detach",
                            "FETCH_HEAD",
                        ],
                        check=True,
                    )
                    subprocess.run(
                        [
                            "npm",
                            "install",
                            "--prefix",
                            str(stage / "deps"),
                            "--no-audit",
                            "--no-fund",
                            "--no-save",
                            *DEPENDENCIES,
                        ],
                        check=True,
                    )
                    (src / "node_modules").symlink_to("../deps/node_modules")
                    stage.rename(directory)
        checkout = directory / "checkout"
    checkout = checkout.resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"external runner requires {REVISION}, got {revision}")
    subprocess.run(
        ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"], check=True
    )
    if not (checkout / "node_modules/.bin/tsx").is_file():
        raise FileNotFoundError(f"{checkout} needs its tsx dependency installed")
    return checkout


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["adapter"], row["questionId"]
            if key in rows:
                raise ValueError(f"{path}: duplicate {key}")
            rows[key] = row
    return rows


def aggregate(records):
    names = sorted({name for name, _ in records})
    result = {}
    for name in names:
        attempts = [row for (engine, _), row in records.items() if engine == name]
        eligible = [row for row in attempts if row["recallAllAtK"] is not None]
        result[name] = {
            "attempted": len(attempts),
            "scored": len(eligible),
            "all_found": sum(row["recallAllAtK"] for row in eligible),
            "any_found": sum(row["hit"] for row in eligible),
            "fractional_recall": sum(row["recallAtK"] for row in eligible)
            / len(eligible),
        }
    return result


def verify(output, receipts, ranked=False):
    expected = json.loads((receipts / "manifest.json").read_bytes())
    actual = json.loads((output / "manifest.json").read_bytes())
    for field in (
        "metricVersion",
        "inputTransform",
        "datasetFiles",
        "datasetSha256",
        "selectedQuestionIds",
        "retrievalUnit",
        "coalescedRepeatedSources",
        "k",
    ):
        if actual[field] != expected[field]:
            raise ValueError(f"published {field} differs")
    for field in ("revision", "contentSha256"):
        if actual["source"][field] != expected["source"][field]:
            raise ValueError(f"upstream harness {field} differs")
    controls = {(name, q) for name in CONTROLS for q in expected["selectedQuestionIds"]}
    native = "pikatel-ranked-bm25" if ranked else "pikatel-logs-bm25"
    all_keys = {
        (name, q)
        for name in (*CONTROLS, native, "fts5-pikatel-source")
        for q in expected["selectedQuestionIds"]
    }
    scores = read_rows(output / "scores.ndjson")
    evidence = read_rows(output / "evidence.ndjson")
    published_scores = read_rows(receipts / "scores.ndjson.gz")
    published_evidence = read_rows(receipts / "evidence.ndjson.gz")
    if (
        set(scores) != all_keys
        or set(evidence) != all_keys
        or set(published_scores) != controls
        or set(published_evidence) != controls
    ):
        raise ValueError("incomplete or unexpected question/adapter keys")
    for key in sorted(all_keys):
        row = scores[key]
        if row["status"] != "ok":
            raise ValueError(f"{key}: {row.get('error', 'failed')}")
        if (
            evidence[key]["goldSessionIds"]
            != published_evidence["grep", key[1]]["goldSessionIds"]
        ):
            raise ValueError(f"{key}: gold labels differ")
    for key in sorted(controls):
        expected_score = published_scores[key]
        for field, value in expected_score.items():
            if (
                field not in ("latencyMs", "ingestionMs")
                and scores[key][field] != value
            ):
                raise ValueError(f"{key}: {field} differs from publication")
        ref = published_evidence[key]["returned"]
        found = evidence[key]["returned"]
        if [(h["sessionId"], h["contentSha256"]) for h in ref] != [
            (h["sessionId"], h["contentSha256"]) for h in found
        ]:
            raise ValueError(f"{key}: published order or returned source differs")
    def ordered_evidence(name, question):
        return [(h["sessionId"], h["contentSha256"]) for h in evidence[name, question]["returned"]]

    return {
        "harness_revision": REVISION,
        "receipt_revision": RECEIPTS_REVISION,
        "dataset_sha256": CHAT_SHA,
        "config": actual["config"],
        "metric": actual["metricVersion"],
        "k": actual["k"],
        "matched_control_attempts": len(controls),
        "successful_attempts": len(all_keys),
        "ordered_top_five_matching_fts5": sum(
            ordered_evidence(native, q) == ordered_evidence("fts5-pikatel-source", q)
            for q in expected["selectedQuestionIds"]
        ),
        "published": aggregate(published_scores),
        "measured": aggregate(scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--pikatel", type=Path, required=True)
    parser.add_argument("--ranked", action="store_true", help="compact and query Pikatel's native ranked index")
    parser.add_argument(
        "--harness",
        type=Path,
        help="clean pinned AgentMemory checkout with dependencies",
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/pikatel-bench/agent-memory"
    )
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    checkout = harness(cache, args.harness)
    data = source_file(cache / CHAT_NAME, CHAT_URL, CHAT_SHA)
    receipts = cache / ("agentmemory-receipts-" + RECEIPTS_REVISION)
    for file, expected in RECEIPTS.items():
        url = (
            f"https://raw.githubusercontent.com/rohitg00/agentmemory/{RECEIPTS_REVISION}/"
            f"docs/benchmarks/receipts/2026-10-28/longmemeval/{file}"
        )
        source_file(receipts / file, url, expected)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = args.pikatel.resolve(strict=True)
    env = {**os.environ, "NODE_OPTIONS": "--max-old-space-size=8192"}
    with (
        TemporaryDirectory(prefix="pikatel-session-benchmark-") as directory,
        (RankedPikatel if args.ranked else PikatelChat).open(binary, Path(directory)) as engine,
    ):
        subprocess.run(
            [
                str(checkout / "node_modules/.bin/tsx"),
                str(ADAPTER),
                str(checkout),
                str(data),
                f"http://127.0.0.1:{engine.port}",
                str(output),
                sha256(binary),
                sha256(ADAPTER),
                "ranked" if args.ranked else "default",
            ],
            check=True,
            env=env,
        )
    result = verify(output, receipts, args.ranked)
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["measured"], indent=2))


if __name__ == "__main__":
    main()
