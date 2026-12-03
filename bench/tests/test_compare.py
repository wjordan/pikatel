import json
import tempfile
import unittest
from pathlib import Path

from agent_memory.compare import compare


def row(i, ms, **fields):
    return {
        "scenario": "chat",
        "engine": "pikatel",
        "operation": "search",
        "id": str(i),
        "ms": ms,
        "sha256": "a" * 64,
        **fields,
    }


class CompareRunsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_dir(self, name, rows, workload=None):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        manifest = {
            "schema": "pikatel-agent-memory/v1",
            "environment": {"revision": name},
            "workload": {"revision": "abc"} if workload is None else workload,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "measurements.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows)
        )
        return directory

    def test_pairs_by_case_and_reports_each_engine(self):
        before = [row(i, i + 1) for i in range(20)]
        after = [row(i, (i + 1) * 2) for i in reversed(range(20))]
        before.append(row(0, 0, engine="sqlite", sha256="b" * 64))
        after.append(row(0, 1, engine="sqlite", sha256="b" * 64))
        result = compare(self.run_dir("a", before), self.run_dir("b", after))
        pika, sqlite = result["groups"]
        self.assertEqual((pika["engine"], pika["n"]), ("pikatel", 20))
        self.assertEqual(pika["before"], {"mean_ms": 10.5, "p95_ms": 19})
        self.assertEqual(pika["after"], {"mean_ms": 21, "p95_ms": 38})
        self.assertEqual(pika["delta_pct"], {"mean": 100, "p95": 100})
        self.assertEqual(sqlite["delta_pct"], {"mean": None, "p95": None})

    def test_mismatched_inputs_are_rejected(self):
        before = self.run_dir("a", [row(0, 1)])
        for rows, error in [
            ([], "empty measurements"),
            ([row(0, 1), row(0, 2)], "duplicate case"),
            ([row(1, 1)], "different case set"),
            ([row(0, 1, engine="sqlite")], "different case set"),
            ([row(0, 1, sha256="b" * 64)], "evidence sha256 differs"),
            ([row(0, 1, sha256="oops")], "invalid evidence sha256"),
            ([row(0, -1)], "invalid latency"),
            ([row(0, float("nan"))], "invalid latency"),
            ([row(0, float("inf"))], "invalid latency"),
            ([row(0, True)], "invalid latency"),
        ]:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, error):
                compare(before, self.run_dir("b", rows))
        with self.assertRaisesRegex(ValueError, "workload manifests differ"):
            compare(
                before, self.run_dir("b", [row(0, 1)], workload={"revision": "changed"})
            )
