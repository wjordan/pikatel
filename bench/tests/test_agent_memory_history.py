import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_memory import history

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/pikatel"


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class EventHistoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.events = self.path / "events.jsonl"
        self.replay = self.path / "replay.jsonl"
        self.now = 1_790_000_000_000_000_000
        self.rows = [
            {
                "tenant": t,
                "trajectory": name,
                "seq": seq,
                "time_ns": self.now - (1 if seq == 5 else 0),
                "payload": {"text": "same 👍", "seq": 99, "owner": t},
            }
            for t in ["tenant-a", "tenant-b"]
            for name in ["turn", "tool"]
            for seq in [5, 2, 0, 1]
        ]
        write(self.events, self.rows)
        anchors = [["tool", 2], ["turn", 1], ["tool", 1], ["tool", 2], ["turn", 5]]
        write(
            self.replay,
            [
                {
                    "id": "window",
                    "tenant": "tenant-a",
                    "anchors": anchors,
                    "radius": 1,
                    "operation": "multi_anchor",
                },
                {
                    "id": "exact",
                    "tenant": "tenant-b",
                    "anchors": [["turn", 2]],
                    "radius": 0,
                    "operation": "exact",
                },
            ],
        )

    def verify(self, name, rows):
        self.assertEqual([r["engine"] for r in rows], [name, name])
        order = [
            ("tool", 1),
            ("tool", 2),
            ("turn", 0),
            ("turn", 1),
            ("turn", 2),
            ("tool", 0),
            ("turn", 5),
        ]

        def digest(t, order):
            out = [
                [
                    t,
                    k,
                    i,
                    self.now - (i == 5),
                    {"text": "same 👍", "seq": 99, "owner": t},
                ]
                for k, i in order
            ]
            return hashlib.sha256(
                json.dumps(
                    out, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()

        self.assertEqual(rows[0]["sha256"], digest("tenant-a", order))
        self.assertEqual(rows[1]["sha256"], digest("tenant-b", [("turn", 2)]))
        self.assertEqual((rows[0]["rows"], rows[0]["requests"]), (7, 3))

    def test_embedded_query_on_reopened_store(self):
        output = self.path / "sqlite"
        report = history.run(self.events, self.replay, output, engine="sqlite")
        self.verify("sqlite", list(history.records(output / "queries.jsonl")))
        self.assertEqual(report["event_count"], 16)
        self.assertGreater(report["engines"]["sqlite"]["footprint_bytes"], 0)

    @unittest.skipUnless(
        BINARY.is_file(), "build the release binary for the public API fixture"
    )
    def test_native_api_keeps_distinct_ordinals_at_identical_times(self):
        output = self.path / "native"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "bench/agent_memory/history.py"),
                "--events",
                str(self.events),
                "--replay",
                str(self.replay),
                "--output",
                str(output),
                "--pikatel",
                str(BINARY),
                "--engine",
                "pikatel",
            ],
            timeout=3,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.verify("pikatel", list(history.records(output / "queries.jsonl")))

    def test_duplicate_sources_and_unavailable_scoped_anchors_fail(self):
        write(self.events, [*self.rows, self.rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate event"):
            history.load(self.events, self.replay)
        write(self.events, self.rows)
        write(
            self.replay,
            [
                {
                    "id": "foreign",
                    "tenant": "third",
                    "anchors": [["turn", 2]],
                    "radius": 0,
                }
            ],
        )
        with self.assertRaisesRegex(ValueError, "unknown anchor"):
            history.load(self.events, self.replay)
