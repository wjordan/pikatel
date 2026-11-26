import json
from pathlib import Path
import struct
import tempfile
import unittest

from benchkit import read_fixture, write_fixture, sha256_file, verify_manifest


class CorpusContract(unittest.TestCase):
    def test_fixture_bits_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edge.mtb"
            bits = [0, 1 << 63, 0x7ff0000000000002, 0x7ff0000000000000]
            samples = [(i - 2, struct.unpack("<d", struct.pack("<Q", bit))[0]) for i, bit in enumerate(bits)]
            write_fixture(path, [([("__name__", "edge")], samples)])
            rows = read_fixture(path)
            self.assertEqual(rows[0][0], [("__name__", "edge")])
            self.assertEqual([t for t, _ in rows[0][1]], [-2, -1, 0, 1])
            self.assertEqual([struct.unpack("<Q", struct.pack("<d", value))[0] for _, value in rows[0][1]], bits)
            original = path.read_bytes()
            for end in range(len(original)):
                path.write_bytes(original[:end])
                with self.assertRaises(ValueError):
                    read_fixture(path)
            path.write_bytes(original + b"extra")
            with self.assertRaises(ValueError):
                read_fixture(path)

    def test_manifest_rejects_modified_data_and_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "records.txt"
            data.write_bytes(b"a\nb\n")
            manifest = dict(schema="telemetry-corpus/v1", id="tiny-v1", signal="text", format="lines",
                            license="Apache-2.0", transform="none", sources=[], expected={"rows": 2},
                            files=[dict(path=data.name, bytes=4, sha256=sha256_file(data))])
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(verify_manifest(path, root)["id"], "tiny-v1")
            data.write_bytes(b"c\nd\n")
            with self.assertRaises(ValueError):
                verify_manifest(path, root)
            manifest["files"][0]["path"] = "../records.txt"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_manifest(path, root)

    def test_checked_in_smoke_corpus(self):
        root = Path(__file__).resolve().parents[1] / "corpora"
        manifest = verify_manifest(root / "smoke-metrics-v1.json", root)
        rows = read_fixture(root / manifest["files"][0]["path"])
        self.assertEqual(len(rows), manifest["expected"]["series"])
        self.assertEqual(sum(len(samples) for _, samples in rows), manifest["expected"]["samples"])

class SyntheticCompatibility(unittest.TestCase):
    def test_generation_matches_the_original_runner(self):
        from benchkit import generate_metrics
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.mtb"
            write_fixture(path, generate_metrics("mixed", 8, 9))
            self.assertEqual(sha256_file(path), "525d79f6725898e3fff2193f795832d55be29f7a44386cf3ed93923838f55cc4")
