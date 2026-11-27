"""Unit tests for the released-engine adapters, their dialects and the store features
they need. No engine process, no network beyond loopback."""
import hashlib
import http.client
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

from suite import dialects, engines
from suite.objectstore import CountingStore, _unchunk

NS = 10**9


class HelpersTest(unittest.TestCase):
    def test_gauge_sums_one_metric_and_its_labelled_samples(self):
        text = "# HELP x\nm 1\nm{a=\"b\"} 2\nm_total 5\nvm_parts{type=\"storage/inmemory\"} 3\n"
        self.assertEqual(engines.gauge(text, "m"), 3)
        self.assertEqual(engines.gauge(text, 'vm_parts{type="storage/inmemory"}'), 3)
        self.assertEqual(engines.gauge(text, "absent"), 0)

    def test_quiet_returns_when_still_and_raises_when_not(self):
        engines.quiet(lambda: 1, still_s=0.01, poll_s=0.001)
        counter = iter(range(10**6))
        with self.assertRaises(RuntimeError):
            engines.quiet(lambda: next(counter), still_s=1, poll_s=0.001, limit_s=0.02)

    def test_prepare_verifies_the_digest_and_unpacks_the_member(self):
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as archive:
            info = tarfile.TarInfo("dir/tool")
            info.size = 4
            archive.addfile(info, io.BytesIO(b"exe!"))
        data = payload.getvalue()

        class Tool(engines.Released):
            name, version, archive, member = "tool", "1", "https://example.invalid/t.tar.gz", "dir/tool"
            sha256 = hashlib.sha256(data).hexdigest()

        opened = mock.MagicMock()
        opened.__enter__.return_value.read.return_value = data
        with tempfile.TemporaryDirectory() as cache, mock.patch("urllib.request.urlopen", return_value=opened):
            self.assertEqual(Tool.prepare(cache).read_bytes(), b"exe!")
            Tool.sha256 = "0" * 64
            with self.assertRaises(RuntimeError):
                Tool.prepare(Path(cache) / "other")

    def test_every_released_engine_renders_its_command_and_config(self):
        for kind in engines.ENGINES.values():
            if not issubclass(kind, engines.Released):
                continue
            with tempfile.TemporaryDirectory() as work, self.subTest(kind.name):
                engine = kind("/bin/true", work, "http://127.0.0.1:9")
                engine.port = 1234
                command = engine.command()
                self.assertTrue(all("{" not in a for a in command[1:]), command)
                if kind.config_text:
                    self.assertNotIn("{", (Path(work) / kind.config_name).read_text().replace("{}", ""))

    def test_tempo_searches_the_live_store_until_settled(self):
        with tempfile.TemporaryDirectory() as work:
            tempo = engines.Tempo("/bin/true", work, "http://127.0.0.1:9")
            tempo.port = 1
            tempo.command()
            self.assertIn("query_backend_after: 100000h", (Path(work) / "config.yaml").read_text())
            tempo.settled = True
            tempo.command()
            self.assertIn("query_backend_after: 15m", (Path(work) / "config.yaml").read_text())

    def test_object_store_engines_enable_and_wipe_local_disk_caches(self):
        with tempfile.TemporaryDirectory() as work:
            tsdb = engines.TsdbRs("/bin/true", work, "http://127.0.0.1:9")
            tsdb.port = 1
            self.assertIn(f"--cache-dir={Path(work) / 'data' / 'cache'}", tsdb.command())

            ch = engines.ClickHouse("/bin/true", work, "http://127.0.0.1:9")
            ch.port = 1
            ch.command()
            config_xml = (Path(work) / "config.xml").read_text()
            self.assertIn("<type>cache</type>", config_xml)
            self.assertIn("<max_cleanup_delay_period>1</max_cleanup_delay_period>", config_xml)
            self.assertIn("<min_bytes_for_full_part_storage>536870912</min_bytes_for_full_part_storage>", config_xml)
            self.assertIn("TIME RANGES ENGINE = AggregatingMergeTree SETTINGS storage_policy='bench_s3'", ch.schemas["metrics"])
            self.assertIn("RECENT SAMPLES ENGINE = MergeTree SETTINGS storage_policy='bench_s3'", ch.schemas["metrics"])
            cache_file = Path(work) / "data" / "s3_cache" / "block"
            meta_file = Path(work) / "data" / "metadata" / "table.sql"
            cache_file.parent.mkdir(parents=True)
            meta_file.parent.mkdir(parents=True)
            cache_file.write_bytes(b"cached")
            meta_file.write_bytes(b"meta")
            ch.wipe()
            self.assertFalse(cache_file.exists())
            self.assertTrue(meta_file.exists())


class LogsQLTest(unittest.TestCase):
    d = dialects.LogsQL()

    def test_time_roundtrip(self):
        self.assertEqual(dialects._ns(dialects._rfc3339(1592409600123456789)), 1592409600123456789)
        self.assertEqual(dialects._ns("2020-06-17T16:00:00Z"), 1592409600 * NS)

    def test_rows_are_a_sorted_limited_half_open_window(self):
        spec = dict(labels={"job": "a"}, contains=["x.y"], start=100 * NS, end=200 * NS, limit=5, backward=True)
        query = unquote(self.d.path(spec))
        self.assertIn("_time:[1970-01-01T00:01:40.000000000Z, 1970-01-01T00:03:20.000000000Z)", query)
        self.assertIn('{job="a"} _msg:~"x\\\\.y" | sort by (_time desc) | limit 5', query)
        body = b'{"_time":"1970-01-01T00:01:41.5Z","_msg":"x.y"}\n'
        self.assertEqual(self.d.answer(spec, body), [(101_500_000_000, "x.y")])

    def test_count_buckets_end_at_each_step_inclusive(self):
        spec = dict(labels=None, any_label="job", by="job", start_s=100, end_s=120, step_s=10, range_s=10)
        query = unquote(self.d.path(spec))
        # buckets start 1 ns after a multiple of the step: [90 s + 1 ns, 100 s + 1 ns) is (90 s, 100 s]
        self.assertIn("_time:(1970-01-01T00:01:30.000000000Z, 1970-01-01T00:02:00.000000000Z]", query)
        self.assertIn(f"offset {10 * NS - 1}ns", query)
        body = b'{"_time":"1970-01-01T00:01:30.000000001Z","job":"a","n":"3"}\n{"_time":"x","job":"b","n":"0"}\n'
        self.assertEqual(self.d.answer(spec, body.split(b"\n")[0]), {("a", 100): 3})


class OtherDialectsTest(unittest.TestCase):
    def test_metricsql_uses_metricsql_rate_semantics(self):
        d = dialects.MetricsQL()
        self.assertTrue(d.metricsql_rate)
        self.assertIn("rate", d.path(dict(expr="sum(rate(x[5m]))", time=1)))
        self.assertIn("query=up", d.path(dict(expr="up", time=1)))

    def test_traceql_reads_tempo_ids_and_writes_typed_literals(self):
        d = dialects.TraceQL()
        self.assertEqual(d.answer({}, b'{"traces":[{"traceID":"abc"}]}'), {"0" * 29 + "abc"})
        self.assertEqual(dialects._hex("AAAAA8migxo="), "00000003c9a2831a")
        self.assertEqual(dialects._hex("00000003c9a2831a"), "00000003c9a2831a")
        base = dict(start_s=1, end_s=2, limit=3)
        self.assertIn("span.n%3D5", d.path(dict(base, attribute=("n", "5", "int"))))
        self.assertIn("span.n%3D%225%22", d.path(dict(base, attribute=("n", "5", "string"))))


class StoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = CountingStore(page=2, latency=0)
        cls.server, endpoint = cls.store.serve()
        cls.port = int(endpoint.rsplit(":", 1)[1])

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path, method="GET", body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        out = response.status, response.read(), dict(response.getheaders())
        conn.close()
        return out

    def test_aws_chunked_bodies_are_stored_decoded(self):
        self.assertEqual(_unchunk(b"3;chunk-signature=ab\r\nabc\r\n2\r\nde\r\n0;chunk-signature=cd\r\n\r\n"), b"abcde")
        chunked = b"4\r\nwxyz\r\n0\r\nx-amz-checksum-crc32:AAAA\r\n\r\n"
        self.get("/bench/k", "PUT", chunked, {"x-amz-content-sha256": "STREAMING-UNSIGNED-PAYLOAD-TRAILER"})
        status, body, headers = self.get("/bench/k")
        self.assertEqual((status, body), (200, b"wxyz"))
        self.assertIn("Last-Modified", headers)

    def test_listing_by_delimiter_and_version_1_markers(self):
        self.store.objects.clear()
        self.store.objects.update({"t/a/1": b"x", "t/a/2": b"x", "t/b/1": b"x", "t/c": b"x", "u": b"x"})
        _, body, _ = self.get("/bench/?list-type=2&prefix=t/&delimiter=/")
        self.assertIn(b"<Prefix>t/a/</Prefix>", body)
        self.assertIn(b"<Prefix>t/b/</Prefix>", body)
        self.assertNotIn(b"t/a/1", body)
        _, body, _ = self.get("/bench/?prefix=t/&delimiter=/&marker=t/b/")
        self.assertIn(b"<Key>t/c</Key>", body)
        self.assertNotIn(b"t/a/", body)
        _, body, _ = self.get("/bench/?prefix=&max-keys=1")
        self.assertIn(b"<NextMarker>t/a/1</NextMarker>", body)


if __name__ == "__main__":
    unittest.main()
