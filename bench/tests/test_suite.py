"""Unit tests for the benchmark suite's own logic. No engine, no corpora, no network."""
import contextlib
import http.client
import json
import math
import os
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from suite import __main__ as cli
from suite import catalog, claims, corpus, dialects, engine, logs, metrics, score, traces, wire, workload
from suite.objectstore import CountingStore


class ObjectStoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = CountingStore(page=2, latency=0)
        cls.server, cls.endpoint = cls.store.serve()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.store.objects.clear()
        self.store.reset()
        self.conn = http.client.HTTPConnection(self.endpoint.removeprefix("http://"), timeout=2)

    def tearDown(self):
        self.conn.close()

    def test_read_time_counts_overlapping_reads_once(self):
        now = 0
        with patch("suite.objectstore.time.perf_counter", lambda: now):
            store = CountingStore(latency=0)
            with store.reading():
                now = 2
                with store.reading():
                    now = 3
                self.assertEqual(store.read_time(), 3)
                store.reset()
                now = 5
            now = 6
            with store.reading():
                now = 7
            self.assertEqual(store.read_time(), 3)

    def call(self, method, path, body=None, headers=None):
        self.conn.request(method, path, body=body, headers=headers or {})
        response = self.conn.getresponse()
        return response.status, response.read(), dict(response.getheaders())

    def test_multipart_object_is_visible_and_counted_after_completion(self):
        status, body, _ = self.call("POST", "/bench/object?uploads")
        self.assertEqual(status, 200)
        upload = ElementTree.fromstring(body).findtext("UploadId")
        status, _, headers = self.call("PUT", f"/bench/object?uploadId={upload}&partNumber=1", b"data")
        self.assertEqual(status, 200)
        self.assertEqual(self.store.listing(), [])
        xml = f"<CompleteMultipartUpload><Part><PartNumber>1</PartNumber><ETag>{headers['ETag']}</ETag></Part></CompleteMultipartUpload>"
        self.assertEqual(self.call("POST", f"/bench/object?uploadId={upload}", xml)[0], 200)
        self.assertEqual(self.call("GET", "/bench/object")[:2], (200, b"data"))
        counters = self.store.snapshot()
        self.assertEqual((counters["requests"], counters["bytes_in"]), (4, 4))

    def test_objects_ranges_and_counts(self):
        self.assertEqual(self.call("PUT", "/b/a/x", b"0123456789")[0], 200)
        self.assertEqual(self.call("GET", "/b/a/x")[1], b"0123456789")
        status, body, _ = self.call("GET", "/b/a/x", headers={"Range": "bytes=2-4"})
        self.assertEqual((status, body), (206, b"234"))
        self.assertEqual(self.call("GET", "/b/a/x", headers={"Range": "bytes=-3"})[1], b"789")
        self.assertEqual(self.call("GET", "/b/missing")[0], 404)
        status, _, headers = self.call("HEAD", "/b/a/x")
        self.assertEqual((status, headers["Content-Length"]), (200, "10"))
        snapshot = self.store.snapshot()
        self.assertEqual((snapshot["put"], snapshot["get"], snapshot["range_get"], snapshot["head"]), (1, 2, 2, 1))
        self.assertEqual((snapshot["bytes_in"], snapshot["bytes_out"]), (10, 16))
        self.assertEqual(self.store.stored(), {"stored_bytes": 10, "stored_objects": 1})
        self.store.reset()
        self.assertEqual(self.store.snapshot()["requests"], 0)

    def test_conditional_writes_copy_and_delete(self):
        once = {"If-None-Match": "*"}
        self.assertEqual(self.call("PUT", "/b/k", b"one", once)[0], 200)
        self.assertEqual(self.call("PUT", "/b/k", b"two", once)[0], 412)
        tag = self.call("GET", "/b/k")[2]["ETag"]
        self.assertEqual(self.call("PUT", "/b/k", b"two", {"If-Match": tag})[0], 200)
        self.assertEqual(self.call("PUT", "/b/k", b"three", {"If-Match": tag})[0], 412)
        self.assertEqual(self.call("PUT", "/b/gone", b"x", {"If-Match": tag})[0], 404)
        self.assertEqual(self.call("PUT", "/b/copy", b"", {"x-amz-copy-source": "/b/k"})[0], 200)
        self.assertEqual(self.call("GET", "/b/copy")[1], b"two")
        self.assertEqual(self.call("DELETE", "/b/k")[0], 204)
        self.assertEqual(self.call("GET", "/b/k")[0], 404)

    def test_one_request_deletes_many_objects(self):
        for key in ("a", "b&c", "d"):
            self.call("PUT", "/b/" + key.replace("&", "%26"), b"x")
        self.store.reset()
        body = b"<Delete><Object><Key>a</Key></Object><Object><Key>b&amp;c</Key></Object><Object><Key>gone</Key></Object></Delete>"
        status, reply, _ = self.call("POST", "/b?delete", body)
        self.assertEqual((status, sorted(self.store.objects)), (200, ["d"]))
        self.assertIn(b"<Deleted><Key>b&amp;c</Key></Deleted>", reply)
        self.assertEqual((self.store.counts["delete"], self.store.counts["multipart"]), (1, 0))

    def test_listing_pages_and_escapes(self):
        for key in ("p/a b&c", "p/b", "p/c", "q/d"):
            self.call("PUT", "/b/" + key.replace(" ", "%20").replace("&", "%26"), b"x")
        status, body, _ = self.call("GET", "/b?list-type=2&prefix=p/")
        text = body.decode()
        self.assertEqual(status, 200)
        self.assertIn("<Key>p/a b&amp;c</Key>", text)
        self.assertIn("<IsTruncated>true</IsTruncated>", text)
        token = text.split("<NextContinuationToken>")[1].split("<")[0]
        rest = self.call("GET", f"/b?list-type=2&prefix=p/&continuation-token={token}")[1].decode()
        self.assertIn("<Key>p/c</Key>", rest)
        self.assertNotIn("q/d", rest)
        self.assertIn("<IsTruncated>false</IsTruncated>", rest)

    def test_an_object_is_hashed_once_however_often_it_is_read_or_listed(self):
        from suite import objectstore
        for key in ("big", "small"):
            self.assertEqual(self.call("PUT", f"/b/{key}", bytes(1 << 20 if key == "big" else 10))[0], 200)
        with mock.patch.object(objectstore, "_etag", side_effect=AssertionError("hashed again")):
            tags = {self.call("GET", "/b/big", headers={"Range": f"bytes={at}-{at + 9}"})[2]["ETag"] for at in (0, 4096)}
            tags.add(self.call("HEAD", "/b/big")[2]["ETag"])
            self.assertEqual(tags, {'"b6d81b360a5672d80c27430f39153e2c"'})
            self.assertIn(b"b6d81b360a5672d80c27430f39153e2c", self.call("GET", "/?list-type=2")[1])
        self.assertEqual(self.call("PUT", "/b/big", b"other")[0], 200)
        self.assertEqual(self.call("GET", "/b/big")[2]["ETag"], '"795f3202b17cb6bc3d4b771d8c6c9eaf"')


class StoreLatencyTest(unittest.TestCase):
    def test_requests_made_together_share_a_round(self):
        store = CountingStore(latency=0.03)
        server, endpoint = store.serve()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def get():
            conn = http.client.HTTPConnection(endpoint.removeprefix("http://"), timeout=2)
            conn.request("GET", "/b/missing")
            conn.getresponse().read()
            conn.close()
        threads = [threading.Thread(target=get) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        get()
        snapshot = store.snapshot()
        self.assertEqual((snapshot["requests"], snapshot["rounds"]), (4, 2))

    def test_a_burst_of_new_connections_is_not_made_to_retry(self):
        store = CountingStore(latency=0)
        server, endpoint = store.serve()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        together = threading.Barrier(64)

        def get():
            conn = http.client.HTTPConnection(endpoint.removeprefix("http://"), timeout=5)
            together.wait()
            conn.request("GET", "/b/missing")
            conn.getresponse().read()
            conn.close()
        threads = [threading.Thread(target=get) for _ in range(64)]
        began = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # A connection the listener's backlog had no room for is retried after a second.
        self.assertLess(time.perf_counter() - began, 0.5)
        self.assertEqual(store.snapshot()["requests"], 64)


def record(benchmark="logs/c", stored=100, cold_bytes=50, instructions=1000, correct=True, warm_s=1.0):
    status = "ok" if correct else "void"
    base = {"instructions": instructions, "cpu_s": 0.1, "wall_s": 1.0, "peak_rss_bytes": 1000, "requests": 4,
            "bytes_in": 300, "bytes_out": 0, "status": "ok", "checks": []}
    return {"benchmark": benchmark, "seed": 1, "correct": correct,
            "corpus": {"id": "c", "raw_bytes": 1000},
            "phases": {"ingest": dict(base), "settle": dict(base, stored_bytes=stored), "verify": dict(base),
                       "query.term.cold": dict(base, bytes_out=cold_bytes, status=status),
                       "query.term.warm": dict(base, status=status, wall_s=warm_s)}}


class ScoreTest(unittest.TestCase):
    def verdicts(self, a, b):
        result = score.compare([a], [b])
        return result["verdict"], {area: verdict for area, _, _, verdict in result["rows"]}

    def test_identical_runs_are_neutral(self):
        self.assertEqual(self.verdicts(record(), record())[0], "neutral")

    def test_one_better_none_worse_accepts(self):
        verdict, areas = self.verdicts(record(stored=100), record(stored=90))
        self.assertEqual((verdict, areas["density.logs"]), ("accept", "better"))  # storing less costs no other area
        verdict, areas = self.verdicts(record(cold_bytes=50), record(cold_bytes=45))
        self.assertEqual((verdict, areas["read_bytes.logs"]), ("accept", "better"))

    def test_any_regression_rejects(self):
        verdict, areas = self.verdicts(record(), record(cold_bytes=51))
        self.assertEqual((verdict, areas["read_bytes.logs"]), ("reject", "worse"))

    def test_wrong_answer_rejects_and_drops_the_item(self):
        verdict, areas = self.verdicts(record(), record(correct=False))
        self.assertEqual((verdict, areas["read_bytes.logs"]), ("reject", "missing"))

    def test_bands_absorb_jitter_but_not_a_request(self):
        self.assertEqual(self.verdicts(record(stored=1000000), record(stored=1000001))[0], "neutral")
        self.assertEqual(self.verdicts(record(instructions=100000), record(instructions=100300))[0], "neutral")
        self.assertEqual(self.verdicts(record(instructions=100000), record(instructions=90000))[0], "accept")
        chattier = record()
        chattier["phases"]["settle"]["requests"] += 1
        self.assertEqual(self.verdicts(record(), chattier)[1]["write_requests.logs"], "worse")

    def test_cold_log_read_requests_allow_measured_jitter(self):
        a, b = record(), record()
        for r in (a, b):
            for i in range(40):
                r["phases"][f"query.q{i}.cold"] = dict(r["phases"]["query.term.cold"], requests=10)
        b["phases"]["query.q0.cold"]["requests"] += 1
        self.assertEqual(self.verdicts(a, b)[0], "neutral")
        a["benchmark"] = b["benchmark"] = "metrics/c"
        self.assertEqual(self.verdicts(a, b)[0], "reject")
        a["benchmark"] = b["benchmark"] = "logs/c"
        for i in range(40):
            b["phases"][f"query.q{i}.cold"]["requests"] += 1
        self.assertEqual(self.verdicts(a, b)[0], "reject")

    def test_bytes_stored_while_data_arrives_are_their_own_area(self):
        def paced(live):
            r = record("logs-paced/c")
            r["phases"]["ingest"]["live_density"] = live
            return r
        verdict, areas = self.verdicts(paced(0.05), paced(0.06))
        self.assertEqual((verdict, areas["live_density.logs-paced"], areas["density.logs-paced"]), ("reject", "worse", "same"))
        self.assertNotIn("live_density.logs", score.areas([record()], "instructions"))

    def test_an_engine_on_local_disk_has_no_store_areas(self):
        local = dict(record(), engine={"config": {"object_store": False}})
        self.assertEqual(
            sorted(score.areas([local], "instructions")),
            ["cold_time.logs", "density.logs", "ingest_cpu.logs", "peak_rss.logs", "query_cpu.logs", "query_time.logs"],
        )

    def test_time_has_a_band_and_cold_and_warm_are_separate_areas(self):
        self.assertEqual(self.verdicts(record(), record(warm_s=1.05))[0], "neutral")
        verdict, areas = self.verdicts(record(), record(warm_s=1.5))
        self.assertEqual((verdict, areas["query_time.logs"], areas["cold_time.logs"]), ("reject", "worse", "same"))

    def test_cpu_spent_to_save_more_time_is_a_trade_not_a_regression(self):
        a, b = record(instructions=10**9), record(instructions=10**9, warm_s=0.5)
        b["phases"]["query.term.warm"]["instructions"] = int(1.5e9)
        verdict, areas = self.verdicts(a, b)
        self.assertEqual((verdict, areas["query_cpu.logs"]), ("accept", "traded"))
        b["phases"]["query.term.warm"]["instructions"] = int(2.5e9)  # more CPU than time saved
        self.assertEqual(self.verdicts(a, b)[1]["query_cpu.logs"], "worse")

    def test_bytes_read_are_priced_as_round_trips(self):
        def reads(rounds, mib):
            r = record(cold_bytes=mib << 20)
            r["phases"]["query.term.cold"]["rounds"] = rounds
            return r
        # A third more bytes that save one round trip of four cost less than they save.
        verdict, areas = self.verdicts(reads(4, 3), reads(3, 4))
        self.assertEqual((verdict, areas["read_bytes.logs"], areas["read_rounds.logs"]), ("accept", "priced", "better"))
        verdict, areas = self.verdicts(reads(4, 3), reads(3, 6))
        self.assertEqual((verdict, areas["read_bytes.logs"], areas["read_rounds.logs"]), ("reject", "worse", "worse"))

    def test_added_benchmark_is_new_and_removed_one_rejects(self):
        cover = {"benchmark": "coverage/api", "seed": 1, "correct": True, "corpus": {"raw_bytes": 0},
                 "phases": {"case.a": {"status": "ok", "pass": 0, "checks": []}, "case.b": {"status": "ok", "pass": 1, "checks": []}}}
        added = score.compare([record()], [record(), cover])
        self.assertEqual((added["verdict"], dict((r[0], r[3]) for r in added["rows"])["coverage"]), ("neutral", "new"))
        self.assertEqual(score.compare([record(), cover], [record()])["verdict"], "reject")
        fixed = dict(cover, phases={"case.a": {"status": "ok", "pass": 1, "checks": []}})
        self.assertEqual(score.compare([cover], [fixed])["verdict"], "accept")

    def test_write_requests_prices_s3_classes_and_excludes_free_deletes(self):
        a = record()
        for ph in ("ingest", "settle"):
            a["phases"][ph].update(put=5, list=1, copy=0, multipart=0, get=10, range_get=0, head=0, delete=2)
        b = record()
        for ph in ("ingest", "settle"):
            # Extra free DELETEs do not worsen write_requests; fewer PUTs with more DELETEs improves it.
            b["phases"][ph].update(put=5, list=1, copy=0, multipart=0, get=10, range_get=0, head=0, delete=50)
        self.assertEqual(self.verdicts(a, b)[0], "neutral")
        c = record()
        for ph in ("ingest", "settle"):
            c["phases"][ph].update(put=4, list=1, copy=0, multipart=0, get=15, range_get=0, head=0, delete=50)
        # -1 PUT (-1.0) + 5 GETs (+0.4) = net -0.6 Class-A equivalents -> better!
        verdict, areas = self.verdicts(a, c)
        self.assertEqual((verdict, areas["write_requests.logs"]), ("accept", "better"))

    def test_an_engine_that_writes_nothing_to_the_store_still_scores(self):
        silent = record()
        for phase in ("ingest", "settle"):
            silent["phases"][phase].update(bytes_in=0, requests=0)
        for entry in score.areas([silent], "instructions").values():
            self.assertGreater(score.headline(entry), 0)

    def test_write_bytes_alone_is_priced_not_blocking(self):
        a = record(stored=100)
        b = record(stored=90)
        b["phases"]["settle"]["bytes_in"] = 500
        verdict, areas = self.verdicts(a, b)
        self.assertEqual((verdict, areas["density.logs"], areas["write_bytes.logs"]), ("accept", "better", "priced"))

    def test_read_requests_traded_only_for_larger_round_trip_win(self):
        a = record()
        a["phases"]["query.term.cold"].update(rounds=10, requests=4, get=2, range_get=2, head=0, list=0, wall_s=0.10)
        b = record()
        # 50% fewer rounds (ratio 0.5) with 20% more requests (ratio 1.2): 0.5 * 1.2 < 1 -> traded!
        b["phases"]["query.term.cold"].update(rounds=5, requests=5, get=2, range_get=3, head=0, list=0, wall_s=0.06)
        verdict, areas = self.verdicts(a, b)
        self.assertEqual((verdict, areas["read_requests.logs"], areas["read_rounds.logs"]), ("accept", "traded", "better"))
        # Extra GETs without saving rounds -> reject!
        c = record()
        c["phases"]["query.term.cold"].update(rounds=10, requests=5, get=2, range_get=3, head=0, list=0, wall_s=0.10)
        self.assertEqual(self.verdicts(a, c)[0], "reject")

    def test_cost_trade_accepts_bounded_net_tco_win_and_blocks_query_regression(self):
        def realistic(stored, ingest_ins, warm_s=0.05, rss=100 << 20):
            r = record(stored=stored, instructions=ingest_ins, warm_s=warm_s)
            r["corpus"]["raw_bytes"] = 100_000_000  # 100 MB raw
            for p in r["phases"].values():
                p["peak_rss_bytes"] = rss
                p["cpu_s"] = p["instructions"] / 3e9
            r["phases"]["ingest"]["instructions"] = ingest_ins
            r["phases"]["ingest"]["cpu_s"] = ingest_ins / 3e9
            r["phases"]["settle"]["instructions"] = ingest_ins
            r["phases"]["settle"]["cpu_s"] = ingest_ins / 3e9
            r["phases"]["query.term.warm"]["instructions"] = 50_000_000
            r["phases"]["query.term.warm"]["cpu_s"] = 50_000_000 / 3e9
            return r

        # Base: 5% density (5 MB/100 MB), heavy ingest CPU (20e9 ins/100MB = 200e9 ins/GB ~ 67 vCPU-s/GB)
        a = realistic(stored=5_000_000, ingest_ins=10_000_000_000)
        # Trade: -40% ingest CPU at +1.5% density -> strong net TCO win across both 30d & 365d!
        b = realistic(stored=5_075_000, ingest_ins=6_000_000_000)
        verdict, areas = self.verdicts(a, b)
        self.assertEqual((verdict, areas["ingest_cpu.logs"], areas["density.logs"]), ("accept", "better", "cost-traded"))

        # Same TCO win, but with a warm query latency regression -> MUST REJECT!
        b_slow_q = realistic(stored=5_075_000, ingest_ins=6_000_000_000, warm_s=0.10)
        verdict, areas = self.verdicts(a, b_slow_q)
        self.assertEqual((verdict, areas["query_time.logs"]), ("reject", "worse"))

        # Density regression exceeding +5% cap -> MUST REJECT even if CPU drops!
        b_bloated = realistic(stored=5_500_000, ingest_ins=4_000_000_000)
        verdict, areas = self.verdicts(a, b_bloated)
        self.assertEqual((verdict, areas["density.logs"]), ("reject", "worse"))


class ClaimsTest(unittest.TestCase):
    registry = {
        "documents": [],
        "claim": {"logs/c": {"stored": "{settle.stored_bytes}", "ratio": "{corpus.raw_bytes / settle.stored_bytes|.1f}x"}},
        "table": {"sizes": {"header": ["store", "bytes"], "align": "lr", "benchmark": "logs/c",
                            "rows": [["pikatel", "{settle.stored_bytes}"], ["read", "{query.term.cold.bytes_out / 10|.1f}"]]}},
    }

    def test_expressions_are_arithmetic_only(self):
        self.assertEqual(claims.evaluate("a.b / (c.d - 1) * 2", {"a.b": 9, "c.d": 4}), 6)
        for hostile in ("__import__('os')", "a.b.__class__", "[1][0]", "a.b if 1 else 2"):
            with self.assertRaises((ValueError, KeyError, SyntaxError)):
                claims.evaluate(hostile, {"a.b": 1})

    def test_render(self):
        rendered = claims.render(self.registry, {"logs/c": record(stored=125)})
        self.assertEqual(rendered["claim", "stored"], "125")
        self.assertEqual(rendered["claim", "ratio"], "8.0x")
        self.assertIn("| pikatel | 125 |", rendered["table", "sizes"])
        self.assertIn("| read | 5.0 |", rendered["table", "sizes"])

    def check_document(self, text, records):
        with tempfile.TemporaryDirectory(dir=claims.REPO / "bench") as tmp:
            doc = Path(tmp) / "doc.md"
            doc.write_text(text)
            registry = dict(self.registry, documents=[str(doc.relative_to(claims.REPO))])
            return claims.check(registry, {r["benchmark"]: r for r in records})

    def test_document_must_match_records(self):
        good = "Stored <!--claim stored-->125<!--/claim--> bytes.\n```\n<!--claim nope-->x<!--/claim-->\n```\n"
        self.assertEqual(self.check_document(good, [record(stored=125)]), [])
        problems = self.check_document(good.replace(">125<", ">124<"), [record(stored=125)])
        self.assertEqual(len(problems), 1)
        self.assertIn("shows '124'", problems[0])
        self.assertIn("unknown claim other", self.check_document("<!--claim other-->1<!--/claim-->", [record()])[0])
        self.assertTrue(self.check_document("", [])[0].startswith("no record"))
        self.assertIn("no usable", self.check_document("", [record(correct=False)])[0])


class TraceBatchTest(unittest.TestCase):
    def test_large_request_splits_without_losing_or_repeating_spans(self):
        def spans(resource, n):
            return [{"traceId": "t", "spanId": f"{resource}-{i}", "name": "n" * 900,
                     "startTimeUnixNano": "1", "endTimeUnixNano": "2"} for i in range(n)]
        big = {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": f"s{r}"}}]},
                                  "scopeSpans": [{"scope": {}, "spans": spans(r, n)}]} for r, n in enumerate((2500, 1, 1999, 4001))]}
        parts = traces._batches(json.dumps(big).encode())
        sizes = [sum(1 for _ in corpus.otlp_spans(json.loads(p))) for p in parts]
        self.assertEqual(sizes, [2000, 2000, 2000, 2000, 501])
        self.assertEqual([(s["service"], s["span"]) for p in parts for s in corpus.otlp_spans(json.loads(p))],
                         [(s["service"], s["span"]) for s in corpus.otlp_spans(big)])
        self.assertEqual(traces._batches(b"{}"), [b"{}"])


def fields(data):
    """[(field number, value)] of one protobuf message; nested messages stay bytes."""
    out, pos = [], 0
    while pos < len(data):
        key = shift = 0
        while True:
            key |= (data[pos] & 0x7F) << shift
            shift += 7
            pos += 1
            if data[pos - 1] < 0x80:
                break
        if key & 7 == 2:
            n = shift = 0
            while True:
                n |= (data[pos] & 0x7F) << shift
                shift += 7
                pos += 1
                if data[pos - 1] < 0x80:
                    break
            out.append((key >> 3, data[pos:pos + n]))
            pos += n
        elif key & 7 == 1:
            out.append((key >> 3, int.from_bytes(data[pos:pos + 8], "little")))
            pos += 8
        else:
            n = shift = 0
            while True:
                n |= (data[pos] & 0x7F) << shift
                shift += 7
                pos += 1
                if data[pos - 1] < 0x80:
                    break
            out.append((key >> 3, n))
    return out


class WireTest(unittest.TestCase):
    def test_loki_push_is_streams_of_timestamped_lines(self):
        block = wire.loki_push({(("app", 'a"b'), ("env", "x")): [(1_700_000_000_000_000_007, "héllo"), (5, "")]})
        (_, stream), = fields(block[block.index(b"\x0a"):])  # past the snappy header
        labels, first, second = fields(stream)
        self.assertEqual(labels, (1, b'{app="a\\"b", env="x"}'))
        when, line = fields(first[1])
        self.assertEqual((fields(when[1]), line), ([(1, 1_700_000_000), (2, 7)], (2, "héllo".encode())))
        self.assertEqual(fields(fields(second[1])[0][1]), [(1, 0), (2, 5)])

    def test_otlp_traces_carry_ids_times_and_attributes(self):
        request = {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "s"}}]},
                                      "scopeSpans": [{"scope": {"name": "lib"}, "spans": [{
                                          "traceId": "0a" * 16, "spanId": "0b" * 8, "parentSpanId": "0c" * 8, "name": "op",
                                          "kind": "SPAN_KIND_SERVER", "startTimeUnixNano": "10", "endTimeUnixNano": "30",
                                          "attributes": [{"key": "n", "value": {"intValue": "7"}}],
                                          "status": {"code": "STATUS_CODE_ERROR"}}]}]}]}
        (_, resource_spans), = fields(wire.otlp_traces(request))
        resource, scope_spans = fields(resource_spans)
        self.assertEqual(fields(fields(fields(resource[1])[0][1])[1][1]), [(1, b"s")])
        scope, span = fields(scope_spans[1])
        got = dict(fields(span[1]))
        self.assertEqual((got[1], got[2], got[4], got[5], got[6], got[7], got[8]),
                         (b"\x0a" * 16, b"\x0b" * 8, b"\x0c" * 8, b"op", 2, 10, 30))
        self.assertEqual(fields(fields(got[9])[1][1]), [(3, 7)])
        self.assertEqual(fields(got[15]), [(3, 2)])


class OracleTest(unittest.TestCase):
    def test_rate_extrapolates_and_adds_resets_back(self):
        # Prometheus's own example shape: samples every 15 s, a 60 s range.
        steady = metrics.Series({"__name__": "c"}, [(t * 1000, t * 2.0) for t in range(0, 300, 15)])
        self.assertAlmostEqual(steady.rate(151_000, 60_000), 2.0)
        reset = metrics.Series({"__name__": "c"}, [(0, 10.0), (15_000, 40.0), (30_000, 5.0), (45_000, 35.0)])
        # increase 25 + 40 = 65 over 45 s sampled, extended 1 s to the range's end and, towards
        # its start, only as far back as the counter would have been zero: 45 * 10 / 65 s
        self.assertAlmostEqual(reset.rate(46_000, 60_000), 65 * ((45 + 45 * 10 / 65 + 1) / 45) / 60)
        self.assertIsNone(reset.rate(1_000, 60_000))
        # MetricsQL includes the sample immediately before the window and does not extrapolate.
        self.assertAlmostEqual(steady.metricsql_rate(151_000, 60_000), 2.0)
        self.assertAlmostEqual(reset.metricsql_rate(46_000, 60_000), 65 / 45)
        self.assertIsNone(reset.metricsql_rate(1_000, 60_000))

    def test_counter_extrapolation_uses_the_pinned_evaluators_zero_boundary(self):
        points = metrics.Series([], [(90_000, 8.0), (100_000, 18.0)])
        self.assertAlmostEqual(points.rate(100_000, 100_000), 0.15)
        self.assertAlmostEqual(points.rate(100_000, 100_000, legacy=True), 0.18)
        self.assertIsNone(points.rate(100_000, 10_000))
        self.assertEqual(points.rate(100_000, 10_000, legacy=True), 1.0)

    def test_regex_selection_excludes_series_that_left_the_lookback(self):
        data = [([("__name__", "x"), ("region", f"r{i}")],
                 [(0, 1.0), (1000, 2.0)] if i == 0 else [(600_000, 1.0), (601_000, 2.0)]) for i in range(8)]
        queries = dict(metrics.build_queries(data, 1, "expired"))["select_regex"]
        expected = {(("__name__", "x"), ("region", f"r{i}")): 2.0 for i in range(1, 8)}
        for q in queries:
            self.assertTrue(q.check({"vector": expected})[0])
            self.assertFalse(q.check({"vector": {**expected, (("__name__", "x"), ("region", "r0")): 2.0}})[0])

    def test_error_ratio_uses_matching_groups_and_checks_nonfinite_values(self):
        def series(job, code, slope):
            labels = (("__name__", "http_requests_total"), ("code", code), ("job", job))
            return labels, [(t * 1000, slope * t) for t in range(0, 181, 15)]
        data = [series("api", "500", 1), series("api", "200", 3),
                series("quiet", "500", 0), series("quiet", "200", 0), series("healthy", "200", 2)]
        panel = dict(metrics.build_queries(data, 1, "fixture"))["error_ratio"]
        for q in panel:
            step = q.spec["step"]
            times = range((1 + step) * 1000, 181_001, step * 1000)
            want = {(("job", "api"),): [(t, 0.25) for t in times],
                    (("job", "quiet"),): [(t, math.nan) for t in times]}
            self.assertTrue(q.check({"matrix": want})[0])
            want[(("job", "api"),)][0] = (times[0], math.inf)
            self.assertFalse(q.check({"matrix": want})[0])
        row = {"metric": {"job": "api"}, "values": [[61, "0.25"]]}
        duplicate = json.dumps({"data": {"resultType": "matrix", "result": [row, row]}})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            dialects.PromQL().answer(panel[0].spec, duplicate)
        self.assertFalse(metrics._close(-math.inf, math.inf, 1e-9))
        self.assertTrue(metrics._close(math.inf, math.inf, 1e-9))

    def test_trace_page_checks_whole_roots_durations_and_distinct_ids(self):
        spans = []
        for i in range(24):
            for service in ("front", "a", "b", "c", "d"):
                root = service == "front"
                spans.append(dict(trace=str(i), span=service, parent="" if root else "front",
                                  service=service, name="serve" if root else "child",
                                  start=(10 + i) * traces.NS + (0 if root else 100), end=(10 + i) * traces.NS + (100 if root else 4_000_000),
                                  attributes={}, types={}))
        cases = dict(traces.build_queries(spans, 5, "fixture"))
        page = cases["search_page"][0]
        rows = [(str(i), "front", "serve", 4) for i in range(20)]
        self.assertTrue(page.check(rows)[0])
        for bad in [rows[:-1], rows[1:] + [rows[1]], [("missing", *rows[0][1:]), *rows[1:]],
                    [("0", "a", "child", 4), *rows[1:]], [("0", "front", "serve", 0), *rows[1:]]]:
            self.assertFalse(page.check(bad)[0])
        discover = cases["trace_discovery"][0]
        values = ["front", "a", "b", "c", "d"]
        self.assertTrue(discover.check(values)[0])
        self.assertFalse(discover.check(values[:-1])[0])
        self.assertFalse(discover.check(values + values[:1])[0])

    def test_page_draws_can_use_operations_when_incomplete_traces_overlap_the_window(self):
        ns = traces.NS
        spans = [dict(trace=str(i), span="1", parent="", service="api", name=f"route{i % 4}",
                      start=(i + 1) * ns, end=(i + 2) * ns) for i in range(100)]
        spans.append(dict(trace="incomplete", span="2", parent="missing", service="other",
                          name="child", start=ns, end=102 * ns))
        classes = dict(traces._discovery_and_pages(spans, 2, "overlap", set(), dict(start_s=0, end_s=103)))
        pages = classes["search_page"]
        self.assertEqual(len(pages), 4)
        self.assertEqual(len({q.spec.get("name") for q in pages}), 4)
        for q in pages:
            if name := q.spec.get("name"):
                rows = [(s["trace"], "api", name, 1000) for s in spans if s["name"] == name]
                self.assertTrue(q.check(rows[:20])[0])
                self.assertFalse(q.check([("incomplete", "api", name, 1000), *rows[1:20]])[0])

    def test_page_windows_skip_overlapping_ambiguous_traces(self):
        ns = traces.NS
        bounds = {str(i): (i * 5 * ns, (i * 5 + 1) * ns) for i in range(55)}
        bounds["ambiguous"] = (123 * ns, 133 * ns)
        regions = list(traces._clean_windows(bounds, {"ambiguous"}))
        self.assertEqual(len(regions), 2)
        self.assertTrue(all(hi <= 123 or lo > 133 for lo, hi, _ in regions))
        for lo, hi, ids in traces._clean_windows(bounds, {"ambiguous"}, page=True):
            self.assertGreater(len(ids), traces.PAGE_SIZE)
            self.assertEqual(ids, {tid for tid, (start, end) in bounds.items() if lo * ns <= start < hi * ns})
            self.assertNotIn("ambiguous", ids)

    def test_bucket_quantile_interpolates_inside_the_bucket(self):
        buckets = [(0.1, 10.0), (0.5, 30.0), (1.0, 40.0), (math.inf, 40.0)]
        self.assertAlmostEqual(metrics.bucket_quantile(0.5, buckets), 0.1 + 0.4 * (20 - 10) / 20)
        self.assertEqual(metrics.bucket_quantile(1.0, buckets), 1.0)
        self.assertTrue(math.isnan(metrics.bucket_quantile(0.5, [(1.0, 5.0)])))

    def test_log_queries_answer_from_the_rows_alone(self):
        rows = [(t * 10**9, {"app": "ab"[t % 2]}, f"request{t % 7} handled status{t % 3} token{t:05d}", {}) for t in range(600)]
        classes = dict(logs.build_queries(rows, {}, 1, "c"))
        self.assertEqual(sorted(classes), ["any_of", "count_over_time", "filtered_count", "group_low", "identifier",
                                           "miss", "newest", "substring", "term", "term_newest", "time_window"])
        self.assertTrue(all(len(queries) == workload.DRAWS for queries in classes.values()))
        # `request3` is as much an identifier by its shape as `token00042`, but is in a seventh of the rows
        self.assertTrue(all(q.spec["contains"][0].startswith("token") for q in classes["identifier"]))
        newest = classes["newest"][0]
        stream = [(ts, line) for ts, labels, line, _ in rows if labels == newest.spec["labels"]]
        self.assertTrue(newest.check(sorted(stream, reverse=True)[:logs.NEWEST])[0])
        self.assertFalse(newest.check(sorted(stream)[:logs.NEWEST])[0])
        self.assertTrue(classes["miss"][0].check([])[0])
        counts = classes["count_over_time"][0]
        total = sum(1 for ts, *_ in rows)
        self.assertFalse(counts.check({})[0])
        path = dialects.LogQL().path(counts.spec)
        self.assertIn("count_over_time", path)
        self.assertIn(f"step={counts.spec['step_s']}", path)
        self.assertGreater(total, 0)
        for name in ("count_over_time", "filtered_count", "group_low"):  # Loki moves any other start or end
            for spec in (q.spec for q in classes[name]):
                self.assertEqual((spec["start_s"] % spec["step_s"], spec["end_s"] % spec["step_s"]), (0, 0), name)

    def test_draws_differ_and_repeat_for_a_seed(self):
        build = lambda r: workload.Query({"n": r.randrange(1000)}, None)
        first = [q.spec for q in workload.draws(1, "c", "x", build)]
        self.assertEqual(len({repr(s) for s in first}), workload.DRAWS)
        self.assertEqual(first, [q.spec for q in workload.draws(1, "c", "x", build)])
        self.assertNotEqual(first, [q.spec for q in workload.draws(2, "c", "x", build)])
        self.assertEqual(workload.draws(1, "c", "x", lambda r: None), [])


class FakeEngine:
    """Answers each query with its own number; counts process starts."""
    memory_limit = workload.MEMORY_LIMIT
    object_store = True

    class dialect:
        @staticmethod
        def path(spec):
            if spec == "inexpressible":
                raise dialects.Unsupported("no such operator")
            return f"/q/{spec}"

        @staticmethod
        def answer(spec, body):
            return int(body)

    dialects = {"logs": dialect}

    def __init__(self):
        self.starts, self.wipes, self.cache_settles, self.asked = 0, 0, 0, []

    def wipe(self):
        self.wipes += 1

    def settle_cache(self, store):
        self.cache_settles += 1

    def start(self):
        self.starts += 1

    @contextlib.contextmanager
    def phase(self):
        yield type("Phase", (), {"metrics": {"instructions": 10, "peak_rss_bytes": 5}})

    def request(self, method, path):
        self.asked.append(path)
        return 200, path.rsplit("/", 1)[1].encode(), 0.5


class RunTest(unittest.TestCase):
    def test_ingest_counts_storage_work_required_for_visibility(self):
        class DurableIngest(FakeEngine):
            def initialize(self, signal):
                pass

            def push(self, signal, body, headers, flush=False):
                return 200, b"", 0.25

            def finish_ingest(self, store):
                store.record("put", "batch.parquet", received=128)
                return 0.5

        run = workload.Run(DurableIngest(), CountingStore(latency=0))
        run.ingest("metrics", [b"samples"], {})
        phase = run.phases["ingest"]
        self.assertEqual((phase["wall_s"], phase["put"], phase["bytes_in"]), (0.75, 1, 128))

    def test_a_paced_ingest_flushes_and_maintains_on_the_rows_clock(self):
        s = 10**9
        rows = [(t * s, "x" * 10) for t in (0, 10, 29, 30, 59, 65, 400, 401)]
        with mock.patch.multiple(workload, FLUSH_S=30, MAINTAIN_S=60):
            parts = workload.paced(rows, lambda row: len(row[1]))
        # Parts end every 30 s, a pass is due every 60 s, and the 300 s without rows flush nothing.
        self.assertEqual([(len(part), raw, at and at // s) for part, raw, at in parts],
                         [(3, 30, None), (2, 50, 60), (1, 60, None), (2, 80, None)])

        class Server(FakeEngine):
            calls = []

            def initialize(self, signal):
                pass

            def finish_ingest(self, store):
                return 0.0

            def push(self, signal, body, headers, flush=False):
                self.calls.append((body, flush))
                return 200, b"", 0.0

            def maintain(self, now_ns):
                self.calls.append(now_ns // s)
                store.objects["o"] = b"12345"

        store = CountingStore(latency=0)
        run = workload.Run(Server(), store)
        run.ingest("logs", [b"a", b"b", b"c", b"d"], {}, {1: (30, None), 2: (50, 60 * s), 3: (60, None)})
        self.assertEqual(Server.calls, [(b"a", True), (b"b", True), 60, (b"c", True), (b"d", False)])
        self.assertEqual((run.phases["ingest"]["live_density"], run.phases["ingest"]["maintenance_passes"]), (0.1, 1))

    def test_a_streamed_corpus_spans_the_set_time_and_goes_a_second_at_a_time(self):
        s = 10**9
        rows = logs.restamped([(100, "a"), (150, "b"), (160, "c"), (300, "d")], 7 * s, 4)
        self.assertEqual([ts / s for ts, _ in rows], [7, 8, 8.2, 11])
        self.assertEqual([(edge // s, [name for _, name in part]) for edge, part in logs.seconds_of(rows, 7 * s, 4)],
                         [(8, ["a"]), (9, ["b", "c"]), (10, []), (11, ["d"])])

        class Server(FakeEngine):
            stream, sent = False, []

            def initialize(self, signal):
                pass

            def finish_ingest(self, store):
                return 0.0

            def push(self, signal, body, headers, flush=False):
                self.sent.append((body, flush, clock[0]))
                return 200, b"", 0.0

        clock = [100.0]
        with patch.object(workload.time, "time", lambda: clock[0]), \
                patch.object(workload.time, "sleep", lambda wait: clock.__setitem__(0, clock[0] + wait)):
            run = workload.Run(Server(), CountingStore(latency=0))
            run.stream("logs", [(101.0, [b"a"]), (99.0, [b"b", b"c"]), (103.5, [])], {})
        # Each body goes at its time or, when that has passed, at once; none asks for a flush.
        self.assertEqual(Server.sent, [(b"a", False, 101.0), (b"b", False, 101.0), (b"c", False, 101.0)])
        self.assertEqual((run.phases["ingest"]["late_s"], run.phases["ingest"]["status"]), (2.0, "ok"))

    def test_only_the_sweep_runs_its_own_benchmarks(self):
        ids = lambda **how: {b.id for b in catalog.select(**how)}
        stream = "logs-stream/hdfs-v1-400k"
        self.assertNotIn(stream, ids(slow=True))
        self.assertIn(stream, ids(sweep=True))
        self.assertEqual(ids(pattern=stream), {stream})
        self.assertLess(ids(slow=True), ids(sweep=True))

    def run_queries(self, specs, object_store=True, **options):
        engine = FakeEngine()
        engine.object_store = object_store
        run = workload.Run(engine, CountingStore(latency=0))
        run.query("logs", "x", [workload.Query(s, lambda got, s=s: (got == s, "", 1)) for s in specs], **options)
        return engine, run.phases

    def test_first_draw_is_cold_and_the_rest_share_its_process(self):
        engine, phases = self.run_queries([1, 2, 3, 4])
        self.assertEqual((engine.starts, engine.asked), (1, ["/q/1", "/q/2", "/q/3", "/q/4"]))
        cold, warm = phases["query.x.cold"], phases["query.x.warm"]
        self.assertEqual((cold["queries"], cold["instructions"], cold["status"]), (1, 10, "ok"))
        self.assertGreaterEqual(cold["wall_s"], 0.5)  # the answer plus the start
        self.assertEqual((cold["request_s"], cold["startup_read_s"]), (0.5, 0.0))
        self.assertAlmostEqual(cold["wall_s"], cold["startup_s"] + cold["request_s"])
        self.assertEqual((warm["queries"], warm["instructions"], warm["wall_s"], warm["peak_rss_bytes"]), (3, 30, 1.5, 5))

    def test_live_draws_all_use_the_running_process(self):
        engine, phases = self.run_queries([1, 2], cold=False)
        self.assertEqual((engine.starts, sorted(phases), phases["query.x.warm"]["queries"]), (0, ["query.x.warm"], 2))

    def test_local_disk_has_warm_draws_and_no_measured_cold_query(self):
        engine, phases = self.run_queries([1, 2, 3, 4], object_store=False)
        self.assertEqual((engine.starts, engine.asked), (0, ["/q/1", "/q/2", "/q/3", "/q/4"]))
        self.assertEqual(list(phases), ["query.x.warm"])
        self.assertEqual(phases["query.x.warm"]["queries"], 3)

    def test_wrong_answer_voids_and_inexpressible_is_unsupported(self):
        engine = FakeEngine()
        run = workload.Run(engine, CountingStore(latency=0))
        run.query("logs", "x", [workload.Query(1, lambda got: (False, "wrong", 1))])
        self.assertEqual(run.phases["query.x.cold"]["status"], "void")
        engine, phases = self.run_queries([1, "inexpressible"])
        self.assertEqual((engine.asked, phases["query.x.cold"]["status"], sorted(phases)), ([], "unsupported", ["query.x.cold"]))

    def test_memory_over_the_limit_fails_the_phase(self):
        run = workload.Run(FakeEngine(), CountingStore(latency=0))
        run.phase("ingest", {"peak_rss_bytes": workload.MEMORY_LIMIT + 1}, [])
        self.assertEqual(run.phases["ingest"]["status"], "void")

    def test_queries_runs_all_warm_draws_before_any_cold_wipe(self):
        engine = FakeEngine()
        run = workload.Run(engine, CountingStore(latency=0))
        classes = [
            ("a", [workload.Query(s, lambda got, s=s: (got == s, "", 1)) for s in (1, 2, 3, 4)]),
            ("b", [workload.Query(s, lambda got, s=s: (got == s, "", 1)) for s in (5, 6, 7, 8)]),
            ("u", [workload.Query("inexpressible", lambda got: (True, "", 0))]),
        ]
        run.queries("logs", classes)
        self.assertEqual(engine.cache_settles, 1)
        self.assertEqual((engine.wipes, engine.starts), (2, 2))
        self.assertEqual(engine.asked, ["/q/2", "/q/3", "/q/4", "/q/6", "/q/7", "/q/8", "/q/1", "/q/5"])
        self.assertEqual(run.phases["query.a.warm"]["queries"], 3)
        self.assertEqual(run.phases["query.a.cold"]["queries"], 1)
        self.assertEqual(run.phases["query.u.cold"]["status"], "unsupported")
        self.assertNotIn("query.u.warm", run.phases)

    def test_queries_on_local_disk_runs_warm_draws_only(self):
        engine = FakeEngine()
        engine.object_store = False
        run = workload.Run(engine, CountingStore(latency=0))
        classes = [
            ("a", [workload.Query(s, lambda got, s=s: (got == s, "", 1)) for s in (1, 2, 3, 4)]),
            ("u", [workload.Query("inexpressible", lambda got: (True, "", 0))]),
        ]
        run.queries("logs", classes)
        self.assertEqual((engine.wipes, engine.starts, engine.asked), (0, 0, ["/q/2", "/q/3", "/q/4"]))
        self.assertEqual(sorted(run.phases), ["query.a.warm", "query.u.warm"])
        self.assertEqual(run.phases["query.u.warm"]["status"], "unsupported")


class HeldOutTest(unittest.TestCase):
    def test_held_out_corpora_run_under_an_alias(self):
        manifest = {"id": "secret-name", "signal": "logs", "files": [], "prepare": {}}
        old = os.environ.get("BENCH_HELD_OUT")
        os.environ["BENCH_HELD_OUT"] = json.dumps([manifest])
        self.addCleanup(lambda: os.environ.pop("BENCH_HELD_OUT") if old is None else os.environ.update(BENCH_HELD_OUT=old))
        self.assertEqual([b.id for b in catalog.select(pattern="held-out")], ["logs/held-out-1"])
        self.assertEqual(corpus.held_out()["held-out-1"]["id"], "held-out-1")
        self.assertNotIn("secret-name", json.dumps(corpus.held_out()))
        self.assertEqual([b.id for b in catalog.select(pattern="logs/hdfs-v1-400k")], ["logs/hdfs-v1-400k"])


class SlotsTest(unittest.TestCase):
    def test_processor_sets_are_disjoint(self):
        used = [cpu for engine, harness in cli.slots() for cpu in engine + harness]
        self.assertEqual(len(used), len(set(used)))
        self.assertTrue(all(len(engine) <= cli.ENGINE_CPUS for engine, _ in cli.slots()))


class SpawnTest(unittest.TestCase):
    def test_an_engine_inherits_its_processors_and_no_code_runs_in_the_child(self):
        own, seen = os.sched_getaffinity(0), {}
        one = {min(own)}

        def popen(command, **kwargs):
            seen.update(kwargs, cpus=os.sched_getaffinity(0))
            return mock.Mock(poll=lambda: None)

        class Fake(engine.Engine):
            def command(self):
                return ["x"]

        with tempfile.TemporaryDirectory() as work, patch("suite.engine.subprocess.Popen", popen), \
                patch("suite.engine.Http.request", return_value=(200, b"", 0.0)):
            Fake("x", work, "", cores=one).start()
        self.assertEqual((seen["cpus"], os.sched_getaffinity(0)), (one, own))
        self.assertNotIn("preexec_fn", seen)  # it would have the harness copied to spawn the engine


class RemoteWriteTest(unittest.TestCase):
    def test_snappy_literals_frame_any_length(self):
        for size in (0, 1, 60, 61, 70000):
            data = bytes(range(256)) * (size // 256) + bytes(size % 256)
            block = wire.snappy_literal(data)
            # decode: uncompressed-length varint, then literal elements
            n = shift = pos = 0
            while True:
                byte = block[pos]
                n |= (byte & 0x7F) << shift
                shift += 7
                pos += 1
                if byte < 0x80:
                    break
            out = bytearray()
            while pos < len(block):
                tag = block[pos]
                self.assertEqual(tag & 3, 0)
                length = tag >> 2
                pos += 1
                if length == 61:
                    length = int.from_bytes(block[pos:pos + 2], "little")
                    pos += 2
                out += block[pos:pos + length + 1]
                pos += length + 1
            self.assertEqual((n, bytes(out)), (len(data), data))


if __name__ == "__main__":
    unittest.main()
