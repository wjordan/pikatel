import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from dashboard.history import comparison_records, history, render
from dashboard.ci import summary
from dashboard import cost, engines, overview


def record(engine, seed=1, cpu="cpu A", store=True, scale=1.0, term="ok", time="2026-01-01T00:00:00Z"):
    """A minimal bench-record/v1 for logs/c; `scale` multiplies time, CPU and bytes."""
    def phase(**extra):
        return dict(status="ok", checks=[], wall_s=0.1 * scale, cpu_s=0.1 * scale, instructions=1e8 * scale,
                    requests=4, rounds=2, bytes_in=100, bytes_out=int(1000 * scale), peak_rss_bytes=1 << 20, **extra)
    phases = {"ingest": phase(), "settle": phase(stored_bytes=int(500 * scale), stored_objects=1), "verify": phase(),
              "query.term.cold": phase(), "query.term.warm": phase(), "query.miss.cold": phase(), "query.miss.warm": phase()}
    if term == "void":
        phases["query.term.cold"].update(status="void", checks=[{"name": "answer", "ok": False, "detail": "0 of 1 correct"}])
    elif term == "memory":
        phases["query.term.cold"].update(status="void", checks=[{"name": "memory", "ok": False, "detail": "peak 600 MiB"}])
    elif term == "unsupported":
        del phases["query.term.warm"]
        phases["query.term.cold"] = {"status": "unsupported", "checks": [], "detail": "no substring operator"}
    return {"schema": "bench-record/v1", "benchmark": "logs/c", "seed": seed, "run": engine, "time": time,
            "correct": term != "void", "corpus": {"id": "c", "raw_bytes": 10000, "sha256": "x"},
            "engine": {"name": engine, "binary_sha256": engine, "config": {"cpus": 4, "flags": [], "object_store": store}},
            "host": {"cpu": cpu, "cores": 8, "counter": True}, "phases": phases}


def shown(group, hidden=()):
    return group["views"][",".join(e for e in group["eligible"] if e not in hidden)]


class EnginesTest(unittest.TestCase):
    def test_overall_means_use_only_common_checked_tests(self):
        table = {"a": {"x": 1.0, "y": 2.0}, "b": {"x": 3.0, "y": 6.0},
                 "failed": {"x": 100.0, "y": None}, "only-x": {"x": 200.0}}
        both = engines.views(table, ["x", "y"])["x,y"]
        self.assertEqual((both["shared"], both["total"]), (2, 3))
        self.assertEqual(both["rows"], [{"engine": "x", "value": 2.0}, {"engine": "y", "value": 4.0}])
        no_shared = engines.views({"a": {"x": 1, "y": None}, "b": {"x": None, "y": 2}}, ["x", "y"])["x,y"]
        self.assertEqual(no_shared["rows"], [])
        self.assertEqual(no_shared["shared"], 0)

    def test_comparability_by_seed_host_and_store(self):
        data = engines.build([record("pikatel"), record("loki", scale=3, term="void"),
                              record("slow-host", cpu="cpu B", scale=0.1), record("disk", store=False, term="unsupported"),
                              record("fat", term="memory"), record("loki", seed=2, scale=0.01)])
        groups = data["groups"]
        self.assertIn("logs/c@2:term", data["items"])  # another seed is another item, never mixed in
        self.assertEqual(data["items"]["logs/c:term"]["cells"]["loki"]["cold_time"], "void")
        self.assertEqual(data["items"]["logs/c:term"]["cells"]["disk"]["cold_time"], "n/a")
        self.assertEqual(data["items"]["logs/c:term"]["cells"]["fat"]["cold_time"], "memory")  # not a wrong answer
        self.assertEqual(data["items"]["logs/c"]["cells"]["disk"]["write_bytes"], "n/a")
        self.assertEqual(groups["logs-write_bytes"]["excluded"]["disk"], "local disk: n/a")
        self.assertEqual(groups["logs-cold_time"]["excluded"]["slow-host"], "different host")
        self.assertIn("slow-host", [r["engine"] for r in shown(groups["logs-density"])["rows"]])  # sizes ignore the host
        self.assertEqual(shown(groups["logs-cold_time"])["shared"], 1)
        self.assertNotIn("faster than loki", engines.render(data))

    def test_hiding_engines_recomputes_means_on_shared_tests(self):
        data = engines.build([record("pikatel", scale=2), record("loki", scale=3, term="void"), record("vl", store=False)])
        group = data["groups"]["logs-cold_time"]
        self.assertEqual(shown(group)["shared"], 1)
        self.assertEqual(shown(group, ["loki"])["shared"], 2)
        self.assertEqual(shown(group, ["loki"])["rows"], [{"engine": "pikatel", "value": 0.2}])

    def test_warm_test_charts_show_time_per_query(self):
        r = record("pikatel")
        r["phases"]["query.term.warm"].update(wall_s=0.12, queries=2)
        data = engines.build([r])
        self.assertEqual(data["items"]["logs/c:term"]["cells"]["pikatel"]["query_time"], 0.06)
        self.assertIn("Mean · ms / query", engines.render(data))

    def test_split_cold_charts_separate_init_and_hide_legacy_latency(self):
        recent, old = record("pikatel"), record("openobserve")
        recent["phases"]["query.term.cold"].update(wall_s=2.5, startup_s=2.4, startup_read_s=0.05, request_s=0.1)
        data = engines.build([recent, old])
        term = data["items"]["logs/c:term"]["cells"]
        self.assertAlmostEqual(term["pikatel"]["cold_time"], 0.15)
        self.assertAlmostEqual(term["pikatel"]["startup_time"], 2.35)
        self.assertEqual(term["openobserve"]["cold_time"], "missing")
        self.assertIn("Process init", engines.render(data))
        self.assertEqual(engines.values(recent, "cpu_s")["cold_time", "term"], 2.5)

    def test_runs_found_one_level_down_and_empty_engine_page(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("a", "b"):
                (Path(root) / name).mkdir()
                (Path(root) / name / "records.jsonl").write_text(json.dumps(record(name)) + "\n")
            self.assertEqual(sorted(r["run"] for r in engines.read([Path(root)])), ["a", "b"])
            self.assertEqual([r["run"] for r in engines.read([Path(root) / "a"])], ["a"])
        page = engines.render(engines.build([]))
        self.assertIn("No suite records available", page)
        self.assertNotIn("Recorded studies", page)

    def test_overall_charts_are_outside_individual_test_disclosures(self):
        data = engines.build([record("pikatel"), record("loki")])
        page = engines.render(data)
        self.assertIn('class="overall-chart"></div><details id="logs-cold_time"', page)
        self.assertIn('id="logs-density" data-group="logs-density"><summary>Individual tests <small class="muted">stored / raw', page)
        self.assertIn('popovertarget="logs-write_bytes-info"', page)
        self.assertIn("Bytes uploaded during ingest and settle", page)
        self.assertNotIn("Recorded studies", page)

    def test_legacy_quickwit_ingest_counters_are_excluded(self):
        quickwit = record("quickwit")
        for measured in (False, True):
            quickwit["engine"]["config"]["publication_in_ingest"] = measured
            data = engines.build([record("pikatel"), quickwit])
            cell = data["items"]["logs/c"]["cells"]["quickwit"]
            self.assertEqual(cell["write_bytes"], 0.02 if measured else "unmeasured")
            self.assertEqual(cell["density"], 0.05)
            group = data["groups"]["logs-write_bytes"]
            self.assertEqual("quickwit" in group["eligible"], measured)

    def test_hero_ranked_at_its_newest_build_others_feed_trends(self):
        old = record("tsdb-rs", scale=2)  # legacy name normalizes to pikatel
        old["engine"]["binary_sha256"], old["run"] = "old", "r0"
        new = record("pikatel", time="2026-01-02T00:00:00Z")
        data = engines.build([old, new, record("</script>", scale=3)])
        self.assertEqual(engines.render(data).count("</script>"), 2)  # names are escaped in markup and payload
        self.assertEqual(data["records"]["pikatel"]["logs/c"]["run"], "pikatel")
        self.assertEqual([p[0] for p in data["trend"]["logs/c:term"]["cold_time"]], ["r0", "pikatel"])


def built(commit, **kw):
    rec = record("pikatel", **kw)
    rec["engine"]["commit"] = commit
    return rec


class OverviewTest(unittest.TestCase):
    def test_current_sweep_pins_overview_when_history_has_a_newer_commit(self):
        current = [built("sweep", time="2026-01-02T00:00:00Z"), record("loki")]
        for r in current:
            r["host"]["comparison"] = "runner-sweep"
        later = built("other", time="2026-01-03T00:00:00Z")
        signal, = overview.build(current + [later], current=current, history={})["signals"]
        self.assertEqual([p["commit"] for p in signal["rollup"]["x"]], ["sweep"])
        self.assertIn("loki", signal["corpora"][0]["engines"])
        self.assertEqual({c["measured"] for c in signal["rollup"]["cards"]}, {"2026-01-02T00:00:00Z"})

    def test_cold_rollup_uses_the_split_and_omits_legacy_points(self):
        old = built("old", time="2026-01-01T00:00:00Z")
        new = built("new", time="2026-01-02T00:00:00Z")
        for key in ("term", "miss"):
            new["phases"][f"query.{key}.cold"].update(wall_s=2.5, startup_s=2.4, startup_read_s=0.05, request_s=0.1)
        signal, = overview.build([old, new], {})["signals"]
        cold = next(c for c in signal["rollup"]["cards"] if c["id"] == "cold")
        self.assertEqual(cold["title"], "Cold query")
        self.assertAlmostEqual(cold["latest"]["pikatel"], 150.0)
        self.assertIsNone(cold["series"]["pikatel"][0])

    def test_storage_mode_changes_do_not_relabel_old_trend_points(self):
        records = [built("old", time="2026-01-01T00:00:00Z"),
                   built("new", time="2026-01-02T00:00:00Z"),
                   record("openobserve", store=False, time="2026-01-01T00:01:00Z"),
                   record("openobserve", store=True, scale=2, time="2026-01-02T00:01:00Z")]
        corpus, = overview.build(records, {})["signals"][0]["corpora"]
        cards = corpus["cards"]
        self.assertNotIn("openobserve", corpus["local"])
        self.assertEqual(cards["size"]["series"]["openobserve"], [None, 0.1])
        self.assertEqual(cards["cold"]["series"]["openobserve"], [None, 200])

    def test_lines_follow_commits_with_each_engine_measured_nearest_in_time(self):
        history = {"c0": 0, "c1": 1, "c2": 2}
        suite_before = built("c0", time="2026-01-01T00:00:00Z")  # asked other queries: not comparable
        del suite_before["phases"]["query.miss.cold"], suite_before["phases"]["query.miss.warm"]
        records = [suite_before, built("c1", scale=2, time="2026-01-02T00:00:00Z"), built("c2", time="2026-01-05T00:00:00Z"),
                   built("c2", scale=9, time="2026-01-04T00:00:00Z"),  # an earlier measurement of c2
                   built("c9", cpu="cpu B", time="2026-01-03T00:00:00Z"),  # another host
                   built("c9", seed=2, time="2026-01-06T00:00:00Z"),
                   record("loki", scale=3, time="2026-01-02T01:00:00Z"), record("loki", scale=4, time="2026-01-05T01:00:00Z"),
                   record("victorialogs", store=False, term="unsupported", time="2026-01-05T02:00:00Z")]
        data = overview.build(records, history)
        corpus, = data["signals"][0]["corpora"]
        self.assertEqual([p["commit"] for p in corpus["x"]], ["c1", "c2"])
        self.assertEqual(set(corpus["x"][0]), {"commit", "date"})
        cards = corpus["cards"]
        self.assertEqual(cards["size"]["series"], {"pikatel": [0.1, 0.05], "loki": [0.15, 0.2], "victorialogs": [0.05, 0.05]})
        self.assertEqual(cards["size"]["latest"]["loki"], 0.2)
        # only `miss` is answered by every engine; a cold query is one draw, warm is the mean of the rest
        self.assertNotIn("victorialogs", cards["cold"]["latest"])
        self.assertEqual([round(v) for v in cards["cold"]["series"]["pikatel"]], [200, 100])
        self.assertEqual(round(cards["warm"]["latest"]["loki"], 1), round(400 / 3, 1))
        self.assertEqual(corpus["queries"]["warm"], ["miss"])
        page = overview.render(data, cost.build(records))
        self.assertIn("Observability engine benchmarks", page)
        self.assertIn("last updated", page)
        self.assertIn("2026-01-05 02:00 UTC", page)
        self.assertNotIn('class="trend"', page)
        self.assertNotIn("overview-data", page)
        self.assertIn("Storage ratio", page)
        self.assertIn("% of raw input", page)
        self.assertIn('href="engines.html#logs-cold_time"', page)
        self.assertIn('popovertarget="logs-cold-info"', page)
        self.assertNotIn("<select", page)
        self.assertIn('<details class="about" id="method"><summary>Methodology &amp; pricing</summary>', page)
        self.assertIn("Held-out", overview.describe("logs/held-out-1")["title"])
        self.assertEqual(overview.build([record("loki")], {})["signals"], [])

    def test_rollup_weights_checked_datasets_equally_and_marks_partial_coverage(self):
        small, large = built("same"), built("same", scale=4)
        large["benchmark"] = "logs/large"
        large["corpus"]["raw_bytes"] *= 10
        small["phases"]["query.term.warm"].update(wall_s=0.3, queries=1)
        small["phases"]["query.miss.warm"].update(wall_s=0.9, queries=3)
        failed = record("loki")
        failed["time"] = "2026-02-01T00:00:00Z"
        failed["benchmark"] = large["benchmark"]
        failed["phases"]["verify"]["status"] = "void"
        data = overview.build([small, large, record("loki"), failed], {})
        signal, = data["signals"]
        cards = {c["id"]: c for c in signal["rollup"]["cards"]}
        self.assertAlmostEqual(cards["size"]["latest"]["pikatel"], (0.05 + 0.02) / 2)
        self.assertEqual(cards["size"]["latest"]["loki"], 0.05)
        self.assertEqual(cards["size"]["coverage"]["loki"], 1)
        self.assertEqual(cards["size"]["series"]["loki"], [0.05])
        self.assertAlmostEqual(cards["warm"]["latest"]["pikatel"], (300 + (400 / 3)) / 2)
        self.assertEqual([p["commit"] for p in signal["rollup"]["x"]], ["same"])
        page = overview.render(data)
        self.assertIn("1/2", page)
        self.assertIn("pikatel", page)

    def test_engine_records_come_from_main_archives_only(self):
        with tempfile.TemporaryDirectory() as root:
            for commit, ref in (("a" * 40, "main"), ("b" * 40, "topic")):
                (Path(root) / commit).mkdir()
                with tarfile.open(Path(root) / commit / "1-1.tar.gz", "w:gz") as archive:
                    for name, content in {"engines/logs/pikatel/records.jsonl": json.dumps(built(commit)), "ref.txt": ref,
                                          "runs/after/records.jsonl": json.dumps(built("other"))}.items():
                        entry = tarfile.TarInfo(name)
                        entry.size = len(content)
                        archive.addfile(entry, io.BytesIO(content.encode()))
            recent, earlier = comparison_records(Path(root))
            self.assertEqual([r["engine"]["commit"] for r in recent], ["a" * 40])
            self.assertEqual(earlier, [])

    def test_latest_sweep_from_a_topic_branch_feeds_engine_pages(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / ("a" * 40)
            folder.mkdir()
            for attempt in (1, 2):
                with tarfile.open(folder / f"17-{attempt}.tar.gz", "w:gz") as archive:
                    for name, content in {"engines/0/pikatel/records.jsonl": json.dumps(built(str(attempt))),
                                          "ref.txt": "topic", "sweep.txt": "workflow url"}.items():
                        entry = tarfile.TarInfo(name)
                        entry.size = len(content)
                        archive.addfile(entry, io.BytesIO(content.encode()))
            recent, earlier = comparison_records(Path(root))
            self.assertEqual([r["engine"]["commit"] for r in recent], ["2"])
            self.assertEqual([r["engine"]["commit"] for r in earlier], ["1"])
            self.assertEqual(history(Path(root))["runs"], [])

    def test_newer_compatible_main_push_updates_pikatel_beside_latest_sweep(self):
        with tempfile.TemporaryDirectory() as root:
            def write_archive(commit, run_name, files):
                folder = Path(root) / commit
                folder.mkdir(exist_ok=True)
                with tarfile.open(folder / run_name, "w:gz") as archive:
                    for name, content in files.items():
                        data = content.encode() if isinstance(content, str) else content
                        entry = tarfile.TarInfo(name)
                        entry.size = len(data)
                        archive.addfile(entry, io.BytesIO(data))

            sweep_pikatel = built("1" * 40, scale=2.0, time="2026-01-01T00:00:00Z")
            sweep_loki = record("loki", scale=3.0, time="2026-01-01T00:01:00Z")
            for r in (sweep_pikatel, sweep_loki):
                r["host"]["comparison"] = "sweep-10-0"
                r["engine"]["config"]["disk_cache"] = True
            untouched = built("1" * 40)
            untouched["benchmark"] = "metrics/old"
            untouched["engine"]["binary_sha256"] = "older build"
            untouched["host"]["comparison"] = "sweep-10-1"
            write_archive("1" * 40, "10-1.tar.gz", {
                "engines/1/pikatel/records.jsonl": json.dumps(untouched),
                "engines/0/pikatel/records.jsonl": json.dumps(sweep_pikatel),
                "engines/0/loki/records.jsonl": json.dumps(sweep_loki),
                "ref.txt": "main",
                "sweep.txt": "https://example.invalid/sweep",
            })

            # Newer compatible main push updates pikatel and feeds the overview trend.
            newer = built("2" * 40, scale=1.0, time="2026-01-02T00:00:00Z")
            newer["engine"]["config"]["disk_cache"] = True
            newer["host"]["cpu"] = "cpu B"
            newer["phases"]["query.new.cold"] = newer["phases"]["query.term.cold"]
            peer = record("loki", scale=4, time="2026-01-02T00:02:00Z")
            peer["engine"]["config"]["disk_cache"] = True
            write_archive("2" * 40, "11-1.tar.gz", {
                "engines/0/loki/records.jsonl": json.dumps(peer),
                "runs/after/records.jsonl": json.dumps(newer),
                "ref.txt": "main",
            })

            # A newer push with a different cache mode or from a topic branch is ignored.
            incompatible = built("3" * 40, scale=0.5, time="2026-01-03T00:00:00Z")
            incompatible["engine"]["config"]["disk_cache"] = False
            write_archive("3" * 40, "12-1.tar.gz", {
                "runs/after/records.jsonl": json.dumps(incompatible),
                "ref.txt": "main",
            })
            topic = built("4" * 40, scale=0.5, time="2026-01-04T00:00:00Z")
            topic["engine"]["config"]["disk_cache"] = True
            write_archive("4" * 40, "13-1.tar.gz", {
                "runs/after/records.jsonl": json.dumps(topic),
                "ref.txt": "topic",
            })

            current, earlier = comparison_records(Path(root))
            by_eng = {r["engine"]["name"]: r for r in current if r["benchmark"] == "logs/c"}
            self.assertEqual(by_eng["pikatel"]["engine"]["commit"], "2" * 40)
            self.assertEqual(by_eng["pikatel"]["host"], newer["host"])
            self.assertEqual(by_eng["loki"]["engine"]["name"], "loki")

            ov = overview.build(earlier + current, current=current, history={"1" * 40: 1, "2" * 40: 2})
            signal = ov["signals"][0]
            self.assertEqual([p["commit"] for p in signal["rollup"]["x"]], ["1" * 40, "2" * 40])
            size = next(c for c in signal["rollup"]["cards"] if c["id"] == "size")
            self.assertEqual(size["series"]["pikatel"], [0.1, 0.05])
            self.assertEqual(size["latest"]["loki"], 0.2)

            eng = engines.build(current)
            self.assertEqual(eng["records"]["pikatel"]["metrics/old"]["version"], "1" * 8)
            self.assertEqual(eng["records"]["pikatel"]["logs/c"]["version"], "2" * 8)
            cells = eng["items"]["logs/c:new"]["cells"]
            self.assertIsInstance(cells["pikatel"]["cold_time"], float)
            self.assertEqual(cells["loki"]["cold_time"], "missing")
            self.assertTrue(eng["engines"]["loki"]["same_host"])


class CostTest(unittest.TestCase):
    def priced(self, engine, benchmark="logs/c", store=True, **ingest):
        rec = record(engine, store=store)
        rec["benchmark"] = benchmark
        rec["corpus"]["raw_bytes"] = 10**9
        rec["phases"]["ingest"].update(cpu_s=30, put=100, list=100, delete=7, **ingest)
        rec["phases"]["settle"].update(cpu_s=6, get=500, stored_bytes=5 * 10**7)
        return rec

    def test_a_terabyte_is_priced_by_cpu_requests_and_where_it_is_stored(self):
        bucket, disk = cost.cost(self.priced("pikatel")), cost.cost(self.priced("victorialogs", store=False))
        # 36 CPU s/GB is ten vCPU hours a TB; 200 writes and 500 reads a GB; 50 GB stored.
        self.assertEqual([round(bucket[k], 4) for k in ("cpu", "density", "compute", "requests", "storage")],
                         [36, 0.05, 0.4048, 1.2, 1.15])
        self.assertEqual([round(disk[k], 4) for k in ("compute", "requests", "storage")], [0.4048, 0, 4])
        self.assertEqual(round(cost.total(bucket, 3), 4), 5.0548)
        failed = self.priced("loki")
        failed["phases"]["verify"].update(status="void", checks=[{"name": "roundtrip", "ok": False, "detail": ""}])
        self.assertIsNone(cost.cost(failed))

    def test_a_signal_shows_its_streamed_datasets_where_it_has_them(self):
        burst = [self.priced("pikatel"), self.priced("loki")]
        data = cost.build(burst)
        self.assertEqual([(s["id"], s["streamed"], [d["id"] for d in s["datasets"]]) for s in data["signals"]],
                         [("logs", False, ["logs/c"])])
        failed = self.priced("loki", "logs-stream/c")
        failed["phases"]["ingest"]["status"] = "void"
        data = cost.build(burst + [self.priced("pikatel", "logs-stream/c", stream_s=600), failed])
        (signal,) = data["signals"]
        (dataset,) = signal["datasets"]
        self.assertEqual((signal["streamed"], dataset["id"], dataset["rate"], dataset["minutes"]), (True, "logs-stream/c", 144, 10))
        self.assertEqual([(r["engine"], "storage" in r, r["why"]) for r in dataset["rows"]],
                         [("pikatel", True, None), ("loki", False, "run failed")])
        self.assertNotIn("logs-stream", json.dumps(engines.build(burst + [self.priced("pikatel", "logs-stream/c")])))
        page = cost.render(data)
        self.assertIn("$5.05", page)  # 3-month default retention
        self.assertIn('title="run failed"', page)

    def test_cost_page_defaults_to_three_month_retention_and_stack_rollup(self):
        a = self.priced("pikatel", "logs/a")
        b = self.priced("pikatel", "logs/b")
        b["corpus"]["raw_bytes"] *= 2
        failed = self.priced("pikatel", "logs/c")
        failed["phases"]["verify"]["status"] = "void"
        data = cost.build([a, b, failed])
        self.assertIn('data-months="3" aria-pressed="true"', cost.page(data))
        self.assertIn("Stack cost (3-month retention)", cost.page(data))

    def test_datadog_and_grafana_managed_rates_cover_all_signals(self):
        rec = self.priced("pikatel")
        rec["corpus"]["rows"] = 500_000
        dataset, = cost.build([rec])["signals"][0]["datasets"]
        log_rates = {name: prices for name, prices, _, _ in cost.managed_rates("logs", dataset["events_per_gb"])}
        self.assertEqual({m: round(v, 4) for m, v in log_rates["Datadog"].items()}, {0: 100, 1: 1350, 3: 1000, 6: 1900, 12: 3700})
        self.assertEqual(log_rates["Grafana Cloud Pro"][3], 650)
        trace_rates = {name: prices for name, prices, _, _ in cost.managed_rates("traces", spans_per_gb=2_000_000)}
        self.assertAlmostEqual(trace_rates["Datadog"][3], 3500)
        metric_rates = {name: prices for name, prices, _, _ in cost.managed_rates("metrics", series_per_tb=300_000)}
        self.assertAlmostEqual(metric_rates["Datadog"][3], 15000)
        self.assertGreater(metric_rates["Grafana Cloud Pro"][3], 9000)

    def test_closed_bars_end_where_outlier_fade_begins(self):
        rows = [
            dict(engine="pikatel", store=True, storage=1.0, compute=1.0, requests=0.0),
            dict(engine="loki", store=True, storage=2.0, compute=1.0, requests=0.0),
            dict(engine="clickhouse", store=True, storage=1.0, compute=1.0, requests=500.0),
        ]
        html = cost.bars(rows, {"pikatel": "pikatel", "loki": "Loki", "clickhouse": "ClickHouse"},
                         {"pikatel": 1, "loki": 5, "clickhouse": 8}, lambda r: cost.total(r, 3), cost.money, cost.PARTS, months=3)
        self.assertIn("ov-rows has-over", html)
        self.assertIn("stack over", html)
        # Loki is the largest non-outlier ($7 = top), so its closed segments sum to 80% (6/7*80=68.57 + 1/7*80=11.43).
        self.assertIn('width:68.57%', html)
        self.assertIn('width:11.43%', html)


class DashboardTest(unittest.TestCase):
    def test_ci_summary_keeps_seed_regressions_and_missing_areas_visible(self):
        run = dict(base="a" * 40, commit="b" * 40, verdict="neutral", seeded="reject",
                   failed=[], unit="instructions")
        result = summary(run, ["density.logs 1.0000 0.10% same",
                               "density.logs 1.0100 0.10% worse\ncoverage missing"])
        self.assertIn("Regressions in `coverage`, `density.logs`", result)
        self.assertIn("+0.00% · same | +1.00% · worse", result)
        self.assertIn("— | missing", result)

    def test_partial_archive_and_rerun(self):
        commit = "a" * 40
        record = {"benchmark": "coverage/api", "engine": {"commit": commit},
                  "schema": "bench-record/v1", "seed": 1, "time": "2026-01-01T00:00:00Z",
                  "correct": True, "phases": {"case.one": {"pass": False}}}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / commit
            path.mkdir()
            for attempt in (1, 2):
                with tarfile.open(path / f"12-{attempt}.tar.gz", "w:gz") as archive:
                    files = {"runs/before/records.jsonl": json.dumps(record), "ref.txt": "</script>"}
                    if attempt == 2:
                        files["runs/after/records.jsonl"] = json.dumps(record)
                        files["compare.txt"] = "verdict: neutral\n"
                    for name, content in files.items():
                        entry = tarfile.TarInfo(name)
                        entry.size = len(content)
                        archive.addfile(entry, io.BytesIO(content.encode()))
            (path / "13-1.tar.gz").write_bytes(b"truncated")
            data = history(Path(root))
        self.assertEqual(len(data["errors"]), 1)
        first, second = data["runs"]
        self.assertEqual(first["verdict"], "incomplete")
        self.assertEqual(first["after"], {})
        self.assertEqual(second["verdict"], "neutral")
        self.assertEqual(second["after"]["coverage"]["failing"], 1)
        self.assertIn(r"\u003c/script>", render(data))
