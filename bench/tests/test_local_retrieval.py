import unittest

from agent_memory.local_retrieval import retrieve


class LocalRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.time = "1770123456789000001"
        self.calls = []
        self.gone = set()

    def row(self, key):
        return {"id": key, "t": self.time, "line": f"line {key}", "fields": {"message": key}}

    def post(self, path, body):
        self.calls.append((path, body))
        if path.endswith("/query"):
            hits = []
            for i in range(body["limit"]):
                hit = {"id": str(i), "t": self.time, "score": 2 / (61 + i)}
                if not body.get("refs_only"):
                    hit.update(self.row(str(i)))
                if "passages" in body:
                    hit["passages"] = [[{"text": f"window {i}", "score": 1.0}], [{"text": str(i), "score": 1.0}]]
                hits.append(hit)
            return {"hits": hits}
        for ref in body["refs"]:
            self.assertEqual(ref["t"], self.time)
        return {"entries": [None if ref["id"] in self.gone else self.row(ref["id"]) for ref in body["refs"]]}

    def test_lexical_results_come_from_one_fused_request(self):
        result = retrieve(self.post, "q", "message")
        self.assertEqual([r["line"] for r in result], [f"line {i}" for i in range(5)])
        self.assertEqual(self.calls, [("/v1/logs/query", {
            "bm25": "q", "fuse": [{"line_only": True}, {"field": "message"}], "fuse_depth": 60, "limit": 5,
        })])

    def test_rerank_scores_passages_and_reads_only_the_winners(self):
        self.gone.add("1")
        seen = []

        class LocalModel:
            def score(self, question, passages):
                seen.extend(passages)
                return {text: 4.0 if text == "14" else -3.0 for text in passages}

        result = retrieve(self.post, "q", "message", LocalModel())
        query, read = self.calls
        self.assertEqual(query[1]["limit"], 15)
        self.assertEqual(query[1]["refs_only"], True)
        self.assertEqual(query[1]["passages"], {"count": 1, "chars": 512})
        self.assertEqual(seen[:2] + seen[-2:], ["window 0", "0", "window 14", "14"])
        self.assertEqual([ref["id"] for ref in read[1]["refs"]], ["14", "0", "1", "2", "3"])
        self.assertEqual([r["id"] for r in result], ["14", "0", "2", "3"])
        self.assertEqual(result[0]["line"], "line 14")

    def test_message_only_search_asks_for_two_windows(self):
        retrieve(self.post, "q", reranker=type("Flat", (), {"score": lambda self, q, texts: dict.fromkeys(texts, 0.0)})())
        self.assertEqual(self.calls[0][1]["fuse"], [{"line_only": True}])
        self.assertEqual(self.calls[0][1]["passages"], {"count": 2, "chars": 512})

    def test_empty_search_avoids_read(self):
        class Unused:
            score = None

        self.assertEqual(retrieve(lambda path, _: {"hits": []}, "?", "message", Unused()), [])

    def test_field_limit_changes_only_fusion_depth(self):
        retrieve(self.post, "q", "message", field_limit=8)
        self.assertEqual((self.calls[0][1]["fuse_depth"], self.calls[0][1]["limit"]), (8, 5))
        with self.assertRaises(ValueError):
            retrieve(self.post, "q", "message", field_limit=0)
