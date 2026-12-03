import unittest

from agent_memory.local_retrieval import retrieve


class LocalRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.time = "1770123456789000001"
        self.calls = []
        self.order = []
        self.gone = set()

    def post(self, path, body):
        self.calls.append((path, body))
        if path.endswith("/query"):
            ids = list(range(20)) if body.get("line_only") else [1, 0, *range(2, 20)]
            return {"hits": [{"id": str(i), "t": self.time, "score": 2} for i in ids]}
        self.order = [ref["id"] for ref in body["refs"]]
        rows = []
        for ref in body["refs"]:
            key = ref["id"]
            self.assertEqual(ref["t"], self.time)
            row = {**ref, "line": f"line {key}", "fields": {"message": key}}
            rows.append(None if key in self.gone else row)
        return {"entries": rows}

    def test_distinct_ids_at_same_time_and_fusion_ties(self):
        result = retrieve(self.post, "q", "message")
        self.assertEqual([r["id"] for r in result], ["0", "1", "2", "3", "4"])
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.calls[0][1], {"bm25": "q", "line_only": True, "refs_only": True, "limit": 60})
        self.assertEqual(self.calls[1][1], {"bm25": "q", "field": "message", "refs_only": True, "limit": 60})
        self.assertEqual(self.calls[2][0], "/v1/logs/read")
        self.assertEqual(self.order, ["0", "1", "2", "3", "4"])

    def test_rerank_reads_one_shortlist_and_keeps_original_rows(self):
        self.gone.add("1")

        class LocalModel:
            def score(self, question, passages):
                return {text: 4.0 if text == "14" else -3.0 for text in passages}

        result = retrieve(self.post, "q", "message", LocalModel())
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.order, [str(i) for i in range(15)])
        self.assertEqual([r["id"] for r in result], ["14", "0", "2", "3", "4"])
        self.assertEqual(result[0]["line"], "line 14")

    def test_empty_search_avoids_read(self):
        self.assertEqual(retrieve(lambda path, _: {"hits": []}, "?", "message"), [])

    def test_field_limit_changes_only_search_depth(self):
        retrieve(self.post, "q", "message", field_limit=8)
        self.assertEqual([body["limit"] for _, body in self.calls[:2]], [8, 8])
        with self.assertRaises(ValueError):
            retrieve(self.post, "q", "message", field_limit=0)
