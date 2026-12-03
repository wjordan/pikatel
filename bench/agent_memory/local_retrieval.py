"""Search two ranked log fields and return up to five original records."""

import argparse
import http.client
import json
import os
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit


class MiniLM:
    """Score question/passage pairs with a local ONNX cross-encoder."""

    def __init__(self, model_dir, threads=4):
        import numpy
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = numpy
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            str(Path(model_dir) / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, question, passages):
        texts = list(dict.fromkeys(passages))
        encoded = self.tokenizer.encode_batch([(question, text) for text in texts])
        # Group similar lengths so short excerpts spend less CPU on padding.
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i].ids))
        scores = {}
        for offset in range(0, len(order), 8):
            batch = order[offset : offset + 8]
            width = max(len(encoded[i].ids) for i in batch)
            inputs = {}
            for name, attr in (
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ):
                values = self.np.zeros((len(batch), width), dtype=self.np.int64)
                for pos, i in enumerate(batch):
                    seq = getattr(encoded[i], attr)
                    values[pos, :len(seq)] = seq
                inputs[name] = values
            logits = self.model.run(None, inputs)[0].reshape(-1)
            if not self.np.isfinite(logits).all():
                raise ValueError("non-finite reranker score")
            for i, value in zip(batch, logits, strict=True):
                scores[texts[i]] = float(value)
        return scores


def retrieve(post, question, field, reranker=None, *, passages=None, field_limit=60):
    """Use a tenant-bound post(path, body); passages(row) may customize the two model inputs."""
    if not isinstance(field_limit, int) or isinstance(field_limit, bool) or field_limit < 1:
        raise ValueError("field_limit must be a positive integer")
    query = {"bm25": question, "refs_only": True, "limit": field_limit}
    full = post("/v1/logs/query", {**query, "line_only": True})["hits"]
    named = post("/v1/logs/query", {**query, "field": field})["hits"]
    refs = {}
    fused = {}
    for hits in (full, named):
        for rank, hit in enumerate(hits, 1):
            key = hit["id"]
            refs[key] = {"id": key, "t": hit["t"]}
            fused[key] = fused.get(key, 0) + 1 / (60 + rank)
    # Stable sorting breaks ties by the first search's rank, then by the second's.
    keys = sorted(fused, key=fused.get, reverse=True)[:15 if reranker else 5]
    if not keys:
        return []
    rows = post("/v1/logs/read", {"refs": [refs[k] for k in keys]})["entries"]
    found = []
    for key, row in zip(keys, rows, strict=True):
        if row is None:  # The source can expire between ranking and reading.
            continue
        if row["id"] != key or row["t"] != refs[key]["t"]:
            raise ValueError("batch read returned a different reference")
        found.append(row)
    if not reranker or not found:
        return found[:5]

    views = {}
    for row in found:
        pair = passages(row) if passages else (row["fields"].get(field, ""), row["line"])
        views[row["id"]] = tuple(text[:512] for text in pair if text) or ("",)
    logits = reranker.score(question, [text for pair in views.values() for text in pair])
    model_score = {key: max(logits[text] for text in pair) for key, pair in views.items()}
    low, high = min(model_score.values()), max(model_score.values())
    best_lexical = fused[found[0]["id"]]

    def score(row):
        key = row["id"]
        neural = (model_score[key] - low) / (high - low) if high > low else 0.5
        return 0.6 * fused[key] / best_lexical + 0.4 * neural

    return sorted(found, key=score, reverse=True)[:5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--field-limit", type=int, default=60, help="maximum hits requested per field")
    parser.add_argument("--model-dir", type=Path, help="directory with model.onnx and tokenizer.json")
    args = parser.parse_args()
    if args.field_limit < 1:
        parser.error("--field-limit must be positive")
    headers = {"X-Scope-OrgID": args.tenant, "Content-Type": "application/json"}
    if token := os.environ.get("PIKATEL_TOKEN"):
        headers["Authorization"] = "Bearer " + token

    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.query or endpoint.fragment:
        parser.error("--endpoint must be an HTTP(S) base URL")
    connection = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
    model = MiniLM(args.model_dir) if args.model_dir else None
    with closing(connection(endpoint.hostname, endpoint.port, timeout=30)) as client:
        def post(path, body):
            payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
            client.request("POST", endpoint.path.rstrip("/") + path, body=payload, headers=headers)
            response = client.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"Pikatel returned {response.status}: {data[:300]!r}")
            return json.loads(data)

        rows = retrieve(post, args.question, args.field, model, field_limit=args.field_limit)
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
