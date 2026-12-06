"""Search a tenant's log messages and one ranked field and return up to five original records."""

import argparse
import http.client
import json
import os
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit


class CrossEncoder:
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


def retrieve(post, question, field=None, reranker=None, *, field_limit=60):
    """Use a tenant-bound post(path, body). The engine fuses the message ranking with the field's, if any."""
    if not isinstance(field_limit, int) or isinstance(field_limit, bool) or field_limit < 1:
        raise ValueError("field_limit must be a positive integer")
    fuse = [{"line_only": True}, *([{"field": field}] if field else [])]
    query = {"bm25": question, "fuse": fuse, "fuse_depth": field_limit}
    if not reranker:
        return post("/v1/logs/query", {**query, "limit": 5})["hits"]
    # The model reads two windows per candidate, chosen by the engine; only the winners' rows are fetched.
    passages = {"count": 2 // len(fuse), "chars": 512}
    hits = post("/v1/logs/query", {**query, "limit": 15, "refs_only": True, "passages": passages})["hits"]
    if not hits:
        return []
    views = [tuple(p["text"] for texts in hit["passages"] for p in texts) or ("",) for hit in hits]
    logits = reranker.score(question, [text for view in views for text in view])
    neural = [max(logits[text] for text in view) for view in views]
    low, high = min(neural), max(neural)
    best = hits[0]["score"]

    def score(i):
        return 0.6 * hits[i]["score"] / best + 0.4 * ((neural[i] - low) / (high - low) if high > low else 0.5)

    refs = [{"id": hits[i]["id"], "t": hits[i]["t"]} for i in sorted(range(len(hits)), key=score, reverse=True)[:5]]
    found = []
    for ref, row in zip(refs, post("/v1/logs/read", {"refs": refs})["entries"], strict=True):
        if row is None:  # The source can expire between ranking and reading.
            continue
        if row["id"] != ref["id"] or row["t"] != ref["t"]:
            raise ValueError("batch read returned a different reference")
        found.append(row)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--field", help="ranked field to fuse with the message")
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
    model = CrossEncoder(args.model_dir) if args.model_dir else None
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
