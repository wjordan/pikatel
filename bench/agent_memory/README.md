# Agent memory benchmarks

## search a transcript and a named field

`local_retrieval.py` searches a tenant's log messages and one configured string field.
The client requests up to 60 source references per field. A source at rank `r` earns
`1 / (60 + r)` from that field. A source found in both fields gets the sum.
Lexical mode reads the five winners in one batch. With a local MiniLM model, the client
reads 15 candidates in one batch. It scores the first 512 characters of both views
and returns five original rows. It keeps 60% of the normalized lexical score and 40% of the
normalized cross-encoder score. Install the model once to run inference offline on CPU.

Start Pikatel with `--log-term-index=ranked --log-ranked-fields=user_text`. Ingest one
row per source with the original transcript in `line` and the user messages in
`fields.user_text`. Run a query against an existing tenant.

```sh
python3 bench/agent_memory/local_retrieval.py --tenant demo --field user_text 'When did the build fail?'
```

The client accepts `--endpoint`, `--field-limit` (60 by default), and the
`PIKATEL_TOKEN` environment variable. Python callers can import
`retrieve(post, question, field, reranker=None, *, passages=None, field_limit=60)`.
`post(path, body)` is a tenant-bound JSON transport. The optional `passages(row)`
returns two strings to score when the application's source format includes markup.
Pass each hit's `id` and nanosecond timestamp string `t` unchanged to the batch read.

To reproduce the local neural run with Python 3.12 on Linux x86-64, install the CPU dependencies and
download the pinned model files. The ONNX export below targets AVX-512 VNNI. For
other CPUs, save the matching ARM64 or AVX2 export as `model.onnx`. [Available exports](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a/onnx)

```sh
python3.12 -m venv /tmp/pikatel-rerank
/tmp/pikatel-rerank/bin/pip install 'onnxruntime==1.32.0' 'tokenizers==0.23.3' 'numpy==2.5.5'
model_dir="$HOME/.cache/pikatel-bench/minilm-l6"
model_url=https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a
mkdir -p "$model_dir"
curl -fL "$model_url/onnx/model_qint8_avx512_vnni.onnx" -o "$model_dir/model.onnx"
curl -fL "$model_url/tokenizer.json" -o "$model_dir/tokenizer.json"
cargo build --release --bin pikatel
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false taskset -c 0-3 \
  /tmp/pikatel-rerank/bin/python bench/agent_memory/field_bench.py \
  --model-dir "$model_dir" --out /tmp/pikatel-field-results
```

Omit `--model-dir` to run lexical retrieval with the Python standard library. The
benchmark compacts the store, reopens it, and scores 470 answerable LongMemEval-S
questions. Use `--split medium` for the same questions with roughly ten times as
many sessions. A question passes when the first five results contain every labeled
evidence session.

BM25 sees the date and role markers in each source. For neural scoring, the
benchmark's `passages(row)` removes those markers before taking the two prefixes.
The standalone CLI uses the raw field and line prefixes. The runner uses synthetic
timestamps to check results and verifies returned transcripts, fields and labels
against the fixture. The client joins the rankings by source ID.

The report gives wall time for the first two field queries per tenant after reopen.
These queries can use the OS page cache warmed by writes and inspection. Warm
retrieval times include the source read and any local inference. The runner hashes
the dataset before ingestion and reads the fixture outside timed queries.

The output includes per-question evidence, HTTP payload sizes, client and engine
CPU time, write and compaction time, and settled object section sizes. Peak engine
RSS covers queries. Peak client RSS covers the whole replay, including corpus
parsing and model loading. Set `TMPDIR` to choose the storage filesystem. On
Linux the runner records its type with `findmnt`.

## Compare session retrieval against a published system

Run Pikatel in the same evaluation harness that AgentMemory used to publish its LongMemEval-S BM25 and grep results. The harness asks for five distinct sessions per question. A success requires every labeled session among those five. It runs 500 questions, including 30 abstention cases that only count toward completion. [Published results and per-question records](https://github.com/rohitg00/agentmemory/blob/da093fa47bc8d47e9f528a881c6a1b0485b842a8/docs/benchmarks/2026-10-28-retrieval-evaluation.md)

From the repository root on Linux with Python 3.11+, Git, npm and Node with SQLite FTS5 (`node:sqlite`, tested with Node 25.6):

```sh
cargo build --release
python3 bench/agent_memory/external.py --pikatel target/release/pikatel --out /tmp/memory-external
python3 bench/agent_memory/external.py --ranked --pikatel target/release/pikatel --out /tmp/memory-ranked
```

The first run fetches the pinned harness, dependencies, dataset and published result files into the local benchmark cache. All four adapters use the external loader and scorer. The searchable text contains the original date and all messages in one document per session. Opaque source IDs and relevance labels stay out of the search text.

| Adapter | What runs |
| --- | --- |
| AgentMemory BM25 and grep | The two unmodified published controls. For all 1,000 control attempts, the runner verifies the order and content hashes of the returned sessions and the per-question retrieval metrics against the released records. |
| Pikatel native | One source session per log entry in an isolated tenant. Pikatel ranks the question via its public log BM25 endpoint and returns the matching session text. |
| FTS5 + Pikatel | A contentless FTS5 index per history ranks session references. The adapter reads each winning session from Pikatel over HTTP and verifies its text against the source hash. |

With `--ranked`, Pikatel compacts each history before querying its native index.
The verification report counts how often Pikatel and FTS5 return the same five sessions in the same order.

`verification.json` holds the external and measured scores. `scores.ndjson` and `evidence.ndjson` contain the individual outcomes. This comparison measures which sessions a system can find. The published controls run in process. Use the engine replay below for latency, durability, and object-store costs under controlled conditions.

## Replay engine operations

Measure the engine work behind an agent searching its past and reading the original events. The runner writes real conversation turns and recorded application tool calls through stock Pikatel HTTP APIs. SQLite provides a local baseline. Each run saves the inputs' identities, returned evidence hashes, timing samples, and settled storage sizes.

From the repository root, on Linux with Python 3.11+ and SQLite FTS5:

```sh
cargo build --release
python3 bench/agent_memory run --out /tmp/memory-first --object-io
python3 bench/agent_memory run --out /tmp/memory-second --object-io
python3 bench/agent_memory compare /tmp/memory-first /tmp/memory-second
```

Choose a new output directory for each run. Use the same filesystem for both runs. For durable write latency, choose a disk-backed destination. Pass `--pikatel /path/to/binary` to compare builds. The first run downloads about 282 MB of pinned public inputs into `~/.cache/pikatel-bench/agent-memory/`. Subsequent runs use that cache offline. `--cache DIR` accepts the four files named in [inputs.py](inputs.py).

## What runs

| Workload | Engine operations | Correctness check |
| --- | --- | --- |
| Conversation history | Append a new turn to an existing session, recover the WAL, compact, reopen, then read a whole session or an inclusive turn range | Compare every persisted turn with the released history, including order, role, text, timestamp, session occurrence and tenant. |
| Discovery and follow-up | Use the original question to retrieve three turns across that tenant's sessions. Use the first hit's session ID and turn number to fetch up to five verbatim turns around it. | Check every hit and window against source. Report how often the top three turns cover any or all labeled evidence sessions. Verify both FTS5 backends produce byte-identical evidence. |
| Recorded tool calls | Append ordered events, reopen, then fetch exact tool calls, neighbors or windows around three separate anchors | Compare the full ordered JSON including tool name, arguments and returned value against the release. Identically numbered episodes belong to different tenants. |
| Object I/O (`--object-io`) | Run discovery and follow-up against a counted, local S3-compatible bucket, starting each backend with a fresh process and cache | Require the same evidence as the local run. Count object requests, rounds and bytes separately for search and the follow-up read. The bucket simulates 10 ms round trips. |

`--scenario chat` uses LongMemEval-S. The default selects 24 of the 470 non-abstention questions by a hash of the question ID. `--histories 470` runs all questions with labeled evidence. Each question gets a separate tenant containing every session in its supplied history, including distractors. Search sees the question and raw turns. Gold session IDs and turn labels are confined to evaluation and the separate known-ID read workload. Public session IDs are hashed before indexing because some encode benchmark annotations. Duplicate IDs within a history get a separate occurrence number. [LongMemEval-S source](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)

`--scenario tools` replays 600 published DolphinBench episodes from three personas. Each source request, recorded tool call, and final assistant answer becomes one event. Timestamps are synthetic because the release gives call order. The runner chooses anchors at fixed intervals from episodes with calls. It never executes the simulated apps or ingests grading rubrics. The tool and conversation workloads use different datasets and operations. [DolphinBench source captures](https://github.com/mem0ai/dolphinbench/tree/81cb6f8405b40a9e76089cef650806a80af06ea2/results/claude-code/claude-sonnet-5/builtin)

To isolate the effect of object layout, reuse a completed run and publish each eight chronological sessions as a separate raw log object. The reader starts before compaction, with the same questions, source, and required evidence as the compacted run.

```sh
python3 bench/agent_memory/object_io.py /tmp/memory-first --sessions-per-flush 8 --out /tmp/memory-raw
```

## What each backend does

- **Pikatel** appends session-labeled log streams, ranks through `POST /v1/logs/query` with its native `bm25` mode, and reads windows through Loki `query_range` with a session selector and turn-number filter. It receives no preselected search hits. The hit itself carries the reference needed to read the original turn.
- **SQLite FTS5** ranks with one contentless Porter/`unicode61` index per history. It treats question words as quoted alternatives. The ranked index holds term postings and logical references. The control reads all three matched turns, then the first window, from a separate SQLite source table with a scoped composite key.
- **FTS5 + Pikatel** uses the same on-disk index and ranking code as the SQLite control. Each matched turn and the follow-up window come from Pikatel over HTTP. It opens only the index and the Pikatel client for retrieval. Its storage cost is the Pikatel store plus the FTS index. The benchmark builds the index once for a fixed source snapshot.

The local timings include serialization, transport and decoding. Pikatel uses persistent loopback HTTP and SQLite is embedded in the runner. First-pass search opens fresh userspace connections and engine processes. The OS page cache can remain warm. In the optional object run, the shared bucket survives provisioning and each backend starts reading with an empty local cache. The FTS side index stays on local disk. Use the emitted request and byte counts to reason about other network conditions.

## Reading the results

- `summary.json` reports timings by phase and operation, storage in bytes, FTS construction time and evidence-session coverage. The object section includes its simulated RTT and traffic counts.
- `chat/search.jsonl` records the ordered references and evidence hash for each question, ranker and pass. `tools/queries.jsonl` records the evidence hash and response bytes per replay. `measurements.jsonl` contains the timing samples used by the two-run comparison.
- `compare` pairs the same engine, case and operation across builds. It checks the workload and returned evidence before reporting latency deltas. For an intentional ranking change, use the per-question records and labeled coverage to evaluate the new behavior.
- Timing covers the storage layer. The workloads use fixed queries and follow-ups for repeatability. A model that reformulates its query, reads additional hits, or uses SQL creates a different request trace. Evidence-session coverage measures retrieval. Answer accuracy requires a reader and grader.

Hatchery's published sessions library is a potential consumer. Its search tool returns a session ID and sequence number that its read tool can expand. This benchmark exercises that boundary across conversations and tool events. A compatible adapter would also need its list operation, filtered FTS5 expressions and snippets, pagination, and read-only SQLite query semantics. Stock Pikatel offers optional DataFusion SQL over its own tables. The replay sits outside the production engine and the release benchmark gate. [Hatchery's article](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) · [Pinned sessions tool interface](https://github.com/clavia-labs/agent-memory-benchmarks/blob/aba73a715354e065f6d455223e27db2621b92fb3/lib/sessions.ts#L62-L151)

For other event producers, `history.py` accepts newline-delimited events with `tenant`, `trajectory`, `seq`, `time_ns`, and any JSON `payload`. The replay file specifies a unique `id`, a tenant, an ordered array of `[trajectory, seq]` anchors, and an inclusive integer `radius`. It restores logical order and removes overlapping results by first occurrence. Use `python3 bench/agent_memory/history.py --help` for file arguments.
