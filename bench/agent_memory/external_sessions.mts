// The external harness owns the documents, questions, adapter interface and scoring.
import { createHash, randomUUID } from "node:crypto";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { DatabaseSync } from "node:sqlite";

const [checkout, dataset, endpoint, output, binarySha, adapterSha, mode] = process.argv.slice(2);
const runner = (file: string) => import(pathToFileURL(join(checkout, "eval/runner", file)).href);
const { sessionText } = await runner("input.ts");
const { loadLongMemEval } = await runner("load.ts");
const { runEvaluation } = await runner("run.ts");
const { bm25Adapter } = await runner("adapters/bm25.ts");
const { grepAdapter } = await runner("adapters/grep.ts");

type Source = { id: string; content: string; timestamp?: string };
type Reference = { id: string; digest: string };
type State = { tenant: string; refs: Reference[]; index?: DatabaseSync };
type Hit = { t: number; line: string; score?: number };

// The log API returns t and line. Give each opaque source one exact second within its
// isolated fixture, without inserting its ID or a benchmark label into searchable text.
const epoch = 1700000000;
const digest = (s: string) => createHash("sha256").update(s).digest("hex");

async function post(tenant: string, path: string, body: unknown) {
  const headers: Record<string, string> = { "Content-Type": "application/json", "X-Scope-OrgID": tenant };
  if (process.env.PIKATEL_TOKEN) headers["Authorization"] = "Bearer " + process.env.PIKATEL_TOKEN;
  const response = await fetch(endpoint + path, {
    method: "POST", headers, body: JSON.stringify(body), signal: AbortSignal.timeout(15000),
  });
  if (!response.ok) throw new Error(path + " returned HTTP " + response.status);
  return response.json();
}

function result(state: State, position: number, hit: Hit, score: number) {
  const ref = state.refs[position];
  if (!ref || hit.t !== (epoch + position) * 1e9 || digest(hit.line) !== ref.digest) {
    throw new Error("Pikatel returned a different source or transcript");
  }
  return { sessionId: ref.id, score, content: hit.line };
}

function pikatel(withIndex: boolean) {
  return {
    name: withIndex ? "fts5-pikatel-source" : mode === "ranked" ? "pikatel-ranked-bm25" : "pikatel-logs-bm25",
    async init(sessions: Source[]): Promise<State> {
      const tenant = randomUUID();
      const docs = sessions.map(s => sessionText(s) as string);
      const refs = sessions.map((s, i) => ({ id: s.id, digest: digest(docs[i]) }));
      const entries = docs.map((line, i) => ({ t: epoch + i, line }));
      const ack = await post(tenant, "/v1/logs/ingest", { labels: { source: "sessions" }, entries, flush: true });
      if (ack.ingested !== entries.length) throw new Error("incomplete session ingest");
      if (!withIndex) {
        if (mode === "ranked") await post(tenant, "/v1/maintain", { now_ns: "1700172800000000000" });
        return { tenant, refs };
      }

      const index = new DatabaseSync(":memory:");
      try {
        index.exec("CREATE VIRTUAL TABLE terms USING fts5(body,content='',tokenize='porter unicode61')");
        const insert = index.prepare("INSERT INTO terms(rowid,body) VALUES(?,?)");
        docs.forEach((text, i) => insert.run(i + 1, text));
        return { tenant, refs, index };
      } catch (error) {
        index.close();
        throw error;
      }
    },
    async query(q: string, state: State, k: number) {
      if (!state.index) {
        const { hits } = await post(state.tenant, "/v1/logs/query", { bm25: q, limit: k });
        return hits.map((hit: Hit) => result(state, hit.t / 1e9 - epoch, hit, hit.score!));
      }
      const words = q.match(/[\p{L}\p{N}]+/gu) ?? [];
      if (!words.length) return [];
      const query = words.map(w => '"' + w + '"').join(" OR ");
      const rows = state.index.prepare(
        "SELECT rowid,rank FROM terms WHERE terms MATCH ? ORDER BY rank,rowid LIMIT ?",
      ).all(query, k);
      const found = [];
      for (const row of rows) {
        const position = Number(row.rowid) - 1;
        const t = epoch + position;
        const { entries } = await post(state.tenant, "/v1/logs/query", { min_t: t, max_t: t, limit: 2 });
        if (entries.length !== 1) throw new Error("index reference did not resolve uniquely");
        found.push(result(state, position, entries[0], -Number(row.rank)));
      }
      return found;
    },
    async teardown(state: State) { state.index?.close(); },
  };
}

const rows = await runEvaluation({
  benchmark: "longmemeval", questions: loadLongMemEval(dataset),
  adapters: [grepAdapter, bm25Adapter, pikatel(false), pikatel(true)], k: 5,
  outDir: output, datasetFiles: [dataset], config: { pikatelSha256: binarySha, adapterSha256: adapterSha, logIndex: mode },
});
if (rows.some((r: { status: string }) => r.status !== "ok")) process.exitCode = 1;
