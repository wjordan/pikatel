"""Published numbers rendered from committed records (see SPEC.md, Published numbers)."""
import ast
import json
import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTRY = REPO / "bench" / "claims.toml"
RECORDS = REPO / "bench" / "claims.jsonl"
SPAN = re.compile(r"<!--(claim|table) ([\w.-]+)-->(.*?)<!--/\1-->", re.S)
NAME = re.compile(r"[A-Za-z_][\w-]*(?:\.[\w-]+)+")
FIELD = re.compile(r"\{([^{}|]+)(?:\|([^{}]*))?\}")
ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Subscript, ast.Name, ast.Load,
           ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub)


def variables(record):
    """Flat names an expression may use: `<phase>.<metric>` and `corpus.<fact>`."""
    out = {f"corpus.{k}": v for k, v in record["corpus"].items() if isinstance(v, (int, float))}
    for phase, metrics in record["phases"].items():
        if metrics["status"] == "ok":
            out.update({f"{phase}.{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
    return out


def evaluate(expression, names):
    """Arithmetic over dotted names; nothing else is evaluated."""
    tree = ast.parse(NAME.sub(lambda m: f"v[{m[0]!r}]", expression), mode="eval")
    if not all(isinstance(node, ALLOWED) for node in ast.walk(tree)):
        raise ValueError(f"unsupported expression: {expression}")
    return eval(compile(tree, "<claim>", "eval"), {"__builtins__": {}}, {"v": names})


def load_registry(path=REGISTRY):
    return tomllib.loads(Path(path).read_text())


def committed():
    """{benchmark: record} from claims.jsonl."""
    lines = RECORDS.read_text().splitlines() if RECORDS.exists() else []
    return {r["benchmark"]: r for r in map(json.loads, lines)}


def fill(text, records, benchmark):
    """Replaces each `{expression}` or `{expression|format spec}` with its value."""
    if benchmark not in records:
        raise KeyError(f"no record for {benchmark}")
    names = variables(records[benchmark])

    def value(match):
        try:
            return format(evaluate(match[1], names), match[2] or ",.0f")
        except KeyError as missing:
            raise KeyError(f"{benchmark} has no usable {missing}") from None
    return FIELD.sub(value, text)


def render(registry, records):
    """{("claim"|"table", id): text} for every registry entry."""
    out = {}
    for benchmark, entries in registry.get("claim", {}).items():
        for name, text in entries.items():
            out["claim", name] = fill(text, records, benchmark)
    for name, table in registry.get("table", {}).items():
        align = table.get("align", "l" * len(table["header"]))
        lines = ["| " + " | ".join(table["header"]) + " |",
                 "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|"]
        lines += ["| " + " | ".join(fill(c, records, table["benchmark"]) for c in row) + " |" for row in table["rows"]]
        out["table", name] = "\n" + "\n".join(lines) + "\n"
    return out


def _spans(text):
    """Spans outside fenced code blocks."""
    fenced = [m.span() for m in re.finditer(r"^```.*?^```", text, re.S | re.M)]
    return [m for m in SPAN.finditer(text) if not any(a <= m.start() < b for a, b in fenced)]


def check(registry=None, records=None):
    """Problems as strings; empty when every document shows what the committed records give."""
    registry = registry or load_registry()
    try:
        rendered = render(registry, committed() if records is None else records)
    except KeyError as error:
        return [str(error.args[0])]
    problems = []
    for doc in registry["documents"]:
        for match in _spans((REPO / doc).read_text()):
            key = (match[1], match[2])
            if key not in rendered:
                problems.append(f"{doc}: unknown {match[1]} {match[2]}")
            elif match[3] != rendered[key]:
                shown = match[3].strip().splitlines()[0][:60] if match[3].strip() else ""
                problems.append(f"{doc}: {match[1]} {match[2]} shows {shown!r}, records give {rendered[key].strip()[:60]!r}")
    return problems


def update(run_records, registry=None):
    """Takes the records the claims need from a run and rewrites every span."""
    registry = registry or load_registry()
    needed = set(registry.get("claim", {})) | {t["benchmark"] for t in registry.get("table", {}).values()}
    records = {**committed(), **{r["benchmark"]: r for r in run_records if r["seed"] == 1}}
    records = {b: records[b] for b in sorted(needed) if b in records}
    rendered = render(registry, records)  # fails before anything is written
    RECORDS.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records.values()))
    changed = []
    for doc in registry["documents"]:
        path = REPO / doc
        text = path.read_text()
        spans = {m.span() for m in _spans(text)}

        def rewrite(match):
            key = (match[1], match[2])
            if match.span() not in spans or key not in rendered:
                return match[0]
            return f"<!--{match[1]} {match[2]}-->{rendered[key]}<!--/{match[1]}-->"
        new = SPAN.sub(rewrite, text)
        if new != text:
            path.write_text(new)
            changed.append(doc)
    return changed
