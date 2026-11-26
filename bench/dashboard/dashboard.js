"use strict";
let data = JSON.parse(document.querySelector("#history").textContent);
const $ = (selector) => document.querySelector(selector);
const repo = "https://github.com/wjordan/pikatel";
const metrics = [
  ["density", "Stored fraction", "stored / raw"],
  ["live_density", "Live stored fraction", "stored / raw during ingest"],
  ["peak_rss", "Peak resident memory", "MiB"],
  ["ingest_cpu", "Ingest CPU", "per raw GB"],
  ["write_requests", "Write requests", "requests per raw GB"],
  ["write_bytes", "Object-store write traffic", "written / raw"],
  ["cold_time", "Cold start + query", "ms from process spawn"],
  ["read_requests", "Object-store read requests", "requests / cold query"],
  ["read_rounds", "Object-store read rounds", "rounds including transfer time"],
  ["read_bytes", "Object-store read traffic", "read / raw"],
  ["query_time", "Warm query time", "ms · 3 queries"],
  ["query_cpu", "Warm query CPU", "· 3 queries"],
  ["coverage", "Failing API cases", "cases"],
];
const signals = ["logs", "logs-paced", "metrics", "traces", "coverage"];
const colors = [
  "var(--blue)",
  "var(--teal)",
  "var(--orange)",
  "#935fa7",
  "#836c32",
];
const hidden = new Set();
let signal = "logs",
  runs = [],
  corpora = [],
  query = "",
  expanded = null;
const uid = (run) => run.id + "-" + run.attempt;
const timestamp = (run) => (run.time || "").replace("T", " ").replace("Z", "");
const format = new Intl.NumberFormat("en", { maximumSignificantDigits: 3 });
const compact = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumSignificantDigits: 3,
});
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function link(text, url) {
  const a = el("a", text);
  a.href = url;
  return a;
}
function choices(select, pairs, preferred = select.value) {
  select.replaceChildren(
    ...pairs.map(([value, label]) => new Option(label, value)),
  );
  if (pairs.some(([value]) => value === preferred)) select.value = preferred;
}
function svgNode(parent, tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  parent.append(node);
  return node;
}
function nameOf(corpus) {
  return signal === "coverage" ? "API cases" : corpus;
}
function color(corpus) {
  return colors[corpora.indexOf(corpus) % colors.length];
}
function marker(corpus) {
  const dot = el("span", null, "dot");
  dot.style.setProperty("--series", color(corpus));
  return dot;
}
function isQuery(id) {
  return id.startsWith("read_") || id.startsWith("query_") || id === "cold_time";
}
function area(id) {
  return id === "coverage" ? id : id + "." + signal;
}
function value(run, side, metric, corpus) {
  if (metric.cpu && run.unit !== metric.cpu) return null;
  const item = isQuery(metric.id) ? corpus + ":" + query : corpus;
  const raw = run[side][area(metric.id)]?.[item];
  if (raw == null) return null;
  if (metric.id === "peak_rss") return raw / (1024 * 1024);
  if (metric.id.endsWith("_time")) return raw * 1000;
  if (metric.id === "query_cpu" && metric.cpu === "cpu_s") return raw * 1000;
  return raw;
}
function plotted(run, metric, corpus) {
  const after = value(run, "after", metric, corpus);
  if ($("#mode").value === "value" || after == null) return after;
  const before = value(run, "before", metric, corpus);
  if (before == null) return null;
  if (before === after) return 0;
  return before ? 100 * (after / before - 1) : null;
}
function subtitle(metric) {
  return $("#mode").value === "change"
    ? "% change vs baseline"
    : metric.unit;
}
function change(before, after) {
  if (before == null || after == null) return "—";
  if (before === after) return "0%";
  if (!before) return "from zero";
  const d = (after / before - 1) * 100;
  if (Math.abs(d) < 0.01) return "<0.01% " + (d > 0 ? "up" : "down");
  return (d > 0 ? "+" : "") + format.format(d) + "%";
}
function measure(n) {
  return n == null ? "—" : format.format(n);
}
const drawn = new Map();
const resize = new ResizeObserver((entries) => {
  for (const { target } of entries)
    if (drawn.has(target)) draw(target, drawn.get(target));
});
function plot(parent, metric) {
  const svg = svgNode(parent, "svg", {
    class: "plot",
    role: "img",
    "aria-label":
      metric.name + " by benchmark run. Open chart for exact values.",
  });
  drawn.set(svg, metric);
  resize.observe(svg);
}
function forgetPlots(parent) {
  for (const svg of parent.querySelectorAll(".plot")) {
    resize.unobserve(svg);
    drawn.delete(svg);
  }
}
function draw(svg, metric) {
  svg.replaceChildren();
  const w = svg.clientWidth,
    h = svg.clientHeight;
  if (!w || !h) return;
  const left = 42,
    right = w - 9,
    top = 12,
    bottom = h - 22;
  const visible = corpora.filter((c) => !hidden.has(c));
  let max = 0,
    min = 0,
    hasData = false;
  for (const c of visible)
    for (const r of runs) {
      const v = plotted(r, metric, c);
      if (v != null) {
        max = Math.max(max, v);
        min = Math.min(min, v);
        hasData = true;
      }
    }
  if (!hasData) {
    const readout = svg.nextElementSibling;
    if (readout?.matches(".plot-readout")) readout.remove();
    svg.onpointermove = svg.onpointerleave = svg.onpointerdown = svg.onpointercancel = null;
    svg.onfocus = svg.onblur = svg.onkeydown = null;
    svg.removeAttribute("tabindex");
    svgNode(svg, "text", { x: left, y: h / 2 }, "No measurements");
    return;
  }
  const step = 10 ** Math.floor(Math.log10(Math.max(max, -min) || 1));
  const relative = $("#mode").value === "change";
  const ceiling = Math.ceil((max || (min < 0 ? 0 : 1)) / step) * step;
  const bound = relative
    ? Math.max(ceiling, Math.ceil(-min / step) * step)
    : ceiling;
  const low = relative ? -bound : 0;
  const x = (i) =>
    runs.length === 1
      ? (right + left) / 2
      : left + (i * (right - left)) / (runs.length - 1);
  const y = (v) => bottom - ((v - low) / (bound - low)) * (bottom - top);
  for (const tick of [low, (low + bound) / 2, bound]) {
    svgNode(svg, "line", {
      x1: left,
      x2: right,
      y1: y(tick),
      y2: y(tick),
      class: relative && tick === 0 ? "baseline" : "guide",
    });
    svgNode(
      svg,
      "text",
      { x: left - 6, y: y(tick) + 3, "text-anchor": "end" },
      compact.format(tick),
    );
  }
  for (const c of visible) {
    let path = "",
      move = true;
    const dots = [];
    runs.forEach((r, i) => {
      const v = plotted(r, metric, c);
      if (v == null) {
        move = true;
        return;
      }
      path += (move ? "M" : "L") + x(i) + " " + y(v) + " ";
      // Isolated observations stay visible on long histories with missing data.
      if (runs.length <= 20 || move || i === runs.length - 1)
        dots.push([x(i), y(v)]);
      move = false;
    });
    svgNode(svg, "path", { d: path, class: "line", stroke: color(c) });
    for (const [cx, cy] of dots)
      svgNode(svg, "circle", { cx, cy, r: 2.6, fill: color(c) });
  }
  const ticks = runs.length === 1 ? [0] : [0, runs.length - 1];
  for (const i of ticks)
    svgNode(
      svg,
      "text",
      {
        x: x(i),
        y: h - 5,
        "text-anchor": runs.length === 1 ? "middle" : i ? "end" : "start",
      },
      runs[i].commit.slice(0, 7),
    );
  const cursor = svgNode(svg, "line", {
    y1: top,
    y2: bottom,
    class: "cursor",
    visibility: "hidden",
  });
  inspectPlot(svg, cursor, runs.length, left, right, x, (i) => {
    const run = runs[i];
    const rows = visible.map((corpus) => {
      const after = value(run, "after", metric, corpus);
      const before = value(run, "before", metric, corpus);
      return [color(corpus), nameOf(corpus), `${measure(after)} (${change(before, after)})`];
    });
    return { title: `${run.commit.slice(0, 8)} · ${timestamp(run)} UTC`, rows };
  });
}
function openChart(metric) {
  expanded = metric;
  const panel = $("#detail-content");
  forgetPlots(panel);
  panel.replaceChildren();
  $("#detail-title").textContent = metric.name;
  panel.append(
    el(
      "p",
      subtitle(metric),
      "secondary",
    ),
  );
  plot(panel, metric);
  const wrap = el("div", null, "table-wrap"),
    table = el("table");
  const tr = table.createTHead().insertRow();
  for (const text of [
    "CI run · UTC",
    "Corpus",
    "Baseline",
    "Measured",
    "Change",
  ])
    tr.append(el("th", text));
  const body = table.createTBody();
  for (const r of [...runs].reverse())
    for (const c of corpora.filter((c) => !hidden.has(c))) {
      const row = body.insertRow(),
        a = value(r, "before", metric, c),
        b = value(r, "after", metric, c);
      row
        .insertCell()
        .append(
          link(
            timestamp(r) + " · " + r.commit.slice(0, 7),
            repo + "/actions/runs/" + r.id + "/attempts/" + r.attempt,
          ),
        );
      for (const text of [nameOf(c), measure(a), measure(b), change(a, b)])
        row.insertCell().textContent = text;
    }
  wrap.append(table);
  panel.append(wrap);
  if (!$("#detail").open) $("#detail").showModal();
}
function chart(grid, metric) {
  const card = el("article", null, "card"),
    head = el("header"),
    title = el("div");
  title.append(el("h3", metric.name), el("small", subtitle(metric)));
  const button = el("button", "↗", "expand");
  button.setAttribute("aria-label", "Open " + metric.name + " chart");
  button.title = "Expand chart and inspect runs";
  button.onclick = () => openChart(metric);
  head.append(title, button);
  card.append(head);
  grid.append(card);
  plot(card, metric);
}
function report() {
  const r = runs.find((r) => uid(r) === $("#report-run").value);
  if (!r) return;
  const links = $("#run-links");
  links.replaceChildren(
    link(r.commit.slice(0, 8), repo + "/commit/" + r.commit),
    " · ",
    link(
      "CI attempt " + r.attempt,
      repo + "/actions/runs/" + r.id + "/attempts/" + r.attempt,
    ),
    " · " + r.verdict + (r.seeded ? " · additional seed " + r.seeded : ""),
  );
  if (r.base)
    links.append(
      " · baseline ",
      link(r.base.slice(0, 8), repo + "/commit/" + r.base),
    );
  $("#report").textContent = [
    ...r.failed.map((f) => "Incorrect: " + f),
    r.comparison || "Comparison unavailable.",
  ].join("\n");
}
function render() {
  const branch = $("#branch"),
    branches = [...new Set(data.runs.map((r) => r.branch))].sort();
  choices(
    branch,
    [
      ["*", "All branches"],
      ...branches.map((b) => [b || ":unknown", b || "Unrecorded"]),
    ],
    branch.value || "*",
  );
  const filtered = data.runs.filter(
    (r) => branch.value === "*" || (r.branch || ":unknown") === branch.value,
  );
  runs = filtered.slice(-Number($("#window").value));
  const latest = runs.filter((r) => r.time).at(-1);
  $("#last-measured").textContent = latest
    ? `Last measured ${timestamp(latest)} UTC`
    : "";
  const areas = new Map();
  for (const r of runs)
    for (const side of ["before", "after"])
      for (const [key, items] of Object.entries(r[side])) {
        if (!areas.has(key)) areas.set(key, new Set());
        for (const item of Object.keys(items)) areas.get(key).add(item);
      }
  const available = signals.filter((s) =>
    Array.from(areas.keys()).some((k) => (k.split(".")[1] || k) === s),
  );
  if (!available.includes(signal)) signal = available[0];
  $("#signals").replaceChildren(
    ...available.map((s) => {
      const b = el("button", s);
      b.setAttribute("aria-pressed", s === signal);
      b.onclick = () => {
        signal = s;
        hidden.clear();
        render();
      };
      return b;
    }),
  );
  const names = new Set(),
    queries = new Set();
  for (const [key, items] of areas)
    if ((key.split(".")[1] || key) === signal)
      for (const item of items) {
        const [c, q] = item.split(":");
        names.add(c);
        if (q) queries.add(q);
      }
  corpora = [...names].sort();
  $("#legend").replaceChildren(
    ...corpora.map((c) => {
      const b = el("button");
      b.append(marker(c), nameOf(c));
      b.setAttribute("aria-pressed", !hidden.has(c));
      b.onclick = () => {
        if (hidden.has(c)) hidden.delete(c);
        else hidden.add(c);
        render();
      };
      return b;
    }),
  );
  $("#warning").textContent = data.errors.join("\n");
  $("#empty").hidden = !!corpora.length;
  const groups = $("#groups");
  forgetPlots(groups);
  groups.replaceChildren();
  for (const group of ["Storage and ingest", "Queries", "API coverage"]) {
    const list = metrics.filter(
      ([id]) =>
        areas.has(area(id)) &&
        (id === "coverage"
          ? "API coverage"
          : isQuery(id)
            ? "Queries"
            : "Storage and ingest") === group &&
        (id === "coverage") === (signal === "coverage"),
    );
    if (!list.length) continue;
    const head = el("div", null, "section-head");
    head.append(el("h2", group));
    if (group === "Queries") {
      const label = el("label", "Query "),
        select = el("select");
      select.setAttribute("aria-label", "Query");
      choices(
        select,
        [...queries].sort().map((q) => [q, q]),
        query,
      );
      query = select.value;
      select.onchange = () => {
        query = select.value;
        render();
      };
      label.append(select);
      head.append(label);
    }
    const grid = el("div", null, "grid");
    groups.append(head, grid);
    for (const [id, name, unit] of list) {
      const units = id.endsWith("_cpu")
        ? [
            ...new Set(
              runs
                .filter((r) => r.before[area(id)] || r.after[area(id)])
                .map((r) => r.unit),
            ),
          ]
        : [null];
      for (const cpu of units) {
        const prefix =
          cpu === "cpu_s" ? (id === "query_cpu" ? "ms" : "CPU s") : cpu;
        chart(grid, {
          id,
          name,
          unit: prefix ? prefix + " " + unit : unit,
          cpu,
        });
      }
    }
  }
  const select = $("#report-run");
  choices(
    select,
    [...runs]
      .reverse()
      .map((r) => [
        uid(r),
        r.commit.slice(0, 8) + " · " + timestamp(r) + " UTC",
      ]),
  );
  $("#run-details").hidden = !runs.length;
  report();
  if (expanded && $("#detail").open) openChart(expanded);
}
$("#branch").onchange = () => {
  hidden.clear();
  render();
};
$("#window").onchange = render;
$("#mode").onchange = render;
$("#report-run").onchange = report;
$("#close").onclick = () => $("#detail").close();
$("#detail").onclose = () => {
  expanded = null;
  forgetPlots($("#detail-content"));
};
// A single run's report stands alone; the served site links its other pages.
for (const a of document.querySelectorAll(".site")) a.hidden = !data.engines;
if (data.runs.length === 1) {
  $("#mode").value = "change";
  $("#run-details details").open = true;
}
render();
if (location.protocol.startsWith("http"))
  setInterval(async () => {
    try {
      const response = await fetch(location.href, { cache: "no-store" });
      if (!response.ok) throw Error();
      const doc = new DOMParser().parseFromString(
        await response.text(),
        "text/html",
      );
      const next = JSON.parse(doc.querySelector("#history").textContent);
      if (JSON.stringify(data) !== JSON.stringify(next)) {
        data = next;
        render();
      }
      $("#warning").textContent = data.errors.join("\n");
    } catch {
      $("#warning").textContent = "Refresh failed. Check the dashboard server.";
    }
  }, 60000);
