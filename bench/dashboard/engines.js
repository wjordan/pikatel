"use strict";
const data = JSON.parse(document.querySelector("#engines-data").textContent);
const $ = (s) => document.querySelector(s);
const metrics = Object.fromEntries(data.metrics.map((m) => [m.id, m]));
const STATUS = {
  failed: "✕ run failed",
  void: "✕ failed check",
  memory: "✕ over memory limit",
  unsupported: "— cannot express",
  missing: "· not run",
  "n/a": "n/a · local disk",
  mismatch: "· different corpus",
  unmeasured: "· incomplete measurement",
};
const drawn = new Set();
const hidden = new Set(
  (new URLSearchParams(location.search).get("hide") || "").split(",").filter(Boolean),
);
function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function svg(parent, tag, attrs, text) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  parent.append(n);
  return n;
}
function num(v) {
  if (v == null) return "—";
  if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString("en-US");
  return v ? String(Number(v.toPrecision(3))) : "0";
}
const isNum = (v) => typeof v === "number";
const show = (v, m) => (isNum(v) ? num(v * m.scale) : STATUS[v] || v);
const slot = (engine) => data.engines[engine].slot;
function swatch(n) {
  const i = el("i", null, "sw");
  i.style.setProperty("--c", `var(--e${n})`);
  return i;
}
function label(key) {
  const it = data.items[key];
  return it.bench.split("/")[1] + (it.query ? " · " + it.query : "");
}
// Engine filters: the URL query lists hidden engines; rows anywhere carry data-engine.
function applyFilters() {
  $("#hide").textContent = [...hidden]
    .map((e) => `[data-engine="${CSS.escape(e)}"]`)
    .join(",") + (hidden.size ? "{display:none}" : "");
  for (const b of $("#filters").children)
    b.setAttribute("aria-pressed", b.dataset.e ? !hidden.has(b.dataset.e) : !hidden.size);
  const url = new URL(location);
  if (hidden.size) url.searchParams.set("hide", [...hidden].join(","));
  else url.searchParams.delete("hide");
  history.replaceState(null, "", url);
  redraw();
}
function filters() {
  document.head.append(Object.assign(el("style"), { id: "hide" }));
  if (!Object.keys(data.engines).length) return;
  const all = el("button", "all");
  all.onclick = () => (hidden.clear(), applyFilters());
  $("#filters").append(all);
  for (const e of Object.keys(data.engines)) {
    const b = el("button");
    b.dataset.e = e;
    b.append(swatch(slot(e)), e);
    b.onclick = () => (hidden.has(e) ? hidden.delete(e) : hidden.add(e), applyFilters());
    $("#filters").append(b);
  }
}
// Open groups live in the fragment: #logs-cold_time,metrics-density; a drill-down is #item=<key>.
function saveFragment(item) {
  const parts = [...document.querySelectorAll("details[open][id]")].map((d) => d.id);
  if (item) parts.push("item=" + encodeURIComponent(item));
  history.replaceState(null, "", parts.length ? "#" + parts.join(",") : location.pathname + location.search);
}
function selectSignal(sig) {
  for (const b of document.querySelectorAll("[data-sig-tab]"))
    b.setAttribute("aria-pressed", String(b.dataset.sigTab === sig));
  for (const p of document.querySelectorAll("[data-sig-panel]"))
    p.hidden = p.dataset.sigPanel !== sig;
}
function loadFragment() {
  const parts = decodeURIComponent(location.hash.slice(1)).split(",").filter(Boolean);
  for (const p of parts) {
    if (p.startsWith("item=")) openItem(p.slice(5));
    else {
      const target = document.getElementById(p);
      const panel = target?.closest("[data-sig-panel]");
      if (panel) selectSignal(panel.dataset.sigPanel);
      if (target?.closest("[data-extra]")?.hidden) toggleExtra(true);
      if (target?.tagName === "DETAILS") target.open = true;
    }
  }
  const first = parts.find((p) => !p.startsWith("item="));
  if (first) document.getElementById(first)?.scrollIntoView();
}
function toggleExtra(force) {
  const btn = $("#more-metrics");
  if (!btn) return;
  const show = force !== undefined ? force : btn.getAttribute("aria-pressed") !== "true";
  btn.setAttribute("aria-pressed", String(show));
  for (const card of document.querySelectorAll("[data-extra]")) card.hidden = !show;
}
function visible(signal) {
  return data.signals[signal].engines.filter((e) => !hidden.has(e));
}
// One bar chart for overall means and individual tests. A row is {name, slot, value (display
// units) or a labelled gap [text, class], label, hero, hollow}.
function bars(caption, rows) {
  const fig = el("figure", null, "mini");
  if (caption) fig.append(caption);
  const nums = rows.map((r) => r.value).filter(isNum);
  const max = Math.max(...nums, 0);
  const pos = nums.filter((v) => v > 0);
  const lo = pos.length ? 10 ** Math.floor(Math.log10(Math.min(...pos)) - 0.0001) : 1;
  const log = $("#scale").value === "log" && max > lo;
  const width = (v) =>
    !max ? 0 : log ? (v <= 0 ? 0 : (100 * Math.log(v / lo)) / Math.log(max / lo)) : (100 * v) / max;
  for (const r of rows) {
    const row = el("div", null, "row" + (r.hero ? " hero" : ""));
    const who = el("span", null, "who");
    who.append(swatch(r.slot), r.name);
    const track = el("span", null, "track");
    if (isNum(r.value)) {
      const bar = el("b", null, r.hollow ? "hollow" : "");
      bar.style.width = Math.max(width(r.value), 0.5) + "%";
      bar.style.setProperty("--c", `var(--e${r.slot})`);
      track.append(bar);
    } else {
      track.append(el("em", ...r.gap));
    }
    row.append(who, track, el("span", r.label, "val"));
    fig.append(row);
  }
  return fig;
}
function chart(key, m) {
  const it = data.items[key];
  const cap = el("figcaption");
  const open = el("button", label(key), "item-link");
  open.onclick = () => openItem(key, m.id);
  cap.append(open, el("small", m.unit, "muted"));
  const rows = visible(it.signal).filter((e) => it.cells[e][m.id] !== "n/a").map((e) => {
    const v = it.cells[e][m.id], other = it.cells[e].other_host && m.timed;
    return {
      name: e, slot: slot(e), hero: e === data.hero, hollow: other,
      value: isNum(v) ? v * m.scale : null, gap: [STATUS[v] || v, ["failed", "void", "memory"].includes(v) ? "bad" : "muted"],
      label: isNum(v) ? show(v, m) + (other ? " · other host" : "") : "",
    };
  });
  return bars(cap, rows);
}
function drawOverall(id, group) {
  const metric = metrics[group.metric];
  const view = group.views[group.eligible.filter((e) => !hidden.has(e)).join(",")];
  const row = (engine) => ({ name: engine, slot: slot(engine), hero: engine === data.hero });
  const rows = view.rows.map((r) => ({
    ...row(r.engine), value: r.value * metric.scale, label: show(r.value, metric),
  }));
  const missing = view.total && !view.shared ? "No shared checked tests" : "No checked result";
  const excluded = { ...group.excluded, ...Object.fromEntries(view.unranked.map((e) => [e, missing])) };
  for (const [e, reason] of Object.entries(excluded)) {
    if (!hidden.has(e)) rows.push({ ...row(e), gap: [reason, "muted"], label: "" });
  }
  const target = document.getElementById(id).closest(".metric-group").querySelector(".overall-chart");
  target.replaceChildren(rows.length ? bars(null, rows) : el("p", "No engines selected", "secondary"));
  const count = document.getElementById(id + "-info").querySelector(".shared-tests");
  count.textContent = view.shared
    ? `Arithmetic mean over ${view.shared} of ${view.total} tests. Every bar uses the same checked tests.`
    : "No checked tests in common for the selected engines.";
}
function draw(details) {
  const g = data.groups[details.id];
  const charts = g.items.map((key) => chart(key, metrics[g.metric]));
  details.querySelector(".charts").replaceChildren(...charts);
  drawn.add(details.id);
}
function redraw() {
  for (const [id, group] of Object.entries(data.groups)) drawOverall(id, group);
  for (const id of drawn) {
    const d = document.getElementById(id);
    if (d.open) draw(d);
    else drawn.delete(id);
  }
  if ($("#detail").open) openItem(current.key, current.metric);
}
// Drill-down: every recorded metric, check and config for one item across engines.
let current = {};
function table(head, rows) {
  const wrap = el("div", null, "table-wrap");
  const t = el("table");
  const tr = t.createTHead().insertRow();
  for (const h of head) tr.append(el("th", h));
  const body = t.createTBody();
  for (const r of rows) {
    const row = body.insertRow();
    for (const c of r) row.insertCell().append(c ?? "—");
  }
  wrap.append(t);
  return wrap;
}
function trend(panel, key, m) {
  const series = data.trend[key]?.[m.id];
  if (!series) return;
  panel.append(el("h3", `${data.hero} over runs · ${m.title} · ${m.unit}`));
  const it = data.items[key];
  const refs = visible(it.signal)
    .filter((e) => e !== data.hero && isNum(it.cells[e][m.id]) && !(m.timed && it.cells[e].other_host))
    .map((e) => [e, it.cells[e][m.id] * m.scale]);
  const s = svg(panel, "svg", { class: "plot trend", role: "img", "aria-label": `${m.title} by ${data.hero} run` });
  const w = s.clientWidth || 600, h = s.clientHeight || 200, left = 52, right = w - 12, top = 10, bottom = h - 22;
  const ys = series.map((p) => p[2] * m.scale);
  const max = Math.max(...ys, ...refs.map((r) => r[1])) * 1.08 || 1;
  const x = (i) => left + (series.length > 1 ? (i * (right - left)) / (series.length - 1) : 0);
  const y = (v) => bottom - (v / max) * (bottom - top);
  const hero = `var(--e${slot(data.hero)})`;
  for (const t of [0, max / 2, max]) {
    svg(s, "line", { x1: left, x2: right, y1: y(t), y2: y(t), class: "guide" });
    svg(s, "text", { x: left - 6, y: y(t) + 3, "text-anchor": "end" }, num(t));
  }
  for (const [e, v] of refs) {
    svg(s, "line", { x1: left, x2: right, y1: y(v), y2: y(v), class: "ref", stroke: `var(--e${slot(e)})` });
    svg(s, "text", { x: right, y: y(v) - 4, "text-anchor": "end" }, `${e} ${num(v)}`);
  }
  svg(s, "path", { d: ys.map((v, i) => (i ? "L" : "M") + x(i) + " " + y(v)).join(" "), class: "line", stroke: hero });
  ys.forEach((v, i) => svg(s, "circle", { cx: x(i), cy: y(v), r: 4, fill: hero, class: "dot-ring" }));
  svg(s, "text", { x: left, y: h - 5 }, series[0][0]);
  svg(s, "text", { x: right, y: h - 5, "text-anchor": "end" }, series.at(-1)[0]);
  const cursor = svg(s, "line", { y1: top, y2: bottom, class: "cursor", visibility: "hidden" });
  inspectPlot(s, cursor, series.length, left, right, x, (i) => ({
    title: `${series[i][0]} · ${series[i][1]}`,
    rows: [[hero, data.hero, `${num(ys[i])} ${m.unit}`]],
  }));
}
function openItem(key, metricId) {
  const it = data.items[key];
  if (!it) return;
  const applicable = data.metrics.filter((m) => m.query === !!it.query);
  const m = metrics[metricId] || applicable[0];
  current = { key, metric: m.id };
  const panel = $("#detail-content");
  $("#detail-title").textContent = it.bench + (it.query ? " · " + it.query : "");
  const engines = visible(it.signal);
  panel.replaceChildren();
  if (!$("#detail").open) $("#detail").showModal(); // open first: the trend sizes itself to the dialog
  if (data.trend[key]) {
    const pick = el("select");
    for (const a of applicable.filter((a) => data.trend[key][a.id])) pick.append(new Option(a.title, a.id));
    pick.value = data.trend[key][m.id] ? m.id : pick.options[0].value;
    pick.onchange = () => openItem(key, pick.value);
    const l = el("label", "Trend ");
    l.append(pick);
    panel.append(l);
    trend(panel, key, metrics[pick.value]);
  }
  panel.append(el("h3", "Compared values"));
  panel.append(
    table(
      ["Metric", ...engines],
      applicable.map((a) => {
        return [
          `${a.title} (${a.unit})`,
          ...engines.map((e) => {
            const v = it.cells[e][a.id];
            return show(v, a) + (isNum(v) && it.cells[e].other_host && a.timed ? " · other host" : "");
          }),
        ];
      }),
    ),
  );
  const phases = it.query ? [`query.${it.query}.cold`, `query.${it.query}.warm`] : ["ingest", "fresh", "settle", "verify"];
  const recs = Object.fromEntries(engines.map((e) => [e, data.records[e]?.[it.bench]]));
  for (const p of phases) {
    const fields = new Set();
    for (const e of engines) for (const k of Object.keys(recs[e]?.phases[p] || {})) fields.add(k);
    for (const k of ["checks", "detail"]) fields.delete(k);
    if (!fields.size) continue;
    panel.append(el("h3", "Recorded · " + p));
    panel.append(
      table(
        ["Field", ...engines],
        [...fields].sort().map((f) => [f, ...engines.map((e) => {
          const v = recs[e]?.phases[p]?.[f];
          return v == null ? "—" : isNum(v) ? num(v) : String(v);
        })]),
      ),
    );
    const checks = el("ul", null, "checks");
    for (const e of engines)
      for (const c of recs[e]?.phases[p]?.checks || [])
        checks.append(el("li", `${e} · ${c.ok ? "✓" : "✕"} ${c.name}: ${c.detail || ""}`, c.ok ? "" : "bad"));
    for (const e of engines) if (recs[e]?.phases[p]?.detail) checks.append(el("li", `${e} · ${recs[e].phases[p].detail}`, "muted"));
    panel.append(checks);
  }
  panel.append(el("h3", "Engines"));
  panel.append(
    table(
      ["Engine", "Version", "Run", "Seed", "Host", "Data", "Flags"],
      engines.map((e) => {
        const info = data.engines[e], r = recs[e];
        return [e, r?.version ?? "—", r?.run, r?.seed, `${r?.host.cpu ?? "—"} · ${r?.host.cores ?? ""}`,
          r && (r.object_store ? "object store" : "local disk"), info.flags.join(" ")];
      }),
    ),
  );
  saveFragment(key);
}
filters();
for (const d of document.querySelectorAll("details[data-group]"))
  d.addEventListener("toggle", () => {
    if (d.open && !drawn.has(d.id)) draw(d);
    saveFragment($("#detail").open ? current.key : null);
  });
for (const b of document.querySelectorAll("[data-sig-tab]"))
  b.addEventListener("click", () => selectSignal(b.dataset.sigTab));
if ($("#more-metrics")) $("#more-metrics").onclick = () => toggleExtra();
$("#expand").onclick = () => document.querySelectorAll(".sig-panel:not([hidden]) details:not(.about)").forEach((d) => (d.open = true));
$("#collapse").onclick = () => document.querySelectorAll("main details").forEach((d) => (d.open = false));
$("#scale").onchange = redraw;
$("#close").onclick = () => $("#detail").close();
$("#detail").onclose = () => saveFragment();
applyFilters();
loadFragment();
addEventListener("hashchange", loadFragment);
