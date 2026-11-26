"use strict";
const data = JSON.parse(document.querySelector("#overview-data").textContent);
const engines = Object.fromEntries(data.engines.map((e) => [e.name, e]));
function svg(parent, tag, attrs, text) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  parent.append(n);
  return n;
}
function fmtTrend(v, card) {
  if (card.id === "size") return (v * 100).toFixed(1) + "%";
  if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString("en-US") + (card.unit ? " " + card.unit : "");
  const s = v ? String(Number(v.toPrecision(3))) : "0";
  return card.unit ? `${s} ${card.unit}` : s;
}
function numAxis(v, card) {
  if (card.id === "size") return Math.round(v * 100) + "%";
  if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString("en-US");
  return v ? String(Number(v.toPrecision(3))) : "0";
}
function ceiling(v) {
  const unit = 10 ** Math.floor(Math.log10(v));
  return unit * [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((m) => m * unit >= v * 0.9999);
}
function trend(box, signal, card) {
  if (!box) return;
  const rollup = signal.rollup;
  const n = rollup.x.length;
  const valid = (v) => v != null && (!card.axis || v > 0);
  const all = Object.values(card.series).flat().filter(valid);
  box.replaceChildren();
  if (n < 2 || !all.length) return;
  const w = box.clientWidth;
  if (!w) return;
  const h = 112, right = 8, top = 8, bottom = 18;
  const max = ceiling(Math.max(...all) || 1);
  const [lo, hi] = card.axis ?? [0, max];
  const left = Math.max(36, numAxis(card.axis ? 10 ** hi : hi, card).length * 6 + 10);
  const x = (i) => left + ((w - left - right) * i) / (n - 1);
  const y = (v) => top + ((h - top - bottom) * (hi - (card.axis ? Math.log10(v) : v))) / (hi - lo);
  const plot = svg(box, "svg", { class: "plot compact-plot", viewBox: `0 0 ${w} ${h}`, role: "img" });
  plot.setAttribute("aria-label", `${signal.id} ${card.title} over ${n} commits`);
  const ticks = card.axis ? [10 ** lo, 10 ** hi] : [0, max / 2, max];
  for (const tick of ticks) {
    svg(plot, "line", { class: "guide", x1: left, x2: w - right, y1: y(tick), y2: y(tick) });
    svg(plot, "text", { x: left - 6, y: y(tick) + 3, "text-anchor": "end" }, numAxis(tick, card));
  }
  svg(plot, "text", { x: left, y: h - 4 }, rollup.x[0].date);
  svg(plot, "text", { x: w - right, y: h - 4, "text-anchor": "end" }, rollup.x[n - 1].date);
  const cursor = svg(plot, "line", { class: "cursor", y1: top, y2: h - bottom, visibility: "hidden" });
  // pikatel is drawn last, on top
  for (const engine of Object.keys(card.series).reverse()) {
    const values = card.series[engine];
    let path = "", pen = false, last = -1;
    values.forEach((v, i) => {
      if (!valid(v)) return (pen = false);
      path += `${pen ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
      pen = true;
      last = i;
    });
    if (last < 0) continue;
    const colour = `var(--e${engines[engine].slot})`;
    svg(plot, "path", { class: rollup.local.includes(engine) ? "line disk" : "line", d: path, style: `stroke:${colour}` });
    svg(plot, "circle", { class: "dot-ring", cx: x(last), cy: y(values[last]), r: 3, style: `fill:${colour}` });
  }
  inspectPlot(plot, cursor, n, left, w - right, x, (i) => {
    const p = rollup.x[i];
    const rows = Object.entries(card.series)
      .filter(([, values]) => valid(values[i]))
      .sort((a, b) => a[1][i] - b[1][i])
      .map(([engine, values]) => [
        `var(--e${engines[engine].slot})`,
        engines[engine].label,
        fmtTrend(values[i], card),
      ]);
    return { title: `${p.commit.slice(0, 7)} · ${p.date}`, rows };
  });
}
function draw() {
  for (const signal of data.signals)
    for (const card of signal.rollup.cards) {
      const box = document.querySelector(`#${signal.id} [data-card="${card.id}"] .trend`);
      trend(box, signal, card);
    }
}
window.redrawTrends = draw;
let width = innerWidth;
addEventListener("resize", () => {
  if (innerWidth !== width) (width = innerWidth), draw();
});
draw();
