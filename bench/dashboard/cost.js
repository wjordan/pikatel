"use strict";
// Interactive retention switching (0, 1, 3, 6, 12 mo) + exact 80%-boundary outlier fade + signal tabs.
const money = (v) => "$" + (v >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(v >= 10 ? 1 : 2));
const mult = (v, hero) => {
  if (!hero || v == null) return "";
  const r = v / hero;
  if (r <= 1.005) return "1x";
  if (r >= 100) return Math.round(r).toLocaleString("en-US") + "x";
  if (r >= 10) return Math.round(r) + "x";
  return r.toFixed(1) + "x";
};

function updateCostCards(months) {
  for (const button of document.querySelectorAll(".months button"))
    button.setAttribute("aria-pressed", String(+button.dataset.months === months));
  for (const card of document.querySelectorAll(".cost-card")) {
    const kept = card.querySelector(".kept");
    if (kept) {
      const base = kept.dataset.prefix || (kept.classList.contains("stack-title") ? "Stack cost" : "Cost per raw TB");
      kept.textContent = months ? `${base} (${months}-month retention)` : `${base} (ingest only)`;
    }
    const rows = [...card.querySelectorAll(".ov-row")];
    const priced = [];
    let heroTotal = null;
    for (const row of rows) {
      if (row.hasAttribute("data-managed")) {
        const price = row.getAttribute(`data-rate-${months}`);
        row.hidden = price === null;
        if (!row.hidden) priced.push({ row, parts: { rate: +price }, total: +price, hero: false });
        continue;
      }
      if (!row.dataset.storage) continue;
      const parts = { storage: months * +row.dataset.storage, compute: +row.dataset.compute, requests: +row.dataset.requests };
      const sum = parts.storage + parts.compute + parts.requests;
      const isHero = row.classList.contains("hero");
      if (isHero) heroTotal = sum;
      priced.push({ row, parts, total: sum, hero: isHero });
    }
    priced.sort((a, b) => a.total - b.total || (b.hero - a.hero));
    if (!priced.length) continue;
    const pos = priced.map((p) => p.total).filter((v) => v > 0);
    const mid = pos.length >> 1;
    const median = pos.length ? (pos.length % 2 ? pos[mid] : (pos[mid - 1] + pos[mid]) / 2) : 1;
    const nonOut = pos.filter((v) => v <= OUTLIER * median);
    const top = Math.max(...(nonOut.length ? nonOut : pos), 1);
    let hasOver = false;
    for (const { row, parts, total } of priced) {
      const isOver = total > top;
      if (isOver) hasOver = true;
      const stack = row.querySelector(".stack");
      if (stack) stack.classList.toggle("over", isOver);
      for (const piece of row.querySelectorAll(".stack i")) {
        const partVal = parts[piece.dataset.part] || 0;
        if (piece.dataset.part === "rate") {
          piece.style.width = (isOver ? 100 : (CAP_PCT * partVal) / top) + "%";
        } else {
          piece.style.width = ((CAP_PCT * partVal) / top) + "%";
        }
        if (piece.title) piece.title = piece.title.replace(/\$.*/, money(partVal));
      }
      const valEl = row.querySelector(".val");
      const m = heroTotal ? ` <small class="mult">(${mult(total, heroTotal)})</small>` : "";
      valEl.innerHTML = `${money(total)}${m}`;
    }
    const container = card.querySelector(".ov-rows");
    container.classList.toggle("has-over", hasOver);
    container.prepend(...priced.map((p) => p.row));
  }
  // Also update any scorecard summary table cost cells if present
  const table = document.querySelector("[data-score-table]");
  if (table) {
    const hdr = table.querySelector("[data-cost-head]");
    if (hdr) hdr.textContent = months ? `${months}-mo cost / TB` : "Ingest / TB";
    const heroCell = table.querySelector("tr.hero-row [data-cost-cell]");
    const heroCost = heroCell ? (+heroCell.dataset.compute + +heroCell.dataset.requests + months * +heroCell.dataset.storage) : null;
    for (const cell of table.querySelectorAll("[data-cost-cell]")) {
      let val;
      if (cell.hasAttribute("data-managed")) {
        const p = cell.getAttribute(`data-rate-${months}`);
        val = p === null ? null : +p;
      } else {
        val = +cell.dataset.compute + +cell.dataset.requests + months * +cell.dataset.storage;
      }
      if (val == null) {
        cell.textContent = "—";
      } else {
        const m = heroCost ? ` <small class="mult">(${mult(val, heroCost)})</small>` : "";
        cell.innerHTML = `<strong>${money(val)}</strong>${m}`;
      }
    }
  }
}

document.querySelector(".months")?.addEventListener("click", (event) => {
  const btn = event.target.closest("button[data-months]");
  if (btn) {
    const m = +btn.dataset.months;
    history.replaceState(null, "", `#${m}`);
    updateCostCards(m);
  }
});

for (const btn of document.querySelectorAll("[data-sig-tab]")) {
  btn.addEventListener("click", () => {
    const sig = btn.dataset.sigTab;
    for (const b of document.querySelectorAll("[data-sig-tab]"))
      b.setAttribute("aria-pressed", String(b.dataset.sigTab === sig));
    for (const p of document.querySelectorAll("[data-sig-panel]"))
      p.hidden = p.dataset.sigPanel !== sig;
    if (typeof window.redrawTrends === "function") window.redrawTrends();
  });
}

function applyHashMonths() {
  const raw = location.hash.slice(1);
  const m = raw !== "" && /^\d+$/.test(raw) ? +raw : (typeof DEFAULT_MONTHS === "number" ? DEFAULT_MONTHS : 3);
  if (document.querySelector(`.months button[data-months="${m}"]`)) updateCostCards(m);
}
addEventListener("hashchange", applyHashMonths);
applyHashMonths();
