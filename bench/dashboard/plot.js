"use strict";

function inspectPlot(plot, cursor, count, left, right, x, point) {
  const host = plot.parentElement;
  if (host) host.classList.add("plot-host");
  let tip = plot.nextElementSibling?.classList.contains("plot-tooltip")
    ? plot.nextElementSibling
    : null;
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "plot-tooltip";
    tip.setAttribute("role", "status");
    tip.setAttribute("aria-live", "polite");
    tip.hidden = true;
    plot.after(tip);
  }
  plot.setAttribute("tabindex", "0");
  let active = -1;

  function hide() {
    active = -1;
    cursor.setAttribute("visibility", "hidden");
    tip.hidden = true;
  }

  function show(index) {
    const i = Math.max(0, Math.min(count - 1, index));
    if (i === active) return;
    active = i;
    const cx = x(i);
    cursor.setAttribute("x1", cx);
    cursor.setAttribute("x2", cx);
    cursor.setAttribute("visibility", "visible");

    const { title, rows } = point(i);
    const heading = document.createElement("strong");
    heading.textContent = title;
    const list = document.createElement("div");
    list.className = "plot-tip-rows";
    for (const [color, name, value] of rows) {
      const row = document.createElement("div");
      row.className = "plot-tip-row";
      const key = document.createElement("i");
      key.style.backgroundColor = color;
      const label = document.createElement("span");
      label.textContent = name;
      const number = document.createElement("b");
      number.textContent = value;
      row.append(key, label, number);
      list.append(row);
    }
    tip.replaceChildren(heading, list);
    tip.hidden = false;

    const plotRect = plot.getBoundingClientRect();
    const hostRect = host ? host.getBoundingClientRect() : plotRect;
    const vbWidth = plot.viewBox.baseVal.width || plotRect.width || 1;
    const cursorX = (plotRect.left - hostRect.left) + (cx / vbWidth) * plotRect.width;
    const topY = (plotRect.top - hostRect.top) + 4;
    const tipW = tip.offsetWidth || 160;
    const hostW = host ? host.clientWidth : plotRect.width;
    const preferRight = cursorX < hostW * 0.52;
    let tipLeft = preferRight ? cursorX + 10 : cursorX - tipW - 10;
    tipLeft = Math.max(4, Math.min(hostW - tipW - 4, tipLeft));
    tip.style.left = `${tipLeft.toFixed(0)}px`;
    tip.style.top = `${topY.toFixed(0)}px`;
  }

  function fromPointer(event) {
    const rect = plot.getBoundingClientRect();
    const width = plot.viewBox.baseVal.width || rect.width;
    const px = ((event.clientX - rect.left) / rect.width) * width;
    show(Math.round(((px - left) / Math.max(1, right - left)) * (count - 1)));
  }

  plot.onpointermove = (event) => {
    if (event.pointerType !== "touch") fromPointer(event);
  };
  plot.onpointerdown = fromPointer;
  plot.onpointerleave = (event) => {
    if (event.pointerType !== "touch" && document.activeElement !== plot) hide();
  };
  plot.onpointercancel = hide;
  plot.onfocus = () => {
    if (active < 0) show(count - 1);
  };
  plot.onblur = hide;
  plot.onkeydown = (event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (step) {
      show((active < 0 ? count - 1 : active) + step);
      event.preventDefault();
    } else if (event.key === "Escape" && active >= 0) {
      hide();
      event.preventDefault();
    }
  };
}
