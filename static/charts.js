/* CrediLens Pure SVG Chart & Interactive Finance Helpers (zero external CDN deps) */

function formatINR(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "₹ 0";
  const neg = num < 0;
  const rounded = Math.round(Math.abs(num));
  const s = String(rounded);
  let out = s;
  if (s.length > 3) {
    const last3 = s.slice(-3);
    let rest = s.slice(0, -3);
    const groups = [];
    while (rest.length > 2) {
      groups.unshift(rest.slice(-2));
      rest = rest.slice(0, -2);
    }
    if (rest) groups.unshift(rest);
    out = groups.join(",") + "," + last3;
  }
  return (neg ? "-" : "") + "₹ " + out;
}

function calcEMI(principal, annualRatePct, months) {
  const p = Number(principal);
  const m = Number(months);
  if (p <= 0 || m <= 0) return 0;
  const r = Number(annualRatePct) / 100 / 12;
  if (r <= 0) return p / m;
  const f = Math.pow(1 + r, m);
  return (p * r * f) / (f - 1);
}

function calcMonths(principal, emi, annualRatePct) {
  const p = Number(principal);
  const e = Number(emi);
  const r = Number(annualRatePct) / 100 / 12;
  if (p <= 0 || e <= 0) return null;
  if (r <= 0) return Math.ceil(p / e);
  if (e <= p * r) return null;
  const ratio = 1 - (p * r) / e;
  if (ratio <= 0) return null;
  return Math.ceil(-Math.log(ratio) / Math.log(1 + r));
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function chartPalette() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    grid: get("--chart-grid", "#e2e8f0"),
    gridSoft: get("--chart-grid-soft", "#f1f5f9"),
    text: get("--chart-text", "#475569"),
    axisText: get("--chart-axis-text", "#334155"),
    muted: get("--chart-muted", "#64748b"),
    needle: get("--chart-needle", "#0f172a"),
  };
}

/**
 * Semi-circular Risk Gauge (0–100% calibrated PD)
 */
function renderRiskGauge(containerId, pdPct, category) {
  const host = document.getElementById(containerId);
  if (!host) return;
  host.innerHTML = "";

  const W = 230, H = 138, cx = 115, cy = 112, r = 82;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", "aria-label": `Risk gauge ${pdPct}%` });

  const pt = (pct, rad = r) => {
    const angle = Math.PI - (Math.max(0, Math.min(100, pct)) / 100) * Math.PI;
    return [cx + rad * Math.cos(angle), cy - rad * Math.sin(angle)];
  };

  const arc = (fromPct, toPct, color) => {
    const [x1, y1] = pt(fromPct);
    const [x2, y2] = pt(toPct);
    const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`;
    return svgEl("path", { d, fill: "none", stroke: color, "stroke-width": 16, "stroke-linecap": "butt" });
  };

  // Risk tier bands matching ml/config.py: <20 Low, 20-40 Medium, 40-60 High, >=60 Very High
  svg.appendChild(arc(0, 20, "#10b981"));
  svg.appendChild(arc(20, 40, "#f59e0b"));
  svg.appendChild(arc(40, 60, "#f97316"));
  svg.appendChild(arc(60, 100, "#ef4444"));

  // Needle
  const pal = chartPalette();
  const [nx, ny] = pt(pdPct, r - 6);
  svg.appendChild(svgEl("line", { x1: cx, y1: cy, x2: nx.toFixed(1), y2: ny.toFixed(1), stroke: pal.needle, "stroke-width": 3, "stroke-linecap": "round" }));
  svg.appendChild(svgEl("circle", { cx, cy, r: 6, fill: pal.needle }));

  const valText = svgEl("text", { x: cx, y: cy - 26, "text-anchor": "middle", "font-size": 24, "font-weight": 800, fill: pal.needle });
  valText.textContent = `${Number(pdPct).toFixed(1)}%`;
  svg.appendChild(valText);

  const subText = svgEl("text", { x: cx, y: cy - 10, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: pal.muted });
  subText.textContent = `DEFAULT PD • ${category.toUpperCase()}`;
  svg.appendChild(subText);

  const lbl0 = svgEl("text", { x: 24, y: 129, "font-size": 10, fill: pal.muted }); lbl0.textContent = "0%";
  const lbl50 = svgEl("text", { x: cx, y: 18, "text-anchor": "middle", "font-size": 10, fill: pal.muted }); lbl50.textContent = "50%";
  const lbl100 = svgEl("text", { x: 188, y: 129, "font-size": 10, fill: pal.muted }); lbl100.textContent = "100%";
  svg.appendChild(lbl0); svg.appendChild(lbl50); svg.appendChild(lbl100);

  host.appendChild(svg);
}

/**
 * Stacked Yearly Amortization Chart (Principal vs Interest)
 */
function renderAmortizationChart(containerId, schedule) {
  const host = document.getElementById(containerId);
  if (!host || !Array.isArray(schedule) || schedule.length === 0) return;
  host.innerHTML = "";

  const W = 640, H = 240;
  const pad = { top: 20, right: 16, bottom: 36, left: 68 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxTotal = Math.max(...schedule.map((r) => r.principal_paid + r.interest_paid), 1);
  const barSlot = plotW / schedule.length;
  const barW = Math.min(44, Math.max(8, barSlot * 0.68));

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });

  // Horizontal grid lines
  const pal = chartPalette();
  for (let i = 0; i <= 4; i++) {
    const val = (maxTotal * i) / 4;
    const y = pad.top + plotH - (plotH * i) / 4;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: pal.grid, "stroke-width": 1 }));
    const lbl = svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", "font-size": 10, fill: pal.muted });
    lbl.textContent = val >= 100000 ? `${(val / 100000).toFixed(1)}L` : `${Math.round(val / 1000)}k`;
    svg.appendChild(lbl);
  }

  schedule.forEach((row, idx) => {
    const x = pad.left + idx * barSlot + (barSlot - barW) / 2;
    const pH = (row.principal_paid / maxTotal) * plotH;
    const iH = (row.interest_paid / maxTotal) * plotH;

    const pRect = svgEl("rect", { x, y: pad.top + plotH - pH, width: barW, height: pH, fill: "#2563eb", rx: 2 });
    const pTitle = svgEl("title");
    pTitle.textContent = `Year ${row.year}: Principal ${formatINR(row.principal_paid)} | Interest ${formatINR(row.interest_paid)}`;
    pRect.appendChild(pTitle);
    svg.appendChild(pRect);

    const iRect = svgEl("rect", { x, y: pad.top + plotH - pH - iH, width: barW, height: iH, fill: "#f59e0b", rx: 2 });
    const iTitle = svgEl("title");
    iTitle.textContent = `Year ${row.year}: Interest ${formatINR(row.interest_paid)} | Ending Balance ${formatINR(row.ending_balance)}`;
    iRect.appendChild(iTitle);
    svg.appendChild(iRect);

    if (schedule.length <= 12 || idx % 2 === 0 || idx === schedule.length - 1) {
      const xl = svgEl("text", { x: x + barW / 2, y: H - 14, "text-anchor": "middle", "font-size": 10, fill: pal.text });
      xl.textContent = `Y${row.year}`;
      svg.appendChild(xl);
    }
  });

  host.appendChild(svg);
}

/**
 * Generic XY Line Chart (ROC, PR, Calibration)
 */
function renderLineChart(containerId, seriesList, options = {}) {
  const host = document.getElementById(containerId);
  if (!host) return;
  host.innerHTML = "";

  const W = 420, H = 260;
  const pad = { top: 18, right: 18, bottom: 40, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  const toX = (v) => pad.left + v * plotW;
  const toY = (v) => pad.top + plotH - v * plotH;

  // Grid ticks 0..1
  const pal = chartPalette();
  for (let i = 0; i <= 5; i++) {
    const t = i / 5;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: toY(t), x2: W - pad.right, y2: toY(t), stroke: pal.grid }));
    svg.appendChild(svgEl("line", { x1: toX(t), y1: pad.top, x2: toX(t), y2: pad.top + plotH, stroke: pal.gridSoft }));
    const yl = svgEl("text", { x: pad.left - 8, y: toY(t) + 3, "text-anchor": "end", "font-size": 10, fill: pal.muted });
    yl.textContent = t.toFixed(1);
    svg.appendChild(yl);
    const xl = svgEl("text", { x: toX(t), y: pad.top + plotH + 16, "text-anchor": "middle", "font-size": 10, fill: pal.muted });
    xl.textContent = t.toFixed(1);
    svg.appendChild(xl);
  }

  // Axis labels
  if (options.xLabel) {
    const tx = svgEl("text", { x: pad.left + plotW / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: pal.axisText });
    tx.textContent = options.xLabel;
    svg.appendChild(tx);
  }
  if (options.yLabel) {
    const ty = svgEl("text", {
      x: 13,
      y: pad.top + plotH / 2,
      "text-anchor": "middle",
      "font-size": 11,
      "font-weight": 600,
      fill: pal.axisText,
      transform: `rotate(-90 13 ${pad.top + plotH / 2})`,
    });
    ty.textContent = options.yLabel;
    svg.appendChild(ty);
  }

  // Reference line
  if (options.diagonal) {
    svg.appendChild(svgEl("line", { x1: toX(0), y1: toY(0), x2: toX(1), y2: toY(1), stroke: "#94a3b8", "stroke-dasharray": "5,4", "stroke-width": 1.5 }));
  }
  if (typeof options.horizontalRef === "number") {
    const y = toY(options.horizontalRef);
    svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#94a3b8", "stroke-dasharray": "5,4", "stroke-width": 1.5 }));
  }

  seriesList.forEach((s) => {
    if (!s.points || s.points.length === 0) return;
    const d = s.points.map((p, i) => `${i === 0 ? "M" : "L"} ${toX(p.x).toFixed(1)} ${toY(p.y).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", {
      d,
      fill: "none",
      stroke: s.color,
      "stroke-width": s.width || 2.5,
      "stroke-dasharray": s.dashed ? "4,3" : "none",
    }));
    if (s.dots) {
      s.points.forEach((p) => {
        const c = svgEl("circle", { cx: toX(p.x).toFixed(1), cy: toY(p.y).toFixed(1), r: 3.8, fill: s.color });
        const t = svgEl("title");
        t.textContent = `${s.name}: (${p.x.toFixed(3)}, ${p.y.toFixed(3)})`;
        c.appendChild(t);
        svg.appendChild(c);
      });
    }
  });

  host.appendChild(svg);
}

/**
 * Scatter Plot for Regression Diagnostics (Actual vs Predicted Affordable EMI)
 */
function renderScatterChart(containerId, points) {
  const host = document.getElementById(containerId);
  if (!host || !Array.isArray(points) || points.length === 0) return;
  host.innerHTML = "";

  const maxVal = Math.max(...points.map((p) => Math.max(p.actual, p.predicted)), 10000);
  const W = 460, H = 270;
  const pad = { top: 18, right: 18, bottom: 42, left: 60 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (v) => pad.left + (v / maxVal) * plotW;
  const toY = (v) => pad.top + plotH - (v / maxVal) * plotH;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });

  const pal = chartPalette();
  for (let i = 0; i <= 4; i++) {
    const v = (maxVal * i) / 4;
    const kLabel = `${Math.round(v / 1000)}k`;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: toY(v), x2: W - pad.right, y2: toY(v), stroke: pal.grid }));
    const yl = svgEl("text", { x: pad.left - 8, y: toY(v) + 4, "text-anchor": "end", "font-size": 10, fill: pal.muted });
    yl.textContent = kLabel;
    svg.appendChild(yl);
    const xl = svgEl("text", { x: toX(v), y: pad.top + plotH + 16, "text-anchor": "middle", "font-size": 10, fill: pal.muted });
    xl.textContent = kLabel;
    svg.appendChild(xl);
  }

  svg.appendChild(svgEl("line", { x1: toX(0), y1: toY(0), x2: toX(maxVal), y2: toY(maxVal), stroke: "#dc2626", "stroke-dasharray": "5,4", "stroke-width": 1.5 }));

  points.forEach((p) => {
    const c = svgEl("circle", { cx: toX(p.actual).toFixed(1), cy: toY(p.predicted).toFixed(1), r: 3.4, fill: "#3b82f6", "fill-opacity": 0.72 });
    const t = svgEl("title");
    t.textContent = `Actual ${formatINR(p.actual)} vs Predicted ${formatINR(p.predicted)}`;
    c.appendChild(t);
    svg.appendChild(c);
  });

  const tx = svgEl("text", { x: pad.left + plotW / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: pal.axisText });
  tx.textContent = "Actual Affordable EMI (₹/mo)";
  svg.appendChild(tx);

  const ty = svgEl("text", { x: 14, y: pad.top + plotH / 2, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: pal.axisText, transform: `rotate(-90 14 ${pad.top + plotH / 2})` });
  ty.textContent = "Predicted EMI (₹/mo)";
  svg.appendChild(ty);

  host.appendChild(svg);
}

/**
 * Simple Vertical Bar Chart (PD Histogram, Daily Trend, Risk Tiers)
 */
function renderBarChart(containerId, items, options = {}) {
  const host = document.getElementById(containerId);
  if (!host || !Array.isArray(items) || items.length === 0) return;
  host.innerHTML = "";

  const pal = chartPalette();
  const color = options.color || "#3b82f6";
  const maxVal = Math.max(...items.map((i) => Number(i.value) || 0), 1);
  const W = 480, H = 220;
  const pad = { top: 18, right: 14, bottom: 38, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const slot = plotW / items.length;
  const bw = Math.min(46, Math.max(10, slot * 0.68));

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  for (let i = 0; i <= 4; i++) {
    const v = (maxVal * i) / 4;
    const y = pad.top + plotH - (plotH * i) / 4;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: pal.grid }));
    const yl = svgEl("text", { x: pad.left - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: pal.muted });
    yl.textContent = Math.round(v);
    svg.appendChild(yl);
  }
  items.forEach((it, idx) => {
    const v = Number(it.value) || 0;
    const h = (v / maxVal) * plotH;
    const x = pad.left + idx * slot + (slot - bw) / 2;
    const rect = svgEl("rect", { x, y: pad.top + plotH - h, width: bw, height: h, fill: it.color || color, rx: 3 });
    const t = svgEl("title");
    t.textContent = `${it.label}: ${v}`;
    rect.appendChild(t);
    svg.appendChild(rect);

    const xl = svgEl("text", { x: x + bw / 2, y: H - 14, "text-anchor": "middle", "font-size": 9.5, fill: pal.text });
    xl.textContent = String(it.label).slice(0, 9);
    svg.appendChild(xl);
  });
  host.appendChild(svg);
}

/**
 * Generic Feature vs SHAP Dependence Scatter Plot
 */
function renderDependencePlot(containerId, points, xLabel) {
  const host = document.getElementById(containerId);
  if (!host || !Array.isArray(points) || points.length === 0) return;
  host.innerHTML = "";

  const pal = chartPalette();
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys, -0.1), maxY = Math.max(...ys, 0.1);
  const spanX = Math.max(maxX - minX, 1e-6);
  const spanY = Math.max(maxY - minY, 1e-6);

  const W = 380, H = 210;
  const pad = { top: 14, right: 14, bottom: 34, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (v) => pad.left + ((v - minX) / spanX) * plotW;
  const toY = (v) => pad.top + plotH - ((v - minY) / spanY) * plotH;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });

  // Zero SHAP baseline
  if (minY <= 0 && maxY >= 0) {
    svg.appendChild(svgEl("line", { x1: pad.left, y1: toY(0), x2: W - pad.right, y2: toY(0), stroke: pal.muted, "stroke-dasharray": "4,3" }));
  }
  points.forEach((p) => {
    const color = p.y >= 0 ? "#ef4444" : "#10b981";
    const c = svgEl("circle", { cx: toX(p.x).toFixed(1), cy: toY(p.y).toFixed(1), r: 3, fill: color, "fill-opacity": 0.65 });
    const t = svgEl("title");
    t.textContent = `${xLabel}=${p.x} -> SHAP=${p.y >= 0 ? "+" : ""}${p.y.toFixed(3)}`;
    c.appendChild(t);
    svg.appendChild(c);
  });
  const tx = svgEl("text", { x: pad.left + plotW / 2, y: H - 8, "text-anchor": "middle", "font-size": 10.5, "font-weight": 600, fill: pal.axisText });
  tx.textContent = xLabel;
  svg.appendChild(tx);
  const ty = svgEl("text", { x: 12, y: pad.top + plotH / 2, "text-anchor": "middle", "font-size": 10, fill: pal.muted, transform: `rotate(-90 12 ${pad.top + plotH / 2})` });
  ty.textContent = "SHAP log-odds";
  svg.appendChild(ty);
  host.appendChild(svg);
}
