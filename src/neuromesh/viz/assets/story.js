{
"use strict";
const D = JSON.parse(document.getElementById("nm-data").textContent);
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const NS = "http://www.w3.org/2000/svg";
const SH = ["er", "ws", "ba", "modular", "yeo_sbm"].filter(t => D.meta.shapes.includes(t));
const LAB = {er: "ER", ws: "WS", ba: "BA", modular: "Modular", yeo_sbm: "Yeo-SBM"};
const LONG = {er: "ER: random links", ws: "WS: a small world", ba: "BA: hubs", modular: "Modular: groups",
  yeo_sbm: "Yeo-SBM: groups wired like the brain"};
const TXT = {
  er: "Every pair of agents is linked with the same small chance. There is no structure at all, which makes it the baseline the other shapes are compared with.",
  ws: "A ring in which every agent knows its two nearest neighbours on each side, then 10 % of the links are rewired into shortcuts across the ring. Neighbourhoods stay tight; paths stay fairly long.",
  ba: "Agents join one at a time and prefer to link to agents that already have many links. A few hubs end up with most of the links, and most paths run through them.",
  modular: "Seven groups with many links inside each group and fewer between them. Information has to cross the few bridges between groups.",
  yeo_sbm: "The seven groups are the seven Yeo brain networks, linked with the strengths measured between those networks in human brains. Roles follow the groups, as in Modular."};
const ROLE = {visual: "Visual", somatomotor: "Somatomotor", dorsal_attention: "Dorsal attention",
  ventral_attention: "Ventral attention", limbic: "Limbic", frontoparietal: "Frontoparietal", default: "Default"};
const TASK = {fact_propagation: "Fact propagation", consensus: "Consensus", aggregation: "Aggregation"};
const GAME = {fact_propagation: "Pass on 5 codes", consensus: "Vote 0 or 1", aggregation: "Collect 7 numbers"};
const condLabel = k => { if (k === "intact") return "Intact"; const [m, p] = k.split("-"); return m === "random" ? `${p} % at random` : `${p} % hubs first`; };
const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
const col = t => `var(--${t})`;
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f2 = v => v == null ? "–" : (+v).toFixed(2);
const f1 = v => v == null ? "–" : (+v).toFixed(1);
const pc = v => v == null ? "–" : Math.round(v * 100) + " %";
const span = s => s[0] === s[s.length - 1] ? `at ${s[0]} agents` : `${s[0]} to ${s[s.length - 1]} agents`;
const pf = p => p == null ? "" : p < 0.001 ? "p < 0.001" : "p = " + (p < 0.01 ? p.toFixed(3) : p.toFixed(2));
const sgn = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
const kfmt = v => v >= 1e6 ? (v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + " M" : v >= 1e3 ? Math.round(v / 1e3) + "k" : String(Math.round(v));
const shapeOf = (isIn, isRead) => isRead ? "diamond" : isIn ? "square" : "circle";
const mix = (a, b, t) => `color-mix(in oklab, ${b} ${Math.round(Math.max(0, Math.min(1, t)) * 100)}%, ${a})`;
const know = (v, top) => mix("var(--k0)", "var(--k1)", v / top);
const voteFill = v => v === 1 ? "var(--v1)" : v === 0 ? "var(--v0)" : "var(--vn)";

function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function mount(el, draw) {
  let key = "";
  const run = force => {
    const W = el.clientWidth, H = el.clientHeight;
    if (!W || !H) return;
    if (!force && key === W + "x" + H) return;
    key = W + "x" + H;
    draw(W, H);
  };
  const ro = new ResizeObserver(() => run(false));
  ro.observe(el);
  return () => run(true);
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(s => span / s <= n) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

// ------------------------------------------------------------------ tooltip
const tip = $("#tip");
function showTip(ev, html) {
  tip.innerHTML = html;
  tip.classList.add("on");
  const r = tip.getBoundingClientRect(), pad = 14;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
const hideTip = () => tip.classList.remove("on");
const tipRow = (c, label, val, extra = "") =>
  `<div class="row"><i style="--c:${c}"></i>${esc(label)} <b>${esc(val)}</b>${extra ? " " + esc(extra) : ""}</div>`;

// ------------------------------------------------------------------ numbers in the text
const sizes = D.meta.sizes;
const BIND = {
  runs: D.meta.runs.toLocaleString("en-US"), sizesText: `${sizes[0]} to ${sizes[sizes.length - 1]}`,
  sizesRange: `${sizes[0]}–${sizes[sizes.length - 1]}`, validPct: (D.meta.validMean * 100).toFixed(1) + " %",
  model: D.meta.model, demoN: String(D.meta.demoN), robustN: String(D.robust ? D.robust.n : D.meta.maxN),
  removalText: (() => { const ps = [...new Set(((D.robust || {}).conds || []).filter(k => k !== "intact").map(k => +k.split("-")[1]))].sort((a, b) => a - b); return ps.length ? ps.slice(0, -1).map(p => p + " %").join(", ") + (ps.length > 1 ? " or " : "") + ps[ps.length - 1] + " %" : ""; })(),
  built: `on ${D.meta.built}, code ${D.meta.code}`};
$$("[data-k]").forEach(e => { e.textContent = BIND[e.dataset.k] ?? ""; });
$$("[data-legend]").forEach(e => {
  const extra = e.dataset.legend === "shapes+single" ? `<span><i class="line" style="--c:var(--ink2)"></i>one agent alone</span>` : "";
  e.innerHTML = SH.map(t => `<span><i style="--c:${col(t)}"></i>${LAB[t]}</span>`).join("") + extra;
});

// ------------------------------------------------------------------ line chart
const TABLES = {};
function lineChart(el, cfg) {
  if (!el) return () => {};
  let S = null;
  const allX = [...new Set(cfg.series.flatMap(s => s.pts.filter(p => p[1] != null).map(p => p[0])))].sort((a, b) => a - b);
  const draw = (W, H) => {
    const m = {l: cfg.ml ?? 44, r: 14, t: 14, b: cfg.x.label ? 42 : 26};
    const iw = Math.max(20, W - m.l - m.r), ih = Math.max(20, H - m.t - m.b);
    const xt = cfg.x.ticks, lo = xt[0], hi = xt[xt.length - 1];
    const tx = cfg.x.log ? v => Math.log2(v) : v => v;
    const span = (tx(hi) - tx(lo)) || 1, padx = span * 0.05;
    const X = v => m.l + (tx(v) - tx(lo) + padx) / (span + 2 * padx) * iw;
    const Y = v => m.t + (1 - (v - cfg.y.min) / (cfg.y.max - cfg.y.min)) * ih;
    const yt = cfg.y.ticks || niceTicks(cfg.y.min, cfg.y.max, ih < 160 ? 3 : 5);
    const fy = cfg.y.fmt || (v => String(+v.toFixed(2)));
    const shown = W < 380 && xt.length > 4 ? xt.filter((_, i) => i % 2 === 0 || i === xt.length - 1) : xt;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(cfg.aria || "")}">`;
    s += `<g class="grid">${yt.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join("")}</g>`;
    s += yt.map(v => `<text class="tick" x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${esc(fy(v))}</text>`).join("");
    s += shown.map(v => `<text class="tick" x="${X(v)}" y="${m.t + ih + 18}" text-anchor="middle">${esc(cfg.x.fmt ? cfg.x.fmt(v) : v)}</text>`).join("");
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${m.t + ih}" y2="${m.t + ih}" style="stroke:var(--rule2)"/>`;
    if (cfg.x.label) s += `<text x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle">${esc(cfg.x.label)}</text>`;
    (cfg.refs || []).forEach(rf => {
      const d = rf.pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
      s += `<path d="${d}" fill="none" style="stroke:${rf.color}" stroke-width="1.6"/>`;
      const first = rf.pts[0];
      if (first && rf.label) { const ly = Y(first[1]) - 9 < m.t + 14 ? Y(first[1]) + 18 : Y(first[1]) - 9; s += `<text x="${X(first[0]) + 4}" y="${ly}" text-anchor="start">${esc(rf.label)}</text>`; }
    });
    const n = cfg.series.length;
    cfg.series.forEach((se, k) => {
      const dx = cfg.spread === false ? 0 : (k - (n - 1) / 2) * Math.min(5, iw / 140);
      const pts = se.pts.filter(p => p[1] != null);
      const d = pts.map((p, i) => `${i ? "L" : "M"}${(X(p[0]) + dx).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
      s += `<g>`;
      if (cfg.sd !== false) pts.forEach(p => {
        if (p[2]) s += `<line x1="${X(p[0]) + dx}" x2="${X(p[0]) + dx}" y1="${Y(Math.min(cfg.y.max, p[1] + p[2]))}" y2="${Y(Math.max(cfg.y.min, p[1] - p[2]))}" style="stroke:${se.color}" stroke-width="1.3" opacity=".5"/>`;
      });
      s += `<path d="${d}" fill="none" style="stroke:${se.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
      if (cfg.dots !== false) pts.forEach(p => { s += `<circle cx="${X(p[0]) + dx}" cy="${Y(p[1])}" r="4" style="fill:${se.color};stroke:var(--bg)" stroke-width="2"/>`; });
      s += `</g>`;
    });
    s += `<line class="xh" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" style="stroke:var(--ink3)" visibility="hidden"/>`;
    s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
    el.innerHTML = s;
    S = {X, m, iw};
  };
  el.addEventListener("pointermove", ev => {
    if (!S || !allX.length) return;
    const box = el.getBoundingClientRect(), px = ev.clientX - box.left;
    let best = allX[0], bd = Infinity;
    allX.forEach(v => { const d = Math.abs(S.X(v) - px); if (d < bd) { bd = d; best = v; } });
    const xh = el.querySelector(".xh");
    if (xh) { xh.setAttribute("x1", S.X(best)); xh.setAttribute("x2", S.X(best)); xh.setAttribute("visibility", "visible"); }
    const rows = cfg.series.map(se => { const p = se.pts.find(q => q[0] === best); return p && p[1] != null ? [se, p] : null; })
      .filter(Boolean).sort((a, b) => b[1][1] - a[1][1]);
    const fv = cfg.tipFmt || (v => (+v).toFixed(2));
    let h = `<div style="margin-bottom:4px;color:var(--ink2)">${esc(cfg.x.tip ? cfg.x.tip(best) : best)}</div>`;
    h += rows.map(([se, p]) => tipRow(se.color, se.label, fv(p[1]), p[2] ? `± ${fv(p[2])}` : "")).join("");
    (cfg.refs || []).forEach(rf => { const p = rf.pts.find(q => q[0] === best); if (p) h += tipRow(rf.color, rf.label, fv(p[1])); });
    showTip(ev, h);
  });
  el.addEventListener("pointerleave", () => { hideTip(); const xh = el.querySelector(".xh"); if (xh) xh.setAttribute("visibility", "hidden"); });
  if (cfg.table) TABLES[cfg.table] = cfg;
  return mount(el, draw);
}
function fillTables() {
  $$("details[data-table]").forEach(d => {
    d.addEventListener("toggle", () => {
      if (!d.open || d.querySelector("table")) return;
      const cfgs = Object.keys(TABLES).filter(k => k === d.dataset.table || k.startsWith(d.dataset.table + ":")).map(k => TABLES[k]);
      d.insertAdjacentHTML("beforeend", cfgs.map(tableHtml).join(""));
    });
  });
}
function tableHtml(cfg) {
  const xs = [...new Set(cfg.series.flatMap(s => s.pts.map(p => p[0])))].sort((a, b) => a - b);
  const fv = cfg.tipFmt || (v => (+v).toFixed(2));
  const head = `<tr><th>${esc(cfg.x.name || cfg.x.label || "x")}</th>${cfg.series.map(s => `<th class="n">${esc(s.label)}</th>`).join("")}${(cfg.refs || []).map(r => `<th class="n">${esc(r.label)}</th>`).join("")}</tr>`;
  const body = xs.map(x => `<tr><td>${esc(cfg.x.fmt ? cfg.x.fmt(x) : x)}</td>${cfg.series.map(s => { const p = s.pts.find(q => q[0] === x); return `<td class="n">${p && p[1] != null ? esc(fv(p[1]) + (p[2] ? " ± " + fv(p[2]) : "")) : ""}</td>`; }).join("")}${(cfg.refs || []).map(r => { const p = r.pts.find(q => q[0] === x); return `<td class="n">${p ? esc(fv(p[1])) : ""}</td>`; }).join("")}</tr>`).join("");
  return `${cfg.caption ? `<p style="margin:8px 0 4px">${esc(cfg.caption)}</p>` : ""}<div class="scroll"><table><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}
const xN = {log: true, ticks: sizes, label: "agents in the group", name: "agents", tip: v => `${v} agents`};
const xR = {ticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], label: "round", name: "round", tip: v => `after round ${v}`};
const shapeSeries = (obj, keyFn = (t => obj[t])) => SH.filter(t => obj && obj[t]).map(t => ({key: t, label: LAB[t], color: col(t), pts: keyFn(t)}));

// ------------------------------------------------------------------ network drawing
function netView(el, opt = {}) {
  const st = {nodes: [], links: [], used: new Set(), fill: [], vis: null, gone: [], circles: [], hotLinks: []};
  let P = [], gNodes = [], gLinks = null, gHot = null, gMsg = null, svg = null;
  const draw = (W, H) => {
    el.innerHTML = "";
    svg = svgEl("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": opt.aria || "network"}, el);
    const pad = opt.pad ?? 26, side = Math.max(40, Math.min(W - 2 * (opt.padX ?? pad), H - 2 * pad));
    const cx = W / 2, cy = H / 2, sc = side / 2;
    P = st.nodes.map(n => [cx + n.x * sc, cy - n.y * sc]);
    const gC = svgEl("g", {}, svg);
    st.circles.forEach(c => svgEl("circle", {cx: cx + c[0] * sc, cy: cy - c[1] * sc, r: c[2] * sc, class: "ring"}, gC));
    gLinks = svgEl("g", {}, svg);
    gHot = svgEl("g", {}, svg);
    const gGone = svgEl("g", {}, svg);
    st.gone.forEach(i => { const [x, y] = P[i] || [0, 0]; svgEl("path", {d: `M${x - 3.5},${y - 3.5}L${x + 3.5},${y + 3.5}M${x + 3.5},${y - 3.5}L${x - 3.5},${y + 3.5}`, class: "gone"}, gGone); });
    gMsg = svgEl("g", {}, svg);
    const gN = svgEl("g", {}, svg);
    const big = opt.nodeSize || (n => 5);
    gNodes = st.nodes.map((n, i) => {
      const [x, y] = P[i], r = big(n, i), shape = n.shape || "circle";
      let e;
      if (shape === "square") e = svgEl("rect", {x: x - r * .9, y: y - r * .9, width: r * 1.8, height: r * 1.8, rx: 2}, gN);
      else if (shape === "diamond") e = svgEl("path", {d: `M${x},${y - r * 1.25}L${x + r * 1.25},${y}L${x},${y + r * 1.25}L${x - r * 1.25},${y}Z`}, gN);
      else e = svgEl("circle", {cx: x, cy: y, r}, gN);
      e.setAttribute("class", "node");
      e.dataset.i = i;
      return e;
    });
    if (opt.labels) {
      const gL = svgEl("g", {}, svg);
      st.nodes.forEach((n, i) => {
        if (!n.label) return;
        const [x, y] = P[i], dx = n.x, dy = -n.y, len = Math.hypot(dx, dy) || 1, off = big(n, i) + 10;
        const lx = x + dx / len * off, ly = y + dy / len * off;
        const anchor = dx > 0.25 ? "start" : dx < -0.25 ? "end" : "middle";
        // above a node the two lines stack upwards, below it downwards, beside it from the middle
        const [y1, y2] = dy < -0.25 ? [ly - 16, ly - 1] : dy > 0.25 ? [ly + 12, ly + 27] : [ly - 2, ly + 14];
        const t = svgEl("text", {x: lx, y: y1, "text-anchor": anchor}, gL);
        t.textContent = n.label;
        if (n.sub) { const t2 = svgEl("text", {x: lx, y: y2, "text-anchor": anchor, class: "tick"}, gL); t2.textContent = n.sub; }
      });
    }
    apply();
  };
  function linkPath(list) {
    return list.map(([a, b]) => P[a] && P[b] ? `M${P[a][0].toFixed(1)},${P[a][1].toFixed(1)}L${P[b][0].toFixed(1)},${P[b][1].toFixed(1)}` : "").join("");
  }
  function apply() {
    if (!gLinks) return;
    const plain = [], used = [];
    st.links.forEach((e, k) => (st.used.has(k) ? used : plain).push(e));
    gLinks.innerHTML = `<path class="link" d="${linkPath(plain)}"/><path class="link used" d="${linkPath(used)}"/>`;
    gHot.innerHTML = st.hotLinks.length ? `<path class="link hot" d="${linkPath(st.hotLinks)}"/>` : "";
    gNodes.forEach((e, i) => {
      e.style.fill = st.fill[i] || "var(--ink3)";
      e.style.display = st.vis && !st.vis.has(i) ? "none" : "";
    });
  }
  const redraw = mount(el, draw);
  return {
    set(o) { const geo = "nodes" in o || "circles" in o || "gone" in o; Object.assign(st, o); if (geo) redraw(); else apply(); },
    nodeEls: () => gNodes,
    send(pairs, ms = 650) {
      if (reduce || !gMsg || !pairs.length) return;
      pairs.forEach(([a, b]) => {
        if (!P[a] || !P[b]) return;
        const c = svgEl("circle", {r: 3.6, class: "msg", cx: 0, cy: 0}, gMsg);
        const an = c.animate([{transform: `translate(${P[a][0]}px,${P[a][1]}px)`}, {transform: `translate(${P[b][0]}px,${P[b][1]}px)`}],
          {duration: ms, easing: "ease-in-out", fill: "forwards"});
        an.onfinish = () => c.remove();
      });
    },
  };
}
function stepper(ctrlEl, max, onStep, opts = {}) {
  ctrlEl.innerHTML = `<button class="btn" data-a="prev" aria-label="Previous round">&#9664;</button><button class="btn primary" data-a="play">&#9654; Play</button><button class="btn" data-a="next" aria-label="Next round">&#9654;</button><input type="range" min="0" max="${max}" value="${opts.start ?? 0}" aria-label="Round"><span class="rlab"></span>`;
  const range = ctrlEl.querySelector("input"), lab = ctrlEl.querySelector(".rlab"), play = ctrlEl.querySelector('[data-a="play"]');
  let r = opts.start ?? 0, timer = null;
  const label = opts.label || (k => k === 0 ? "start" : `round ${k}`);
  const go = (k, animate) => {
    const prev = r;
    r = Math.max(0, Math.min(+range.max, k));
    range.value = r; lab.textContent = label(r);
    onStep(r, animate && r === prev + 1);
  };
  const stop = () => { clearInterval(timer); timer = null; play.innerHTML = "&#9654; Play"; };
  ctrlEl.querySelector('[data-a="prev"]').onclick = () => { stop(); go(r - 1, false); };
  ctrlEl.querySelector('[data-a="next"]').onclick = () => { stop(); go(r + 1, true); };
  range.oninput = () => { stop(); go(+range.value, false); };
  play.onclick = () => {
    if (timer) return stop();
    if (r >= +range.max) go(0, false);
    play.innerHTML = "&#10074;&#10074; Pause";
    timer = setInterval(() => { if (r >= +range.max) return stop(); go(r + 1, true); }, opts.every || 1400);
  };
  return {go, stop, setMax(m) { range.max = m; }, get r() { return r; }};
}
function seg(el, items, onPick, start) {
  el.innerHTML = items.map(([v, label, dot]) => `<button type="button" data-v="${esc(v)}" aria-pressed="false">${dot ? `<span class="dot" style="background:${dot}"></span>` : ""}${esc(label)}</button>`).join("");
  const set = v => { $$("button", el).forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === String(v)))); onPick(v); };
  $$("button", el).forEach(b => b.addEventListener("click", () => set(b.dataset.v)));
  set(start ?? items[0][0]);
  return set;
}
function spark(el, scores, r, color) {
  const W = el.clientWidth || 260, H = 64, m = 6;
  const X = i => m + i / Math.max(1, scores.length - 1) * (W - 2 * m), Y = v => H - m - v * (H - 2 * m);
  const pts = scores.map((v, i) => v == null ? null : [X(i), Y(v)]).filter(Boolean);
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true"><line x1="${m}" x2="${W - m}" y1="${Y(0)}" y2="${Y(0)}" style="stroke:var(--rule2)"/><line x1="${m}" x2="${W - m}" y1="${Y(1)}" y2="${Y(1)}" style="stroke:var(--rule)"/><path d="${pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("")}" fill="none" style="stroke:${color}" stroke-width="2"/>${scores[r] != null ? `<circle cx="${X(r)}" cy="${Y(scores[r])}" r="5" style="fill:${color};stroke:var(--bg)" stroke-width="2"/>` : ""}</svg>`;
}

// ------------------------------------------------------------------ the opening example
(function toy() {
  const ex = D.example;
  if (!ex) { $("#toy").hidden = true; return; }
  const idx = new Map(ex.nodes.map((n, i) => [n.id, i]));
  const input = new Set(ex.input.map(v => idx.get(v))), readout = new Set(ex.readout.map(v => idx.get(v)));
  const ri = [...readout][0];
  const eIdx = new Map(ex.edges.map((e, k) => [e.map(v => idx.get(v)).sort((a, b) => a - b).join("-"), k]));
  const view = netView($("#toy-fig"), {pad: 64, padX: 120, labels: true, nodeSize: () => 13, aria: "The 7 agents and their links"});
  view.set({nodes: ex.nodes.map((n, i) => ({x: n.x, y: n.y, shape: shapeOf(input.has(i), readout.has(i)), label: ROLE[n.role] || n.role, sub: `agent ${n.id}`})),
    links: ex.edges.map(e => e.map(v => idx.get(v)))});
  let game = "fact_propagation", st = null;
  const G = () => ex.games[game];
  const fills = (g, row) => row.map(v => game === "consensus" ? voteFill(v) : know(v, game === "fact_propagation" ? 5 : 7));
  function legend() {
    const base = `<span><i class="sq" style="--c:var(--ink2)"></i>input agent (Visual)</span><span><i class="dia" style="--c:var(--ink2)"></i>readout agent (Frontoparietal)</span><span><i class="line" style="--c:var(--carmine)"></i>a message on its way</span>`;
    const k = game === "consensus" ? `<span><i style="--c:var(--v0)"></i>vote 0</span><span><i style="--c:var(--v1)"></i>vote 1</span><span><i style="--c:var(--vn)"></i>no valid vote</span>`
      : `<span>knows nothing<span class="ramp"></span>${game === "fact_propagation" ? "all 5 codes" : "all 7 numbers"}</span>`;
    $("#toy-legend").innerHTML = k + base;
  }
  function show(r, animate) {
    const g = G(), R = g.rounds[r], prev = g.rounds[Math.max(0, r - 1)];
    view.set({fill: fills(g, R.val), used: new Set(R.msgs.map(([a, b]) => eIdx.get([idx.get(a), idx.get(b)].sort((x, y) => x - y).join("-"))))});
    if (animate) {
      view.set({fill: fills(g, prev.val)});
      view.send(R.msgs.map(([a, b]) => [idx.get(a), idx.get(b)]), 700);
      setTimeout(() => view.set({fill: fills(g, R.val)}), reduce ? 0 : 650);
    }
    const last = g.rounds.length - 1;
    $("#toy-round").textContent = r === 0 ? "Before round 1" : `Round ${r} of ${last}`;
    $("#toy-msgs").textContent = r ? `${R.msgs.length} messages delivered` : "inboxes empty";
    const who = ex.nodes[ri];
    $("#toy-who").innerHTML = `Agent ${esc(who.id)} · ${esc(ROLE[who.role] || who.role)}<small>the readout agent, whose answer is scored</small>`;
    $("#toy-holds").textContent = (R.ok[ri] ? "Holds: " : "Its reply this round was not valid JSON, so it counts as empty. ") + (R.ok[ri] ? R.state[ri] : "");
    const say = $("#toy-say");
    say.hidden = !r || !R.said[ri];
    say.textContent = R.said[ri] || "";
    const val = R.val, n = val.length;
    let what = "", score = "";
    if (game === "fact_propagation") {
      const full = val.filter(v => v === 5).length;
      what = r === 0 ? `Only the Visual agent starts with the 5 codes, such as ${Object.entries(g.truth).slice(0, 2).map(([k, v]) => `${k} = ${v}`).join(" and ")}. Nobody else knows anything.`
        : `${full} of ${n} agents now hold all 5 codes correctly.`;
      score = `Codes right at the readout: <b>${val[ri]} of 5 = ${f2(R.score)}</b>` + (g.t50 != null ? `<br><span class="small">Half of the codes first reached the readout in round ${g.t50}.</span>` : "");
    } else if (game === "consensus") {
      const z = val.filter(v => v === 0).length, o = val.filter(v => v === 1).length, none = n - z - o;
      what = (r === 0 ? `At the start ${z} agents vote 0 and ${o} vote 1.` : `${z} agents vote 0 and ${o} vote 1${none ? `; ${none} gave no valid vote` : ""}.`);
      score = `Agents with the majority vote: <b>${Math.max(z, o)} of ${n} = ${f2(R.score)}</b>` + (Math.max(z, o) === n ? `<br><span class="small">Everyone agrees: unanimous.</span>` : "");
    } else {
      what = r === 0 ? "Every agent knows only its own network's secret number. The readout agent must collect all 7 and add them up." : `The readout agent holds ${val[ri]} of the 7 numbers correctly.`;
      score = `Readout agents with all 7 values: <b>${val[ri] === 7 ? 1 : 0} of 1 = ${f2(R.score)}</b>`;
      if (r === last && g.answer) score += `<br><span class="small">Its sum: <b>${esc(g.answer.sum)}</b>. The true sum: <b>${esc(g.truth.sum)}</b>.${+g.answer.sum === +g.truth.sum ? " Right." : " Wrong, although every value was right."}</span>`;
    }
    $("#toy-what").textContent = what;
    $("#toy-score").innerHTML = score + `<div id="toy-spark" style="margin-top:8px"></div><span class="small">The score after each round; the dot is this round.</span>`;
    spark($("#toy-spark"), g.rounds.map(x => x.score), r, "var(--prussian)");
    $("#toy-note").textContent = {fact_propagation: "Five made-up codes start at the input agent. The readout agent must repeat them exactly.",
      consensus: "Each agent starts with a random vote of 0 or 1 and can change it after hearing its neighbours.",
      aggregation: "Each of the 7 brain networks holds one secret number. The readout agent must report all 7 and their sum."}[game];
  }
  const ctrl = $("#toy").querySelector(".ctrl");
  ctrl.innerHTML = "";
  st = stepper(ctrl, 10, show, {start: 2, every: 1600, label: r => r === 0 ? "start" : `round ${r}`});
  seg($("#toy-game"), Object.keys(GAME).filter(t => ex.games[t]).map(t => [t, GAME[t]]), v => {
    game = v; legend();
    const g = G(); st.setMax(g.rounds.length - 1); st.stop();
    st.go(v === "aggregation" ? 3 : v === "consensus" ? 10 : 2, false);
  }, "fact_propagation");
})();

// ------------------------------------------------------------------ how it works: pictures
(function pictures() {
  const put = (id, svg) => { const e = $("#" + id); if (e) e.innerHTML = svg; };
  const roles = Object.keys(ROLE);
  put("pic-roles", `<svg viewBox="0 0 300 130" preserveAspectRatio="xMidYMid meet">${roles.map((r, i) => {
    const a = -Math.PI / 2 + i * 2 * Math.PI / 7, x = 150 + 92 * Math.cos(a), y = 66 + 44 * Math.sin(a);
    const sh = r === "visual" ? `<rect x="${x - 8}" y="${y - 8}" width="16" height="16" rx="2" style="fill:var(--prussian)"/>` : r === "frontoparietal" ? `<path d="M${x},${y - 10}L${x + 10},${y}L${x},${y + 10}L${x - 10},${y}Z" style="fill:var(--carmine)"/>` : `<circle cx="${x}" cy="${y}" r="7" style="fill:var(--ink3)"/>`;
    return sh;
  }).join("")}<text x="150" y="70" text-anchor="middle" style="fill:var(--ink)">7 roles</text></svg>`);
  put("pic-round", `<svg viewBox="0 0 300 130" preserveAspectRatio="xMidYMid meet"><circle cx="58" cy="70" r="14" style="fill:var(--ink3)"/><circle cx="242" cy="70" r="14" style="fill:var(--k1)"/><line x1="76" y1="70" x2="224" y2="70" class="link used"/><circle cx="150" cy="70" r="5" class="msg"/><rect x="96" y="18" width="108" height="30" rx="8" style="fill:var(--bg);stroke:var(--rule2)"/><text x="150" y="38" text-anchor="middle" style="fill:var(--ink)">&#8804; 80 words</text><text x="58" y="108" text-anchor="middle">reads, updates</text><text x="242" y="108" text-anchor="middle">gets it next round</text></svg>`);
  const tri = [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]];
  const mini = (ox, links, label) => `${links.map(([a, b]) => `<line x1="${ox + tri[a][0] * 26}" y1="${34 + tri[a][1] * 36}" x2="${ox + tri[b][0] * 26}" y2="${34 + tri[b][1] * 36}" class="link used"/>`).join("")}${tri.map(([x, y]) => `<circle cx="${ox + x * 26}" cy="${34 + y * 36}" r="5" style="fill:var(--ink2)"/>`).join("")}<text x="${ox + 26}" y="116" text-anchor="middle">${label}</text>`;
  put("pic-wire", `<svg viewBox="0 0 300 130" preserveAspectRatio="xMidYMid meet">${mini(22, [[0, 4], [1, 5], [2, 3], [0, 1], [3, 4]], "random")}${mini(122, [[0, 1], [1, 2], [2, 5], [5, 4], [4, 3], [3, 0]], "ring")}${mini(222, [[1, 0], [1, 2], [1, 3], [1, 4], [1, 5]], "hub")}</svg>`);
  put("pic-score", `<svg viewBox="0 0 300 130" preserveAspectRatio="xMidYMid meet"><rect x="30" y="16" width="240" height="98" rx="10" style="fill:var(--bg);stroke:var(--rule2)"/><text x="46" y="42" style="fill:var(--ink)">{ "messages": { … },</text><text x="58" y="66" style="fill:var(--ink)">"state": { "facts": … } }</text><path d="M58 88l8 8l16 -18" style="stroke:var(--carmine);fill:none" stroke-width="3" stroke-linecap="round"/><text x="92" y="98">valid: scored</text></svg>`);
})();

// ------------------------------------------------------------------ the games and their scores
(function games() {
  const ex = D.example, g = ex ? ex.games : {};
  const fp = g.fact_propagation, co = g.consensus, ag = g.aggregation;
  const fpEg = fp ? `In the run above the readout agent held all 5 codes after round ${fp.t50 ?? "–"}: 5 of 5 = 1.00, so half of the codes arrived in round ${fp.t50 ?? "–"}.` : "";
  const coEg = co ? `In the run above ${Math.round(co.initial_majority * 7)} of 7 agents started on the same vote (${f2(co.initial_majority)}); after round ${co.rounds.length - 1} the score was ${f2(co.rounds[co.rounds.length - 1].score)}.` : "";
  const allBy = g => { const ri = D.example.nodes.findIndex(n => D.example.readout.includes(n.id)); const r = g.rounds.find(x => x.val[ri] === 7); return r ? r.r : null; };
  const agRound = ag ? allBy(ag) : null, agRight = ag && ag.answer && +ag.answer.sum === +ag.truth.sum;
  const agEg = ag && ag.answer ? `In the run above the readout agent had all 7 values ${agRound != null ? `by round ${agRound} (1.00)` : "only partly"}${agRight ? ` and the right sum, ${ag.truth.sum}.` : `, but said the sum was ${ag.answer.sum}; the true sum is ${ag.truth.sum}.`}` : "";
  const icon = {
    fact_propagation: `<svg class="ic" viewBox="0 0 34 34"><rect x="2" y="12" width="10" height="10" rx="2" style="fill:var(--prussian)"/><path d="M14 17h8" style="stroke:var(--ink3)" stroke-width="2"/><path d="M26 9l7 8l-7 8l-7 -8z" style="fill:var(--carmine)"/></svg>`,
    consensus: `<svg class="ic" viewBox="0 0 34 34"><circle cx="9" cy="10" r="6" style="fill:var(--v0)"/><circle cx="25" cy="10" r="6" style="fill:var(--v1)"/><circle cx="9" cy="25" r="6" style="fill:var(--v0)"/><circle cx="25" cy="25" r="6" style="fill:var(--v0)"/></svg>`,
    aggregation: `<svg class="ic" viewBox="0 0 34 34">${[0, 1, 2, 3, 4, 5, 6].map(i => `<rect x="${2 + i * 4.4}" y="${26 - (i % 3 + 2) * 5}" width="3.4" height="${(i % 3 + 2) * 5}" rx="1" style="fill:var(--k1)"/>`).join("")}<path d="M2 30h30" style="stroke:var(--ink3)" stroke-width="2"/></svg>`};
  const cards = [
    ["fact_propagation", "The Visual agents get 5 made-up codes, such as “the access code of Project Kesix-12 is 2206”. Can the readout agents repeat them exactly?",
      `<b>Codes right at the readout</b>: the share of the 5 codes each readout agent repeats exactly, averaged over the readout agents. <b>Rounds until half arrive</b>: the first round that share reaches 0.5.`, fpEg],
    ["consensus", "Every agent starts with a random vote, 0 or 1, and may change it after hearing its neighbours. Can the whole group agree?",
      `<b>Agreement</b>: the share of agents with the majority vote at the end. <b>Unanimous</b>: every agent votes the same way.`, coEg],
    ["aggregation", "Each of the 7 brain networks holds one secret number between 10 and 99. Can the readout agents collect all 7 and add them up?",
      `<b>All 7 values at the readout</b>: the share of readout agents holding all 7 numbers correctly. <b>Right sum</b>: the share that also adds them up correctly.`, agEg]];
  $("#games").innerHTML = cards.map(([t, q, s, eg]) => `<div class="game"><h3>${icon[t]}${esc(GAME[t])}</h3><p><span class="small" style="display:block;margin-bottom:4px">${esc(TASK[t])}</span>${esc(q)}</p><div class="score">${s}${eg ? `<span class="eg">${esc(eg)}</span>` : ""}</div></div>`).join("");
})();

// ------------------------------------------------------------------ five shapes
(function shapes() {
  const view = netView($("#shape-fig"), {pad: 18, nodeSize: n => 3.2 + 1.1 * Math.sqrt(n.deg), aria: "The network"});
  let cur = null, timer = null;
  const range = $("#shape-step"), build = $("#shape-build");
  function step(j) {
    const s = D.shapes[cur].steps[j];
    view.set({links: s.p, used: new Set(), hotLinks: s.h, vis: new Set(s.n)});
    range.value = j;
    $("#shape-cap").textContent = `Step ${j}: ${s.c}`;
  }
  function stop() { clearInterval(timer); timer = null; build.innerHTML = "&#9654; Build"; }
  build.onclick = () => {
    if (timer) return stop();
    let j = 0; step(0);
    build.innerHTML = "&#10074;&#10074; Pause";
    timer = setInterval(() => { j += 1; if (j >= D.shapes[cur].steps.length) return stop(); step(j); }, reduce ? 300 : 650);
  };
  range.oninput = () => { stop(); step(+range.value); };
  $("#shape-legend").innerHTML = `<span><i class="sq" style="--c:var(--prussian)"></i>input agents (Visual)</span><span><i class="dia" style="--c:var(--carmine)"></i>readout agents (Frontoparietal)</span><span><i style="--c:var(--ink3)"></i>other agents, size = links</span><span><i class="line" style="--c:var(--carmine)"></i>shortcuts, newest links or links between groups</span>`;
  seg($("#shape-pick"), SH.filter(t => D.shapes[t]).map(t => [t, LAB[t], col(t)]), t => {
    stop(); cur = t;
    const b = D.shapes[t];
    view.set({nodes: b.nodes.map(n => ({x: n[0], y: n[1], deg: n[2], shape: shapeOf(n[3], n[4])})), circles: b.circles || []});
    view.set({fill: b.nodes.map(n => n[4] ? "var(--carmine)" : n[3] ? "var(--prussian)" : "var(--ink3)")});
    range.max = b.steps.length - 1;
    step(b.steps.length - 1);
    $("#shape-name").textContent = LONG[t];
    $("#shape-text").textContent = TXT[t];
    const s = b.stats;
    $("#shape-facts").innerHTML = [[s.links, `links among ${s.agents} agents`], [f1(s.average_shortest_path_length), "links on the average shortest path"],
      [f2(s.average_clustering), "clustering: neighbours who are also linked"], [s.degree_max, "links of the best-connected agent"],
      [f1(s.input_readout_mean_distance), "links from an input to a readout agent"], [f1(2 * s.links / s.agents), "links per agent on average"]]
      .map(([v, l]) => `<div><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
    const deg = D.degrees[t] || [], top = Math.max(1, ...deg.map(d => d[1]));
    $("#shape-deg-title").textContent = `How many links each agent has, ${D.meta.maxN} agents (seed 0)`;
    $("#shape-deg").innerHTML = deg.map(([k, c]) => `<div class="r"><span>${k}</span><span class="b" style="--c:${col(t)};width:${c / top * 100}%"></span><span>${c}</span></div>`).join("");
  }, "er");
  const box = $("#structure");
  const metrics = [["average_shortest_path_length", "Average path length (links)"], ["average_clustering", "Clustering"],
    ["degree_max", "Links of the best-connected agent"], ["input_readout_mean_distance", "Links from input to readout"]];
  box.innerHTML = metrics.map(([k, t]) => `<div class="mini"><h4>${esc(t)}</h4><div class="fig" id="st-${k}"></div></div>`).join("");
  metrics.forEach(([k, t]) => {
    const series = shapeSeries(D.structure, s => D.structure[s][k]);
    const top = Math.max(...series.flatMap(s => s.pts.map(p => p[1] + (p[2] || 0))));
    lineChart($("#st-" + k), {series, x: {...xN, label: ""}, y: {min: 0, max: top * 1.08, fmt: v => String(+v.toFixed(k === "average_clustering" ? 1 : 0))}, ml: 34, sd: true, tipFmt: v => (+v).toFixed(k === "average_clustering" ? 2 : 1), aria: t});
  });
})();

// ------------------------------------------------------------------ the study: every run
(function study() {
  const runs = D.runs.map(r => ({id: r[0], task: r[1], topo: r[2], n: r[3], seed: r[4], rem: r[5], gpu: r[6], valid: r[7], h1: r[8], h2: r[9], tok: r[10], min: r[11]}));
  const maxN = D.meta.maxN, games = ["fact_propagation", "consensus", "aggregation"];
  const blocks = [
    ["Every game, every shape, " + sizes.filter(n => n < maxN).join(", ") + " agents", games.flatMap(t => sizes.filter(n => n < maxN).map(n => [`${TASK[t]} · ${n}`, r => r.task === t && r.rem === "intact" && r.n === n]))],
    [`The large groups, ${maxN} agents`, games.map(t => [`${TASK[t]} · ${maxN}`, r => r.task === t && r.rem === "intact" && r.n === maxN])],
    [`Agents removed, aggregation at ${maxN} agents`, [...new Set(runs.filter(r => r.rem !== "intact").map(r => r.rem))].sort((x, y) => (x.startsWith("random") ? 0 : 1) - (y.startsWith("random") ? 0 : 1) || parseFloat(x.split(" ")[1]) - parseFloat(y.split(" ")[1])).map(c => [c.replace("targeted", "hubs first"), r => r.rem === c])]];
  const vals = runs.map(r => r.valid).filter(v => v != null), vlo = Math.min(...vals);
  const modes = {
    score: {label: "Headline score", fill: r => r.h1 == null ? "var(--vn)" : know(r.h1, 1), legend: `<span>0<span class="ramp"></span>1: codes right, agreement, or all 7 values at the readout</span>`},
    gpu: {label: "GPU type", fill: r => r.gpu === "H200" ? "var(--h200)" : r.gpu === "L40S" ? "var(--l40s)" : "var(--ink3)", legend: `<span><i class="sq" style="--c:var(--l40s)"></i>L40S</span><span><i class="sq" style="--c:var(--h200)"></i>H200</span>`},
    valid: {label: "Valid replies", fill: r => know((r.valid - vlo) / (1 - vlo || 1), 1), legend: `<span>${(vlo * 100).toFixed(1)} %<span class="ramp"></span>100 % of the replies valid</span>`}};
  const m = $("#matrix");
  let h = `<div class="mgrid" style="grid-template-columns:minmax(8em,13em) repeat(${SH.length},max-content)"><div></div>${SH.map(t => `<div class="mh" style="--c:${col(t)}"><i></i>${LAB[t]}</div>`).join("")}`;
  blocks.forEach(([title, rows]) => {
    h += `<div class="mb">${esc(title)}</div>`;
    rows.forEach(([lab, pick]) => {
      const sel = runs.filter(pick);
      if (!sel.length) return;
      h += `<div class="ml" title="${esc(lab)}">${esc(lab)}</div>` + SH.map(t => `<div class="cells">${sel.filter(r => r.topo === t).sort((x, y) => x.seed - y.seed).map(r => `<span class="c" tabindex="0" data-id="${esc(r.id)}"></span>`).join("")}</div>`).join("");
    });
  });
  m.innerHTML = h + "</div>";
  const byId = new Map(runs.map(r => [r.id, r]));
  const paint = mode => { $$(".c", m).forEach(c => { c.style.setProperty("--c", modes[mode].fill(byId.get(c.dataset.id))); }); $("#matrix-legend").innerHTML = modes[mode].legend; };
  seg($("#matrix-mode"), Object.entries(modes).map(([k, v]) => [k, v.label]), paint, "score");
  const tipFor = (ev, c) => {
    const r = byId.get(c.dataset.id);
    if (!r) return;
    const heads = {fact_propagation: ["codes right at the readout", "rounds until half arrived"], consensus: ["agreement", "unanimous"], aggregation: ["all 7 values at the readout", "right sum"]}[r.task];
    showTip(ev, `<b>${esc(TASK[r.task])} · ${esc(LAB[r.topo])} · ${r.n} agents</b><br>seed ${r.seed} · ${esc(r.rem)} · ${esc(r.gpu || "no GPU")}<br>${esc(heads[0])}: <b>${f2(r.h1)}</b><br>${esc(heads[1])}: <b>${f2(r.h2)}</b><br>valid replies: <b>${pc(r.valid)}</b> · ${r.min != null ? r.min.toFixed(1) : "–"} min`);
  };
  m.addEventListener("pointerover", ev => { const c = ev.target.closest(".c"); if (c) tipFor(ev, c); });
  m.addEventListener("pointermove", ev => { const c = ev.target.closest(".c"); if (c) tipFor(ev, c); else hideTip(); });
  m.addEventListener("pointerleave", hideTip);
  m.addEventListener("focusin", ev => { const c = ev.target.closest(".c"); if (c) { const bx = c.getBoundingClientRect(); tipFor({clientX: bx.right, clientY: bx.bottom}, c); } });
  m.addEventListener("focusout", hideTip);
  const mt = D.meta, gh = mt.gpuHours || {};
  $("#study-facts").innerHTML = [[mt.calls.toLocaleString("en-US"), "model calls, retries included"], [kfmt(mt.tokens), "tokens read and written"],
    [mt.messages.toLocaleString("en-US"), `messages delivered, ${mt.dropped} dropped`], [(mt.gpuHoursTotal ?? Object.values(gh).reduce((a, b) => a + b, 0)).toFixed(1), "GPU-hours: " + Object.entries(gh).map(([g, h]) => `${g} ${h}`).join(", ")]]
    .map(([v, l]) => `<div><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
})();

// ------------------------------------------------------------------ results: charts
function sizePicker(span, onPick) {
  if (!span) return;
  span.innerHTML = `<span class="seg" role="group" aria-label="Group size" style="vertical-align:middle;margin-left:6px"></span>`;
  seg(span.firstChild, sizes.map(n => [n, String(n)]), v => onPick(+v), String(sizes[sizes.length - 1]));
}
function roundsChart(id, task, yLabel) {
  let el = $("#" + id);
  if (!el) return;
  sizePicker($(`.sizepick[data-for="${id}"]`), n => {
    const series = shapeSeries(D.rounds[task] || {}, t => (D.rounds[task][t][String(n)] || []).map(p => [p[0], p[1]]));
    const cfg = {series, x: xR, y: {min: 0, max: 1}, sd: false, spread: false, aria: yLabel, table: id, caption: `${n} agents`};
    const fresh = el.cloneNode(false);  // a fresh element: no listeners or observer of the old chart
    el.replaceWith(fresh);
    el = fresh;
    const redraw = lineChart(fresh, cfg);
    redraw();
    const d = $(`details[data-table="${id}"]`);
    if (d) d.querySelectorAll(".scroll, p").forEach(x => x.remove());
    if (d && d.open) d.insertAdjacentHTML("beforeend", tableHtml(cfg));
  });
}
(function results() {
  const R = D.results, st = Object.fromEntries((D.stats || []).map(p => [p.task, p]));
  const t50 = shapeSeries(R.fact_propagation.propagation_delay_t50);
  const top = Math.max(...t50.flatMap(s => s.pts.map(p => p[1] + (p[2] || 0))));
  lineChart($("#fact-t50"), {series: t50, x: xN, y: {min: 0, max: Math.ceil(top + 0.3), fmt: v => String(v)}, tipFmt: v => (+v).toFixed(2), aria: "Rounds until half of the codes arrive", table: "fact-t50"});
  roundsChart("fact-rounds", "fact_propagation", "Codes right at the readout per round");
  lineChart($("#cons-agree"), {series: shapeSeries(R.consensus.agreement_ratio), x: xN, y: {min: 0, max: 1}, aria: "Agreement", table: "cons-agree"});
  roundsChart("cons-rounds", "consensus", "Agreement per round");
  lineChart($("#agg-complete"), {series: shapeSeries(R.aggregation.values_complete), x: xN, y: {min: 0, max: 1}, aria: "All 7 values at the readout", table: "agg-complete"});
  lineChart($("#agg-sum"), {series: shapeSeries(R.aggregation.sum_accuracy), x: xN, y: {min: 0, max: 1}, refs: D.baseline.aggregation ? [{label: "one agent alone", color: "var(--ink2)", pts: D.baseline.aggregation}] : [], aria: "Right sum", table: "agg-sum"});
  // the sentences, from the data
  const last = s => s.pts[s.pts.length - 1];
  const maxN = D.meta.maxN;
  const at = (obj, n) => SH.filter(t => obj[t]).map(t => [t, (obj[t].find(p => p[0] === n) || [])[1]]);
  const rf = at(R.fact_propagation.readout_fidelity, maxN), tt = at(R.fact_propagation.propagation_delay_t50, maxN);
  const minRf = Math.min(...rf.map(x => x[1])), maxRf = Math.max(...rf.map(x => x[1]));
  const sorted = tt.slice().sort((a, b) => a[1] - b[1]);
  $("#fact-lede").textContent = `In every shape the readout agents end up with the codes (codes right at the readout at ${maxN} agents: ${minRf === maxRf ? f2(minRf) + " everywhere" : f2(minRf) + " to " + f2(maxRf)}). What differs is speed: at ${maxN} agents ${LAB[sorted[0][0]]} gets half of the codes to the readout in ${f1(sorted[0][1])} rounds, ${sorted.slice(1).map(([t, v]) => `${LAB[t]} in ${f1(v)}`).join(", ")}.`;
  const fs = st.fact_propagation;
  if (fs) {
    const plainSig = Object.entries(fs.terms).filter(([, v]) => v.plain && v.plain[3] < 0.05);
    const structSig = Object.entries(fs.terms).filter(([, v]) => v.struct && v.struct[3] < 0.05);
    $("#fact-verdict").textContent = plainSig.length ? "The shape matters, for speed" : "No significant difference between shapes";
    const pRange = plainSig.length ? `p ${plainSig.every(([, v]) => v.plain[3] < 0.01) ? "< 0.01" : "< 0.05"}` : "";
    $("#fact-stat").textContent = `Statistics, ${span(fs.sizes)} (${fs.runs} runs): ${plainSig.length ? `${plainSig.map(([t]) => LAB[t]).join(", ")} ${plainSig.length > 1 ? "are" : "is"} slower than ER (${pRange}).` : "no shape differs significantly from ER."} ${structSig.length ? `With path length, clustering, the biggest hub and the input-to-readout distance in the model, ${structSig.map(([t, v]) => `${LAB[t]} (${sgn(v.struct[0])} rounds, ${pf(v.struct[3])})`).join(" and ")} stay${structSig.length > 1 ? "" : "s"} slower: the group structure itself slows the spread.` : "Once the structure is in the model, no shape differs significantly from ER."}`;
  }
  const ag = at(R.consensus.agreement_ratio, maxN), un = R.consensus.consensus_reached;
  const big = SH.flatMap(t => (un[t] || []).filter(p => p[0] >= 28)), unanimous = big.reduce((a, p) => a + p[1] * p[3], 0), total = big.reduce((a, p) => a + p[3], 0);
  $("#cons-lede").textContent = `Agreement falls as groups grow: at ${maxN} agents ${f2(Math.min(...ag.map(x => x[1])))} to ${f2(Math.max(...ag.map(x => x[1])))} of the agents share the majority vote, and from 28 agents up ${Math.round(unanimous)} of ${total} runs ended unanimous. The five shapes stay close together at every size.`;
  const cs = st.consensus;
  if (cs) {
    const sig = Object.entries(cs.terms).filter(([, v]) => v.plain && v.plain[3] < 0.05);
    $("#cons-verdict").textContent = sig.length ? "The shape matters" : "No significant difference between shapes";
    $("#cons-verdict").classList.toggle("no", !sig.length);
    const ps = Object.values(cs.terms).map(v => v.plain && v.plain[3]).filter(p => p != null);
    const n2 = cs.other && cs.other.log2_n;
    $("#cons-stat").textContent = `Statistics, ${span(cs.sizes)} (${cs.runs} runs): ${n2 ? `agreement changes by ${sgn(n2[0])} per doubling of the group (${pf(n2[3])}); ` : ""}${sig.length ? sig.map(([t]) => LAB[t]).join(", ") + " differ from ER." : `we did not find statistically significant differences between topologies in consensus performance (each shape against ER: smallest ${pf(Math.min(...ps))}).`}`;
  }
  const vc = at(R.aggregation.values_complete, maxN), sa = at(R.aggregation.sum_accuracy, maxN);
  const single = (D.baseline.aggregation || []).find(p => p[0] === maxN);
  $("#agg-lede").textContent = `At ${maxN} agents ${pc(Math.min(...vc.map(x => x[1])))} to ${pc(Math.max(...vc.map(x => x[1])))} of the readout agents collect all 7 values, but only ${pc(Math.min(...sa.map(x => x[1])))} to ${pc(Math.max(...sa.map(x => x[1])))} get the sum right${single ? `, while one agent alone with all 7 numbers gets it right in ${pc(single[1])} of runs` : ""}. The bottleneck is the model's arithmetic, not the network.`;
  const as = st.aggregation;
  if (as) {
    const sig = Object.entries(as.terms).filter(([, v]) => v.plain && v.plain[3] < 0.05);
    $("#agg-verdict").textContent = sig.length ? "The shape matters" : "No significant difference between shapes";
    $("#agg-verdict").classList.toggle("no", !sig.length);
    const n2 = as.other && as.other.log2_n;
    $("#agg-stat").textContent = `Statistics, ${span(as.sizes)} (${as.runs} runs): ${n2 ? `the share with all 7 values changes by ${sgn(n2[0])} per doubling of the group (${pf(n2[3])}); ` : ""}${sig.length ? sig.map(([t]) => LAB[t]).join(", ") + " differ from ER." : "no shape differs significantly from ER."}`;
  }
  const eg = D.example && D.example.games.aggregation;
  if (eg && eg.answer) {
    $("#agg-eg-title").textContent = `What a readout agent actually answered (${D.example.n} agents, ER)`;
    const ri = D.example.nodes.findIndex(n => n.id === eg.answer.agent), first = eg.rounds.find(x => x.val[ri] === 7);
    const right = +eg.answer.sum === +eg.truth.sum;
    $("#agg-eg-text").textContent = `Agent ${eg.answer.agent} ${first ? `collected every value correctly by round ${first.r}` : "collected some of the values"}, then ${right ? "added them up correctly." : "added them up wrongly. This is the typical failure at every size."}`;
    const vals = eg.answer.values || {}, truth = eg.truth.values;
    $("#agg-eg").innerHTML = Object.keys(truth).map(k => `<div><span>${esc(ROLE[k] || k)}</span><b>${esc(vals[k] ?? "–")}</b><span>${+vals[k] === +truth[k] ? "right" : "true " + esc(truth[k])}</span></div>`).join("") + `<div class="sum"><span>its sum</span><b>${esc(eg.answer.sum)}</b><span>true ${esc(eg.truth.sum)}</span></div>`;
  } else { $("#agg-eg-title").closest(".card").hidden = true; }
})();

// ------------------------------------------------------------------ results: replays
function busiest(rows, top) {  // the round in which the agents differ the most
  let best = rows.length - 1, bv = -1;
  rows.forEach((row, r) => {
    const xs = row.map(v => Math.max(0, v) / top), m = xs.reduce((a, b) => a + b, 0) / xs.length;
    const v = xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length;
    if (v > bv + 1e-9) { bv = v; best = r; }
  });
  return best;
}
function replayBlock(task) {
  const fig = $(`[data-replay="${task}"]`), side = $(`[data-replay-side="${task}"]`), ctrlEl = $(`[data-replay-ctrl="${task}"]`);
  if (!fig || !D.replays[task]) return;
  const view = netView(fig, {pad: 16, nodeSize: () => 4.6, aria: "A real run"});
  const top = task === "fact_propagation" ? 5 : 7;
  const fillOf = v => task === "consensus" ? voteFill(v) : know(v, top);
  $(`[data-replay-legend="${task}"]`).innerHTML = (task === "consensus" ? `<span><i style="--c:var(--v0)"></i>vote 0</span><span><i style="--c:var(--v1)"></i>vote 1</span><span><i style="--c:var(--vn)"></i>no valid vote</span>`
    : `<span>knows nothing<span class="ramp"></span>${task === "fact_propagation" ? "all 5 codes" : "all 7 values"}</span>`)
    + (task === "fact_propagation" ? `<span><i class="sq" style="--c:var(--ink2)"></i>input agents</span>` : "") + `<span><i class="dia" style="--c:var(--ink2)"></i>readout agents</span><span><i class="line" style="--c:var(--ink2)"></i>link used this round</span>`;
  const name = {fact_propagation: "Codes right at the readout", consensus: "Agents with the majority vote", aggregation: "Readout agents with all 7 values"}[task];
  let cur = null, rep = null;
  side.innerHTML = `<div class="k"><span class="small" data-r></span></div><div class="k" style="margin-top:6px"><span class="who">${esc(name)}</span><span class="v" data-v></span></div><div data-spark style="margin-top:8px"></div><p class="small" data-txt style="margin-top:10px"></p>`;
  const show = r => {
    if (!rep) return;
    view.set({fill: rep.val[r].map(fillOf), used: new Set(rep.used[r] || [])});
    side.querySelector("[data-r]").textContent = r === 0 ? "Before round 1" : `Round ${r} of ${rep.val.length - 1}`;
    side.querySelector("[data-v]").textContent = f2(rep.score[r]);
    spark(side.querySelector("[data-spark]"), rep.score, r, col(cur));
    const v = rep.val[r], n = v.length;
    let txt = "";
    if (task === "fact_propagation") txt = `${v.filter(x => x === 5).length} of ${n} agents hold all 5 codes.`;
    else if (task === "consensus") txt = `${v.filter(x => x === 0).length} vote 0, ${v.filter(x => x === 1).length} vote 1${v.filter(x => x < 0).length ? `, ${v.filter(x => x < 0).length} without a valid vote` : ""}.`;
    else txt = `${v.filter(x => x === 7).length} of ${n} agents hold all 7 values.`;
    side.querySelector("[data-txt]").textContent = `${txt} ${(rep.used[r] || []).length} of the ${D.shapes[cur].edges.length} links carried a message this round. Seed ${rep.seed}.`;
  };
  const stp = stepper(ctrlEl, 10, show, {start: 0, every: 1100});
  seg($(`[data-replay-pick="${task}"]`), SH.filter(t => D.replays[task][t]).map(t => [t, LAB[t], col(t)]), t => {
    stp.stop(); cur = t; rep = D.replays[task][t];
    const b = D.shapes[t];
    view.set({nodes: b.nodes.map(n => ({x: n[0], y: n[1], shape: shapeOf(task === "fact_propagation" && n[3], n[4])})), circles: b.circles || [], links: b.edges});
    stp.setMax(rep.val.length - 1);
    stp.go(busiest(rep.val, task === "consensus" ? 1 : top), false);
  }, "er");
}
["fact_propagation", "consensus", "aggregation"].forEach(replayBlock);

// ------------------------------------------------------------------ breaking the network
(function breaking() {
  const B = D.robust;
  if (!B) { $("#breaking").hidden = true; return; }
  const view = netView($("#dmg-fig"), {pad: 16, nodeSize: () => 4.2, aria: "The damaged network"});
  let t = "ba", c = "targeted-10", cell = null;
  $("#dmg-legend").innerHTML = `<span>knows no value<span class="ramp"></span>all 7 values</span><span><i class="dia" style="--c:var(--ink2)"></i>readout agents</span><span><i class="x" style="--c:var(--ink3)"></i>removed agent</span><span><i class="line" style="--c:var(--ink2)"></i>link used this round</span>`;
  const side = $("#dmg-side");
  const show = r => {
    if (!cell) return;
    const rep = cell.replay;
    view.set({fill: (() => { const f = []; rep.alive.forEach((i, k) => { f[i] = know(rep.val[r][k], 7); }); return f; })(), used: new Set(rep.used[r] || [])});
    side.querySelector("[data-r]").textContent = r === 0 ? "Before round 1" : `Round ${r} of ${rep.val.length - 1}, seed ${rep.seed}`;
    side.querySelector("[data-v]").textContent = f2(rep.score[r]);
    spark(side.querySelector("[data-spark]"), rep.score, r, col(t));
  };
  const ctrl = stepper($("#dmg-ctrl"), 10, show, {start: 10, every: 1000});
  function pick() {
    const S = B.shapes[t];
    if (!S || !S.cells[c]) return;
    cell = S.cells[c];
    const rep = cell.replay, alive = new Set(rep.alive), n = S.nodes.length;
    const gone = [...Array(n).keys()].filter(i => !alive.has(i));
    view.set({nodes: S.nodes.map(x => ({x: x[0], y: x[1], shape: shapeOf(0, x[4])})), circles: S.circles || [], gone, links: rep.edges});
    view.set({vis: alive});
    side.innerHTML = `<div class="facts" style="margin:0;grid-template-columns:repeat(2,minmax(0,1fr))"><div><b>${alive.size} of ${n}</b><span>agents left</span></div><div><b>${pc(cell.largest)}</b><span>of them in the largest piece${cell.pieces > 1.05 ? `, about ${Math.round(cell.pieces)} pieces in all` : ""}</span></div><div><b>${f2(cell.limit)}</b><span>what the graph allows: readout agents it still connects to all 7 values</span></div><div><b style="color:${col(t)}">${f2(cell.got)}</b><span>arrived: readout agents with all 7 values, mean of ${cell.runs} runs</span></div></div><p class="what">${esc(story(t, c, cell))}</p><div class="k"><span class="small" data-r></span></div><div class="k"><span class="who">This run, readout agents with all 7 values</span><span class="v" data-v></span></div><div data-spark></div>`;
    ctrl.setMax(rep.val.length - 1); ctrl.stop(); ctrl.go(rep.val.length - 1, false);
  }
  function story(t, c, x) {
    if (c === "intact") return `Nothing removed: the ${LAB[t]} graph lets every readout agent be reached by all 7 values (${f2(x.limit)}), and ${f2(x.got)} got them.`;
    const gap = (x.limit ?? 0) - (x.got ?? 0);
    if ((x.limit ?? 1) < 0.75) return `${condLabel(c)} breaks ${LAB[t]} into about ${Math.round(x.pieces)} pieces: only ${pc(x.limit)} of the readout agents can still be reached by all 7 values, and ${pc(x.got)} got them. The graph itself is the limit.`;
    if (gap > 0.25) return `${LAB[t]} stays in one piece (the graph allows ${f2(x.limit)}), yet only ${f2(x.got)} got all 7 values: the values get lost on the way, over ${f1(x.hops)} links on average.`;
    return `${LAB[t]} copes: the graph allows ${f2(x.limit)} and ${f2(x.got)} arrived; paths stay short (${f1(x.hops)} links on average).`;
  }
  seg($("#dmg-shape"), SH.filter(s => B.shapes[s]).map(s => [s, LAB[s], col(s)]), v => { t = v; pick(); }, "ba");
  const CONDS = B.conds || ["intact"];
  if (!CONDS.includes(c)) c = CONDS[CONDS.length > 3 ? 3 : CONDS.length - 1];
  seg($("#dmg-cond"), CONDS.map(k => [k, condLabel(k)]), v => { c = v; pick(); }, c);
  // findings, from the data
  const cellOf = (s, k) => (B.shapes[s] || {cells: {}}).cells[k];
  const cards = [];
  const ba10 = cellOf("ba", "random-10"), bat = cellOf("ba", "targeted-10");
  if (ba10 && bat) cards.push(["BA: robust to chance, fragile to attack", `Removed at random, its hubs mostly survive: ${f2(ba10.got)} of the readout agents still got all 7 values. Remove the best-connected 10 % and the graph breaks into about ${Math.round(bat.pieces)} pieces: the graph allows ${f2(bat.limit)} and ${f2(bat.got)} arrived. The classic scale-free result, now with language-model agents.`]);
  const ws10 = cellOf("ws", "random-10"), ws30 = cellOf("ws", "random-30");
  if (ws10 && ws30) cards.push(["WS: connected, but the values get lost", `With 10 % removed at random the WS graph still allows ${f2(ws10.limit)}, yet only ${f2(ws10.got)} arrived (${f2(ws30.got)} at 30 %). Its paths are the longest and it is by far the most clustered shape: much of what an agent hears, its neighbours already know.`]);
  const worst = CONDS.filter(k => k.startsWith("targeted-")).slice(-1)[0];
  const t30 = worst ? SH.map(s => cellOf(s, worst)).filter(Boolean) : [];
  if (t30.length && Math.max(...t30.map(x => x.limit)) < 0.5) cards.push([`${condLabel(worst)}: every shape breaks`, `With the best-connected 30 % gone, no shape keeps its readout agents connected (the graph allows at most ${f2(Math.max(...t30.map(x => x.limit)))}), and at most ${f2(Math.max(...t30.map(x => x.got)))} arrived.`]);
  $("#break-findings").innerHTML = cards.map(([h, p]) => `<div class="card"><h3>${esc(h)}</h3><p>${esc(p)}</p></div>`).join("");
  const an = B.anova || {}, sig = Object.entries(an).filter(([, p]) => p < 0.05);
  $("#break-verdict").textContent = sig.length ? "The shape matters, clearly" : "No significant difference between shapes";
  // removal lines
  ["random", "targeted"].forEach(mode => {
    const levels = CONDS.filter(k => k.startsWith(mode + "-")).map(k => [+k.split("-")[1], k]);
    const xs = [[0, "intact"], ...levels];
    const series = SH.filter(s => B.shapes[s]).map(s => ({key: s, label: LAB[s], color: col(s), pts: xs.map(([x, k]) => { const q = cellOf(s, k); return q ? [x, q.got, q.gotSd] : [x, null]; })}));
    lineChart($("#rm-" + mode), {series, x: {ticks: xs.map(p => p[0]), label: mode === "random" ? "% removed at random" : "% removed, hubs first", name: "% removed", tip: v => `${v} % removed`}, y: {min: 0, max: 1}, aria: "All 7 values arrived", table: `rm:${mode}`, caption: mode === "random" ? "Removed at random" : "Best-connected first", ml: 36});
  });
  // what the graph allows, and what arrived: damage down the side, shapes across
  const shown = SH.filter(s => B.shapes[s]);
  $("#dumb").innerHTML = `<div class="dgrid" style="grid-template-columns:9em repeat(${shown.length},minmax(0,1fr))"><div></div>${shown.map(s => `<div class="dh" style="--c:${col(s)}"><i></i>${LAB[s]}</div>`).join("")}` + CONDS.map(k => `<div class="dl">${esc(condLabel(k))}</div>` + shown.map(s => {
    const q = cellOf(s, k);
    if (!q) return "<div></div>";
    const a = Math.min(q.got, q.limit) * 100, b = Math.max(q.got, q.limit) * 100;
    return `<div class="dc" style="--c:${col(s)}"><span class="dumb"><span class="track" style="position:relative;height:24px;display:block"><span class="span" style="left:${a}%;width:${b - a}%"></span><span class="lim" style="left:${q.limit * 100}%"></span><span class="got" style="left:${q.got * 100}%"></span></span></span><small>${f2(q.got)} of ${f2(q.limit)}</small></div>`;
  }).join("")).join("") + "</div>";
  // relay scatter
  const pts = B.points || [], hops = pts.map(p => p[3]), hlo = Math.floor(Math.min(...hops)), hhi = Math.ceil(Math.max(...hops));
  const sp = B.spearman;
  $("#relay-cap").textContent = `Each dot is one run where the damaged graph still allowed something: the links a readout agent needs to reach all 7 values, against the share of the possible readout agents that got them.${sp ? ` Over all ${sp.runs} runs, Spearman ρ = ${sp.rho.toFixed(2)} (${pf(sp.p)}).` : ""}`;
  $("#relay").innerHTML = SH.filter(s => B.shapes[s]).map(s => `<div class="mini"><h4><span style="color:${col(s)}">&#9679;</span> ${LAB[s]}</h4><div class="fig" id="relay-${s}" style="min-height:190px"></div></div>`).join("");
  SH.filter(s => B.shapes[s]).forEach(s => {
    const el = $("#relay-" + s), mine = pts.filter(p => p[0] === s);
    mount(el, (W, H) => {
      const m = {l: 30, r: 8, t: 8, b: 26}, iw = W - m.l - m.r, ih = H - m.t - m.b;
      const X = v => m.l + (v - hlo) / (hhi - hlo || 1) * iw, Y = v => m.t + (1 - v) * ih;
      const xt = niceTicks(hlo, hhi, W < 200 ? 2 : 3);
      el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${LAB[s]}"><g class="grid">${[0, 0.5, 1].map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join("")}</g>${[0, 0.5, 1].map(v => `<text class="tick" x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("")}${xt.map(v => `<text class="tick" x="${X(v)}" y="${H - 6}" text-anchor="middle">${v}</text>`).join("")}${mine.map(p => `<circle cx="${X(p[3])}" cy="${Y(p[4])}" r="4.5" style="fill:${col(s)};stroke:var(--bg)" stroke-width="1.5" data-t="${esc(`${LAB[s]}, ${condLabel(p[1])}, seed ${p[2]}: needs ${p[3]} links; ${f2(p[5])} arrived of ${f2(p[6])} possible`)}"/>`).join("")}</svg>`;
    });
    el.addEventListener("pointermove", ev => { const c = ev.target.closest("circle[data-t]"); if (c) showTip(ev, esc(c.dataset.t)); else hideTip(); });
    el.addEventListener("pointerleave", hideTip);
  });
})();

// ------------------------------------------------------------------ is it the shape?
(function why() {
  const panels = D.stats || [];
  const box = $("#forest");
  box.innerHTML = panels.map((p, k) => `<div class="mini"><h4>${esc(p.title)}</h4><p class="small" style="margin:0">difference from ER, ${p.task === "fact_propagation" ? "rounds" : "share"}</p><div class="fig" id="forest-${k}" style="min-height:230px"></div></div>`).join("");
  panels.forEach((p, k) => {
    const el = $("#forest-" + k), terms = SH.filter(t => t !== "er" && p.terms[t]);
    const all = terms.flatMap(t => ["plain", "struct"].flatMap(m => p.terms[t][m] ? [p.terms[t][m][1], p.terms[t][m][2]] : []));
    const lo = Math.min(0, ...all), hi = Math.max(0, ...all), pad = (hi - lo) * 0.08;
    mount(el, (W, H) => {
      const m = {l: 70, r: 12, t: 8, b: 26}, iw = W - m.l - m.r, ih = H - m.t - m.b;
      const X = v => m.l + (v - lo + pad) / (hi - lo + 2 * pad) * iw, row = ih / terms.length;
      const xt = niceTicks(lo, hi, W < 260 ? 3 : 4);
      let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(p.title)}"><g class="grid">${xt.map(v => `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${m.t + ih}"/>`).join("")}</g><line x1="${X(0)}" x2="${X(0)}" y1="${m.t}" y2="${m.t + ih}" style="stroke:var(--ink3)"/>`;
      s += xt.map(v => `<text class="tick" x="${X(v)}" y="${H - 6}" text-anchor="middle">${v > 0 ? "+" : ""}${+v.toFixed(2)}</text>`).join("");
      terms.forEach((t, i) => {
        const y0 = m.t + row * (i + 0.5);
        s += `<text x="${m.l - 10}" y="${y0 + 4}" text-anchor="end" style="fill:var(--ink)">${LAB[t]}</text>`;
        [["plain", -7, "var(--ink3)"], ["struct", 7, "var(--prussian)"]].forEach(([mm, dy, c]) => {
          const v = p.terms[t][mm];
          if (!v) return;
          s += `<line x1="${X(v[1])}" x2="${X(v[2])}" y1="${y0 + dy}" y2="${y0 + dy}" style="stroke:${c}" stroke-width="2"/><circle cx="${X(v[0])}" cy="${y0 + dy}" r="5" style="fill:${c};stroke:var(--bg)" stroke-width="2" data-t="${esc(`${LAB[t]} vs ER, ${mm === "plain" ? "shape only" : "with graph structure"}: ${sgn(v[0])} [${sgn(v[1])}, ${sgn(v[2])}], ${pf(v[3])}`)}"/>`;
        });
      });
      el.innerHTML = s + "</svg>";
    });
    el.addEventListener("pointermove", ev => { const c = ev.target.closest("circle[data-t]"); if (c) showTip(ev, esc(c.dataset.t)); else hideTip(); });
    el.addEventListener("pointerleave", hideTip);
  });
  const f = panels.find(p => p.task === "fact_propagation");
  if (f) {
    const o = f.other || {}, bits = [];
    if (o.average_clustering) bits.push(`more clustering (${sgn(o.average_clustering[0])} rounds from none to full, ${pf(o.average_clustering[3])})`);
    if (o.input_readout_mean_distance) bits.push(`a longer distance from the input to the readout agents (${sgn(o.input_readout_mean_distance[0])} rounds per link, ${pf(o.input_readout_mean_distance[3])})`);
    const stay = SH.filter(t => f.terms[t] && f.terms[t].struct && f.terms[t].struct[3] < 0.05);
    $("#why-stat").textContent = `For fact propagation, ${bits.join(" and ")} slow the spread, and they explain the delays of ${SH.filter(t => t !== "er" && f.terms[t] && !stay.includes(t)).map(t => LAB[t]).join(" and ") || "no shape"}. ${stay.length ? `${stay.map(t => LAB[t]).join(" and ")} stay slower even then: the groups themselves slow the spread, probably because the codes must cross the few links between groups.` : ""} With three runs per condition, read the intervals rather than single p-values; the full tables are in the report's regression file.`;
  }
})();

// ------------------------------------------------------------------ checks
(function checks() {
  const G = D.gpu || {}, ck = G.check;
  const gpuCol = g => g === "H200" ? "var(--h200)" : g === "L40S" ? "var(--l40s)" : "var(--ink3)";
  if (ck && ck.pairs.length) {
    const ga = ck.pairs[0].a.gpu, gb = ck.pairs[0].b.gpu;
    const mean = (k, side) => ck.pairs.reduce((a, p) => a + p[side][k], 0) / ck.pairs.length;
    $("#gpu-cap").textContent = `The ${ck.pairs.length} runs we checked ran on an ${ga} in the study; we ran them again on an ${gb} with the same graphs, roles, values and settings. The wording of the replies changed from round 1 on, so each run took a different path, but the scores did not move in one direction: all 7 values ${f2(mean("vc", "a"))} on ${ga}, ${f2(mean("vc", "b"))} on ${gb}. The GPU adds noise like another seed, not a bias.`;
    $("#gpu-legend").innerHTML = `<span><i style="--c:${gpuCol(ga)}"></i>${esc(ga)}</span><span><i style="--c:${gpuCol(gb)}"></i>${esc(gb)}</span><span><i class="line" style="--c:var(--rule2)"></i>the same run</span>`;
    ["vc", "pa"].forEach(k => {
      const el = $("#gpu-" + k);
      mount(el, (W, H) => {
        const m = {l: 30, r: 10, t: 10, b: 26}, iw = W - m.l - m.r, ih = H - m.t - m.b;
        const X = side => m.l + (side === "a" ? 0.25 : 0.75) * iw, Y = v => m.t + (1 - v) * ih;
        el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="GPU check"><g class="grid">${[0, 0.5, 1].map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join("")}</g>${[0, 0.5, 1].map(v => `<text class="tick" x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("")}<text class="tick" x="${X("a")}" y="${H - 6}" text-anchor="middle">${esc(ga)}</text><text class="tick" x="${X("b")}" y="${H - 6}" text-anchor="middle">${esc(gb)}</text>${ck.pairs.map(p => `<line x1="${X("a")}" x2="${X("b")}" y1="${Y(p.a[k])}" y2="${Y(p.b[k])}" style="stroke:var(--rule2)" stroke-width="1.5"/><circle cx="${X("a")}" cy="${Y(p.a[k])}" r="5.5" style="fill:${gpuCol(p.a.gpu)};stroke:var(--bg)" stroke-width="2"/><circle cx="${X("b")}" cy="${Y(p.b[k])}" r="5.5" style="fill:${gpuCol(p.b.gpu)};stroke:var(--bg)" stroke-width="2"/>`).join("")}</svg>`;
      });
    });
    const same = Object.entries(ck.identical || {});
    const meanPts = [];
    if (same.length) for (let r = 1; r <= 10; r++) { const v = same.map(([, s]) => (s.find(p => p[0] === r) || [])[1]).filter(x => x != null); if (v.length) meanPts.push([r, v.reduce((a, b) => a + b, 0) / v.length]); }
    lineChart($("#gpu-same"), {series: [...same.map(([lab, s], i) => ({key: "s" + i, label: `run ${i + 1}`, color: "var(--rule2)", pts: s})), {key: "mean", label: "mean", color: "var(--prussian)", pts: meanPts}],
      x: {...xR, label: "", ticks: [1, 4, 7, 10]}, y: {min: 0, max: 1, fmt: v => Math.round(v * 100) + "%"}, sd: false, spread: false, dots: false, ml: 40, tipFmt: v => Math.round(v * 100) + " %", aria: "Identical replies per round", table: "gpu"});
  } else { $("#gpu-vc").closest(".panel").hidden = true; }
  const split = G.split || {};
  const blocks = [["large", `${D.meta.maxN} agents, intact`], ["removal", "agents removed"]].filter(([k]) => split[k]);
  const gpus = [...new Set(blocks.flatMap(([k]) => Object.values(split[k]).flatMap(o => Object.keys(o))))].sort();
  $("#split-legend").innerHTML = gpus.map(g => `<span><i class="sq" style="--c:${gpuCol(g)}"></i>${esc(g)}</span>`).join("");
  $("#split").innerHTML = blocks.map(([k, title]) => `<div class="small" style="margin:10px 0 4px"><b>${esc(title)}</b></div>` + SH.filter(t => split[k][t]).map(t => {
    const o = split[k][t], tot = Object.values(o).reduce((a, b) => a + b, 0) || 1;
    return `<div style="display:grid;grid-template-columns:5.5em minmax(0,1fr) 4em;gap:10px;align-items:center;margin:4px 0;font:13px/1 var(--sans)"><span>${LAB[t]}</span><span style="display:flex;height:14px;gap:2px">${gpus.map(g => o[g] ? `<span title="${esc(g)}: ${o[g]}" style="width:${o[g] / tot * 100}%;background:${gpuCol(g)};border-radius:3px"></span>` : "").join("")}</span><span class="num" style="color:var(--ink2)">${gpus.map(g => o[g] || 0).join(" / ")}</span></div>`;
  }).join("")).join("");
  // validity strip
  const V = D.validity || {}, el = $("#valid"), tasks = Object.keys(V);
  const lo = Math.min(0.8, ...tasks.flatMap(t => V[t])) - 0.01;
  let seed = 7;
  const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const jit = tasks.map(t => V[t].map(() => rnd() - 0.5));
  mount(el, (W, H) => {
    const m = {l: 44, r: 12, t: 12, b: 28}, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const X = i => m.l + (i + 0.5) / tasks.length * iw, Y = v => m.t + (1 - (v - lo) / (1 - lo)) * ih;
    const yt = [0.8, 0.85, 0.9, 0.95, 1].filter(v => v >= lo);
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Valid replies per run"><g class="grid">${yt.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join("")}</g>${yt.map(v => `<text class="tick" x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${Math.round(v * 100)}%</text>`).join("")}<line x1="${m.l}" x2="${W - m.r}" y1="${Y(0.8)}" y2="${Y(0.8)}" style="stroke:var(--carmine)" stroke-width="1.5"/><text x="${W - m.r}" y="${Y(0.8) - 6}" text-anchor="end" style="fill:var(--carmine)">the 80 % rule</text>${tasks.map((t, i) => `<text class="tick" x="${X(i)}" y="${H - 6}" text-anchor="middle">${esc(TASK[t])}</text>` + V[t].map((v, j) => `<circle cx="${X(i) + jit[i][j] * iw / tasks.length * 0.6}" cy="${Y(v)}" r="3.4" style="fill:var(--prussian)" opacity=".55"/>`).join("")).join("")}</svg>`;
  });
  // longest prompt
  const C = (D.costs || {}).context || {};
  const series = SH.map(t => {
    const byN = {};
    Object.values(C).forEach(o => (o[t] || []).forEach(p => { (byN[p[0]] = byN[p[0]] || []).push(p[1]); }));
    return {key: t, label: LAB[t], color: col(t), pts: Object.entries(byN).map(([n, v]) => [+n, v.reduce((a, b) => a + b, 0) / v.length]).sort((a, b) => a[0] - b[0])};
  }).filter(s => s.pts.length);
  const top = Math.max(...series.flatMap(s => s.pts.map(p => p[1])));
  lineChart($("#context"), {series, x: xN, y: {min: 0, max: Math.ceil(top / 1000) * 1000, fmt: v => v >= 1000 ? (v / 1000) + "k" : String(v)}, sd: false, tipFmt: v => Math.round(v).toLocaleString("en-US"), aria: "Longest prompt", table: "context"});
  const cav = [
    ["Three runs per condition.", "Large differences are clear; small ones, in consensus for example, cannot be seen."],
    ["Roles follow the groups in Modular and Yeo-SBM.", "Where the input and readout agents sit is part of those shapes; the regression keeps the input-to-readout distance for that reason."],
    ["Ten rounds allow at most nine links.", "In the largest WS groups some agents are farther apart than that, which is part of what is measured."],
    ["Removing agents was tested on one game.", "Only aggregation, at 112 agents, 10 % and 30 %."],
    ["The GPU type partly lines up with shape in the two big blocks.", "A rerun of three runs on the other GPU found noise like another seed, not a bias."],
    ["One model, one prompt version.", `${D.meta.model}, prompt ${D.meta.prompt}. Other models (Qwen3-4B, DeepSeek) are not part of this study yet.`]];
  $("#caveats").innerHTML = cav.map(([b, t]) => `<li><b>${esc(b)}</b> ${esc(t)}</li>`).join("");
})();

// ------------------------------------------------------------------ every run
(function table() {
  const cols = [["Game", r => TASK[r[1]]], ["Shape", r => LAB[r[2]]], ["N", r => r[3], 1], ["Seed", r => r[4], 1], ["Removed", r => r[5]], ["GPU", r => r[6]],
    ["Valid replies", r => r[7], 1, 3], ["Headline", r => r[8], 1, 2], ["Second", r => r[9], 1, 2], ["Tokens", r => r[10], 1, 0], ["Minutes", r => r[11], 1, 1], ["Run", r => r[0]]];
  const t = $("#runs-t"), q = $("#runs-q");
  t.tHead.innerHTML = `<tr>${cols.map((c, i) => `<th class="s${c[2] ? " n" : ""}" data-i="${i}">${esc(c[0])}</th>`).join("")}</tr>`;
  let key = null, dir = 1;
  const fmt = (c, v) => v == null || v === "" ? "" : c[3] != null && typeof v === "number" ? (c[3] === 0 ? v.toLocaleString("en-US") : v.toFixed(c[3])) : String(v);
  const draw = () => {
    const s = (q.value || "").toLowerCase().trim();
    let rows = D.runs.filter(r => !s || cols.some(c => String(c[1](r) ?? "").toLowerCase().includes(s)));
    if (key != null) rows = rows.slice().sort((a, b) => { const x = cols[key][1](a), y = cols[key][1](b); return (x < y ? -1 : x > y ? 1 : 0) * dir; });
    t.tBodies[0].innerHTML = rows.map(r => `<tr>${cols.map(c => `<td${c[2] ? ' class="n"' : ""}>${esc(fmt(c, c[1](r)))}</td>`).join("")}</tr>`).join("");
    $("#runs-n").textContent = `${rows.length} of ${D.runs.length} runs`;
  };
  $$("th.s", t).forEach(th => th.addEventListener("click", () => {
    const i = +th.dataset.i; dir = key === i ? -dir : 1; key = i;
    $$("th.s", t).forEach(x => x.removeAttribute("aria-sort"));
    th.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending"); draw();
  }));
  q.addEventListener("input", draw);
  $("#runs-csv").addEventListener("click", () => {
    const e = v => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    const lines = [cols.map(c => e(c[0])).join(",")].concat(D.runs.map(r => cols.map(c => e(c[1](r))).join(",")));
    try {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([lines.join("\n")], {type: "text/csv"}));
      a.download = "neuromesh_runs.csv"; document.body.appendChild(a); a.click(); a.remove();
    } catch (err) { /* downloads blocked: the table stays on the page */ }
  });
  draw();
})();

// ------------------------------------------------------------------ chapter links
(function nav() {
  const links = new Map($$(".top nav a").map(a => [a.getAttribute("href").slice(1), a]));
  const alias = {consensus: "fact", aggregation: "fact"};
  const io = new IntersectionObserver(es => {
    es.forEach(e => {
      if (!e.isIntersecting) return;
      const id = alias[e.target.id] || e.target.id;
      links.forEach((a, k) => a.classList.toggle("on", k === id));
    });
  }, {rootMargin: "-45% 0px -50% 0px"});
  $$("main section[id]").forEach(s => io.observe(s));
})();
fillTables();
}
