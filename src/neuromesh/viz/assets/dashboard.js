(function () {
  "use strict";
  const FIGS = JSON.parse(document.getElementById("nm-figs").textContent);
  const PAL = JSON.parse(document.getElementById("nm-pal").textContent);
  const RUNS = JSON.parse(document.getElementById("nm-runs").textContent);
  const rendered = new Set();
  const hidden = new Set();
  let groupSize = null;
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
  };

  // ---------------------------------------------------------------- theme
  let mode = store.get("nm-theme") || "auto";
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  function activeTheme() { return mode === "auto" ? (mq && mq.matches ? "dark" : "light") : mode; }
  function setTheme(m) {
    mode = m; store.set("nm-theme", m);
    if (m === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = m;
    document.querySelectorAll("[data-theme-btn]").forEach(b =>
      b.setAttribute("aria-pressed", String(b.dataset.themeBtn === m)));
    redrawAll();
  }
  if (mq && mq.addEventListener) mq.addEventListener("change", () => { if (mode === "auto") redrawAll(); });

  function resolve(x, pal) {
    if (typeof x === "string") return x.charAt(0) === "$" && pal[x.slice(1)] !== undefined ? pal[x.slice(1)] : x;
    if (Array.isArray(x)) return x.map(v => resolve(v, pal));
    if (x && typeof x === "object") { const o = {}; for (const k in x) o[k] = resolve(x[k], pal); return o; }
    return x;
  }
  function visibleFor(trace) {
    const m = trace.meta || {};
    if (m.topology && hidden.has(m.topology)) return false;
    if (m.n !== undefined && groupSize !== null && m.n !== groupSize) return false;
    return true;
  }
  function figure(id) {
    const spec = resolve(FIGS[id], PAL[activeTheme()]);
    spec.data.forEach(t => { if (!visibleFor(t)) t.visible = false; });
    spec.config = Object.assign({ responsive: true, displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
      toImageButtonOptions: { format: "png", scale: 2, filename: id } }, spec.config || {});
    return spec;
  }
  function draw(el) {
    const id = el.dataset.fig;
    if (!FIGS[id] || rendered.has(id) || !el.offsetParent) return;
    rendered.add(id);
    Plotly.newPlot(el, figure(id));
  }
  function redrawAll() {
    rendered.forEach(id => {
      const el = document.getElementById("fig-" + id);
      if (el) Plotly.react(el, figure(id));
    });
    buildLegendKeys();
  }
  function drawVisible(root) {
    (root || document).querySelectorAll(".fig[data-fig]").forEach(el => {
      if (rendered.has(el.dataset.fig)) { if (el.offsetParent) Plotly.Plots.resize(el); }
      else draw(el);
    });
  }
  function applyFilters() {
    rendered.forEach(id => {
      const el = document.getElementById("fig-" + id);
      if (!el || !el.data) return;
      const vis = FIGS[id].data.map(t => visibleFor(t));
      Plotly.restyle(el, { visible: vis });
    });
  }

  // ---------------------------------------------------------------- tabs, switchers
  function showTab(name, push) {
    document.querySelectorAll(".tab").forEach(t => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
    if (push) history.replaceState(null, "", "#" + name);
    window.scrollTo({ top: 0 });
    drawVisible(document.getElementById("tab-" + name));
  }
  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => showTab(t.dataset.tab, true)));
  document.querySelectorAll("[data-goto]").forEach(a => a.addEventListener("click", e => {
    e.preventDefault(); showTab(a.dataset.goto, true); }));

  document.querySelectorAll(".switcher").forEach(sw => {
    const groups = Array.from(sw.querySelectorAll("[data-dim]"));
    const state = {};
    groups.forEach(g => { const first = g.querySelector(".opt"); state[g.dataset.dim] = first.dataset.val; });
    function update() {
      groups.forEach(g => g.querySelectorAll(".opt").forEach(b =>
        b.setAttribute("aria-pressed", String(b.dataset.val === state[g.dataset.dim]))));
      const key = sw.dataset.prefix + groups.map(g => state[g.dataset.dim]).join("-");
      document.querySelectorAll('[data-switch="' + sw.id + '"]').forEach(box => {
        box.hidden = box.dataset.key !== key;
      });
      drawVisible(document.querySelector('[data-switch-root="' + sw.id + '"]'));
    }
    groups.forEach(g => g.querySelectorAll(".opt").forEach(b => b.addEventListener("click", () => {
      state[g.dataset.dim] = b.dataset.val; update(); })));
    update();
  });

  // ---------------------------------------------------------------- filters
  document.querySelectorAll(".chip[data-topology]").forEach(c => c.addEventListener("click", () => {
    const t = c.dataset.topology;
    if (hidden.has(t)) hidden.delete(t); else hidden.add(t);
    if (hidden.size === document.querySelectorAll(".chip[data-topology]").length) hidden.delete(t);
    c.setAttribute("aria-pressed", String(!hidden.has(t)));
    applyFilters();
  }));
  const sizeButtons = document.querySelectorAll(".opt[data-size]");
  sizeButtons.forEach(b => b.addEventListener("click", () => {
    groupSize = Number(b.dataset.size);
    sizeButtons.forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    applyFilters();
  }));
  if (sizeButtons.length) groupSize = Number(sizeButtons[sizeButtons.length - 1].dataset.size);
  sizeButtons.forEach(x => x.setAttribute("aria-pressed", String(Number(x.dataset.size) === groupSize)));

  function buildLegendKeys() {
    const pal = PAL[activeTheme()];
    document.querySelectorAll(".chip[data-topology] .key").forEach(k => {
      k.style.background = pal["s" + k.dataset.slot];
    });
  }

  // ---------------------------------------------------------------- table views
  function cell(tr, text, num) {
    const td = document.createElement(num ? "td" : "td");
    if (num) td.className = "num";
    td.textContent = text; tr.appendChild(td);
  }
  function fmt(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-US") : v.toFixed(3).replace(/\.?0+$/, "");
    return String(v);
  }
  function tableFor(id) {
    const spec = FIGS[id], panels = spec.panels || {};
    const head = ["panel", "series", "x", "y", "± sd"];
    const table = document.createElement("table");
    const thead = table.createTHead().insertRow();
    head.forEach((h, i) => { const th = document.createElement("th"); th.textContent = h;
      if (i >= 2) th.className = "num"; thead.appendChild(th); });
    const body = table.createTBody();
    spec.data.forEach(t => {
      if ((t.meta || {}).notable || !Array.isArray(t.x) || !Array.isArray(t.y)) return;
      if (!t.name && t.showlegend === false && !(t.meta || {}).topology) return;
      const err = t.error_y && Array.isArray(t.error_y.array) ? t.error_y.array : null;
      t.x.forEach((x, i) => {
        if (x === null || t.y[i] === null || t.y[i] === undefined) return;
        const tr = body.insertRow();
        cell(tr, panels[t.xaxis || "x"] || ""); cell(tr, t.name || "");
        cell(tr, fmt(x), true); cell(tr, fmt(t.y[i]), true); cell(tr, err ? fmt(err[i]) : "", true);
      });
    });
    return table;
  }
  document.querySelectorAll(".tbl-btn").forEach(b => b.addEventListener("click", () => {
    const box = document.getElementById("tbl-" + b.dataset.for);
    const open = box.hidden;
    box.hidden = !open; b.setAttribute("aria-pressed", String(open));
    if (open && !box.firstChild) box.appendChild(tableFor(b.dataset.for));
  }));

  // ---------------------------------------------------------------- all runs
  const cols = JSON.parse(document.getElementById("nm-run-cols").textContent);
  const runsBody = document.getElementById("runs-body");
  const search = document.getElementById("runs-search");
  const count = document.getElementById("runs-count");
  let sortKey = null, sortDir = 1;
  function drawRuns() {
    if (!runsBody) return;
    const q = (search.value || "").toLowerCase().trim();
    let rows = RUNS.filter(r => !q || cols.some(c => String(r[c.key] ?? "").toLowerCase().includes(q)));
    if (sortKey) rows = rows.slice().sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      if (x === y) return 0; if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1;
      return (x < y ? -1 : 1) * sortDir; });
    runsBody.textContent = "";
    rows.forEach(r => { const tr = runsBody.insertRow();
      cols.forEach(c => cell(tr, c.num ? fmt(r[c.key]) : String(r[c.key] ?? ""), c.num)); });
    count.textContent = rows.length + " of " + RUNS.length + " runs";
  }
  document.querySelectorAll("th.sortable").forEach(th => th.addEventListener("click", () => {
    const k = th.dataset.key; sortDir = sortKey === k ? -sortDir : 1; sortKey = k;
    document.querySelectorAll("th.sortable").forEach(x => x.removeAttribute("aria-sort"));
    th.setAttribute("aria-sort", sortDir === 1 ? "ascending" : "descending"); drawRuns(); }));
  if (search) search.addEventListener("input", drawRuns);
  const dl = document.getElementById("runs-csv");
  if (dl) dl.addEventListener("click", () => {
    const esc = v => { const s = String(v ?? ""); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
    const lines = [cols.map(c => esc(c.label)).join(",")].concat(RUNS.map(r => cols.map(c => esc(r[c.key])).join(",")));
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
    const a = document.createElement("a"); a.href = url; a.download = "neuromesh_runs.csv";
    document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url); });
  drawRuns();

  // ---------------------------------------------------------------- start
  document.querySelectorAll("[data-theme-btn]").forEach(b => b.addEventListener("click", () => setTheme(b.dataset.themeBtn)));
  document.querySelectorAll("[data-theme-btn]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.themeBtn === mode)));
  if (mode !== "auto") document.documentElement.dataset.theme = mode;
  buildLegendKeys();
  const start = (location.hash || "").slice(1);
  showTab(document.getElementById("tab-" + start) ? start : "overview", false);
  window.addEventListener("resize", () => drawVisible(document.querySelector(".tab-panel.active")));
})();
