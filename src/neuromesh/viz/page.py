"""The dashboard page: one self-contained HTML file (Plotly from its CDN, or inline).

Figures are stored once as JSON specs with ``$colour`` tokens and drawn by the page's script
when their tab is first opened; switching the theme redraws them with the other palette, and
the topology filter hides a topology in every chart at once. Every chart has a table view.
Text that comes from the data is inserted with ``textContent`` only.
"""

from __future__ import annotations

import html
import json
from importlib import resources
from typing import Any

from neuromesh.viz import theme as th


def _asset(name: str) -> str:
    """The page's stylesheet and script (src/neuromesh/viz/assets), shipped with the package."""
    return resources.files("neuromesh.viz").joinpath("assets", name).read_text(encoding="utf-8")


CSS = _asset("dashboard.css")
JS = _asset("dashboard.js")


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def legend(items: list[tuple[str, str, str]] | None) -> str:
    """Legend keys as HTML: (shape: dot | ring | line | bar, colour token e.g. "s0", label).
    The key carries the colour; the label stays in the text colour."""
    if not items:
        return ""
    keys = "".join(f'<span class="it"><span class="lk {esc(kind)}" style="--c: var(--{esc(tok)})">'
                   f"</span>{esc(label)}</span>" for kind, tok, label in items)
    return f'<div class="legend-row">{keys}</div>'


def topology_legend(topologies: list[str], extra: list[tuple[str, str, str]] | None = None) -> str:
    return legend([("dot", f"s{th.TOPOLOGY_ORDER.index(t)}", th.TOPOLOGY_LABEL[t])
                   for t in topologies] + (extra or []))


def card(fig_id: str | None, title: str, sub: str = "", note: str = "", table: bool = True,
         extra_class: str = "", keys: str = "") -> str:
    """A chart card: title, one-line explanation, legend keys, the figure, its table view and
    a reading note."""
    btn = (f'<button class="tbl-btn" data-for="{esc(fig_id)}" aria-pressed="false">Table</button>'
           if fig_id and table else "")
    # element ids carry a prefix: a bare figure id like "costs" would clash with the tab's #costs
    fig = (f'<div class="fig" id="fig-{esc(fig_id)}" data-fig="{esc(fig_id)}"></div>'
           f'<div class="tbl" id="tbl-{esc(fig_id)}" hidden></div>' if fig_id else "")
    return (f'<article class="card {extra_class}"><div class="card-head"><div><h3>{title}</h3>'
            + (f'<p class="sub">{sub}</p>' if sub else "") + f"</div>{btn}</div>{keys}{fig}"
            + (f'<p class="note">{note}</p>' if note else "") + "</article>")


def tile(label: str, value: str, hint: str = "", big: bool = False) -> str:
    return (f'<div class="card tile{" big" if big else ""}"><div class="label">{esc(label)}</div>'
            f'<div class="value">{esc(value)}</div>'
            + (f'<div class="hint">{esc(hint)}</div>' if hint else "") + "</div>")


def switcher(sw_id: str, prefix: str, dims: list[tuple[str, str, list[tuple[str, str]]]]) -> str:
    """Option buttons (one group per dimension) that show one of several figure boxes."""
    groups = []
    for dim, label, options in dims:
        buttons = "".join(f'<button class="opt" data-val="{esc(v)}" aria-pressed="false">'
                          f"{esc(lab)}</button>" for v, lab in options)
        groups.append(f'<span class="lab">{esc(label)}</span>'
                      f'<span class="grp" data-dim="{esc(dim)}"'
                      f' style="display:inline-flex;gap:6px;flex-wrap:wrap">{buttons}</span>')
    return (f'<div class="switch switcher" id="{esc(sw_id)}" data-prefix="{esc(prefix)}">'
            + "".join(groups) + "</div>")


def switch_box(sw_id: str, key: str, inner: str) -> str:
    return f'<div data-switch="{esc(sw_id)}" data-key="{esc(key)}" hidden>{inner}</div>'


TABS = [("overview", "Overview"), ("topologies", "Topologies"), ("replays", "Replays"),
        ("results", "Results"), ("robustness", "Robustness"), ("statistics", "Statistics"),
        ("costs", "Costs & GPUs"), ("runs", "All runs")]


def render(*, title: str, lede: str, pills: list[str], sections: dict[str, str],
           figs: dict[str, Any], runs: list[dict], run_cols: list[dict], footer: str,
           plotly_js: str, topologies: list[str]) -> str:
    """The whole page. ``plotly_js``: a ``<script src=...>`` tag or the library inline."""
    def dump(obj: Any) -> str:
        return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    tabs = "".join(f'<button class="tab" role="tab" data-tab="{k}" aria-selected="false">'
                   f"{esc(v)}</button>" for k, v in TABS if k in sections)
    chips = "".join(
        f'<button class="chip" data-topology="{t}" aria-pressed="true">'
        f'<span class="key" data-slot="{th.TOPOLOGY_ORDER.index(t)}"></span>'
        f"{esc(th.TOPOLOGY_LABEL[t])}</button>" for t in topologies)
    panels = "".join(f'<section class="tab-panel" id="tab-{k}" role="tabpanel">{sections[k]}'
                     "</section>" for k, _ in TABS if k in sections)
    theme_seg = ('<div class="seg" role="group" aria-label="Theme">'
                 + "".join(f'<button data-theme-btn="{m}" aria-pressed="false">{lab}</button>'
                           for m, lab in (("auto", "Auto"), ("light", "Light"), ("dark", "Dark")))
                 + "</div>")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{CSS}</style>
{plotly_js}
</head>
<body>
<header class="top"><div class="wrap"><div class="row"><div>
<h1>{esc(title)}</h1><p class="lede">{lede}</p>
<div>{"".join(f'<span class="pill">{esc(p)}</span>' for p in pills)}</div></div>
{theme_seg}</div></div></header>
<nav class="tabs" role="tablist"><div class="wrap">{tabs}</div></nav>
<div class="wrap"><div class="filters" aria-label="Filters"><span>Topologies shown in every
chart:</span>{chips}</div>
<main>{panels}</main>
<footer>{footer}</footer></div>
<script id="nm-figs" type="application/json">{dump(figs)}</script>
<script id="nm-pal" type="application/json">{dump(th.palettes())}</script>
<script id="nm-runs" type="application/json">{dump(runs)}</script>
<script id="nm-run-cols" type="application/json">{dump(run_cols)}</script>
<script>{JS}</script>
</body>
</html>
"""
