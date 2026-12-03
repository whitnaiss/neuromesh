"""Colours and Plotly layout defaults of the dashboard.

The palette is the validated categorical set of the dataviz guidance (light and dark steps
chosen separately, not flipped): the five topologies always take slots 1-5 in this fixed order,
the two GPU types slots 6-7. Figures are built with the light colours; :func:`tokenize` then
replaces every theme colour by a ``$token`` that the page resolves for the light or dark theme,
so one figure spec serves both themes.
"""

from __future__ import annotations

from typing import Any

TOPOLOGY_ORDER = ["er", "ws", "ba", "modular", "yeo_sbm"]
TOPOLOGY_LABEL = {"er": "ER", "ws": "WS", "ba": "BA", "modular": "Modular", "yeo_sbm": "Yeo-SBM"}
TOPOLOGY_BLURB = {
    "er": "Erdős–Rényi: every pair of agents is linked with the same small chance. No structure "
          "at all: the baseline.",
    "ws": "Watts–Strogatz small world: a ring where each agent knows its nearest neighbours, "
          "then 10 % of the links are rewired into shortcuts across the ring.",
    "ba": "Barabási–Albert scale-free: agents join one by one and link to agents that already "
          "have many links, so a few hubs grow very large.",
    "modular": "Modular: agents form groups with many links inside each group and only a few "
               "links between groups.",
    "yeo_sbm": "Yeo-SBM: the 7 groups are the 7 Yeo brain networks, linked with the strengths "
               "measured between those networks in the human brain.",
}
TASK_LABEL = {"fact_propagation": "Fact propagation", "consensus": "Consensus",
              "aggregation": "Aggregation"}
TASK_ORDER = ["fact_propagation", "consensus", "aggregation"]
GPU_ORDER = ["L40S", "H200"]

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

#: Blue sequential ramp, steps 200 -> 700 (light: near zero is light and recedes; it starts at
#: step 200 so an agent that knows nothing yet stays visible as a mark on the surface).
SEQ = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
       "#1757ac", "#0f4a96", "#0e3d7e"]

LIGHT = {
    "surface": "#ffffff", "page": "#f9f9f9", "text": "#191919", "text2": "#666666",
    "grid": "#e7e7e7", "axis": "#c2c2c2", "border": "rgba(11,11,11,0.10)",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
               "#ec4647"],
}
DARK = {
    "surface": "#191919", "page": "#0b0b0b", "text": "#efefef", "text2": "#9c9c9c",
    "grid": "#303030", "axis": "#474747", "border": "rgba(255,255,255,0.10)",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef",
               "#eb6263"],
}


def _scale(colors: list[str]) -> list[list[Any]]:
    return [[round(i / (len(colors) - 1), 4), c] for i, c in enumerate(colors)]


def _vote_scale(zero: str, none: str, one: str) -> list[list[Any]]:
    """Stepped scale for a binary vote: 0 -> slot 1, 0.5 (no valid vote) -> gray, 1 -> slot 2."""
    return [[0, zero], [0.33, zero], [0.33, none], [0.67, none], [0.67, one], [1, one]]


#: Light-theme colour scales (dark mode: the same ramp reversed, so zero recedes into the
#: dark surface; the vote scale takes the dark slot steps).
SEQ_SCALE = _scale(SEQ)
VOTE_SCALE = _vote_scale(LIGHT["series"][0], LIGHT["axis"], LIGHT["series"][1])


def palettes() -> dict[str, dict[str, Any]]:
    """Token -> colour for both themes, as the page resolves them."""
    out = {}
    for name, pal, seq, vote in (
            ("light", LIGHT, SEQ_SCALE, VOTE_SCALE),
            ("dark", DARK, _scale(SEQ[::-1]),
             _vote_scale(DARK["series"][0], DARK["axis"], DARK["series"][1]))):
        tokens = {k: v for k, v in pal.items() if k != "series"}
        tokens.update({f"s{i}": c for i, c in enumerate(pal["series"])})
        tokens.update({f"f{i}": _rgba(c, 0.12) for i, c in enumerate(pal["series"])})
        tokens.update(seq=seq, vote=vote)
        out[name] = tokens
    return out


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def series(slot: int) -> str:
    """Light colour of categorical slot ``slot`` (0-based)."""
    return LIGHT["series"][slot]


def fill(slot: int) -> str:
    """Light area-fill wash of slot ``slot`` (the series hue at about 10 % opacity)."""
    return _rgba(LIGHT["series"][slot], 0.12)


def topo_color(topology: str) -> str:
    return series(TOPOLOGY_ORDER.index(topology)) if topology in TOPOLOGY_ORDER else LIGHT["axis"]


def gpu_color(gpu: str) -> str:
    return series(5 + GPU_ORDER.index(gpu)) if gpu in GPU_ORDER else LIGHT["axis"]


def _light_tokens() -> dict[str, str]:
    pal = palettes()["light"]
    return {v: f"${k}" for k, v in pal.items() if isinstance(v, str)}


def _scale_key(x: Any) -> tuple | None:
    """A colour scale ([[position, colour], ...]) as comparable values, else None."""
    if not isinstance(x, list | tuple) or len(x) < 2:
        return None
    key = []
    for step in x:
        if not (isinstance(step, list | tuple) and len(step) == 2
                and isinstance(step[0], int | float) and isinstance(step[1], str)):
            return None
        key.append((round(float(step[0]), 4), step[1].lower()))
    return tuple(key)


def tokenize(obj: Any) -> Any:
    """Replace the light theme's colours (and colour scales) in a JSON figure spec by
    ``$tokens``; the page swaps each token for the active theme's value."""
    colors = _light_tokens()
    scales = {_scale_key(SEQ_SCALE): "$seq", _scale_key(VOTE_SCALE): "$vote"}

    def walk(x: Any) -> Any:
        if isinstance(x, str):
            return colors.get(x.lower(), x) if x.startswith(("#", "rgba(")) else x
        if isinstance(x, list | tuple):
            key = _scale_key(x)
            if key is not None and key in scales:
                return scales[key]
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(obj)


def base_layout(**overrides: Any) -> dict[str, Any]:
    """Recessive chrome: hairline solid grid, secondary ink for ticks, legend on top."""
    axis = dict(gridcolor=LIGHT["grid"], linecolor=LIGHT["axis"], zeroline=False,
                showline=True, ticks="outside", tickcolor=LIGHT["axis"], ticklen=4,
                tickfont=dict(color=LIGHT["text2"], size=12),
                title=dict(font=dict(color=LIGHT["text2"], size=12)), automargin=True)
    layout = dict(
        paper_bgcolor=LIGHT["surface"], plot_bgcolor=LIGHT["surface"],
        font=dict(family=FONT, color=LIGHT["text"], size=13),
        margin=dict(l=56, r=20, t=40, b=48),
        hoverlabel=dict(bgcolor=LIGHT["surface"], bordercolor=LIGHT["axis"],
                        font=dict(family=FONT, color=LIGHT["text"], size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=LIGHT["text2"], size=12), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(axis), yaxis=dict(axis),
    )
    for key, value in overrides.items():
        layout[key] = value
    return layout


def axis_style() -> dict[str, Any]:
    """The axis defaults, for subplot axes beyond the first."""
    return {k: v for k, v in base_layout()["xaxis"].items()}
