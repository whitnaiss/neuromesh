"""The dashboard's charts (Plotly figures built with the light theme; see ``theme``).

Every trace of a topology carries ``meta={"topology": ...}`` so the page's topology filter can
hide it everywhere; traces of one group size carry ``meta["n"]`` for the group-size filter.
Lines are 2 px, markers carry a 2 px surface ring, gridlines are hairlines, there is never a
second y-axis, and every chart with two or more series has a legend.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from neuromesh.viz import theme as th

TOPOS = th.TOPOLOGY_ORDER
LABEL = th.TOPOLOGY_LABEL


def _topos(df: pd.DataFrame) -> list[str]:
    present = set(df["topology"]) if "topology" in df else set()
    return [t for t in TOPOS if t in present]


def _stats(df: pd.DataFrame, by: list[str], metric: str) -> pd.DataFrame:
    """mean, sd and runs per group (NaN scores left out)."""
    sub = df.dropna(subset=[metric])
    if sub.empty:
        return pd.DataFrame(columns=[*by, "mean", "sd", "runs"])
    g = sub.groupby(by)[metric]
    out = g.agg(["mean", "std", "count"]).reset_index()
    return out.rename(columns={"std": "sd", "count": "runs"}).fillna({"sd": 0.0})


def _style(fig: go.Figure, height: int, **layout) -> go.Figure:
    fig.update_layout(th.base_layout(height=height, **layout))
    axis = th.axis_style()
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font=dict(size=13, color=th.LIGHT["text"]))
    return fig


def _log_n_axis(fig: go.Figure, sizes: list[int], **where) -> None:
    fig.update_xaxes(type="log", tickvals=sizes, ticktext=[str(s) for s in sizes],
                     title=dict(text="agents (N)"), showspikes=True, spikemode="across",
                     spikethickness=1, spikecolor=th.LIGHT["axis"], spikedash="solid", **where)


def _offset(n: float, k: int, total: int) -> float:
    """Spread the topologies a little around each N on the log axis (error bars stay apart)."""
    return n * (1 + 0.035 * (k - (total - 1) / 2))


def _line(x, y, sd, runs, topology: str, *, show_legend: bool, unit: str = ".2f",
          meta_extra: dict | None = None, name: str | None = None) -> go.Scatter:
    color = th.topo_color(topology)
    return go.Scatter(
        x=x, y=y, mode="lines+markers", name=name or LABEL.get(topology, topology),
        legendgroup=topology, showlegend=show_legend,
        line=dict(color=color, width=2),
        marker=dict(size=8, color=color, line=dict(color=th.LIGHT["surface"], width=2)),
        error_y=dict(type="data", array=sd, visible=sd is not None, color=color, thickness=1,
                     width=0),
        customdata=np.column_stack([sd if sd is not None else [0] * len(y), runs]).tolist(),
        hovertemplate=(f"<b>%{{y:{unit}}}</b>" + (f" ± %{{customdata[0]:{unit}}}" if sd is not None
                                                 else "")
                       + f" · {LABEL.get(topology, topology)} (%{{customdata[1]}} runs)"
                       "<extra></extra>"),
        meta={"topology": topology, **(meta_extra or {})})


# ------------------------------------------------------------------------------- results
SCALING_PANELS = [
    ("fact_propagation", "propagation_delay_t50", "Fact propagation: rounds until the readout "
     "agents hold half of the codes", ".2f", None),
    ("consensus", "agreement_ratio", "Consensus: share of agents with the majority vote", ".2f",
     None),
    ("aggregation", "values_complete", "Aggregation: readout agents with all 7 values", ".2f",
     None),
    ("fact_propagation", "readout_fidelity", "Fact propagation: codes right at the readout",
     ".2f", "baseline_fidelity"),
    ("consensus", "consensus_reached", "Consensus: runs that end unanimous", ".2f", None),
    ("aggregation", "sum_accuracy", "Aggregation: readout agents with the right sum", ".2f",
     "baseline_sum_accuracy"),
]


def scaling(valid: pd.DataFrame) -> go.Figure:
    """Headline and secondary scores against group size, one line per topology (mean ± sd)."""
    intact = valid[valid["removal_mode"] == "none"]
    sizes = sorted(int(n) for n in set(intact["n"]))
    fig = make_subplots(rows=2, cols=3, subplot_titles=[_wrap(p[2]) for p in SCALING_PANELS],
                        vertical_spacing=0.2, horizontal_spacing=0.07)
    topos = _topos(intact)
    first, single_shown = True, False
    for i, (task, metric, _, unit, baseline) in enumerate(SCALING_PANELS):
        row, col = i // 3 + 1, i % 3 + 1
        sub = intact[intact["task"] == task]
        if sub.empty or metric not in sub:
            continue
        stats = _stats(sub, ["topology", "n"], metric)
        for k, t in enumerate(topos):
            s = stats[stats["topology"] == t].sort_values("n")
            if s.empty:
                continue
            fig.add_trace(_line([_offset(n, k, len(topos)) for n in s["n"]], s["mean"].round(4),
                                s["sd"].round(4).tolist(), s["runs"].tolist(), t,
                                show_legend=first, unit=unit), row=row, col=col)
        first = first and stats.empty
        if baseline and baseline in sub and sub[baseline].notna().any():
            b = sub.groupby("n")[baseline].mean().reset_index()
            fig.add_trace(go.Scatter(
                x=b["n"], y=b[baseline].round(4), mode="lines", name="one agent alone",
                legendgroup="single", showlegend=not single_shown,
                line=dict(color=th.LIGHT["text2"], width=1.5),
                hovertemplate="one agent alone: <b>%{y:.2f}</b><extra></extra>"),
                row=row, col=col)
            single_shown = True
    _log_n_axis(fig, sizes)
    for i, (_, metric, *_rest) in enumerate(SCALING_PANELS):
        # shares stay on 0..1 (an sd bar may reach past it); rounds start at 0
        rng = [0, None] if metric == "propagation_delay_t50" else [-0.03, 1.08]
        if rng[1] is None:
            top = intact[metric].max() if metric in intact else 1
            rng[1] = float(top) + 1 if pd.notna(top) else 1
        fig.update_yaxes(range=rng, row=i // 3 + 1, col=i % 3 + 1)
    return _style(fig, 640, hovermode="x unified", margin=dict(l=56, r=20, t=90, b=56))


def _wrap(text: str, width: int = 44) -> str:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return "<br>".join([*lines, cur])


ROUND_PANELS = [("fact_propagation", "readout_fidelity", "Fact propagation: codes right at "
                 "the readout"),
                ("consensus", "agreement_ratio", "Consensus: agents with the majority vote"),
                ("aggregation", "values_complete", "Aggregation: readout agents with all 7 "
                 "values")]


def round_by_round(rounds: pd.DataFrame) -> go.Figure:
    """Score after every round (mean over seeds), intact graphs; ``meta.n`` per trace."""
    fig = make_subplots(rows=1, cols=3, subplot_titles=[_wrap(p[2], 38) for p in ROUND_PANELS],
                        horizontal_spacing=0.07)
    if rounds.empty:
        return _style(fig, 400)
    intact = rounds[rounds["removal"] == "intact"]
    topos = _topos(intact)
    sizes = sorted(set(intact["n"]))
    for c, (task, metric, _) in enumerate(ROUND_PANELS, start=1):
        sub = intact[intact["task"] == task]
        if sub.empty:
            continue
        stats = _stats(sub, ["topology", "n", "round"], metric)
        for n in sizes:
            for t in topos:
                s = stats[(stats["topology"] == t) & (stats["n"] == n)].sort_values("round")
                if s.empty:
                    continue
                fig.add_trace(_line(s["round"], s["mean"].round(4), None, s["runs"].tolist(), t,
                                    show_legend=(c == 1), meta_extra={"n": int(n)}),
                              row=1, col=c)
    fig.update_xaxes(title=dict(text="round"), dtick=1, showspikes=True, spikemode="across",
                     spikethickness=1, spikecolor=th.LIGHT["axis"], spikedash="solid")
    fig.update_yaxes(range=[-0.03, 1.03])
    return _style(fig, 420, hovermode="x unified", margin=dict(l=56, r=20, t=80, b=56))


# ------------------------------------------------------------------------------- topologies
STRUCTURE_PANELS = [("average_shortest_path_length", "Average path length (links)"),
                    ("average_clustering", "Clustering (share of closed triangles)"),
                    ("degree_max", "Links of the best-connected agent"),
                    ("input_readout_mean_distance", "Links from input to readout agents")]


def structure(valid: pd.DataFrame) -> go.Figure:
    # the graph depends on topology, N and seed only: count every graph once
    intact = valid[valid["removal_mode"] == "none"].drop_duplicates(["topology", "n", "seed"])
    sizes = sorted(int(n) for n in set(intact["n"]))
    fig = make_subplots(rows=1, cols=4, subplot_titles=[_wrap(p[1], 30) for p in STRUCTURE_PANELS],
                        horizontal_spacing=0.06)
    topos = _topos(intact)
    for c, (metric, _) in enumerate(STRUCTURE_PANELS, start=1):
        if metric not in intact:
            continue
        stats = _stats(intact, ["topology", "n"], metric)
        for k, t in enumerate(topos):
            s = stats[stats["topology"] == t].sort_values("n")
            fig.add_trace(_line([_offset(n, k, len(topos)) for n in s["n"]], s["mean"].round(3),
                                s["sd"].round(3).tolist(), s["runs"].tolist(), t,
                                show_legend=(c == 1)), row=1, col=c)
    _log_n_axis(fig, sizes)
    fig.update_yaxes(rangemode="tozero")
    return _style(fig, 380, hovermode="x unified", margin=dict(l=48, r=16, t=76, b=56))


def degrees(table: pd.DataFrame, n: int) -> go.Figure:
    """How many agents have k links, one small panel per topology (one series each)."""
    topos = _topos(table)
    fig = make_subplots(rows=1, cols=max(1, len(topos)), shared_yaxes=True,
                        subplot_titles=[LABEL[t] for t in topos], horizontal_spacing=0.03)
    top = int(table["degree"].max()) if not table.empty else 1
    for c, t in enumerate(topos, start=1):
        counts = table[table["topology"] == t]["degree"].value_counts().sort_index()
        fig.add_trace(go.Bar(x=counts.index.tolist(), y=counts.values.tolist(), showlegend=False,
                             name=LABEL[t], marker=dict(color=th.topo_color(t), cornerradius=3,
                                                        line=dict(color=th.LIGHT["surface"],
                                                                  width=1)),
                             hovertemplate=f"{LABEL[t]}: <b>%{{y}}</b> agents with %{{x}} links"
                                           "<extra></extra>",
                             meta={"topology": t}), row=1, col=c)
    fig.update_xaxes(title=dict(text="links"), range=[0, top + 1])
    fig.update_yaxes(title=dict(text=f"agents (of {n})"), col=1)
    return _style(fig, 300, bargap=0.15, margin=dict(l=56, r=16, t=48, b=56))


# ------------------------------------------------------------------------------- robustness
def _cond_order(df: pd.DataFrame) -> list[tuple[str, float]]:
    conds = {(m, float(f)) for m, f in zip(df["removal_mode"], df["removal_fraction"],
                                            strict=True)}
    return sorted(conds, key=lambda c: (c[0] != "none", c[0], c[1]))


def removal_lines(valid: pd.DataFrame, damage: pd.DataFrame | None = None) -> go.Figure | None:
    """Readout agents with all 7 values, and the share of agents left in one piece, against the
    share removed (random | best-connected first)."""
    agg = valid[valid["task"] == "aggregation"]
    removed = agg[agg["removal_mode"] != "none"]
    if removed.empty:
        return None
    n = int(removed["n"].max())
    agg = agg[agg["n"] == n]
    modes = [m for m in ("random", "targeted") if m in set(removed["removal_mode"])]
    titles = [f"All 7 values arrived · {_mode(m)}" for m in modes]
    rows = 2 if damage is not None and not damage.empty else 1
    if rows == 2:
        titles += [f"Agents still in the largest piece · {_mode(m)}" for m in modes]
    fig = make_subplots(rows=rows, cols=len(modes), subplot_titles=titles,
                        vertical_spacing=0.2, horizontal_spacing=0.08)
    topos = _topos(agg)
    for c, mode in enumerate(modes, start=1):
        sel = agg[(agg["removal_mode"] == mode) | (agg["removal_mode"] == "none")].copy()
        sel["pct"] = [0.0 if m == "none" else 100 * f for m, f in
                      zip(sel["removal_mode"], sel["removal_fraction"], strict=True)]
        stats = _stats(sel, ["topology", "pct"], "values_complete")
        for t in topos:
            s = stats[stats["topology"] == t].sort_values("pct")
            fig.add_trace(_line(s["pct"], s["mean"].round(3), s["sd"].round(3).tolist(),
                                s["runs"].tolist(), t, show_legend=(c == 1)), row=1, col=c)
        if rows == 2:
            d = damage[(damage["removal_mode"] == mode) & (damage["n"] == n)].copy()
            d["pct"] = 100 * d["removal_fraction"]
            ds = _stats(d, ["topology", "pct"], "largest_share")
            for t in topos:
                s = ds[ds["topology"] == t].sort_values("pct")
                if s.empty:
                    continue
                intact_runs = int(((agg["topology"] == t) & (agg["removal_mode"] == "none")).sum())
                x = [0.0, *s["pct"].tolist()]  # intact graphs are in one piece
                fig.add_trace(_line(x, [1.0, *s["mean"].round(3).tolist()],
                                    [0.0, *s["sd"].round(3).tolist()],
                                    [intact_runs, *s["runs"].tolist()], t, show_legend=False),
                              row=2, col=c)
    fig.update_xaxes(title=dict(text="agents removed (%)"), tickvals=[0, 10, 30],
                     showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor=th.LIGHT["axis"], spikedash="solid")
    fig.update_yaxes(range=[-0.03, 1.05])
    return _style(fig, 300 * rows + 60, hovermode="x unified",
                  margin=dict(l=56, r=20, t=80, b=56))


def _mode(mode: str) -> str:
    return "best-connected removed first" if mode == "targeted" else "removed at random"


def ceiling_dumbbells(valid: pd.DataFrame) -> go.Figure | None:
    """What each damaged graph allows (ring) against what arrived (dot), per topology."""
    agg = valid[valid["task"] == "aggregation"]
    if "values_complete_ceiling" not in agg or (agg["removal_mode"] == "none").all():
        return None
    n = int(agg[agg["removal_mode"] != "none"]["n"].max())
    agg = agg[agg["n"] == n]
    conds = _cond_order(agg)
    labels = {c: "intact" if c[0] == "none" else
              f"{100 * c[1]:g} % {'hubs first' if c[0] == 'targeted' else 'random'}" for c in conds}
    topos = _topos(agg)
    fig = make_subplots(rows=1, cols=len(topos), shared_yaxes=True,
                        subplot_titles=[LABEL[t] for t in topos], horizontal_spacing=0.025)
    for c, t in enumerate(topos, start=1):
        color = th.topo_color(t)
        for cond in conds:
            s = agg[(agg["topology"] == t) & (agg["removal_mode"] == cond[0])
                    & np.isclose(agg["removal_fraction"].astype(float), cond[1])]
            if s.empty:
                continue
            got = float(s["values_complete"].mean())
            limit = float(s["values_complete_ceiling"].mean())
            y = labels[cond]
            fig.add_trace(go.Scatter(x=[got, limit], y=[y, y], mode="lines", showlegend=False,
                                     hoverinfo="skip", line=dict(color=color, width=2),
                                     meta={"topology": t}), row=1, col=c)
            fig.add_trace(go.Scatter(
                x=[limit], y=[y], mode="markers", name="the graph allows",
                legendgroup="limit", showlegend=(c == 1 and cond == conds[0]),
                marker=dict(size=11, color=th.LIGHT["surface"], line=dict(color=color, width=2)),
                hovertemplate=(f"{LABEL[t]} · {y}<br>the graph allows <b>%{{x:.2f}}</b>"
                               "<extra></extra>"),
                meta={"topology": t}), row=1, col=c)
            fig.add_trace(go.Scatter(
                x=[got], y=[y], mode="markers", name="arrived", legendgroup="got",
                showlegend=(c == 1 and cond == conds[0]),
                marker=dict(size=11, color=color, line=dict(color=th.LIGHT["surface"], width=2)),
                hovertemplate=f"{LABEL[t]} · {y}<br>arrived <b>%{{x:.2f}}</b><extra></extra>",
                meta={"topology": t}), row=1, col=c)
    fig.update_xaxes(range=[-0.05, 1.08], tickvals=[0, 0.5, 1],
                     title=dict(text="share of readout agents"))
    fig.update_yaxes(categoryorder="array", categoryarray=[labels[c] for c in conds][::-1])
    return _style(fig, 330, margin=dict(l=96, r=16, t=70, b=56))


def relay_vs_hops(valid: pd.DataFrame) -> go.Figure | None:
    """Per run: share of the possible readout agents that got all 7 values, against the links
    a readout agent needs to reach them (runs where the graph allows something)."""
    agg = valid[(valid["task"] == "aggregation")].copy()
    if "values_complete_ceiling" not in agg:
        return None
    agg = agg[(agg["values_complete_ceiling"] > 0) & agg["hops_to_all_values"].notna()]
    if agg.empty:
        return None
    n = int(agg["n"].max())
    agg = agg[agg["n"] == n]
    agg["relay"] = (agg["values_complete"] / agg["values_complete_ceiling"]).clip(upper=1)
    from scipy.stats import spearmanr

    varied = agg["hops_to_all_values"].nunique() > 1 and agg["relay"].nunique() > 1
    rho = spearmanr(agg["hops_to_all_values"], agg["relay"]) if len(agg) > 2 and varied else None
    topos = _topos(agg)
    fig = make_subplots(rows=1, cols=len(topos), shared_yaxes=True,
                        subplot_titles=[LABEL[t] for t in topos], horizontal_spacing=0.025)
    for c, t in enumerate(topos, start=1):
        s = agg[agg["topology"] == t]
        fig.add_trace(go.Scatter(
            x=s["hops_to_all_values"].round(2), y=s["relay"].round(3), mode="markers",
            name=LABEL[t], showlegend=False,
            marker=dict(size=10, color=th.topo_color(t), opacity=0.9,
                        line=dict(color=th.LIGHT["surface"], width=2)),
            customdata=s["removal"].tolist(),
            hovertemplate=(f"{LABEL[t]} · %{{customdata}}<br>needs %{{x:.1f}} links · "
                           "<b>%{y:.2f}</b> of the possible readout agents got all 7"
                           "<extra></extra>"),
            meta={"topology": t}), row=1, col=c)
    title = (f"Spearman ρ = {rho.statistic:.2f} (p = {rho.pvalue:.1g}, {len(agg)} runs)"
             if rho is not None and not math.isnan(rho.statistic) else "")
    fig.update_xaxes(title=dict(text="links needed"))
    fig.update_yaxes(range=[-0.05, 1.08], title=dict(text="got all 7 / could"), col=1)
    return _style(fig, 320, margin=dict(l=56, r=16, t=70, b=56),
                  title=dict(text=title, x=0.01, font=dict(size=12, color=th.LIGHT["text2"])))


# ------------------------------------------------------------------------------- statistics
REGRESSION_PANELS = [("fact_propagation", "propagation_delay_t50", "Fact propagation: rounds "
                      "until half of the codes arrive"),
                     ("fact_propagation", "network_fidelity", "Fact propagation: codes right "
                      "over all agents"),
                     ("consensus", "agreement_ratio", "Consensus: agreement"),
                     ("aggregation", "values_complete", "Aggregation: all 7 values arrived")]


def regression(valid: pd.DataFrame) -> go.Figure | None:
    """Each topology against ER (coefficient and 95 % CI), without and with the structure of
    each run's graph in the model; intact graphs with N >= 14, as the report's regression."""
    from neuromesh.evaluation.stats import covariate_regression
    from neuromesh.runner.report import COVARIATES

    intact = valid[(valid["removal_mode"] == "none") & (valid["n"] >= 14)]
    if intact.empty or intact["topology"].nunique() < 2:
        return None
    fig = make_subplots(rows=1, cols=len(REGRESSION_PANELS), shared_yaxes=True,
                        subplot_titles=[_wrap(p[2], 26) for p in REGRESSION_PANELS],
                        horizontal_spacing=0.03)
    order = [t for t in _topos(intact) if t != "er"]
    models = (("topology only", [], th.LIGHT["text2"], -0.14),
              ("with graph structure", COVARIATES, th.series(0), 0.14))
    for c, (task, outcome, _) in enumerate(REGRESSION_PANELS, start=1):
        data = intact[intact["task"] == task]
        if data.empty or outcome not in data:
            continue
        for name, covs, color, shift in models:
            try:
                res = covariate_regression(data, outcome, [v for v in covs if v in data])
            except Exception:  # noqa: BLE001 - a model that cannot be fitted is left out
                continue
            tab = res.table.set_index("term")
            ys, xs, lo, hi, ps = [], [], [], [], []
            for i, t in enumerate(order):
                term = f"topology[{t}]"
                if term not in tab.index:
                    continue
                row = tab.loc[term]
                ys.append(i + shift)
                xs.append(round(float(row["coef"]), 3))
                lo.append(round(float(row["coef"] - row["ci_low"]), 3))
                hi.append(round(float(row["ci_high"] - row["coef"]), 3))
                ps.append(float(row["p"]))
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", name=name, legendgroup=name, showlegend=(c == 1),
                marker=dict(size=9, color=color, line=dict(color=th.LIGHT["surface"], width=2)),
                error_x=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=color,
                             thickness=1.5, width=0),
                customdata=[[p, LABEL[order[round(y - shift)]]]
                            for p, y in zip(ps, ys, strict=True)],
                hovertemplate=("%{customdata[1]} vs ER · " + name + "<br><b>%{x:+.2f}</b> "
                               "(p = %{customdata[0]:.3g})<extra></extra>")), row=1, col=c)
        fig.add_vline(x=0, line=dict(color=th.LIGHT["axis"], width=1), row=1, col=c)
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=[LABEL[t] for t in order],
                     range=[len(order) - 0.5, -0.5])
    fig.update_xaxes(title=dict(text="difference from ER"))
    return _style(fig, 360, margin=dict(l=72, r=16, t=86, b=56))


# ------------------------------------------------------------------------------- costs
def costs(valid: pd.DataFrame) -> go.Figure:
    """Tokens per run and the longest prompt an agent saw, against group size."""
    intact = valid[valid["removal_mode"] == "none"]
    sizes = sorted(int(n) for n in set(intact["n"]))
    tasks = [t for t in th.TASK_ORDER if t in set(intact["task"])]
    titles = [th.TASK_LABEL[t] for t in tasks] + [""] * len(tasks)
    fig = make_subplots(rows=2, cols=len(tasks), subplot_titles=titles, vertical_spacing=0.14,
                        horizontal_spacing=0.07)
    topos = _topos(intact)
    for c, task in enumerate(tasks, start=1):
        sub = intact[intact["task"] == task]
        for r, metric in ((1, "total_tokens"), (2, "max_context_tokens")):
            if metric not in sub:
                continue
            stats = _stats(sub, ["topology", "n"], metric)
            for k, t in enumerate(topos):
                s = stats[stats["topology"] == t].sort_values("n")
                fig.add_trace(_line([_offset(n, k, len(topos)) for n in s["n"]],
                                    s["mean"].round(0), s["sd"].round(0).tolist(),
                                    s["runs"].tolist(), t, show_legend=(c == 1 and r == 1),
                                    unit=",.0f"), row=r, col=c)
    _log_n_axis(fig, sizes)
    top = intact["total_tokens"].max() if "total_tokens" in intact else 1
    low = intact["total_tokens"].min() if "total_tokens" in intact else 1
    ticks = [m * 10 ** e for e in range(2, 9) for m in (1, 2, 5)
             if low / 2 <= m * 10 ** e <= top * 2]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[_compact(x) for x in ticks], row=1)
    fig.update_yaxes(title=dict(text="tokens per run"), row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=2)
    fig.update_yaxes(title=dict(text="longest prompt (tokens)"), row=2, col=1)
    return _style(fig, 640, hovermode="x unified", margin=dict(l=72, r=20, t=60, b=56))


def _compact(x: float) -> str:
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= div:
            return f"{x / div:g}{suffix}"
    return f"{x:g}"


def validity(metrics: pd.DataFrame) -> go.Figure:
    """Valid replies per run (every finished run), against the validity rule's 0.8."""
    tasks = [t for t in th.TASK_ORDER if t in set(metrics["task"])]
    rng = np.random.default_rng(0)
    fig = go.Figure()
    for i, task in enumerate(tasks):
        s = metrics[metrics["task"] == task]
        fig.add_trace(go.Scatter(
            x=(i + rng.uniform(-0.28, 0.28, len(s))).round(3), y=s["valid_turn_rate"].round(4),
            mode="markers", showlegend=False, name=th.TASK_LABEL[task],
            marker=dict(size=8, color=th.series(0), opacity=0.7,
                        line=dict(color=th.LIGHT["surface"], width=1)),
            customdata=s["exp_id"].tolist(),
            hovertemplate="%{customdata}<br>valid replies <b>%{y:.3f}</b><extra></extra>"))
    fig.add_hline(y=0.8, line=dict(color=th.LIGHT["text2"], width=1),
                  annotation=dict(text="validity rule: 0.8", font=dict(color=th.LIGHT["text2"],
                                                                         size=11),
                                  xanchor="left", x=0, yanchor="bottom"))
    fig.update_xaxes(tickvals=list(range(len(tasks))),
                     ticktext=[th.TASK_LABEL[t] for t in tasks], range=[-0.6, len(tasks) - 0.4])
    low = float(metrics["valid_turn_rate"].min()) if len(metrics) else 0.8
    fig.update_yaxes(range=[min(0.79, low - 0.01), 1.004],
                     title=dict(text="share of valid replies per run"))
    return _style(fig, 340, margin=dict(l=64, r=20, t=24, b=40))


# ------------------------------------------------------------------------------- GPUs
def gpu_time(metrics: pd.DataFrame) -> go.Figure | None:
    """Minutes per run against group size, per GPU type (intact graphs)."""
    m = metrics[(metrics["removal_mode"] == "none") & metrics["gpu"].notna()].copy()
    if m.empty:
        return None
    m["minutes"] = m["wall_clock_s"] / 60
    sizes = sorted(int(n) for n in set(m["n"]))
    fig = go.Figure()
    for gpu in [g for g in th.GPU_ORDER if g in set(m["gpu"])]:
        s = _stats(m[m["gpu"] == gpu], ["n"], "minutes").sort_values("n")
        color = th.gpu_color(gpu)
        fig.add_trace(go.Scatter(
            x=s["n"], y=s["mean"].round(2), mode="lines+markers", name=gpu,
            line=dict(color=color, width=2),
            marker=dict(size=8, color=color, line=dict(color=th.LIGHT["surface"], width=2)),
            customdata=s["runs"].tolist(),
            hovertemplate=(f"{gpu}: <b>%{{y:.1f}} min</b> per run (%{{customdata}} runs)"
                           "<extra></extra>")))
    _log_n_axis(fig, sizes)
    lo, hi = float(m["minutes"].min()), float(m["minutes"].max())
    ticks = [k * 10 ** e for e in range(-1, 4) for k in (1, 2, 5)
             if lo / 2 <= k * 10 ** e <= hi * 2]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{x:g}" for x in ticks],
                     title=dict(text="minutes per run (all games)"))
    return _style(fig, 340, hovermode="x unified", margin=dict(l=64, r=20, t=40, b=56))


def gpu_split(metrics: pd.DataFrame) -> go.Figure | None:
    """Runs of each topology per GPU type, in the blocks that used more than one GPU type."""
    m = metrics[metrics["gpu"].notna()]
    mixed = [b for b, g in m.groupby(m["removal_mode"] != "none")["gpu"] if g.nunique() > 1]
    if not mixed:
        return None
    blocks = [("intact", m[(m["removal_mode"] == "none") & (m["n"] == m["n"].max())],
               f"{int(m['n'].max())} agents, intact"),
              ("robustness", m[m["removal_mode"] != "none"], "agents removed")]
    blocks = [b for b in blocks if not b[1].empty and b[1]["gpu"].nunique() > 1]
    fig = make_subplots(rows=1, cols=len(blocks), subplot_titles=[b[2] for b in blocks],
                        horizontal_spacing=0.08)
    for c, (_, sub, _) in enumerate(blocks, start=1):
        topos = _topos(sub)
        for gpu in [g for g in th.GPU_ORDER if g in set(sub["gpu"])]:
            counts = [int(((sub["topology"] == t) & (sub["gpu"] == gpu)).sum()) for t in topos]
            fig.add_trace(go.Bar(
                x=[LABEL[t] for t in topos], y=counts, name=gpu, legendgroup=gpu,
                showlegend=(c == 1),
                marker=dict(color=th.gpu_color(gpu), line=dict(color=th.LIGHT["surface"], width=2)),
                hovertemplate=f"%{{x}} · {gpu}: <b>%{{y}}</b> runs<extra></extra>"), row=1, col=c)
    fig.update_yaxes(title=dict(text="runs"), col=1)
    return _style(fig, 320, barmode="stack", bargap=0.45, margin=dict(l=56, r=16, t=70, b=40))


def gpu_check(pairs: pd.DataFrame, identical: pd.DataFrame) -> go.Figure | None:
    """The same runs on two GPU types: scores per run, and identical replies per round."""
    if pairs.empty:
        return None
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=[
        "All 7 values at the readout", "Share of the 7 values right",
        "Identical replies per round"])
    gpus = list(dict.fromkeys([*pairs["gpu_a"], *pairs["gpu_b"]]))
    for c, metric in enumerate(["values_complete", "partial_accuracy"], start=1):
        for _, row in pairs.iterrows():
            fig.add_trace(go.Scatter(
                x=[row["gpu_a"], row["gpu_b"]], y=[row[f"{metric}_a"], row[f"{metric}_b"]],
                mode="lines", showlegend=False, hoverinfo="skip",
                line=dict(color=th.LIGHT["axis"], width=1.5)), row=1, col=c)
        for side in ("a", "b"):
            gpu = pairs[f"gpu_{side}"].iloc[0]
            fig.add_trace(go.Scatter(
                x=pairs[f"gpu_{side}"], y=pairs[f"{metric}_{side}"].round(3), mode="markers",
                name=gpu, legendgroup=gpu, showlegend=(c == 1),
                marker=dict(size=11, color=th.gpu_color(gpu),
                            line=dict(color=th.LIGHT["surface"], width=2)),
                customdata=pairs["label"].tolist(),
                hovertemplate=f"%{{customdata}} · {gpu}: <b>%{{y:.2f}}</b><extra></extra>"),
                row=1, col=c)
        fig.update_xaxes(categoryorder="array", categoryarray=gpus, row=1, col=c)
        fig.update_yaxes(range=[-0.03, 1.03], row=1, col=c)
    for label, sub in identical.groupby("label", sort=True):
        fig.add_trace(go.Scatter(
            x=sub["round"], y=sub["identical"].round(3), mode="lines", showlegend=False,
            name=label, line=dict(color=th.LIGHT["axis"], width=1.5),
            hovertemplate=f"{label}: <b>%{{y:.0%}}</b> identical in round %{{x}}<extra></extra>"),
            row=1, col=3)
    if not identical.empty:
        mean = identical.groupby("round")["identical"].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=mean["round"], y=mean["identical"].round(3), mode="lines+markers",
            name="mean over runs", line=dict(color=th.series(0), width=2),
            marker=dict(size=8, color=th.series(0), line=dict(color=th.LIGHT["surface"], width=2)),
            hovertemplate="mean: <b>%{y:.0%}</b> identical in round %{x}<extra></extra>"),
            row=1, col=3)
    fig.update_xaxes(title=dict(text="round"), dtick=1, row=1, col=3)
    fig.update_yaxes(range=[0, 1.03], tickformat=".0%", row=1, col=3)
    return _style(fig, 340, margin=dict(l=56, r=16, t=70, b=56))
