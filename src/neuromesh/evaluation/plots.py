"""Figure functions (matplotlib, headless). Each returns the saved path.

Figures are sized for a 6.5-inch report column and saved as 300-dpi PNG; pass
``pdf=True`` to also write a vector PDF next to it (used for the final report).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TOPOLOGY_ORDER = ["er", "ws", "ba", "modular", "yeo_sbm"]
TOPOLOGY_LABEL = {"er": "ER", "ws": "WS", "ba": "BA", "modular": "Modular", "yeo_sbm": "Yeo-SBM"}
TOPOLOGY_COLOR = {"er": "#1f4e9c", "ws": "#b8860b", "ba": "#1b7a3d", "modular": "#a33b8f",
                  "yeo_sbm": "#c0392b"}  # same palette as Track A's figures
#: Metrics that are proportions; their CIs are clipped to [0, 1] when drawn.
BOUNDED_METRICS = {"readout_fidelity", "network_fidelity", "readout_complete", "distortion_rate",
                   "agreement_ratio", "consensus_reached", "valid_vote_rate", "exact_accuracy",
                   "partial_accuracy", "sum_accuracy", "values_complete"}
#: Cost metrics that span orders of magnitude; drawn on a log axis.
LOG_METRICS = {"total_tokens", "prompt_tokens", "completion_tokens", "max_context_tokens",
               "wall_clock_s", "tokens_per_agent"}
TASK_LABEL = {"fact_propagation": "Fact Propagation", "consensus": "Consensus",
              "aggregation": "Distributed Aggregation"}


def _finish(fig, path: str | Path, layout: bool = True, pdf: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout:
        fig.tight_layout()
    fig.savefig(path, dpi=300)
    if pdf:
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def _legend_and_finish(fig, axes, path: str | Path, pdf: bool = False) -> Path:
    handles, labels = [], []
    for ax in (a for row in axes for a in row):  # every entry once, from whichever panel has it
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if handles:  # one shared legend to the right of the panels, never over the data
        fig.legend(handles, labels, fontsize=7, frameon=False, loc="center right")
        fig.tight_layout(rect=(0, 0, 1 - 1.1 / fig.get_size_inches()[0], 1))  # 1.1 in legend
        return _finish(fig, path, layout=False, pdf=pdf)
    return _finish(fig, path, pdf=pdf)


def plot_metric_vs_n(
    summary: pd.DataFrame,
    panels: list[tuple[str, str, str]],
    path: str | Path,
    baseline: dict | None = None,
    pdf: bool = False,
) -> Path:
    """One panel per (task, metric, y-label): mean +/- 95% CI against N, one line per topology.

    ``summary`` is the long table from :func:`neuromesh.evaluation.stats.summarize`.
    ``baseline`` maps ``(task, metric)``, or just ``task``, to a single-agent score, drawn as a
    dashed line.
    """
    ncols = 2 if len(panels) == 4 else len(panels)  # four panels print as a 2 x 2 grid
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols + 1.1, 2.9 * nrows),
                             squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[len(panels):]:
        ax.set_visible(False)
    for ax, (task, metric, ylabel) in zip(flat, panels, strict=False):
        sub = summary[(summary["task"] == task) & (summary["metric"] == metric)]
        for k, topo in enumerate(TOPOLOGY_ORDER):
            s = sub[sub["topology"] == topo].sort_values("n")
            if s.empty:
                continue
            lo, hi = s["ci_low"], s["ci_high"]
            if metric in BOUNDED_METRICS:
                lo, hi = lo.clip(0, 1), hi.clip(0, 1)
            elif (sub["mean"] >= 0).all():  # counts and costs cannot fall below zero
                lo = lo.clip(lower=0)
            dodge = 2 ** (0.035 * (k - 2))  # small horizontal offset so the CIs do not overlap
            ax.errorbar(s["n"] * dodge, s["mean"], yerr=[s["mean"] - lo, hi - s["mean"]],
                        label=TOPOLOGY_LABEL[topo], color=TOPOLOGY_COLOR[topo], marker="o",
                        ms=4, lw=1.5, capsize=2)
        line = (baseline or {}).get((task, metric), (baseline or {}).get(task))
        if isinstance(line, dict) and line:  # per-N baseline: the same instances as the network
            xs = sorted(line)
            ax.plot(xs, [line[x] for x in xs], color="black", ls="--", lw=1, marker="x", ms=4,
                    label="Single agent")
        elif line is not None and not isinstance(line, dict):
            ax.axhline(line, color="black", ls="--", lw=1, label="Single agent")
        if metric in BOUNDED_METRICS:
            ax.set_ylim(-0.02, 1.05)
        elif metric in LOG_METRICS and (sub["mean"] > 0).all() and not sub.empty:
            ax.set_yscale("log")
        ax.set_xscale("log", base=2)
        ns = sorted(sub["n"].unique())
        ax.set_xticks(ns, [str(int(n)) for n in ns])
        ax.set_xlabel("Number of agents N")
        ax.set_ylabel(ylabel)
        ax.set_title(TASK_LABEL.get(task, task), fontsize=10)
        ax.grid(alpha=0.3)
    return _legend_and_finish(fig, axes, path, pdf=pdf)


def plot_metric_vs_removal(
    summary: pd.DataFrame, panels: list[tuple[str, str, str]], path: str | Path, title: str = "",
    pdf: bool = False,
) -> Path:
    """One panel per (removal mode, metric, y-label): mean +/- 95% CI against the share of
    agents removed, one line per topology.

    ``summary`` comes from :func:`~neuromesh.evaluation.stats.summarize` grouped by topology,
    ``removal_mode`` and ``removal_fraction``; rows with mode ``none`` are the intact graph
    (0 % removed) and appear in every panel.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    for ax, (mode, metric, ylabel) in zip(axes[0], panels, strict=True):
        sub = summary[(summary["metric"] == metric) & summary["removal_mode"].isin([mode, "none"])]
        for topo in TOPOLOGY_ORDER:
            s = sub[sub["topology"] == topo].sort_values("removal_fraction")
            if s.empty:
                continue
            lo, hi = s["ci_low"], s["ci_high"]
            if metric in BOUNDED_METRICS:
                lo, hi = lo.clip(0, 1), hi.clip(0, 1)
            ax.errorbar(100 * s["removal_fraction"], s["mean"],
                        yerr=[s["mean"] - lo, hi - s["mean"]], label=TOPOLOGY_LABEL[topo],
                        color=TOPOLOGY_COLOR[topo], marker="o", ms=4, lw=1.5, capsize=2)
        if metric in BOUNDED_METRICS:
            ax.set_ylim(-0.02, 1.05)
        xs = sorted(sub["removal_fraction"].unique())
        ax.set_xticks([100 * x for x in xs], [f"{100 * x:g}" for x in xs])
        ax.set_xlabel(f"Agents removed, {mode} (%)")
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    return _legend_and_finish(fig, axes, path, pdf=pdf)


def plot_fidelity_vs_hop(
    hop_long: pd.DataFrame, path: str | Path, title: str = "", min_runs: int = 3,
    pdf: bool = False,
) -> Path:
    """Mean fidelity against hop distance from the input agents, one line per topology.

    ``hop_long`` has columns ``topology, hop, fidelity`` (one row per run x hop).
    Hops observed in fewer than ``min_runs`` runs are not drawn (too few agents).
    """
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for topo in TOPOLOGY_ORDER:
        s = hop_long[hop_long["topology"] == topo]
        if s.empty:
            continue
        g = s.groupby("hop")["fidelity"].agg(["mean", "sem", "count"]).reset_index()
        g = g[g["count"] >= min_runs]
        ax.errorbar(g["hop"], g["mean"], yerr=1.96 * g["sem"].fillna(0), marker="o", ms=4,
                    capsize=2, color=TOPOLOGY_COLOR[topo], label=TOPOLOGY_LABEL[topo])
    ax.set_xlabel("Hop distance from nearest Visual (input) agent")
    ax.set_ylabel("Fact fidelity")
    ax.set_ylim(-0.02, 1.02)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False)
    return _finish(fig, path, pdf=pdf)


def plot_topology_effects(
    coef: pd.DataFrame, panels: list[tuple[str, str, str]], path: str | Path, pdf: bool = False,
) -> Path:
    """Topology effects relative to ER, with 95% CIs, one panel per (task, metric, label).

    ``coef`` is ``regression_coefficients.csv`` from :mod:`neuromesh.evaluation.analysis`
    (columns ``term, coef, ci_low, ci_high, task, metric, model``). Filled markers come from the
    topology-only model, hollow ones from the model that also holds the graph's structural
    covariates fixed: an effect that survives there is not explained by path length,
    clustering, the largest hub or the input-to-readout distance alone.
    """
    topos = [t for t in TOPOLOGY_ORDER if t != "er"]
    ncols = 2 if len(panels) == 4 else len(panels)  # four panels print as a 2 x 2 grid
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.5 * nrows + 0.4),
                             squeeze=False, sharey=True)
    flat = [ax for row in axes for ax in row]
    for ax in flat[len(panels):]:
        ax.set_visible(False)
    styles = {"topology_only": ("Topology only", "o", "full", -0.12),
              "with_covariates": ("+ structural covariates", "o", "none", 0.12)}
    for ax, (task, metric, label) in zip(flat, panels, strict=False):
        sub = coef[(coef["task"] == task) & (coef["metric"] == metric)]
        for model, (_, marker, fill, dy) in styles.items():
            m = sub[sub["model"] == model].set_index("term")
            for i, topo in enumerate(topos):
                term = f"topology[{topo}]"
                if term not in m.index:
                    continue
                r = m.loc[term]
                ax.errorbar(r["coef"], i + dy, xerr=[[r["coef"] - r["ci_low"]],
                                                    [r["ci_high"] - r["coef"]]],
                            fmt=marker, fillstyle=fill, color=TOPOLOGY_COLOR[topo], ms=5,
                            capsize=2, lw=1.2)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(topos)), [TOPOLOGY_LABEL[t] for t in topos])
        ax.set_ylim(len(topos) - 0.5, -0.5)
        ax.set_xlabel(f"Difference from ER\n{label}", fontsize=8)
        ax.set_title(TASK_LABEL.get(task, task), fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    # proxy legend entries in neutral grey (colour already names the topology)
    used = set(coef[coef["task"].isin([t for t, _, _ in panels])]["model"])
    handles = [Line2D([], [], marker=mk, fillstyle=fill, ls="", color="#444444", ms=5)
               for model, (_, mk, fill, _) in styles.items() if model in used]
    labels = [name for model, (name, _, _, _) in styles.items() if model in used]
    if handles:
        fig.legend(handles, labels, fontsize=7, frameon=False, loc="lower center", ncol=2)
        fig.tight_layout(rect=(0, 0.35 / fig.get_size_inches()[1], 1, 1))  # 0.35 in legend
        return _finish(fig, path, layout=False, pdf=pdf)
    return _finish(fig, path, pdf=pdf)


def plot_baseline_vs_network(rows: pd.DataFrame, path: str | Path, pdf: bool = False,
                             title: str = "") -> Path:
    """Grouped bars: ``rows`` has ``label, system, score`` (system = baseline or a topology),
    and optionally ``ci_low, ci_high`` (drawn as 95% error bars, clipped to [0, 1])."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    labels = list(dict.fromkeys(rows["label"]))
    systems = list(dict.fromkeys(rows["system"]))
    width = 0.8 / max(len(systems), 1)
    for i, sysname in enumerate(systems):
        s = rows[rows["system"] == sysname].set_index("label").reindex(labels)
        err = None
        if {"ci_low", "ci_high"} <= set(s.columns) and s["ci_low"].notna().any():
            lo, hi = s["ci_low"].clip(0, 1), s["ci_high"].clip(0, 1)
            err = [(s["score"] - lo).fillna(0).clip(lower=0),
                   (hi - s["score"]).fillna(0).clip(lower=0)]
        ax.bar([j + i * width for j in range(len(labels))], s["score"], width,
               label=TOPOLOGY_LABEL.get(sysname, sysname),
               color=TOPOLOGY_COLOR.get(sysname, "#555555"), yerr=err,
               error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": "#333333"})
    ax.set_xticks([j + width * (len(systems) - 1) / 2 for j in range(len(labels))], labels,
                  fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.3)
    return _finish(fig, path, pdf=pdf)
