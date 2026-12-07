"""Core analysis for the final report: one command from logs to tables and figures.

::

    python -m neuromesh.evaluation.analysis --runs results/runs.parquet \\
        --calls results/calls.parquet --baseline results/baseline_n14/baseline.csv \\
        --out results/analysis

or, with per-run metrics already computed (e.g. ``metrics.csv`` from ``neuromesh report``)::

    python -m neuromesh.evaluation.analysis --metrics results/report/metrics.csv \\
        --where model=qwen8 --out results/analysis

When no ``--baseline`` file is given, the single-agent baseline comes from the
``baseline_*`` columns that the runner writes for every run (same instance as the network).

Outputs (``--out``):

* ``metrics.csv`` -- one row per run, with Track A structural covariates attached
* ``summary.csv`` -- mean, 95% CI, sd and count per task x topology x N x metric
* ``regression_<task>_<metric>_{topology_only,with_covariates}.txt`` and
  ``regression_coefficients.csv`` -- OLS with HC1 SEs on log2(N), topology, covariates
* ``fig1_scaling`` -- one metric per panel vs N (propagation delay, agreement, all seven
  values, sum correct), one line per topology, single-agent baseline dashed
* ``fig2_topology_effects`` -- each topology's difference from ER with 95% CIs, with and
  without the structural covariates (the covariate regression in one picture)
* ``fig3_cost`` -- tokens, maximum per-agent context and wall-clock time vs N
* ``fig4_baseline_vs_network`` -- proportion metrics at the largest N, network vs baseline
* ``figS_fidelity_vs_hop`` -- fact fidelity vs hop distance at the largest N, only when
  fidelity varies with distance (with ten rounds it is often 1.0 everywhere)
* ``analysis_summary.md`` -- the numbers the report quotes, in one place

Figures are 300-dpi PNG plus vector PDF. Runs with node removal are excluded from
the scaling analysis (robustness is analysed by Track A).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neuromesh.evaluation.metrics import compute_metrics
from neuromesh.evaluation.plots import (
    BOUNDED_METRICS,
    TASK_LABEL,
    TOPOLOGY_LABEL,
    TOPOLOGY_ORDER,
    plot_baseline_vs_network,
    plot_fidelity_vs_hop,
    plot_metric_vs_n,
    plot_topology_effects,
)
from neuromesh.evaluation.stats import covariate_regression, summarize

#: (task, metric, label) of the metrics the report rests on: summarised, regressed and
#: written to ``analysis_summary.md``. Aggregation is split into "all seven values correct"
#: (integration: did the information arrive?) and "sum correct" (the model's arithmetic).
HEADLINE = [
    ("fact_propagation", "readout_fidelity", "Readout fact fidelity"),
    ("fact_propagation", "propagation_delay_t50", "Rounds until half the facts arrive"),
    ("consensus", "agreement_ratio", "Final agreement ratio"),
    ("aggregation", "values_complete", "All seven values correct"),
    ("aggregation", "sum_accuracy", "Sum correct"),
]
#: Panels of fig1 and fig2: the metric of each task that varies (fact fidelity is often
#: 1.0 everywhere after ten rounds, so its speed is shown instead).
SCALING_PANELS = [
    ("fact_propagation", "propagation_delay_t50", "Rounds until half the facts arrive"),
    ("consensus", "agreement_ratio", "Final agreement ratio"),
    ("aggregation", "values_complete", "All seven values correct"),
    ("aggregation", "sum_accuracy", "Sum correct"),
]
#: Single-agent column for each (task, metric): in a baseline CSV as named here, in the
#: runner's metrics table with a ``baseline_`` prefix. Consensus has no comparable line: one
#: agent always "agrees" with itself (agreement 1.0 by definition), so the summary reports
#: instead whether it picked the initial majority (BASELINE_NOTE).
BASELINE_COLUMN = {("fact_propagation", "readout_fidelity"): "fidelity",
                   ("aggregation", "values_complete"): "values_complete",
                   ("aggregation", "sum_accuracy"): "sum_accuracy"}
#: Single-agent scores reported in the summary next to a metric, but not drawn as its baseline.
BASELINE_NOTE = {("consensus", "agreement_ratio"): ("picked_initial_majority",
                                                    "Single agent picked the initial majority")}
#: Short labels for the bars of fig4.
SHORT_LABEL = {"readout_fidelity": "Fact fidelity", "agreement_ratio": "Agreement",
               "values_complete": "All 7 values", "sum_accuracy": "Sum correct"}
COST = [("total_tokens", "Total tokens per run"),
        ("max_context_tokens", "Max per-agent context (tokens)"),
        ("wall_clock_s", "Wall-clock time per run (s)")]
COVARIATES = ["average_shortest_path_length", "average_clustering", "degree_max",
              "input_readout_mean_distance"]
SUMMARY_METRICS = ["readout_fidelity", "network_fidelity", "distortion_rate",
                   "propagation_delay_t50", "fidelity_hop_slope", "agreement_ratio",
                   "consensus_reached", "convergence_round", "exact_accuracy",
                   "partial_accuracy", "values_complete", "sum_accuracy", "total_tokens",
                   "tokens_per_agent", "max_context_tokens", "parse_error_rate",
                   "wall_clock_s"]


# --------------------------------------------------------------------------- loading
def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV, Parquet or JSON-lines by extension."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def load_metrics(metrics: str | Path | None = None, runs: str | Path | None = None,
                 calls: str | Path | None = None) -> pd.DataFrame:
    """Per-run metrics from a metrics table, or computed from the runs/calls logs."""
    if metrics is not None:
        return read_table(metrics)
    if runs is None or calls is None:
        raise ValueError("give either --metrics, or both --runs and --calls")
    return compute_metrics(read_table(runs), read_table(calls))


def add_structure(metrics: pd.DataFrame, covariates: list[str] = COVARIATES) -> pd.DataFrame:
    """Attach Track A structural covariates by regenerating each run's graph.

    Graphs are deterministic in (topology, n, seed), so the covariates need no
    extra log column. A ``graph_seed`` column, if present, overrides ``seed``.
    Rows with topologies outside the experiment (e.g. prototype rings) get NaN.
    """
    from neuromesh.graphs import assign_roles, generate_graph, structural_metrics

    out = metrics.copy()
    if all(c in out and out[c].notna().all() for c in covariates):
        return out  # e.g. metrics.csv from ``neuromesh report`` already carries them
    seed_col = "graph_seed" if "graph_seed" in out else "seed"
    cache: dict[tuple, dict] = {}
    values = {c: [] for c in covariates}
    for topo, n, seed in zip(out["topology"], out["n"], out[seed_col], strict=True):
        key = (str(topo), int(n), int(seed))
        if key not in cache:
            if key[0] in TOPOLOGY_ORDER:
                g = assign_roles(generate_graph(key[0], key[1], seed=key[2]), seed=key[2])
                sm = structural_metrics(g)
                cache[key] = {c: sm.get(c) for c in covariates}
            else:
                cache[key] = {c: np.nan for c in covariates}
        for c in covariates:
            values[c].append(cache[key][c])
    for c in covariates:
        if c not in out:
            out[c] = values[c]
    return out


def baseline_means(baseline: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    """Single-agent score per (task, metric) from baseline CSV rows, on the network's scale."""
    if baseline is None or baseline.empty:
        return {}
    out = {}
    for (task, metric), col in BASELINE_COLUMN.items():
        rows = baseline[baseline["task"] == task]
        if col not in rows and col == "values_complete" and "partial_accuracy" in rows:
            # older baseline files: all seven values correct <=> partial accuracy == 1
            rows = rows.assign(values_complete=(rows["partial_accuracy"] == 1.0).astype(float))
        if not rows.empty and col in rows and rows[col].notna().any():
            out[(task, metric)] = float(rows[col].astype(float).mean())
    return out


def baseline_from_metrics(metrics: pd.DataFrame) -> dict[tuple[str, str], dict[int, float]]:
    """Single-agent score per (task, metric) and N, from the runner's ``baseline_*`` columns.

    The runner asks one agent the same instance as each network run, so the baseline can be
    drawn against N like the networks. Runs with node removal reuse the intact instance and
    are left out to count each baseline once.
    """
    out: dict[tuple[str, str], dict[int, float]] = {}
    intact = _intact(metrics)
    for (task, metric), col in BASELINE_COLUMN.items():
        col = f"baseline_{col}"
        rows = intact[intact["task"] == task] if "task" in intact else intact.iloc[0:0]
        if col not in rows or rows[col].notna().sum() == 0:
            continue
        by_n = rows.dropna(subset=[col]).groupby("n")[col].mean()
        out[(task, metric)] = {int(n): float(v) for n, v in by_n.items()}
    return out


def _overall(value: float | dict[int, float]) -> float:
    """A baseline as one number (the mean over N when it is given per N)."""
    return float(np.mean(list(value.values()))) if isinstance(value, dict) else float(value)


# --------------------------------------------------------------------------- analysis
def _intact(metrics: pd.DataFrame) -> pd.DataFrame:
    if "removal_mode" not in metrics:
        return metrics
    return metrics[metrics["removal_mode"].fillna("none") == "none"]


def run_regressions(metrics: pd.DataFrame, out: Path, min_n: int = 14) -> pd.DataFrame:
    """Topology-only and covariate models for each headline metric (N >= ``min_n``)."""
    rows = []
    for task, metric, _ in HEADLINE:
        data = metrics[(metrics["task"] == task) & (metrics["n"] >= min_n)]
        data = data[data["topology"].isin(TOPOLOGY_ORDER)]
        if metric not in data or data.empty:
            continue
        specs = [("topology_only", [])]
        if all(c in data for c in COVARIATES):
            specs.append(("with_covariates", COVARIATES))
        for name, covs in specs:
            try:
                res = covariate_regression(data, metric, covariates=covs)
            except ValueError as exc:  # too little data for this model
                (out / f"regression_{task}_{metric}_{name}.txt").write_text(f"skipped: {exc}\n")
                continue
            text = res.to_text() + (f"\ndropped: {res.dropped}" if res.dropped else "")
            (out / f"regression_{task}_{metric}_{name}.txt").write_text(text + "\n")
            t = res.table.assign(task=task, metric=metric, model=name, r2=res.r2, n_obs=res.n_obs)
            rows.append(t)
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    table.to_csv(out / "regression_coefficients.csv", index=False)
    return table


def analyze(metrics: pd.DataFrame, out: str | Path, baseline: pd.DataFrame | None = None,
            structure: bool = True, pdf: bool = True) -> dict[str, Path]:
    """Write every table and figure listed in the module docstring; return their paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    if structure:
        metrics = add_structure(metrics)
    metrics.to_csv(out / "metrics.csv", index=False)
    intact = _intact(metrics)

    metric_cols = [m for m in SUMMARY_METRICS if m in intact]
    summary = summarize(intact, metric_cols, by=("task", "topology", "n"))
    summary.to_csv(out / "summary.csv", index=False)
    paths["summary"] = out / "summary.csv"
    # a baseline file wins; otherwise the runner's per-run baseline columns, per N
    base: dict = baseline_means(baseline) or baseline_from_metrics(metrics)
    for (task, metric), (col, label_note) in BASELINE_NOTE.items():  # summary text only
        col = f"baseline_{col}"
        if col not in intact:
            continue
        rows = intact[intact["task"] == task].dropna(subset=[col])
        if not rows.empty:
            by_n = rows.groupby("n")[col].mean()
            base[("note", task, metric)] = (label_note, {int(n): float(v) for n, v in by_n.items()})

    has = set(zip(summary["task"], summary["metric"], strict=True)) if not summary.empty else set()
    panels = [p for p in SCALING_PANELS if (p[0], p[1]) in has]
    if panels:
        paths["fig1"] = plot_metric_vs_n(summary, panels, out / "fig1_scaling.png", base, pdf=pdf)

    reg = run_regressions(intact, out)  # node-removal runs would bias the size and shape terms
    if not reg.empty:
        fitted = set(zip(reg["task"], reg["metric"], strict=True))
        effect_panels = [p for p in SCALING_PANELS if (p[0], p[1]) in fitted]
        if effect_panels:
            paths["fig2"] = plot_topology_effects(reg, effect_panels,
                                                  out / "fig2_topology_effects.png", pdf=pdf)

    fp = intact[intact["task"] == "fact_propagation"]
    if not fp.empty:
        n_max = int(fp["n"].max())
        at = fp[fp["n"] == n_max]
        hop_cols = [c for c in at.columns if c.startswith("fidelity_hop_") and c[13:].isdigit()]
        hop = at.melt(id_vars=["topology"], value_vars=hop_cols, var_name="hop",
                      value_name="fidelity").dropna()
        # a flat line at 1.0 says nothing: draw only when some hop loses at least 5 points
        if not hop.empty and hop["fidelity"].max() - hop["fidelity"].min() >= 0.05:
            hop["hop"] = hop["hop"].str.replace("fidelity_hop_", "").astype(int)
            paths["figS_hop"] = plot_fidelity_vs_hop(
                hop, out / "figS_fidelity_vs_hop.png", f"Fact Propagation, N = {n_max}", pdf=pdf)

    # a cost column that is zero everywhere (e.g. no timing in the logs) carries no information
    cost_cols = [c for c, _ in COST if c in intact and intact[c].fillna(0).abs().max() > 0]
    if cost_cols:
        pooled = summarize(intact.assign(task="all"), cost_cols, by=("task", "topology", "n"))
        TASK_LABEL.setdefault("all", "All tasks")
        cost_panels = [("all", c, lbl) for c, lbl in COST if c in cost_cols]
        paths["fig3"] = plot_metric_vs_n(pooled, cost_panels, out / "fig3_cost.png", pdf=pdf)

    rows = []
    n_max = int(intact["n"].max()) if not intact.empty else 0
    for task, metric, _ in HEADLINE:
        if metric not in BOUNDED_METRICS:  # bars share one 0-1 axis
            continue
        sub = intact[(intact["task"] == task) & (intact["n"] == n_max)]
        if metric not in sub or sub.empty:
            continue
        label = SHORT_LABEL.get(metric, TASK_LABEL[task])
        b = base.get((task, metric))
        if isinstance(b, dict):
            b = b.get(n_max)
        if b is not None:
            rows.append({"label": label, "system": "Single agent", "score": float(b)})
        for topo in TOPOLOGY_ORDER:
            c = summary[(summary["task"] == task) & (summary["metric"] == metric)
                        & (summary["topology"] == topo) & (summary["n"] == n_max)]
            if not c.empty:
                rows.append({"label": label, "system": topo, "score": float(c["mean"].iloc[0]),
                             "ci_low": float(c["ci_low"].iloc[0]),
                             "ci_high": float(c["ci_high"].iloc[0])})
    if rows:
        paths["fig4"] = plot_baseline_vs_network(
            pd.DataFrame(rows), out / "fig4_baseline_vs_network.png", pdf=pdf,
            title=f"N = {n_max}: networks (mean, 95% CI) vs one agent")

    paths["summary_md"] = write_summary_md(summary, reg, base, out / "analysis_summary.md")
    return paths


def write_summary_md(summary: pd.DataFrame, reg: pd.DataFrame, base: dict,
                     path: Path) -> Path:
    """Headline means per N with 95% CIs, the baseline, and the topology terms of both models."""
    lines = ["# NeuroMesh analysis summary", "",
             "Means with 95% t-intervals over seeds; intact graphs only. Regressions: OLS with "
             "HC1 standard errors on log2(N) and topology (ER = reference), N >= 14.", ""]
    for task, metric, label in HEADLINE:
        s = summary[(summary["task"] == task) & (summary["metric"] == metric)]
        if s.empty:
            continue
        lines += [f"## {TASK_LABEL[task]}: {label} (`{metric}`)", ""]
        b = base.get((task, metric))
        if b is not None:
            per_n = (" (" + ", ".join(f"N = {n}: {v:.3f}" for n, v in sorted(b.items())) + ")"
                     if isinstance(b, dict) else "")
            lines += [f"Single-agent baseline: {_overall(b):.3f}{per_n}", ""]
        note = base.get(("note", task, metric))
        if note is not None:
            label_note, value = note
            per_n = ", ".join(f"N = {n}: {v:.3f}" for n, v in sorted(value.items()))
            lines += [f"{label_note}: {_overall(value):.3f} ({per_n})", ""]
        ns = sorted(s["n"].unique())
        lines += ["| Topology | " + " | ".join(f"N = {int(n)}" for n in ns) + " |",
                  "|---|" + "---|" * len(ns)]
        for topo in TOPOLOGY_ORDER:
            t = s[s["topology"] == topo].set_index("n")
            if t.empty:
                continue
            lo, hi = t["ci_low"], t["ci_high"]
            if metric in BOUNDED_METRICS:  # proportions: show the CI inside [0, 1]
                lo, hi = lo.clip(0, 1), hi.clip(0, 1)
            cells = [f"{t.loc[n, 'mean']:.2f} [{lo[n]:.2f}, {hi[n]:.2f}]" if n in t.index else ""
                     for n in ns]
            lines.append(f"| {TOPOLOGY_LABEL[topo]} | " + " | ".join(cells) + " |")
        lines.append("")
        skipped = path.parent / f"regression_{task}_{metric}_topology_only.txt"
        if skipped.is_file() and skipped.read_text().startswith("skipped"):
            lines.append(f"- Regression {skipped.read_text().strip()}")
        if not reg.empty:
            for model, title in (("topology_only", "topology-only model"),
                                 ("with_covariates", "with structural covariates")):
                r = reg[(reg["task"] == task) & (reg["metric"] == metric) & (reg["model"] == model)]
                if r.empty:
                    continue
                terms = "; ".join(f"`{row['term']}` {row['coef']:+.3f} "
                                  f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}], "
                                  f"p = {row['p']:.3g}"
                                  for _, row in r[r["term"] != "const"].iterrows())
                lines.append(f"- {title.capitalize()} (R² = {r['r2'].iloc[0]:.3f}, "
                             f"n = {int(r['n_obs'].iloc[0])} runs): {terms}")
        lines.append("")
    path.write_text("\n".join(lines))
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuromesh.evaluation.analysis",
                                description="Tables, regressions and figures for the report.")
    p.add_argument("--metrics", help="per-run metrics table (CSV/Parquet)")
    p.add_argument("--runs", help="runs log (Parquet/CSV/JSONL)")
    p.add_argument("--calls", help="calls log (Parquet/CSV/JSONL)")
    p.add_argument("--baseline", nargs="*", default=[], help="baseline.csv file(s)")
    p.add_argument("--setting", help="keep only rows whose 'setting' column equals this")
    p.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE",
                   help="keep only rows where COLUMN equals VALUE (repeatable), "
                        "e.g. --where model=qwen8 --where prompt_version=nm-prompt-v4")
    p.add_argument("--out", default="results/analysis")
    p.add_argument("--no-structure", action="store_true", help="skip structural covariates")
    p.add_argument("--no-pdf", action="store_true")
    args = p.parse_args(argv)

    metrics = load_metrics(args.metrics, args.runs, args.calls)
    if args.setting:
        metrics = metrics[metrics["setting"] == args.setting]
    for cond in args.where:
        col, sep, value = cond.partition("=")
        if not sep or col not in metrics:
            p.error(f"--where {cond!r}: expected COLUMN=VALUE with a column of the table")
        metrics = metrics[metrics[col].astype(str) == value]
    if metrics.empty:
        p.error("no runs left after filtering")
    baseline = (pd.concat([read_table(b) for b in args.baseline], ignore_index=True)
                if args.baseline else None)
    paths = analyze(metrics, args.out, baseline, structure=not args.no_structure,
                    pdf=not args.no_pdf)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
