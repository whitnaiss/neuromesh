"""``neuromesh dashboard``: the whole study as one interactive HTML page.

Reads the results folders read-only (the same loader as ``neuromesh report``), draws every
chart with Plotly, replays real runs round by round on their own graphs, animates how each
topology is built, and writes a single HTML file.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import plotly
import plotly.graph_objects as go

from neuromesh.viz import figures as F
from neuromesh.viz import page as P
from neuromesh.viz import theme as th
from neuromesh.viz.data import (
    compare_calls,
    damage,
    degree_table,
    demo_size,
    load_study,
    pick_run,
    read_graph,
)
from neuromesh.viz.replay import build_figure, replay_figure

LABEL = th.TOPOLOGY_LABEL
REPLAY_NOTE = {
    "fact_propagation": "The input agents (squares) start with 5 codes; colour = share of the "
                        "codes an agent holds correctly. Readout agents are diamonds.",
    "consensus": "Every agent starts with a vote of 0 or 1 and may change it after hearing its "
                 "neighbours; colour = the vote after each round.",
    "aggregation": "Every agent knows the value of its own brain network; the readout agents "
                   "(diamonds) must collect all 7. Colour = values an agent holds correctly.",
}


# ------------------------------------------------------------------------------- helpers
def _spec(fig: go.Figure, notable: bool = False, keep_legend: bool = False) -> dict[str, Any]:
    """Figure -> JSON spec with theme tokens and the panel title of each subplot axis.

    The card shows the legend as HTML keys, so Plotly's own legend is off unless
    ``keep_legend``. ``notable``: a network picture (no table rows for its nodes and links,
    no toolbar)."""
    spec = json.loads(fig.to_json())
    spec.get("layout", {}).pop("template", None)
    spec["panels"] = _panels(spec.get("layout", {}))
    if not keep_legend:
        spec["layout"]["showlegend"] = False
    if notable:
        spec["config"] = {"displayModeBar": False}
        for t in spec.get("data", []):
            if t.get("xaxis", "x") == "x":
                t.setdefault("meta", {})["notable"] = True
    return th.tokenize(spec)


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def _model_name(metrics: pd.DataFrame, model: str) -> str:
    """'Qwen3-8B' from a weights id like 'hf:Qwen/Qwen3-8B@<revision>' (else the profile)."""
    ids = metrics.loc[metrics["model"] == model, "weights_id"].dropna()
    if not ids.empty and "/" in str(ids.iloc[0]):
        return str(ids.iloc[0]).split("/")[-1].split("@")[0]
    return model


def _panels(layout: dict) -> dict[str, str]:
    """Subplot titles (make_subplots puts each at the top centre of its subplot) by x-axis."""
    out = {}
    anns = [a for a in layout.get("annotations", []) if a.get("text")]
    for key, ax in layout.items():
        if not key.startswith("xaxis") or "domain" not in ax:
            continue
        name = "x" + key[5:]
        ykey = "yaxis" + (ax.get("anchor", "y")[1:])
        ydom = (layout.get(ykey) or {}).get("domain", [0, 1])
        cx = (ax["domain"][0] + ax["domain"][1]) / 2
        for a in anns:
            if abs(a.get("x", -9) - cx) < 1e-6 and abs(a.get("y", -9) - ydom[1]) < 1e-6:
                out[name] = a["text"].replace("<br>", " ")
                break
    return out


def _fmt(x: float, digits: int = 2) -> str:
    return "–" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001 - not a checkout
        return "unknown"


def _plotly_js(mode: str) -> str:
    if mode == "inline":
        from plotly.offline import get_plotlyjs

        return f"<script>{get_plotlyjs()}</script>"
    version = plotly.offline.get_plotlyjs_version()
    return (f'<script src="https://cdn.plot.ly/plotly-{version}.min.js" '
            'charset="utf-8"></script>')


def _topology_p(valid: pd.DataFrame, task: str, outcome: str) -> dict[str, float]:
    """p-value of each topology against ER (topology-only OLS, intact graphs, N >= 14)."""
    from neuromesh.evaluation.stats import covariate_regression

    data = valid[(valid["task"] == task) & (valid["removal_mode"] == "none") & (valid["n"] >= 14)]
    if data.empty or data["topology"].nunique() < 2 or outcome not in data:
        return {}
    try:
        tab = covariate_regression(data, outcome, []).table.set_index("term")
    except Exception:  # noqa: BLE001
        return {}
    return {t: float(tab.loc[f"topology[{t}]", "p"]) for t in th.TOPOLOGY_ORDER
            if f"topology[{t}]" in tab.index}


# ------------------------------------------------------------------------------- sections
def _overview(valid: pd.DataFrame, metrics: pd.DataFrame, model: str) -> str:
    intact = valid[valid["removal_mode"] == "none"]
    nmax = int(intact["n"].max())
    hours = metrics.groupby(metrics["gpu"].fillna("no GPU"))["wall_clock_s"].sum() / 3600
    rate = metrics["valid_turn_rate"]
    tiles = "".join([
        P.tile("Runs, all finished", f"{len(metrics):,}",
               f"{int(metrics['scientifically_valid'].sum())} scientifically valid", big=True),
        P.tile("Valid agent replies", f"{100 * rate.mean():.1f} %",
               f"lowest run {100 * rate.min():.1f} %"),
        P.tile("Model calls", f"{int(metrics['llm_calls'].sum()):,}",
               "agent replies incl. retries"),
        P.tile("Tokens", f"{metrics['total_tokens'].sum() / 1e6:,.0f} M", "prompt + reply"),
        P.tile("Messages delivered", f"{int(metrics['messages_delivered'].sum()):,}",
               f"{int(metrics['messages_dropped'].fillna(0).sum())} dropped"),
        P.tile("GPU-hours", f"{hours.sum():.1f}",
               " · ".join(f"{g} {h:.1f}" for g, h in hours.items())),
    ])

    def by_topo(task: str, metric: str, n: int, digits: int = 1) -> str:
        s = intact[(intact["task"] == task) & (intact["n"] == n)].groupby("topology")[metric].mean()
        return " · ".join(f"{LABEL[t]} {s[t]:.{digits}f}" for t in th.TOPOLOGY_ORDER if t in s)

    def span(task: str, metric: str, n: int) -> str:
        s = intact[(intact["task"] == task) & (intact["n"] == n)].groupby("topology")[metric].mean()
        if s.empty:
            return "–"
        if f"{s.min():.2f}" == f"{s.max():.2f}":
            return f"{s.min():.2f} in every shape"
        return f"{s.min():.2f}–{s.max():.2f}"

    def verdict(ps: dict[str, float], yes: str, no: str = "Not clearly") -> tuple[str, str]:
        hits = [LABEL[t] for t, p in ps.items() if p < 0.05]
        return (yes, "") if hits else (no, "no")

    cards = []
    if (intact["task"] == "fact_propagation").any():
        ps = _topology_p(valid, "fact_propagation", "propagation_delay_t50")
        v, cls = verdict(ps, "Yes, for speed")
        slower = ", ".join(f"{LABEL[t]} ({_p(p)})" for t, p in ps.items() if p < 0.05)
        cards.append(_answer("Fact propagation", "Five codes start at the input agents; can the "
                             "readout agents repeat them?", v, cls, [
            f"Codes right at the readout, N = {nmax}: "
            f"{span('fact_propagation', 'readout_fidelity', nmax)}",
            f"Rounds until the readout agents hold half of the codes, N = {nmax}: "
            f"{by_topo('fact_propagation', 'propagation_delay_t50', nmax)}",
            (f"Slower than ER over 14–{nmax} agents: {slower}" if slower else
             "No shape is clearly slower than ER")], "results"))
    if (intact["task"] == "consensus").any():
        ps = _topology_p(valid, "consensus", "agreement_ratio")
        v, cls = verdict(ps, "Yes")
        big = intact[(intact["task"] == "consensus") & (intact["n"] >= 28)]
        cards.append(_answer("Consensus", "Every agent starts with a random vote; do they agree?",
                             v, cls, [
            f"Share of agents with the majority vote, N = {nmax}: "
            f"{span('consensus', 'agreement_ratio', nmax)}",
            f"Unanimous at the end from 28 agents up: {int(big['consensus_reached'].sum())} of "
            f"{len(big)} runs",
            "No shape differs from ER" + (f" (smallest p = {min(ps.values()):.2f})" if ps else "")
            if cls else "Shapes differ: see Results"], "results"))
    if (intact["task"] == "aggregation").any():
        ps = _topology_p(valid, "aggregation", "values_complete")
        v, cls = verdict(ps, "Yes", "No")
        sub = intact[(intact["task"] == "aggregation") & (intact["n"] == nmax)]
        single = sub["baseline_sum_accuracy"].mean() if "baseline_sum_accuracy" in sub else None
        cards.append(_answer("Aggregation", "7 secret numbers, one per brain network; can the "
                             "readout agents collect them and add them up?", v, cls, [
            f"Readout agents with all 7 values, N = {nmax}: "
            f"{span('aggregation', 'values_complete', nmax)}",
            f"…with the right sum: {span('aggregation', 'sum_accuracy', nmax)}; one agent alone "
            f"with all 7 numbers: {_fmt(single)}",
            "The numbers arrive; the adding up fails (the model's arithmetic)"], "results"))
    rob = valid[(valid["task"] == "aggregation") & (valid["removal_mode"] != "none")]
    if not rob.empty:
        from scipy.stats import f_oneway

        pvals = []
        for _, grp in rob.groupby(["removal_mode", "removal_fraction"]):
            samples = [g["values_complete"].dropna().values for _, g in grp.groupby("topology")]
            samples = [s for s in samples if len(s) > 1]
            if len(samples) > 1:
                pvals.append(f_oneway(*samples).pvalue)
        v, cls = ("Yes, clearly", "") if pvals and min(pvals) < 0.05 else ("Not clearly", "no")
        lines = []
        examples = (("ba", "targeted", 0.1), ("ba", "random", 0.1), ("ws", "random", 0.1))
        for t, mode, frac in examples:
            s = rob[(rob["topology"] == t) & (rob["removal_mode"] == mode)
                    & ((rob["removal_fraction"] - frac).abs() < 1e-9)]
            if not s.empty:
                lim = (s["values_complete_ceiling"].mean() if "values_complete_ceiling" in s
                       else None)
                how = "best-connected first" if mode == "targeted" else "at random"
                lines.append(f"{LABEL[t]}, {100 * frac:g} % {how}: "
                             f"{s['values_complete'].mean():.2f} of the readout agents got all 7 "
                             f"(the graph allows {_fmt(lim)})")
        cards.append(_answer("Removing agents", f"Aggregation with 10 % or 30 % of the "
                             f"{int(rob['n'].max())} agents removed", v, cls, lines, "robustness"))
    how = (
        "<p class='intro'>Every agent is the same language model (" + P.esc(model) + ") with a "
        "role: one of the 7 Yeo brain networks. Agents only talk to their neighbours in the "
        "network: in each of 10 rounds every agent reads what its neighbours sent last round, "
        "updates what it "
        "knows and sends short messages (at most 80 words) on. Input agents are Visual, readout "
        "agents Frontoparietal. One agent alone, given everything, is the comparison.</p>")
    sizes = ", ".join(str(n) for n in sorted(set(int(x) for x in intact["n"])))
    return (f"<h2>Does the network shape matter?</h2><p class='intro'>Groups of {sizes} agents "
            "on five "
            "network shapes play three games; then agents are removed. Every number below comes "
            "from the logged runs.</p>"
            f"<div class='hero'>{tiles}</div><h2>The answers</h2>"
            f"<div class='grid g2'>{''.join(cards)}</div><h2>How a run works</h2>{how}")


def _answer(title: str, question: str, verdict: str, cls: str, lines: list[str], goto: str) -> str:
    items = "".join(f"<li>{P.esc(x)}</li>" for x in lines if x)
    return (f"<article class='card answer'><h3>{P.esc(title)} <span class='verdict {cls}'>"
            f"{P.esc(verdict)}</span></h3><p class='sub'>{P.esc(question)}</p><ul>{items}</ul>"
            f"<div class='go'><a href='#{goto}' data-goto='{goto}'>See the charts →</a></div>"
            "</article>")


# ------------------------------------------------------------------------------- build
def build(roots: list[Path], *, check: list[Path] | None = None, include_archived: bool = False
          ) -> dict[str, Any]:
    """Everything the page needs: sections (HTML), figure specs, the runs table."""
    study = load_study(roots, include_archived)
    metrics = study["metrics"]
    if metrics is None:
        raise ValueError("no finished runs under " + ", ".join(str(r) for r in roots))
    groups = metrics.groupby(["model", "prompt_version"]).size().sort_values(ascending=False)
    (model, version), _ = next(iter(groups.items()))
    other = int(groups.sum() - groups.iloc[0])
    metrics = metrics[(metrics["model"] == model) & (metrics["prompt_version"] == version)]
    valid = study["valid"]
    valid = valid[(valid["model"] == model) & (valid["prompt_version"] == version)]
    rounds = study["rounds"]
    if not rounds.empty:
        rounds = rounds[rounds["exp_id"].isin(set(valid["exp_id"]))]
    topologies = [t for t in th.TOPOLOGY_ORDER if t in set(valid["topology"])]
    intact = valid[valid["removal_mode"] == "none"]
    sizes = sorted(int(n) for n in set(intact["n"]))
    nmax = max(sizes) if sizes else None
    ndemo = demo_size(valid)
    figs: dict[str, Any] = {}
    S: dict[str, str] = {}

    S["overview"] = _overview(valid, metrics, _model_name(metrics, model))

    # topologies -----------------------------------------------------------------------
    cards = []
    for t in topologies:
        run = pick_run(intact, topology=t, n=ndemo)
        if run is None:
            continue
        g = read_graph(Path(run["dir"]))
        figs[f"build-{t}"] = _spec(build_figure(g, t), notable=True)
        cards.append(P.card(f"build-{t}", f"{LABEL[t]} · {g.number_of_nodes()} agents, "
                            f"{g.number_of_edges()} links", th.TOPOLOGY_BLURB[t], table=False,
                            note="Press ▶ to watch it being built; the last step is the graph "
                                 "the agents used (seed 0). Dot size = number of links."))
    figs["structure"] = _spec(F.structure(valid))
    if nmax:
        figs["degrees"] = _spec(F.degrees(degree_table(valid, nmax), nmax))
    S["topologies"] = (
        "<h2>Five network shapes</h2><p class='intro'>Every shape has the same number of agents "
        "and, on average, 4 links per agent; only the wiring differs. Highlighted links: the "
        "shortcuts (WS), the newest agent's links (BA), the links between groups (Modular, "
        "Yeo-SBM).</p>"
        f"<div class='grid g3'>{''.join(cards)}</div><h2>What the wiring does</h2>"
        "<div class='grid'>"
        + P.card("structure", "Structure of the graphs the agents used",
                 "Mean over seeds, intact graphs; every graph counted once.",
                 "Longer paths and more clustering slow information down (Statistics tab).",
                 keys=P.topology_legend(topologies))
        + (P.card("degrees", f"How many links each agent has · {nmax} agents, seed 0",
                  "BA has a long tail: a few hubs with many links.") if nmax else "")
        + "</div>")

    # replays ----------------------------------------------------------------------------
    tasks = [t for t in th.TASK_ORDER if t in set(intact["task"])]
    boxes = []
    for task in tasks:
        for t in topologies:
            run = pick_run(intact, task=task, topology=t, n=ndemo)
            if run is None:
                continue
            fid = f"replay-{task}-{t}"
            figs[fid] = _spec(replay_figure(
                Path(run["dir"]), t, task,
                title=f"{th.TASK_LABEL[task]} · {LABEL[t]} · {int(run['n'])} agents · seed "
                      f"{int(run['seed'])}"), notable=True, keep_legend=True)
            boxes.append(P.switch_box("sw-replay", f"r-{task}-{t}", P.card(
                fid, f"{th.TASK_LABEL[task]} on {LABEL[t]}", REPLAY_NOTE[task],
                note="Darker links carried a message in that round. Right: the run's score after "
                     "each round, the dot follows the slider.")))
    S["replays"] = (
        "<h2>Watch a run</h2><p class='intro'>Real runs from the study, replayed from their logs: "
        "every agent's state after each round, scored by the game's own scorer. Pick a game and "
        "a shape, then press ▶ or drag the slider.</p>"
        + P.switcher("sw-replay", "r-", [
            ("task", "Game", [(t, th.TASK_LABEL[t]) for t in tasks]),
            ("topo", "Shape", [(t, LABEL[t]) for t in topologies])])
        + "".join(boxes))

    # results ------------------------------------------------------------------------------
    figs["scaling"] = _spec(F.scaling(valid))
    figs["rounds"] = _spec(F.round_by_round(rounds))
    size_buttons = "".join(f"<button class='opt' data-size='{n}' aria-pressed='false'>{n}</button>"
                           for n in sizes)
    S["results"] = (
        "<h2>Scores against group size</h2><p class='intro'>Mean ± sd over the seeds (3 runs per "
        "point), intact graphs. The grey line is one agent alone with all the information.</p>"
        + P.card("scaling", "Six scores, five shapes, five group sizes",
                 "Hover for the values; use the shape buttons at the top to hide a shape.",
                 "Fact propagation always succeeds, but Modular and Yeo-SBM need more rounds; "
                 "agreement falls as groups grow; the numbers reach the readout agents but the "
                 "sums are mostly wrong.",
                 keys=P.topology_legend(topologies, [("line", "text2", "one agent alone")]))
        + "<h2>Round by round</h2><div class='switch'><span class='lab'>Group size</span>"
        + size_buttons + "</div>"
        + P.card("rounds", "Score after every round (mean over seeds)",
                 "How fast each shape gets there, at the group size picked above.",
                 keys=P.topology_legend(topologies)))

    # robustness ----------------------------------------------------------------------------
    rob_parts = []
    dmg = damage(valid)
    fig = F.removal_lines(valid, dmg)
    if fig is not None:
        figs["removal"] = _spec(fig)
        rob_parts.append(P.card("removal", "Removing agents: what still arrives, and what is "
                                "left of the graph", "Aggregation; mean ± sd over 3 seeds.",
                                "BA is the most robust to random removal but falls apart when "
                                "its hubs go first.", keys=P.topology_legend(topologies)))
    fig = F.ceiling_dumbbells(valid)
    if fig is not None:
        figs["ceiling"] = _spec(fig)
        rob_parts.append(P.card("ceiling", "What the damaged graph allows, and what arrived",
                                "Ring: share of readout agents that could collect all 7 values "
                                "within the 10 rounds, from the graph alone. Dot: share that did.",
                                "A short gap: the graph was the limit. A long gap: the values got "
                                "lost on the way, although a path was there.",
                                keys=P.legend([("ring", "text2", "the graph allows"),
                                               ("dot", "text2", "arrived")])))
    fig = F.relay_vs_hops(valid)
    if fig is not None:
        figs["relay"] = _spec(fig)
        rob_parts.append(P.card("relay", "Longer paths, more values lost",
                                "Each dot is a run where the graph still allowed something.",
                                "WS loses more than its path length alone explains: it is also "
                                "by far the most clustered shape."))
    rob = valid[(valid["task"] == "aggregation") & (valid["removal_mode"] != "none")]
    if not rob.empty:
        nrob = int(rob["n"].max())
        conds = [("ba", "none", 0.0), ("ba", "random", 0.1), ("ba", "targeted", 0.1),
                 ("ws", "random", 0.1), ("ws", "targeted", 0.3)]
        opts, rboxes = [], []
        for t, mode, frac in conds:
            sel = valid[(valid["task"] == "aggregation") & (valid["topology"] == t)
                        & (valid["n"] == nrob) & (valid["removal_mode"] == mode)
                        & ((valid["removal_fraction"] - frac).abs() < 1e-9)]
            if sel.empty:
                continue
            run = sel.sort_values("seed").iloc[0]
            ref_run = pick_run(intact, topology=t, n=nrob, seed=int(run["seed"]))
            ref = read_graph(Path(ref_run["dir"])) if ref_run is not None else None
            key = f"{t}-{mode}-{int(round(100 * frac))}"
            label = (f"{LABEL[t]} intact" if mode == "none" else
                     f"{LABEL[t]}, {100 * frac:g} % "
                     + ("hubs first" if mode == "targeted" else "random"))
            fid = f"rreplay-{key}"
            figs[fid] = _spec(replay_figure(Path(run["dir"]), t, "aggregation", reference=ref,
                                            title=f"Aggregation · {label} · {nrob} agents · seed "
                                                  f"{int(run['seed'])}"), notable=True,
                              keep_legend=True)
            opts.append((key, label))
            rboxes.append(P.switch_box("sw-rob", f"k-{key}", P.card(
                fid, label, "Grey crosses: removed agents, where they sat in the intact graph.",
                note=REPLAY_NOTE["aggregation"])))
        if opts:
            rob_parts.append("<h2>Watch the damage</h2>" + P.switcher("sw-rob", "k-", [
                ("cond", "Run", opts)]) + "".join(rboxes))
    if rob_parts:
        S["robustness"] = ("<h2>Taking agents away</h2><p class='intro'>Remove 10 % or 30 % of "
                           "the agents, at random or the best-connected first, and play the "
                           "aggregation game again.</p><div class='grid'>"
                           + "".join(rob_parts) + "</div>")

    # statistics ------------------------------------------------------------------------------
    fig = F.regression(valid)
    if fig is not None:
        figs["regression"] = _spec(fig)
        S["statistics"] = (
            "<h2>Is it the shape, or just path length and clustering?</h2><p class='intro'>"
            "OLS with robust (HC1) standard errors on the intact runs with 14 or more agents: "
            "score ~ log2(N) + shape (grey), then also the structure of each run's own graph: "
            "average path length, clustering, the biggest hub and the input–readout distance "
            "(blue). Bars: 95 % intervals. A shape whose blue bar stays away from 0 differs from "
            "ER beyond what that structure explains.</p>"
            + P.card("regression", "Each shape against ER",
                     "Positive = more rounds (fact propagation) or a higher share.",
                     "Codes right over all agents is about 1.00 everywhere, so that panel shows "
                     "no differences. With three seeds per condition, read the intervals, not "
                     "single stars; the full tables are in the report's regression_*.txt.",
                     keys=P.legend([("dot", "text2", "topology only"),
                                    ("dot", "s0", "with graph structure")])))

    # costs & GPUs ----------------------------------------------------------------------------
    figs["costs"] = _spec(F.costs(valid))
    figs["validity"] = _spec(F.validity(metrics))
    gpus = [g for g in th.GPU_ORDER if g in set(metrics["gpu"].dropna())]
    gpu_keys = [("dot", f"s{5 + th.GPU_ORDER.index(g)}", g) for g in gpus]
    parts = [P.card("costs", "What a run costs", "Tokens per run (log scale) and the longest "
                    "prompt any agent saw.", "BA hubs read the most messages, so their prompts "
                    "are the longest.", keys=P.topology_legend(topologies)),
             P.card("validity", "Valid replies in every run", "A run is scientifically valid "
                    "when at least 80 % of the replies (and of the last round's) are valid.")]
    fig = F.gpu_time(metrics)
    if fig is not None:
        figs["gputime"] = _spec(fig)
        parts.append(P.card("gputime", "Minutes per run on each GPU type",
                            "Speed never changes a score: fixed rounds, greedy decoding, no time "
                            "limit inside a run.", keys=P.legend(gpu_keys)))
    fig = F.gpu_split(metrics)
    if fig is not None:
        figs["gpusplit"] = _spec(fig)
        parts.append(P.card("gpusplit", "Which GPU type ran which shape",
                            "Not balanced: the L40S chains went shape by shape, the H200 jobs "
                            "took what was left.", "See the check below.",
                            keys=P.legend([("bar", tok, g) for _, tok, g in gpu_keys])))
    if check:
        got = load_study(check, include_archived)
        cm = got["valid"]
        pair_rows, ident = [], []
        if cm is not None:
            for rec in cm.itertuples(index=False):
                twin = valid[valid["exp_id"] == rec.exp_id]
                if twin.empty:
                    continue
                twin = twin.iloc[0]
                label = (f"{LABEL.get(rec.topology, rec.topology)} · {rec.removal} · seed "
                         f"{int(rec.seed)}")
                pair_rows.append({"label": label, "gpu_a": twin["gpu"], "gpu_b": rec.gpu,
                                  **{f"{m}_a": twin[m] for m in ("values_complete",
                                                                  "partial_accuracy")},
                                  **{f"{m}_b": getattr(rec, m) for m in ("values_complete",
                                                                         "partial_accuracy")}})
                ident += [{"label": label, **r} for r in compare_calls(Path(twin["dir"]),
                                                                       Path(rec.dir))]
        fig = F.gpu_check(pd.DataFrame(pair_rows), pd.DataFrame(ident))
        if fig is not None:
            figs["gpucheck"] = _spec(fig)
            parts.append(P.card("gpucheck", "The check: the same runs on the other GPU",
                                "Same graphs, roles, values and settings; only the GPU differs.",
                                "The wording of the replies changes already in round 1, so the "
                                "runs take different paths, but the scores land in the same "
                                "place: noise like another seed, not a bias.",
                                keys=P.legend(gpu_keys + [("line", "axis", "each run"),
                                                          ("line", "s0", "mean over runs")])))
    # the cost chart and the GPU check have several panels: full width; the rest in pairs
    wide = [x for x in parts if "data-fig=\"costs\"" in x or "data-fig=\"gpucheck\"" in x]
    pairs = [x for x in parts if x not in wide]
    S["costs"] = ("<h2>Costs, validity and GPUs</h2><div class='grid'>" + (wide[0] if wide else "")
                  + "<div class='grid g2'>" + "".join(pairs) + "</div>" + "".join(wide[1:])
                  + "</div>")

    # all runs ---------------------------------------------------------------------------------
    run_cols = [
        {"key": "exp_id", "label": "run"}, {"key": "task", "label": "game"},
        {"key": "topology", "label": "shape"}, {"key": "n", "label": "N", "num": True},
        {"key": "seed", "label": "seed", "num": True}, {"key": "removal", "label": "removed"},
        {"key": "gpu", "label": "GPU"},
        {"key": "valid_turn_rate", "label": "valid replies", "num": True},
        {"key": "headline", "label": "headline score", "num": True},
        {"key": "second", "label": "second score", "num": True},
        {"key": "total_tokens", "label": "tokens", "num": True},
        {"key": "minutes", "label": "minutes", "num": True}]
    head = {"fact_propagation": ("readout_fidelity", "propagation_delay_t50"),
            "consensus": ("agreement_ratio", "consensus_reached"),
            "aggregation": ("values_complete", "sum_accuracy")}
    runs = []
    ordered = metrics.sort_values(["task", "topology", "n", "removal", "seed"])
    for rec in ordered.itertuples(index=False):
        a, b = head.get(rec.task, (None, None))
        runs.append({"exp_id": rec.exp_id, "task": th.TASK_LABEL.get(rec.task, rec.task),
                     "topology": LABEL.get(rec.topology, rec.topology), "n": int(rec.n),
                     "seed": int(rec.seed), "removal": rec.removal, "gpu": rec.gpu or "",
                     "valid_turn_rate": _round(rec.valid_turn_rate, 4),
                     "headline": _round(getattr(rec, a, None) if a else None, 4),
                     "second": _round(getattr(rec, b, None) if b else None, 4),
                     "total_tokens": int(rec.total_tokens) if pd.notna(rec.total_tokens) else None,
                     "minutes": _round(rec.wall_clock_s / 60, 2)})
    heads = "".join(f"<th class='sortable{' num' if c.get('num') else ''}' data-key='{c['key']}'>"
                    f"{P.esc(c['label'])}</th>" for c in run_cols)
    S["runs"] = (
        "<h2>Every run</h2><p class='intro'>Headline score: codes right at the readout (fact "
        "propagation), agents with the majority vote (consensus), readout agents with all 7 "
        "values (aggregation). Second score: rounds until half of the codes arrived, unanimous "
        "(1/0), readout agents with the right sum. Click a column to sort.</p>"
        "<div class='runs-tools'><input type='search' id='runs-search' placeholder='Filter, e.g. "
        "BA or targeted' aria-label='Filter runs'><span id='runs-count' class='lab'></span>"
        "<button class='tbl-btn' id='runs-csv'>Download CSV</button></div>"
        f"<div class='runs-wrap'><table><thead><tr>{heads}</tr></thead>"
        "<tbody id='runs-body'></tbody></table></div>")
    return {"sections": S, "figs": figs, "runs": runs, "run_cols": run_cols, "model": model,
            "version": version, "other": other, "metrics": metrics, "topologies": topologies,
            "sizes": sizes}


def _round(x: Any, digits: int) -> float | None:
    try:
        return None if x is None or pd.isna(x) else round(float(x), digits)
    except (TypeError, ValueError):
        return None


def write_dashboard(roots: list[Path], out: Path, *, check: list[Path] | None = None,
                    include_archived: bool = False, plotly_js: str = "cdn") -> Path:
    """Write the dashboard HTML to ``out`` (a file path) and return it."""
    got = build(roots, check=check, include_archived=include_archived)
    m = got["metrics"]
    seeds = sorted(int(s) for s in set(m["seed"]))
    pills = [f"{_model_name(m, got['model'])} · prompt {got['version']}", f"{len(m)} runs",
             f"{len(got['topologies'])} shapes", "N = " + ", ".join(str(s) for s in got["sizes"]),
             "seeds " + ", ".join(str(s) for s in seeds), "10 rounds"]
    where = ", ".join(Path(r).name or str(r) for r in roots)
    footer = (f"Built by <span class='kbd'>neuromesh dashboard</span> from {P.esc(len(m))} runs in "
              f"{P.esc(where)}"
              + (" (and the check runs in " + P.esc(", ".join(Path(c).name for c in check)) + ")"
                 if check else "")
              + f" on {dt.date.today().isoformat()}, code {P.esc(_git_sha())}. "
              + (f"{got['other']} runs of other models or prompt versions are not shown. "
                 if got["other"] else "")
              + "Colours: a validated colour-blind-safe palette; every chart has a table view.")
    html_text = P.render(
        title="NeuroMesh: does the network shape matter?",
        lede=("Groups of language-model agents that can only talk to their neighbours, on five "
              "network shapes, play three games. Explore the shapes, replay real runs round by "
              "round, and see every result of the study."),
        pills=pills, sections=got["sections"], figs=got["figs"], runs=got["runs"],
        run_cols=got["run_cols"], footer=footer, plotly_js=_plotly_js(plotly_js),
        topologies=got["topologies"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    return out
