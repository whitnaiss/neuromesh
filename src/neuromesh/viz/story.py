"""Everything the study page shows, as one JSON-ready bundle (read-only on the results).

Numbers come from the same loader as ``neuromesh report`` (``runner.report.collect``), graphs
from each run's ``graph.json``, and the round-by-round pictures from the runs' own logs, scored
with the games' own scorers. The opening example recomputes each round's score from the agents'
states and checks it against the score the run logged.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from neuromesh.contracts import READOUT_ROLE
from neuromesh.viz.data import compare_calls, damage, load_study, pick_run, read_graph, read_rounds
from neuromesh.viz.network import (
    build_steps,
    group_circles,
    input_nodes,
    layout,
    messages_by_round,
    read_calls,
    read_instance,
    states_by_round,
)

SHAPES = ["er", "ws", "ba", "modular", "yeo_sbm"]
TASKS = ["fact_propagation", "consensus", "aggregation"]
ROUND_KEY = {"fact_propagation": "readout_fidelity", "consensus": "agreement_ratio",
             "aggregation": "values_complete"}
STRUCTURE = ["average_shortest_path_length", "average_clustering", "degree_max",
             "input_readout_mean_distance"]


def _r(x: Any, digits: int = 4) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else round(x, digits)


def _cond_key(mode: str, frac: float) -> str:
    return "intact" if mode == "none" else f"{mode}-{int(round(100 * frac))}"


def _sel(df: pd.DataFrame, **where: Any) -> pd.DataFrame:
    for key, value in where.items():
        if key == "removal_fraction":
            df = df[np.isclose(df[key].astype(float), float(value))]
        else:
            df = df[df[key] == value]
    return df


def _series(df: pd.DataFrame, metric: str, by: str = "n") -> list[list]:
    """[[by, mean, sd, runs], ...] sorted by ``by``."""
    out = []
    if metric not in df:
        return out
    for key, grp in df.dropna(subset=[metric]).groupby(by):
        vals = grp[metric].astype(float)
        out.append([_r(key, 3) if by != "n" else int(key), _r(vals.mean()),
                    _r(vals.std(ddof=1) if len(vals) > 1 else 0.0), int(len(vals))])
    return sorted(out)


# ------------------------------------------------------------------------------- the example
def _readout_score(task: str, vals: list[int], nodes: list[int], readout: set[int],
                   n_facts: int) -> float:
    if task == "fact_propagation":
        rs = [v for v, node in zip(vals, nodes, strict=True) if node in readout]
        return sum(x / n_facts for x in rs) / len(rs) if rs else 0.0
    if task == "consensus":
        ones, zeros = vals.count(1), vals.count(0)
        return max(ones, zeros) / len(vals) if vals else 0.0
    rs = [v for v, node in zip(vals, nodes, strict=True) if node in readout]
    return sum(1 for x in rs if x == 7) / len(rs) if rs else 0.0


def _short(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _state_text(task: str, state: dict) -> str:
    if not isinstance(state, dict) or not state:
        return "nothing valid this round"
    if task == "fact_propagation":
        facts = state.get("facts") or {}
        return ", ".join(f"{k} {v}" for k, v in sorted(facts.items())) or "no codes yet"
    if task == "consensus":
        return f"vote {state.get('vote')}"
    vals = state.get("values") or {}
    parts = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in vals.items())
    return (parts or "no values yet") + (f" · sum {state.get('sum')}" if "sum" in state else "")


def example(valid: pd.DataFrame) -> dict | None:
    """The real 7-agent runs (ER, seed 0) of all three games, round by round."""
    intact = valid[valid["removal_mode"] == "none"]
    n = int(intact["n"].min()) if not intact.empty else None
    topo = "er" if (intact["topology"] == "er").any() else (sorted(set(intact["topology"]))
                                                              or [None])[0]
    if n is None or topo is None:
        return None
    first = pick_run(intact, topology=topo, n=n)
    graph = read_graph(Path(first["dir"]))
    nodes = sorted(graph.nodes)
    # a ring in the Yeo order: every link runs inside it, every label sits outside it
    yeo = ["visual", "somatomotor", "dorsal_attention", "ventral_attention", "limbic",
           "frontoparietal", "default"]
    ring = sorted(nodes, key=lambda v: (yeo.index(graph.nodes[v].get("role"))
                                        if graph.nodes[v].get("role") in yeo else 99, v))
    pos = {v: (round(math.cos(math.pi / 2 + 2 * math.pi * i / len(ring)), 4),
               round(math.sin(math.pi / 2 + 2 * math.pi * i / len(ring)), 4))
           for i, v in enumerate(ring)}
    readout = {v for v in nodes if graph.nodes[v].get("role") == READOUT_ROLE}
    out = {"topology": topo, "n": n, "seed": int(first["seed"]),
           "nodes": [{"id": v, "role": graph.nodes[v].get("role"), "x": pos[v][0], "y": pos[v][1]}
                     for v in nodes],
           "edges": [list(e) for e in sorted(tuple(sorted(e)) for e in graph.edges)],
           "input": input_nodes(graph), "readout": sorted(readout), "games": {}}
    for task in TASKS:
        run = pick_run(intact, task=task, topology=topo, n=n)
        if run is None:
            continue
        d = Path(run["dir"])
        inst, calls = read_instance(d), read_calls(d)
        vals = states_by_round(task, inst, calls, nodes)
        msgs = messages_by_round(calls)
        n_facts = len(inst.ground_truth.get("facts") or {}) or 5
        logged = {int(r["round"]): (r.get("scores") or {}).get(ROUND_KEY[task])
                  for r in read_rounds(d)}
        initial = {int(k): v for k, v in inst.initial_state.items()}
        rounds = []
        for r, row in enumerate(vals):
            score = _readout_score(task, row, nodes, readout, n_facts)
            if r in logged and logged[r] is not None:
                assert abs(score - float(logged[r])) < 1e-9, (task, r, score, logged[r])
            recs = calls.get(r, {})
            rounds.append({
                "r": r, "val": row, "score": _r(score),
                "ok": [True if r == 0 else bool((recs.get(v) or {}).get("parse_ok"))
                       for v in nodes],
                "state": [_state_text(task, initial.get(v) if r == 0 else
                                      ((recs.get(v) or {}).get("state") or {})) for v in nodes],
                "said": [_short(next(iter(((recs.get(v) or {}).get("messages") or {}).values()),
                                     "")) if r else "" for v in nodes],
                "msgs": [list(p) for p in msgs[r]] if r < len(msgs) else []})
        truth = inst.ground_truth
        game = {"metric": ROUND_KEY[task], "rounds": rounds,
                "t50": _r(run.get("propagation_delay_t50"))}
        if task == "fact_propagation":
            game["truth"] = {k: f["value"] for k, f in truth["facts"].items()}
        elif task == "consensus":
            game["initial_majority"] = _r(truth.get("initial_majority_share"))
        else:
            game["truth"] = {"values": truth["values"], "sum": truth["sum"]}
            # the readout agent's own last answer (its state after the final round)
            reads = [v for v in nodes if v in readout]
            last = calls[max(calls)].get(reads[0]) if reads and calls else None
            if last and last.get("state"):
                game["answer"] = {"agent": reads[0], "values": last["state"].get("values"),
                                  "sum": last["state"].get("sum")}
        out["games"][task] = game
    return out


# ------------------------------------------------------------------------------- shapes
def _graph_block(graph: nx.Graph, topology: str) -> tuple[dict, dict[int, int], dict]:
    nodes = sorted(graph.nodes)
    index = {v: i for i, v in enumerate(nodes)}
    pos = layout(graph, topology)
    deg = dict(graph.degree())
    block = {"nodes": [[pos[v][0], pos[v][1], int(deg[v]),
                        int(graph.nodes[v].get("role") == "visual"),
                        int(graph.nodes[v].get("role") == READOUT_ROLE)] for v in nodes],
             "edges": [[index[a], index[b]] for a, b in
                       sorted(tuple(sorted(e)) for e in graph.edges)],
             "circles": group_circles(graph, pos)}
    return block, index, pos


def shapes(valid: pd.DataFrame, n: int) -> dict:
    intact = valid[valid["removal_mode"] == "none"]
    out = {}
    for t in SHAPES:
        run = pick_run(intact, topology=t, n=n)
        if run is None:
            continue
        g = read_graph(Path(run["dir"]))
        block, index, _ = _graph_block(g, t)
        block["steps"] = [{"n": [index[v] for v in s["nodes"]],
                           "p": [[index[a], index[b]] for a, b in s["plain"]],
                           "h": [[index[a], index[b]] for a, b in s["hot"]], "c": s["caption"]}
                          for s in build_steps(g, t)]
        block["stats"] = {k: _r(run.get(k), 3) for k in STRUCTURE}
        block["stats"].update(links=g.number_of_edges(), agents=g.number_of_nodes())
        out[t] = block
    return out


def replays(valid: pd.DataFrame, n: int, blocks: dict) -> dict:
    """Every game on every shape at ``n`` agents (seed 0): what each agent holds after each
    round, which links carried a message, and the run's score."""
    intact = valid[valid["removal_mode"] == "none"]
    out: dict[str, dict] = {}
    for task in TASKS:
        for t in SHAPES:
            run = pick_run(intact, task=task, topology=t, n=n)
            if run is None or t not in blocks:
                continue
            d = Path(run["dir"])
            g = read_graph(d)
            nodes = sorted(g.nodes)
            edge_ix = {tuple(e): i for i, e in enumerate(map(tuple, blocks[t]["edges"]))}
            index = {v: i for i, v in enumerate(nodes)}
            out.setdefault(task, {})[t] = _replay(d, task, nodes, index, edge_ix,
                                                  int(run["seed"]))
    return out


def _replay(d: Path, task: str, nodes: list[int], index: dict[int, int],
            edge_ix: dict[tuple, int], seed: int) -> dict:
    inst, calls = read_instance(d), read_calls(d)
    vals = states_by_round(task, inst, calls, nodes)
    used = []
    for pairs in messages_by_round(calls):
        ids = {edge_ix.get(tuple(sorted((index[a], index[b]))))
               for a, b in pairs if a in index and b in index}
        used.append(sorted(i for i in ids if i is not None))
    logged = {int(r["round"]): (r.get("scores") or {}).get(ROUND_KEY[task])
              for r in read_rounds(d)}
    readout = set(inst.readout_nodes)
    n_facts = len(inst.ground_truth.get("facts") or {}) or 5
    score = [_r(_readout_score(task, vals[0], nodes, readout, n_facts))]
    score += [_r(logged.get(r)) for r in range(1, len(vals))]
    return {"seed": seed, "val": vals, "used": used, "score": score}


# ------------------------------------------------------------------------------- robustness
def robustness(valid: pd.DataFrame) -> dict | None:
    agg = valid[valid["task"] == "aggregation"]
    removed = agg[agg["removal_mode"] != "none"]
    if removed.empty:
        return None
    n = int(removed["n"].max())
    agg = agg[agg["n"] == n]
    dmg = damage(valid)
    conds = [("none", 0.0)] + sorted({(m, float(f)) for m, f in
                                      zip(removed["removal_mode"], removed["removal_fraction"],
                                          strict=True)}, key=lambda c: (c[0] != "random", c[1]))
    out: dict[str, Any] = {"n": n, "shapes": {}, "points": [],
                           "conds": [_cond_key(m, f) for m, f in conds]}
    for t in SHAPES:
        base_run = pick_run(agg[agg["removal_mode"] == "none"], topology=t, seed=0) \
            if (agg["topology"] == t).any() else None
        if base_run is None:
            continue
        g0 = read_graph(Path(base_run["dir"]))
        block, index, _ = _graph_block(g0, t)
        cells = {}
        for mode, frac in conds:
            sel = _sel(agg, topology=t, removal_mode=mode, removal_fraction=frac)
            if sel.empty:
                continue
            key = _cond_key(mode, frac)
            cell = {"got": _r(sel["values_complete"].mean(), 3),
                    "gotSd": _r(sel["values_complete"].std(ddof=1), 3),
                    "limit": _r(sel.get("values_complete_ceiling",
                                        pd.Series(dtype=float)).mean(), 3),
                    "hops": _r(sel.get("hops_to_all_values", pd.Series(dtype=float)).mean(), 2),
                    "partial": _r(sel["partial_accuracy"].mean(), 3), "runs": int(len(sel))}
            if mode == "none":
                cell.update(largest=1.0, pieces=1.0)
            else:
                dd = _sel(dmg, topology=t, removal_mode=mode, removal_fraction=frac)
                cell.update(largest=_r(dd["largest_share"].mean(), 3),
                            pieces=_r(dd["pieces"].mean(), 1))
            run = sel.sort_values("seed").iloc[0]
            gd = read_graph(Path(run["dir"]))
            alive = sorted(gd.nodes)
            dedges = sorted(tuple(sorted((index[a], index[b]))) for a, b in gd.edges)
            edge_ix = {e: i for i, e in enumerate(dedges)}
            rep = _replay(Path(run["dir"]), "aggregation", alive, index, edge_ix,
                          int(run["seed"]))
            rep.update(alive=[index[v] for v in alive], edges=[list(e) for e in dedges])
            cell["replay"] = rep
            cells[key] = cell
            for rec in sel.itertuples(index=False):
                lim = getattr(rec, "values_complete_ceiling", None)
                hops = getattr(rec, "hops_to_all_values", None)
                if lim and hops is not None and not pd.isna(hops) and lim > 0:
                    out["points"].append([t, key, int(rec.seed), _r(hops, 2),
                                          _r(min(1.0, rec.values_complete / lim), 3),
                                          _r(rec.values_complete, 3), _r(lim, 3)])
        block["cells"] = cells
        out["shapes"][t] = block
    pts = [p for p in out["points"]]
    if len(pts) > 2:
        from scipy.stats import spearmanr

        hops, relay = [p[3] for p in pts], [p[4] for p in pts]
        if len(set(hops)) > 1 and len(set(relay)) > 1:
            rho = spearmanr(hops, relay)
            out["spearman"] = {"rho": _r(rho.statistic, 3), "p": float(rho.pvalue),
                               "runs": len(pts)}
    from scipy.stats import f_oneway

    out["anova"] = {}
    for mode, frac in conds[1:]:
        sel = _sel(agg, removal_mode=mode, removal_fraction=frac)
        groups = [g["values_complete"].dropna().values for _, g in sel.groupby("topology")]
        groups = [x for x in groups if len(x) > 1]
        if len(groups) > 1:
            out["anova"][_cond_key(mode, frac)] = float(f_oneway(*groups).pvalue)
    return out


# ------------------------------------------------------------------------------- statistics
STAT_PANELS = [("fact_propagation", "propagation_delay_t50",
                "Rounds until half of the codes arrive"),
               ("consensus", "agreement_ratio", "Share with the majority vote"),
               ("aggregation", "values_complete", "Readout agents with all 7 values")]


def statistics(valid: pd.DataFrame) -> list[dict]:
    from neuromesh.evaluation.stats import covariate_regression
    from neuromesh.runner.report import COVARIATES

    intact = valid[(valid["removal_mode"] == "none") & (valid["n"] >= 14)]
    panels = []
    for task, outcome, title in STAT_PANELS:
        data = intact[intact["task"] == task]
        if data.empty or data["topology"].nunique() < 2 or outcome not in data:
            continue
        terms: dict[str, dict] = {}
        extra: dict[str, list] = {}
        for name, covs in (("plain", []), ("struct", [c for c in COVARIATES if c in data])):
            try:
                tab = covariate_regression(data, outcome, covs).table.set_index("term")
            except Exception:  # noqa: BLE001 - a model that cannot be fitted is left out
                continue
            for t in SHAPES[1:]:
                key = f"topology[{t}]"
                if key in tab.index:
                    row = tab.loc[key]
                    terms.setdefault(t, {})[name] = [_r(row["coef"], 3), _r(row["ci_low"], 3),
                                                     _r(row["ci_high"], 3), float(row["p"])]
            if name == "struct":
                for c in covs:
                    if c in tab.index:
                        row = tab.loc[c]
                        extra[c] = [_r(row["coef"], 3), _r(row["ci_low"], 3),
                                    _r(row["ci_high"], 3), float(row["p"])]
            if "log2_n" in tab.index and name == "plain":
                row = tab.loc["log2_n"]
                extra["log2_n"] = [_r(row["coef"], 3), _r(row["ci_low"], 3),
                                   _r(row["ci_high"], 3), float(row["p"])]
        panels.append({"task": task, "outcome": outcome, "title": title, "terms": terms,
                       "other": extra, "runs": int(len(data)),
                       "sizes": sorted(int(x) for x in set(data["n"]))})
    return panels


# ------------------------------------------------------------------------------- the bundle
def build_bundle(roots: list[Path], *, check: list[Path] | None = None,
                 include_archived: bool = False) -> dict[str, Any]:
    study = load_study(roots, include_archived)
    metrics = study["metrics"]
    if metrics is None:
        raise ValueError("no finished runs under " + ", ".join(str(r) for r in roots))
    groups = metrics.groupby(["model", "prompt_version"]).size().sort_values(ascending=False)
    (model, version), _ = next(iter(groups.items()))
    other = int(groups.sum() - groups.iloc[0])
    metrics = metrics[(metrics["model"] == model) & (metrics["prompt_version"] == version)].copy()
    valid = study["valid"]
    valid = valid[(valid["model"] == model) & (valid["prompt_version"] == version)].copy()
    rounds = study["rounds"]
    if not rounds.empty:
        rounds = rounds[rounds["exp_id"].isin(set(valid["exp_id"]))]
    intact = valid[valid["removal_mode"] == "none"]
    sizes = sorted(int(n) for n in set(intact["n"]))
    shown = [t for t in SHAPES if t in set(valid["topology"])]
    ndemo = 56 if 56 in sizes else (sizes[-2] if len(sizes) > 1 else sizes[0])
    nmax = sizes[-1]
    weights = metrics["weights_id"].dropna()
    model_name = (str(weights.iloc[0]).split("/")[-1].split("@")[0]
                  if not weights.empty and "/" in str(weights.iloc[0]) else model)
    hours = (metrics.groupby(metrics["gpu"].fillna("no GPU"))["wall_clock_s"].sum() / 3600)
    blocks = {"core": int(((metrics["removal_mode"] == "none") & (metrics["n"] < nmax)).sum()),
              "large": int(((metrics["removal_mode"] == "none") & (metrics["n"] == nmax)).sum()),
              "removal": int((metrics["removal_mode"] != "none").sum())}
    meta = {"model": model_name, "profile": model, "prompt": version, "runs": int(len(metrics)),
            "valid": int(metrics["scientifically_valid"].sum()),
            "validMean": _r(metrics["valid_turn_rate"].mean(), 6),
            "validMin": _r(metrics["valid_turn_rate"].min(), 6),
            "calls": int(metrics["llm_calls"].sum()), "tokens": int(metrics["total_tokens"].sum()),
            "messages": int(metrics["messages_delivered"].sum()),
            "dropped": int(metrics["messages_dropped"].fillna(0).sum()),
            "gpuHours": {g: _r(h, 1) for g, h in hours.items()},
            "gpuHoursTotal": _r(hours.sum(), 1),
            "sizes": sizes, "seeds": sorted(int(s) for s in set(metrics["seed"])),
            "rounds": int(metrics["n_rounds"].max()) if "n_rounds" in metrics else 10,
            "shapes": shown, "blocks": blocks, "demoN": ndemo, "maxN": nmax,
            "otherRuns": other}

    results: dict[str, dict] = {}
    for task, metric in [("fact_propagation", "propagation_delay_t50"),
                         ("fact_propagation", "readout_fidelity"),
                         ("consensus", "agreement_ratio"), ("consensus", "consensus_reached"),
                         ("aggregation", "values_complete"), ("aggregation", "sum_accuracy"),
                         ("aggregation", "exact_accuracy")]:
        sub = intact[intact["task"] == task]
        results.setdefault(task, {})[metric] = {t: _series(sub[sub["topology"] == t], metric)
                                                for t in shown}
    baseline = {}
    for task, col in [("fact_propagation", "baseline_fidelity"),
                      ("aggregation", "baseline_sum_accuracy")]:
        sub = intact[intact["task"] == task]
        if col in sub:
            baseline[task] = [[int(n), _r(g[col].mean())] for n, g in sub.groupby("n")]
    per_round: dict[str, dict] = {}
    if not rounds.empty:
        ri = rounds[rounds["removal"] == "intact"]
        for task, key in ROUND_KEY.items():
            sub = ri[ri["task"] == task]
            for (t, n), grp in sub.groupby(["topology", "n"]):
                means = grp.groupby("round")[key].mean()
                per_round.setdefault(task, {}).setdefault(t, {})[str(int(n))] = \
                    [[int(r), _r(v)] for r, v in means.items()]
    graphs = intact.drop_duplicates(["topology", "n", "seed"])
    structure = {t: {k: _series(graphs[graphs["topology"] == t], k) for k in STRUCTURE}
                 for t in shown}
    degrees = {}
    for t in shown:
        run = pick_run(intact, topology=t, n=nmax)
        if run is not None:
            deg = pd.Series(dict(read_graph(Path(run["dir"])).degree())).value_counts().sort_index()
            degrees[t] = [[int(k), int(v)] for k, v in deg.items()]
    blocks_shapes = shapes(valid, ndemo)
    costs = {"tokens": {}, "context": {}}
    for task in TASKS:
        sub = intact[intact["task"] == task]
        costs["tokens"][task] = {t: _series(sub[sub["topology"] == t], "total_tokens")
                                 for t in shown}
        costs["context"][task] = {t: _series(sub[sub["topology"] == t], "max_context_tokens")
                                  for t in shown}
    gpu: dict[str, Any] = {"minutes": {}, "split": {}}
    m_int = metrics[(metrics["removal_mode"] == "none") & metrics["gpu"].notna()].assign(
        minutes=lambda d: d["wall_clock_s"] / 60)
    for g, grp in m_int.groupby("gpu"):
        gpu["minutes"][g] = _series(grp, "minutes")
    large = metrics[(metrics["removal_mode"] == "none") & (metrics["n"] == nmax)]
    for name, sub in (("large", large),
                      ("removal", metrics[metrics["removal_mode"] != "none"])):
        if sub["gpu"].nunique() > 1:
            gpu["split"][name] = {t: {str(g): int(((sub["topology"] == t)
                                                   & (sub["gpu"] == g)).sum())
                                      for g in sorted(set(sub["gpu"].dropna()))} for t in shown}
    if check:
        got = load_study(check, include_archived)
        cm = got["valid"]
        pairs, same = [], {}
        if cm is not None:
            for rec in cm.itertuples(index=False):
                twin = valid[valid["exp_id"] == rec.exp_id]
                if twin.empty:
                    continue
                twin = twin.iloc[0]
                label = f"{rec.topology}|{rec.removal}|{int(rec.seed)}"
                pairs.append({"label": label, "a": {"gpu": twin["gpu"],
                                                    "vc": _r(twin["values_complete"], 3),
                                                    "pa": _r(twin["partial_accuracy"], 3)},
                              "b": {"gpu": rec.gpu, "vc": _r(rec.values_complete, 3),
                                    "pa": _r(rec.partial_accuracy, 3)}})
                same[label] = [[r["round"], _r(r["identical"], 3)]
                               for r in compare_calls(Path(twin["dir"]), Path(rec.dir))]
        gpu["check"] = {"pairs": pairs, "identical": same}
    validity = {task: [_r(x, 4) for x in metrics.loc[metrics["task"] == task, "valid_turn_rate"]]
                for task in TASKS}
    head = {"fact_propagation": ("readout_fidelity", "propagation_delay_t50"),
            "consensus": ("agreement_ratio", "consensus_reached"),
            "aggregation": ("values_complete", "sum_accuracy")}
    runs = []
    ordered = metrics.sort_values(["task", "topology", "n", "removal", "seed"])
    for rec in ordered.itertuples(index=False):
        a, b = head.get(rec.task, (None, None))
        runs.append([rec.exp_id, rec.task, rec.topology, int(rec.n), int(rec.seed), rec.removal,
                     rec.gpu or "", _r(rec.valid_turn_rate),
                     _r(getattr(rec, a, None) if a else None),
                     _r(getattr(rec, b, None) if b else None),
                     int(rec.total_tokens) if pd.notna(rec.total_tokens) else None,
                     _r(rec.wall_clock_s / 60, 2)])
    return {"meta": meta, "example": example(valid), "shapes": blocks_shapes,
            "structure": structure, "degrees": degrees, "results": results,
            "baseline": baseline, "rounds": per_round,
            "replays": replays(valid, ndemo, blocks_shapes), "robust": robustness(valid),
            "stats": statistics(valid), "costs": costs, "gpu": gpu, "validity": validity,
            "runs": runs}
