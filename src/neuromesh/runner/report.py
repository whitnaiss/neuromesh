"""``neuromesh report``: experiment folders -> tables, summaries and figures.

Needs pandas/scipy/matplotlib (run it locally or on a login node, not in the GPU job).

Outputs in ``--out``:

* ``status.csv`` -- every experiment found, with its status (nothing is hidden)
* ``runs.jsonl`` / ``calls.jsonl`` -- finished runs in Track C's ``to_frames`` format,
  readable by ``neuromesh.evaluation.compute_metrics``
* ``metrics.csv`` -- one row per finished run: task scores, costs, validity,
  model, ``evidence`` class and the matched single-agent baseline
* ``summary.csv`` -- mean and 95% CI per evidence x model x task x topology x N x
  removal, over **scientifically valid** runs only
* ``fig_scaling_<model>.png`` -- headline metric vs N per topology (valid runs)
* ``fig_process_<model>.png`` / ``fig_aggregation_<model>.png`` -- secondary scores vs N
  (propagation delay, fidelity over all agents, unanimity; values delivered vs sum correct)
* ``fig_robustness_<model>_<task>_n<N>.png`` -- scores vs share of agents removed
* ``regression_<model>.txt`` -- does topology matter once graph structure is controlled for?
* ``legacy.csv`` -- classification of old ``hpc/results`` prototype folders
* ``report.md`` -- counts by evidence class and status, validity, run time per GPU type
  (never averaged across GPU types) and results tables

Evidence classes are never pooled: ``mock``, ``local-small`` (Ollama models on a
PC), ``qwen8``/``qwen4``/``deepseek8``/``moonlight16`` (Explorer) and
``legacy-prototype`` (the ring prototype, not a study topology).
"""

from __future__ import annotations

from pathlib import Path

from neuromesh.agents.engine import CallResult
from neuromesh.contracts import RemovalSpec, RunResult, TaskInstance
from neuromesh.runner.experiment import DONE
from neuromesh.runner.status import experiment_status, find_experiments
from neuromesh.runner.storage import read_json, read_jsonl

HEADLINE = [("fact_propagation", "readout_fidelity", "Readout fact fidelity"),
            ("consensus", "agreement_ratio", "Final agreement ratio"),
            ("aggregation", "exact_accuracy", "Exact aggregation accuracy")]
BASELINE_COLUMN = {"fact_propagation": "fidelity", "consensus": "agreement_ratio",
                   "aggregation": "exact_accuracy"}
#: Secondary scores from the same scorers (nothing new is measured). They show what still
#: differs where a headline saturates (readout fidelity) or sits near zero (aggregation, whose
#: readout agents often mis-add correct values: ``values_complete`` vs ``sum_accuracy``).
PROCESS_PANELS = [
    ("fact_propagation", "propagation_delay_t50", "Rounds until readout fidelity ≥ 0.5"),
    ("fact_propagation", "network_fidelity", "Fact fidelity over all agents"),
    ("consensus", "consensus_reached", "Unanimous at the end (share of runs)")]
AGGREGATION_PANELS = [("aggregation", "values_complete", "All 7 values at the readout"),
                      ("aggregation", "sum_accuracy", "Readout sum correct")]
#: What the graph itself allows in an aggregation run (aggregation_reach): tables only.
REACH_PANELS = [("aggregation", "values_complete_ceiling",
                 "Readouts that could collect all 7 values in time (limit set by the graph)"),
                ("aggregation", "hops_to_all_values",
                 "Hops a readout needs to reach all 7 values (readouts that can)")]
LABEL = {(t, m): label for t, m, label
         in HEADLINE + PROCESS_PANELS + AGGREGATION_PANELS + REACH_PANELS}
ROBUSTNESS_METRICS = {"fact_propagation": ["readout_fidelity", "network_fidelity"],
                      "consensus": ["agreement_ratio"],
                      "aggregation": ["exact_accuracy", "values_complete"]}
#: Structure of the graph each run used (its graph.json), as in the reference-agent pilot.
COVARIATES = ["average_shortest_path_length", "average_clustering", "degree_max",
              "input_readout_mean_distance"]
REGRESSION_OUTCOMES = [("fact_propagation", "propagation_delay_t50"),
                       ("fact_propagation", "network_fidelity"),
                       ("consensus", "agreement_ratio"), ("aggregation", "values_complete")]
TASK_TITLE = {"fact_propagation": "Fact propagation", "consensus": "Consensus",
              "aggregation": "Aggregation"}
SUMMARY_METRICS = ["readout_fidelity", "network_fidelity", "distortion_rate",
                   "propagation_delay_t50", "agreement_ratio", "consensus_reached",
                   "convergence_round", "exact_accuracy", "partial_accuracy", "values_complete",
                   "sum_accuracy", "total_tokens", "tokens_per_agent", "max_context_tokens",
                   "parse_error_rate", "valid_turn_rate"]
# Run time is not averaged per condition: runs of one block may use different GPU types, and
# seconds are only comparable within one type. compute_table() reports it per GPU instead.


def load_run(exp_dir: Path) -> dict:
    """Metadata for any experiment, plus ``(result, instance)`` once it is finished."""
    config = read_json(exp_dir / "config.json") or {}
    summary = read_json(exp_dir / "summary.json") or {}
    validity = summary.get("validity") or {}
    baseline = (summary.get("baseline") or {}).get("scores") or {}
    exp_id, uid = config.get("exp_id", exp_dir.name), config.get("run_uid") or "nouid"
    meta = {
        # unique per execution: two teammates' copies of one condition never pool their calls
        "run_id": f"{exp_id}@{uid[:8]}", "exp_id": exp_id, "run_uid": uid,
        "dir": str(exp_dir), "archived": ".archived-" in exp_dir.name,
        "model": (config.get("profile") or {}).get("name"), "evidence": config.get("evidence"),
        # results from different prompt versions are different methods: never pooled
        "prompt_version": (config.get("identity") or {}).get("prompt_version"),
        "weights_id": (config.get("identity") or {}).get("model", {}).get("weights_id"),
        "git_sha": (config.get("code") or {}).get("sha"),
        "status": summary.get("status", "incomplete"),
        "scientifically_valid": bool(summary.get("scientifically_valid")),
        "valid_turn_rate": validity.get("valid_turn_rate"),
        "final_round_valid_rate": validity.get("final_round_valid_rate"),
        "llm_calls": validity.get("llm_calls"), "retries_total": validity.get("retries"),
        "messages_delivered": validity.get("messages_delivered"),
        "messages_dropped": validity.get("messages_dropped"),
        "messages_truncated": validity.get("messages_truncated"),
        "segments": len(summary.get("segments") or []),
        # the GPU type that ran it ("L40S", "H200"); None for the mock backend
        "gpu": ((config.get("model_info") or {}).get("gpu") or "").replace("NVIDIA ", "") or None,
        **{f"baseline_{k}": v for k, v in baseline.items()},
    }
    out = {"meta": meta, "result": None, "instance": None}
    if summary.get("status") not in DONE:
        return out
    spec = config["spec"]
    meta.update(graph_structure(exp_dir, spec))
    instance = TaskInstance.model_validate(read_json(exp_dir / "instance.json"))
    if spec.get("task") == "aggregation":
        meta.update(aggregation_reach(read_json(exp_dir / "graph.json"), instance,
                                      int(spec["rounds"])))
    records, _ = read_jsonl(exp_dir / "calls.jsonl")
    calls = [CallResult.from_record(r) for r in records]
    removal = (RemovalSpec(mode=spec["removal_mode"], fraction=spec["removal_fraction"])
               if spec.get("removal_mode") else None)
    result = RunResult(
        run_id=meta["run_id"], topology=spec["topology"], n=int(spec["n"]), task=spec["task"],
        seed=int(spec["seed"]), removal=removal,
        wall_clock_s=float((summary.get("timing") or {}).get("engine_wall_s") or 0.0),
        calls=[rec for c in sorted(calls, key=lambda c: (c.round, c.node_id))
               for rec in c.call_records(meta["run_id"])],
        final_answers={int(k): v for k, v in (summary.get("final_answers") or {}).items()},
    )
    out.update(result=result, instance=instance)
    return out


def graph_structure(exp_dir: Path, spec: dict) -> dict:
    """:data:`COVARIATES` of the graph the agents ran on (``graph.json``); {} if unreadable."""
    import networkx as nx

    from neuromesh.graphs import structural_metrics

    data = read_json(exp_dir / "graph.json")
    try:
        graph = nx.Graph(topology=spec.get("topology"), n=spec.get("n"), seed=spec.get("seed"))
        graph.add_nodes_from((v["id"], {"role": v.get("role"), "community": v.get("community")})
                             for v in data["nodes"])
        graph.add_edges_from(tuple(e) for e in data["edges"])
        found = structural_metrics(graph)
    except Exception:  # noqa: BLE001 - one unreadable graph must not stop a report
        return {}
    return {k: found.get(k) for k in COVARIATES}


def aggregation_reach(graph_data: dict | None, instance, rounds: int) -> dict:
    """What an aggregation run's own graph allows, whatever the agents do.

    Information travels at most ``rounds - 1`` hops (round 1 has an empty inbox). For each
    readout agent, a value is within reach if an agent holding it at the start is at most that
    many hops away. ``values_complete_ceiling``: share of readout agents with every value within
    reach (``values_complete`` cannot be higher). ``hops_to_all_values``: hops to the farthest
    of the nearest holders, mean over the readout agents with every value within reach (how far
    the agents had to relay). {} if the graph cannot be read.
    """
    import networkx as nx

    try:
        graph = nx.Graph()
        graph.add_nodes_from(v["id"] for v in graph_data["nodes"])
        graph.add_edges_from(tuple(e) for e in graph_data["edges"])
        holders: dict[str, set[int]] = {}
        for node, state in instance.initial_state.items():
            for name in (state or {}).get("values") or {}:
                holders.setdefault(str(name), set()).add(int(node))
        wanted = list(instance.ground_truth.get("networks_present") or holders)
        complete, hops = [], []
        for readout in instance.readout_nodes:
            if readout not in graph:
                continue
            dist = nx.single_source_shortest_path_length(graph, readout, cutoff=rounds - 1)
            nearest = [min((dist[h] for h in holders.get(name, ()) if h in dist), default=None)
                       for name in wanted]
            complete.append(None not in nearest)
            if None not in nearest:
                hops.append(max(nearest))
    except Exception:  # noqa: BLE001 - one unreadable graph must not stop a report
        return {}
    return {"values_complete_ceiling": sum(complete) / len(complete) if complete else None,
            "hops_to_all_values": sum(hops) / len(hops) if hops else None}


def _md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
            + ["| " + " | ".join(r) + " |" for r in rows])


def _cell(summary, **where) -> str:
    sel = summary
    for key, value in where.items():
        sel = sel[sel[key] == value]
    if sel.empty:
        return "—"
    r = sel.iloc[0]
    return f"{r['mean']:.2f} ± {r['sd']:.2f} ({int(r['n_runs'])})"


def results_tables(valid_runs, title: str) -> list[str]:
    """report.md section: per task and score, N down, topologies across, mean ± sd (runs)."""
    from neuromesh.evaluation.plots import TOPOLOGY_LABEL, TOPOLOGY_ORDER
    from neuromesh.evaluation.stats import summarize

    tasks = set(valid_runs["task"])
    wanted = [p for p in HEADLINE + PROCESS_PANELS + AGGREGATION_PANELS if p[0] in tasks]
    summary = summarize(valid_runs, sorted({m for _, m, _ in wanted}), by=("task", "topology", "n"))
    topos = [t for t in TOPOLOGY_ORDER if t in set(valid_runs["topology"])]
    lines = [f"### {title}", ""]
    for task, metric, label in wanted:
        col = f"baseline_{BASELINE_COLUMN[task] if (task, metric, label) in HEADLINE else metric}"
        runs = valid_runs[valid_runs["task"] == task]
        # one agent's valid vote counts as agreement 1.0 by definition: not a comparison
        single = task != "consensus" and col in runs and runs[col].notna().any()
        rows = []
        for n in sorted(runs["n"].unique()):
            row = [str(int(n))] + [_cell(summary, task=task, metric=metric, topology=t, n=n)
                                   for t in topos]
            if single:
                row.append(f"{runs[runs['n'] == n][col].mean():.2f}")
            rows.append(row)
        head = ["N", *(TOPOLOGY_LABEL[t] for t in topos)] + (["single agent"] if single else [])
        lines += [f"**{TASK_TITLE[task]}: {label}** (`{metric}`)", "", *_md_table(head, rows), ""]
        if task == "consensus" and metric == "agreement_ratio":
            lines += ["No single-agent column: one agent's valid vote counts as agreement 1.0 by "
                      "definition, so it is not a comparison.", ""]
    return lines


def compute_table(metrics) -> list[str]:
    """report.md section: run time per GPU type, N and removal level (minutes, GPU-hours), and
    how many runs of each topology every GPU type ran."""
    from neuromesh.evaluation.plots import TOPOLOGY_LABEL, TOPOLOGY_ORDER

    m = metrics.assign(gpu=metrics["gpu"].fillna("none (mock or CPU)"),
                       graph=["intact" if mode == "none" else f"{mode} {100 * frac:g} %"
                              for mode, frac in zip(metrics["removal_mode"],
                                                    metrics["removal_fraction"], strict=True)])
    present = set(m["topology"])
    topos = [t for t in TOPOLOGY_ORDER if t in present] + sorted(present - set(TOPOLOGY_ORDER))
    rows = [[gpu, str(int(n)), graph, str(len(g)),
             " / ".join(str(int((g["topology"] == t).sum())) for t in topos),
             f"{g['wall_clock_s'].mean() / 60:.1f}", f"{g['wall_clock_s'].sum() / 3600:.1f}"]
            for (gpu, n, graph), g in m.groupby(["gpu", "n", "graph"], sort=True)]
    per_topology = "runs per topology (" + " / ".join(TOPOLOGY_LABEL.get(t, t) for t in topos) + ")"
    hours = m.groupby("gpu")["wall_clock_s"].sum() / 3600
    total = ", ".join(f"{gpu} {h:.1f}" for gpu, h in hours.items())
    return ["## Compute (run time per GPU type)", "",
            *_md_table(["GPU", "N", "graph", "runs", per_topology, "minutes per run",
                        "GPU-hours"], rows), "",
            f"GPU-hours of model time: {total}. The scores do not depend on speed (a fixed "
            "number of rounds, greedy decoding, no time limit inside a run), so runs on "
            "different GPU types are pooled; seconds are only comparable within one GPU type, "
            "so costs across conditions are compared in tokens. The runs per topology show "
            "whether one GPU type ran more of some topologies than of others in a block.", ""]


def robustness_tables(both, task: str, n: int, title: str) -> list[str]:
    """report.md section: removal condition down, topologies across, mean ± sd (runs)."""
    from neuromesh.evaluation.plots import TOPOLOGY_LABEL, TOPOLOGY_ORDER
    from neuromesh.evaluation.stats import summarize

    metrics = ROBUSTNESS_METRICS.get(task, []) + [m for t, m, _ in REACH_PANELS
                                                  if t == task and m in both]
    summary = summarize(both, metrics, by=("topology", "removal_mode", "removal_fraction"))
    topos = [t for t in TOPOLOGY_ORDER if t in set(both["topology"])]
    conditions = sorted({(m, f) for m, f in zip(both["removal_mode"], both["removal_fraction"],
                                                 strict=True)},
                        key=lambda c: (c[0] != "none", c[0], c[1]))
    lines = [f"### {title}", ""]
    for metric in metrics:
        rows = [["intact" if mode == "none" else f"{mode} {100 * frac:g} %"]
                + [_cell(summary, metric=metric, topology=t, removal_mode=mode,
                         removal_fraction=frac) for t in topos] for mode, frac in conditions]
        head = ["removed", *(TOPOLOGY_LABEL[t] for t in topos)]
        lines += [f"**{TASK_TITLE[task]}, N = {n}: {LABEL.get((task, metric), metric)}** "
                  f"(`{metric}`)", "", *_md_table(head, rows), ""]
    return lines


def regressions(valid_runs) -> str:
    """Does topology matter once graph structure is controlled for? (text for one model)"""
    import numpy as np

    from neuromesh.evaluation.stats import covariate_regression

    parts = ["OLS with HC1 robust standard errors: score ~ log2(N) + topology (ER is the",
             "reference), then + the structure of each run's graph (" + ", ".join(COVARIATES)
             + ").", "Intact graphs with N >= 14 (as in the reference pilot), scientifically "
             "valid runs only.", "With 3 seeds per condition, read coefficients with their "
             "CIs; covariates collinear with topology are dropped and listed.", ""]
    for task, outcome in REGRESSION_OUTCOMES:
        data = valid_runs[(valid_runs["task"] == task) & (valid_runs["n"] >= 14)]
        if data.empty or outcome not in data:
            continue
        for name, covs in (("topology only", []), ("with structure", COVARIATES)):
            parts.append(f"## {task}: {outcome}, {name}")
            try:
                res = covariate_regression(data, outcome, [c for c in covs if c in data])
                parts.append(res.to_text() + (f"\ndropped: {res.dropped}" if res.dropped else ""))
            except (ValueError, np.linalg.LinAlgError) as exc:
                parts.append(f"not fitted: {exc}")
            parts.append("")
    return "\n".join(parts)


def classify_legacy(run_dir: Path) -> dict:
    """Read-only classification of one old ``hpc/prototype_network.py`` output folder."""
    config = read_json(run_dir / "config.json") or {}
    summary = read_json(run_dir / "summary.json")
    try:
        rounds, _ = read_jsonl(run_dir / "rounds.jsonl")
        calls, _ = read_jsonl(run_dir / "calls.jsonl")
        readable = True
    except Exception:  # noqa: BLE001 - classify, never crash
        rounds, calls, readable = [], [], False
    network = [c for c in calls if c.get("kind") == "network"]
    valid = sum(1 for c in network if c.get("parse_ok"))
    expected = config.get("rounds")
    if not config:
        label = "not a prototype folder (no config.json)"
    elif not readable:
        label = "malformed log"
    elif summary is None:
        label = "interrupted (no summary.json)"
    elif expected and len(rounds) < expected:
        label = f"incomplete ({len(rounds)}/{expected} rounds)"
    elif network and valid < len(network):
        label = "complete, with invalid replies"
    else:
        label = "complete"
    return {
        "dir": str(run_dir), "model": config.get("model"), "agents": config.get("agents"),
        "rounds": expected, "seed": config.get("seed"), "mock": config.get("mock"),
        "topology": config.get("topology"), "network_calls": len(network),
        "valid_calls": valid, "valid_rate": round(valid / len(network), 3) if network else None,
        "final_agreement": (summary or {}).get("final_agreement"),
        "inference_seconds": (summary or {}).get("inference_seconds"),
        "classification": label, "evidence": "legacy-prototype",
    }


def collect(roots: list[Path], include_archived: bool = False) -> dict:
    """Read every experiment under ``roots``: what write_report (and the dashboard) tabulate.

    Returns ``dirs`` (every experiment folder), ``finished`` (load_run of the finished ones) and,
    once something has finished, Track C's ``runs``/``calls`` frames and ``metrics`` (one row per
    finished run: scores, costs, validity, graph structure, GPU); otherwise those three are None.
    """
    import pandas as pd

    from neuromesh.evaluation import compute_metrics, to_frames

    dirs = [d for root in roots for d in find_experiments(root, include_archived)]
    finished = [x for x in (load_run(d) for d in dirs) if x["result"] is not None]
    out = {"dirs": dirs, "finished": finished, "runs": None, "calls": None, "metrics": None}
    if finished:
        runs, calls = to_frames([(x["result"], x["instance"]) for x in finished])
        meta = pd.DataFrame([x["meta"] for x in finished])
        metrics = compute_metrics(runs, calls).merge(meta, on="run_id")
        metrics["replicate_of_same_condition"] = metrics["exp_id"].duplicated(keep=False)
        out.update(runs=runs, calls=calls, metrics=metrics)
    return out


def write_report(roots: list[Path], out: Path, include_archived: bool = False,
                 legacy: list[Path] | None = None) -> Path:
    import pandas as pd

    from neuromesh.evaluation import summarize
    from neuromesh.evaluation.plots import plot_metric_vs_n, plot_metric_vs_removal

    out.mkdir(parents=True, exist_ok=True)
    got = collect(roots, include_archived)
    dirs, finished = got["dirs"], got["finished"]
    pd.DataFrame([experiment_status(d) for d in dirs]).to_csv(out / "status.csv", index=False)
    lines = ["# NeuroMesh results report", "", f"Experiments found: {len(dirs)}; finished: "
             f"{len(finished)}.", ""]
    if finished:
        runs, calls, metrics = got["runs"], got["calls"], got["metrics"]
        runs.to_json(out / "runs.jsonl", orient="records", lines=True)
        calls.to_json(out / "calls.jsonl", orient="records", lines=True)
        metrics.to_csv(out / "metrics.csv", index=False)
        valid = metrics[metrics["scientifically_valid"]]
        by = ("evidence", "model", "prompt_version", "task", "topology", "n", "removal_mode",
              "removal_fraction")
        summarize(valid, SUMMARY_METRICS, by=by).to_csv(out / "summary.csv", index=False)
        results_md: list[str] = []
        groups = valid[valid["removal_mode"] == "none"].groupby(["model", "prompt_version"])
        for (model, version), sub in groups:
            tag = f"{model.replace(':', '-')}_{version}"
            panels = [p for p in HEADLINE if p[0] in set(sub["task"])]
            if not panels:
                continue
            baseline = {}
            for task, column in BASELINE_COLUMN.items():
                if task == "consensus":  # one agent's vote agrees with itself: no comparison line
                    continue
                col = f"baseline_{column}"
                rows = sub[sub["task"] == task]
                if col in rows and rows[col].notna().any():
                    baseline[task] = float(rows[col].mean())
            plot_metric_vs_n(summarize(sub, [p[1] for p in panels]), panels,
                             out / f"fig_scaling_{tag}.png", baseline)
            for name, extra in (("process", PROCESS_PANELS), ("aggregation", AGGREGATION_PANELS)):
                extra = [p for p in extra if p[0] in set(sub["task"])]
                if not extra:
                    continue
                single = {}
                for task, metric, _ in extra:
                    col, rows = f"baseline_{metric}", sub[sub["task"] == task]
                    if col in rows and rows[col].notna().any():
                        single[(task, metric)] = float(rows[col].mean())
                plot_metric_vs_n(summarize(sub, [p[1] for p in extra]), extra,
                                 out / f"fig_{name}_{tag}.png", single)
            (out / f"regression_{tag}.txt").write_text(regressions(sub) + "\n", encoding="utf-8")
            results_md += results_tables(sub, f"{model}, prompt {version}: intact graphs")
        removed = valid[valid["removal_mode"] != "none"]
        for (model, version, task, n), sub in removed.groupby(
                ["model", "prompt_version", "task", "n"]):
            same = valid[(valid["model"] == model) & (valid["prompt_version"] == version)
                         & (valid["task"] == task) & (valid["n"] == n)]  # intact + removed
            wanted = ROBUSTNESS_METRICS.get(task, [])
            panels = [(mode, metric, LABEL.get((task, metric), metric)) for metric in wanted
                      for mode in sorted(set(sub["removal_mode"]))]
            if not panels:
                continue
            tag = f"{model.replace(':', '-')}_{version}"
            stats = summarize(same, wanted, by=("topology", "removal_mode", "removal_fraction"))
            plot_metric_vs_removal(stats, panels, out / f"fig_robustness_{tag}_{task}_n{n:03d}.png",
                                   f"{TASK_TITLE[task]}, N = {n}")
            results_md += robustness_tables(same, task, n, f"{model}, prompt {version}: "
                                            f"{TASK_TITLE[task].lower()} with agents removed")
        table = metrics.groupby(["evidence", "model", "prompt_version", "status"]).size()
        table = table.rename("runs")
        lines += ["## Finished runs by evidence class", "", "```",
                  table.to_string(), "```", "",
                  "Only runs with `scientifically_valid` enter summary.csv and the figures.",
                  ""]
        rate = metrics["valid_turn_rate"].dropna()
        lines += [f"Scientifically valid: {len(valid)} of {len(metrics)} finished runs. Valid "
                  f"agent replies per run: mean {rate.mean():.3f}, lowest {rate.min():.3f}. "
                  f"Messages dropped: {int(metrics['messages_dropped'].fillna(0).sum())}.", ""]
        lines += compute_table(metrics)
        if results_md:
            lines += ["## Results (mean ± sd over seeds, runs in brackets)", "",
                      "Figures: `fig_scaling_*` (headline scores), `fig_process_*` and "
                      "`fig_aggregation_*` (secondary scores), `fig_robustness_*`; "
                      "`regression_*.txt` (topology vs graph structure).", "", *results_md]
    statuses = pd.Series([experiment_status(d)["status"] for d in dirs], dtype="object")
    if len(statuses):
        lines += ["## All experiments by status", "", "```",
                  statuses.value_counts().to_string(), "```", ""]
    if legacy:
        rows = [classify_legacy(p) for root in legacy
                for p in ([root] if (root / "config.json").is_file()
                          else sorted(x for x in root.iterdir() if x.is_dir()))]
        pd.DataFrame(rows).to_csv(out / "legacy.csv", index=False)
        lines += [f"Legacy prototype folders classified: {len(rows)} (see legacy.csv; "
                  "ring-4 prototype, not a study topology).", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out


__all__ = ["classify_legacy", "collect", "load_run", "write_report"]
