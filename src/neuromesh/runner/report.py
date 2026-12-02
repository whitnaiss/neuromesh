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
* ``legacy.csv`` -- classification of old ``hpc/results`` prototype folders
* ``report.md`` -- counts by evidence class and status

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
SUMMARY_METRICS = ["readout_fidelity", "network_fidelity", "distortion_rate",
                   "propagation_delay_t50", "agreement_ratio", "consensus_reached",
                   "convergence_round", "exact_accuracy", "partial_accuracy", "values_complete",
                   "sum_accuracy", "total_tokens", "tokens_per_agent", "max_context_tokens",
                   "parse_error_rate", "valid_turn_rate", "wall_clock_s"]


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
        **{f"baseline_{k}": v for k, v in baseline.items()},
    }
    out = {"meta": meta, "result": None, "instance": None}
    if summary.get("status") not in DONE:
        return out
    spec = config["spec"]
    instance = TaskInstance.model_validate(read_json(exp_dir / "instance.json"))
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


def write_report(roots: list[Path], out: Path, include_archived: bool = False,
                 legacy: list[Path] | None = None) -> Path:
    import pandas as pd

    from neuromesh.evaluation import compute_metrics, summarize, to_frames
    from neuromesh.evaluation.plots import plot_metric_vs_n

    out.mkdir(parents=True, exist_ok=True)
    dirs = [d for root in roots for d in find_experiments(root, include_archived)]
    pd.DataFrame([experiment_status(d) for d in dirs]).to_csv(out / "status.csv", index=False)
    loaded = [load_run(d) for d in dirs]
    finished = [x for x in loaded if x["result"] is not None]
    lines = ["# NeuroMesh results report", "", f"Experiments found: {len(dirs)}; finished: "
             f"{len(finished)}.", ""]
    if finished:
        runs, calls = to_frames([(x["result"], x["instance"]) for x in finished])
        runs.to_json(out / "runs.jsonl", orient="records", lines=True)
        calls.to_json(out / "calls.jsonl", orient="records", lines=True)
        meta = pd.DataFrame([x["meta"] for x in finished])
        metrics = compute_metrics(runs, calls).merge(meta, on="run_id")
        duplicated = metrics["exp_id"].duplicated(keep=False)
        metrics["replicate_of_same_condition"] = duplicated
        metrics.to_csv(out / "metrics.csv", index=False)
        valid = metrics[metrics["scientifically_valid"]]
        by = ("evidence", "model", "prompt_version", "task", "topology", "n", "removal_mode",
              "removal_fraction")
        summarize(valid, SUMMARY_METRICS, by=by).to_csv(out / "summary.csv", index=False)
        groups = valid[valid["removal_mode"] == "none"].groupby(["model", "prompt_version"])
        for (model, version), sub in groups:
            panels = [p for p in HEADLINE if p[0] in set(sub["task"])]
            if not panels:
                continue
            baseline = {}
            for task, column in BASELINE_COLUMN.items():
                col = f"baseline_{column}"
                rows = sub[sub["task"] == task]
                if col in rows and rows[col].notna().any():
                    baseline[task] = float(rows[col].mean())
            name = f"fig_scaling_{model.replace(':', '-')}_{version}.png"
            plot_metric_vs_n(summarize(sub, [p[1] for p in panels]), panels, out / name, baseline)
        table = metrics.groupby(["evidence", "model", "prompt_version", "status"]).size()
        table = table.rename("runs")
        lines += ["## Finished runs by evidence class", "", "```",
                  table.to_string(), "```", "",
                  "Only runs with `scientifically_valid` enter summary.csv and the figures.",
                  ""]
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


__all__ = ["classify_legacy", "load_run", "write_report"]
