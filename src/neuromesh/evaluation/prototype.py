"""Score the Explorer prototype runs (``hpc/prototype_network.py``) with Track C metrics.

Andrew's prototype runs neighbour-only consensus with a real model on Explorer and
writes one folder per job::

    hpc/results/<model>-n<N>-r<R>-<job>/
        config.json    model, agents, rounds, seed, topology, initial votes, neighbours, roles
        calls.jsonl    one line per LLM call (network calls and the optional baseline call)
        rounds.jsonl   votes and agreement after every round
        summary.json   totals, wall-clock time

This module converts such a folder into the same ``RunResult`` / ``TaskInstance``
objects the main pipeline uses, so ``ConsensusTask.score`` and ``cost_metrics``
produce exactly the metrics the full experiment will report::

    python -m neuromesh.evaluation.prototype hpc/results/* --out results/prototype_scores.csv

Semantics follow the prototype: an agent whose reply fails to parse keeps its
previous vote (``final_answers`` come from the last round's votes), while the
parse failure itself is counted in ``parse_error_rate``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from neuromesh.contracts import CallRecord, RunResult, TaskInstance
from neuromesh.evaluation.metrics import cost_metrics
from neuromesh.tasks import get_task

READOUT_ROLE_NAME = "frontoparietal"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_prototype_run(run_dir: str | Path) -> tuple[RunResult, TaskInstance, dict | None, dict]:
    """Return ``(result, instance, baseline_row_or_None, config)`` for one prototype folder."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{run_dir} has no config.json; is it a prototype output folder?")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    calls_raw = _read_jsonl(run_dir / "calls.jsonl")
    rounds_raw = _read_jsonl(run_dir / "rounds.jsonl")

    votes = [int(v) for v in config["initial_votes"]]
    n = len(votes)
    roles = config.get("roles") or [""] * n
    ones = sum(votes)
    instance = TaskInstance(
        task="consensus",
        seed=int(config.get("seed", 0)),
        private_info={i: f"Your initial vote is {v}." for i, v in enumerate(votes)},
        initial_state={i: {"vote": v} for i, v in enumerate(votes)},
        readout_nodes=[i for i, r in enumerate(roles) if str(r).lower() == READOUT_ROLE_NAME],
        ground_truth={
            "initial_votes": {str(i): v for i, v in enumerate(votes)},
            "initial_majority_share": max(ones, n - ones) / n if n else 0.0,
            "initial_majority": int(ones * 2 > n) if ones * 2 != n else -1,
        },
    )

    run_id = run_dir.name
    calls: list[CallRecord] = []
    baseline = None
    for c in calls_raw:
        if c.get("kind") == "single_agent_baseline":
            vote = c.get("vote")
            valid = vote in (0, 1)
            majority = instance.ground_truth["initial_majority"]
            baseline = {
                "run_id": run_id, "model": config.get("model"), "n": n, "task": "consensus",
                "seed": instance.seed, "parse_ok": float(bool(c.get("parse_ok"))),
                "agreement_ratio": 1.0 if valid else 0.0,
                "picked_initial_majority": 1.0 if valid and vote == majority else 0.0,
                "prompt_tokens": int(c.get("prompt_tokens", 0)),
                "completion_tokens": int(c.get("completion_tokens", 0)),
                "latency_s": float(c.get("latency_seconds", 0.0)),
            }
            continue
        if c.get("kind") != "network":
            continue
        ok = bool(c.get("parse_ok"))
        calls.append(CallRecord(
            run_id=run_id, round=int(c["round"]), node_id=int(c["agent_id"]),
            role=str(c.get("role", "")), prompt_tokens=int(c.get("prompt_tokens", 0)),
            completion_tokens=int(c.get("completion_tokens", 0)),
            latency_s=float(c.get("latency_seconds", 0.0)), parse_ok=ok,
            state={"vote": c.get("vote")} if ok else {},
        ))

    if rounds_raw:
        final_votes = rounds_raw[-1]["votes"]
    else:
        final_votes = summary.get("final_votes") or []
    # The prototype's topology (a 4-regular ring) is outside the experiment's five
    # topologies, so the result is built without Literal validation.
    result = RunResult.model_construct(
        run_id=run_id, topology=str(config.get("topology", "prototype")), n=n,
        task="consensus", seed=instance.seed, removal=None,
        wall_clock_s=float(summary.get("experiment_seconds_excluding_model_load", 0.0)),
        calls=calls, final_answers={i: {"vote": v} for i, v in enumerate(final_votes)},
    )
    return result, instance, baseline, config


def score_prototype_runs(run_dirs: list[str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(network_metrics, baseline_metrics)``: one row per prototype run (and baseline call)."""
    task = get_task("consensus")
    rows, base_rows = [], []
    for d in run_dirs:
        result, instance, baseline, config = load_prototype_run(d)
        calls = pd.DataFrame([c.model_dump() for c in result.calls],
                             columns=list(CallRecord.model_fields))
        row = {
            "run_id": result.run_id, "model": config.get("model"),
            "topology": result.topology, "n": result.n, "task": "consensus",
            "seed": result.seed, "rounds_configured": int(config.get("rounds", 0)),
            "mock": bool(config.get("mock", False)), "wall_clock_s": result.wall_clock_s,
        }
        row.update(cost_metrics(calls))
        row["tokens_per_agent"] = row["total_tokens"] / max(result.n, 1)
        row.update(task.score(instance, result))
        rows.append(row)
        if baseline:
            base_rows.append(baseline)
    return pd.DataFrame(rows), pd.DataFrame(base_rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuromesh.evaluation.prototype",
                                description="Score hpc/prototype_network.py output folders.")
    p.add_argument("run_dirs", nargs="+", help="prototype output folders (hpc/results/...)")
    p.add_argument("--out", default="results/prototype_scores.csv")
    args = p.parse_args(argv)
    dirs = [d for d in args.run_dirs if (Path(d) / "config.json").is_file()]
    if not dirs:
        print("no prototype output folders found", file=sys.stderr)
        return 1
    network, baseline = score_prototype_runs(dirs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    network.to_csv(out, index=False)
    if not baseline.empty:
        baseline.to_csv(out.with_name(out.stem + "_baseline.csv"), index=False)
    cols = ["run_id", "n", "agreement_ratio", "consensus_reached", "convergence_round",
            "parse_error_rate", "total_tokens", "max_context_tokens", "wall_clock_s"]
    print(network[cols].to_string(index=False))
    print(f"wrote {len(network)} runs to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
