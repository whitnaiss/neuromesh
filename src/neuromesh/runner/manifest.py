"""Run a list of experiments in sequence with one loaded model.

Used inside one Slurm allocation: the model loads once, each experiment is
skipped if complete, resumed if incomplete, and checkpointed when the time
budget runs out (the remaining experiments then wait for the next launch of
the same command). ``shard`` splits a manifest between teammates.
"""

from __future__ import annotations

from collections.abc import Iterable

from neuromesh.agents.engine import ResumeMismatch
from neuromesh.runner.config import ExperimentConfig
from neuromesh.runner.experiment import (
    ExperimentReport,
    IncompatibleRun,
    RunOptions,
    StopControl,
    experiment_dir,
    run_experiment,
)
from neuromesh.runner.spec import ExperimentSpec
from neuromesh.runner.storage import LockHeld


def specs_from_config(cfg: ExperimentConfig, model: str, **overrides) -> list[ExperimentSpec]:
    specs = []
    for row in cfg.matrix():
        removal = row.get("removal")
        fields = {
            "model": model, "task": row["task"], "topology": row["topology"],
            "n": int(row["n"]), "seed": int(row["seed"]),
            "rounds": int(row.get("rounds", cfg.rounds)),
            "history_rounds": cfg.history_rounds, "mean_degree": cfg.mean_degree,
            "removal_mode": removal.mode if removal else None,
            "removal_fraction": removal.fraction if removal else None,
        }
        fields.update({k: v for k, v in overrides.items() if v is not None})
        specs.append(ExperimentSpec(**fields))
    return specs


def shard(specs: list[ExperimentSpec], index: int, count: int) -> list[ExperimentSpec]:
    """Every ``count``-th experiment starting at ``index`` (1-based): ``--shard 2/3``."""
    if not 1 <= index <= count:
        raise ValueError("shard must be I/K with 1 <= I <= K")
    return [s for i, s in enumerate(specs) if i % count == index - 1]


def run_manifest(specs: Iterable[ExperimentSpec], profile, llm, options: RunOptions,
                 stop: StopControl, model_info: dict | None = None,
                 log=print) -> list[ExperimentReport]:
    """Run ``specs`` in order; stop early on a deadline, a signal or a backend failure."""
    reports: list[ExperimentReport] = []
    specs = list(specs)
    for i, spec in enumerate(specs, start=1):
        reason = stop.should_stop()
        if reason:
            log(f"stopping before experiment {i}/{len(specs)}: {reason}; "
                f"{len(specs) - i + 1} not started (run the same command again)")
            break
        exp_id = spec.exp_id(profile)
        log(f"=== experiment {i}/{len(specs)}: {exp_id}")
        try:
            report = run_experiment(spec, profile, llm, options, stop, model_info)
        except LockHeld as exc:
            report = ExperimentReport(exp_id, experiment_dir(options.results_dir, spec, profile),
                                      "locked", str(exc))
        except (IncompatibleRun, ResumeMismatch) as exc:
            report = ExperimentReport(exp_id, experiment_dir(options.results_dir, spec, profile),
                                      "incompatible", str(exc))
        if report.status in ("locked", "incompatible"):
            log(f"{report.status.upper()}: {report.message}")
        reports.append(report)
        if report.status == "failed":
            log(f"stopping the manifest after a failure in {report.exp_id}")
            break
        if report.status == "checkpointed":
            break
    return reports


__all__ = ["experiment_dir", "run_manifest", "shard", "specs_from_config"]
