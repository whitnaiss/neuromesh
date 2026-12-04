"""Tests for the Explorer-prototype adapter and the core analysis pipeline."""

from __future__ import annotations

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuromesh.evaluation import analysis
from neuromesh.evaluation.analysis import (
    add_structure,
    analyze,
    baseline_means,
    load_metrics,
    read_table,
)
from neuromesh.evaluation.metrics import to_frames
from neuromesh.evaluation.prototype import load_prototype_run, score_prototype_runs
from neuromesh.evaluation.prototype import main as prototype_main
from neuromesh.evaluation.reference import run_reference
from neuromesh.evaluation.stats import covariate_regression
from neuromesh.graphs import assign_roles, generate_graph
from neuromesh.tasks import TASK_NAMES, get_task

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "prototype" / "qwen8-n7-r2-fixture"


# --------------------------------------------------------------------------- prototype adapter
def test_prototype_fixture_scores_match_hand_derived_values():
    net, base = score_prototype_runs([FIXTURE])
    row = net.iloc[0]
    assert row["n"] == 7 and row["task"] == "consensus" and row["model"] == "qwen8"
    assert row["agreement_ratio"] == pytest.approx(6 / 7)  # agent 4 keeps its old vote 0
    assert row["consensus_reached"] == 0.0
    assert row["convergence_round"] == 3.0  # never unanimous in 2 rounds: censored
    assert row["n_calls"] == 14 and row["parse_error_rate"] == pytest.approx(1 / 14)
    assert row["prompt_tokens"] == 3052 and row["completion_tokens"] == 560
    assert row["max_context_tokens"] == 226 and row["wall_clock_s"] == 21.5
    assert row["initial_majority_share"] == pytest.approx(4 / 7)
    b = base.iloc[0]
    assert b["agreement_ratio"] == 1.0 and b["picked_initial_majority"] == 1.0


def test_prototype_instance_marks_frontoparietal_readout():
    _, instance, _, config = load_prototype_run(FIXTURE)
    assert instance.readout_nodes == [5] and config["agents"] == 7


def test_prototype_missing_config_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_prototype_run(tmp_path)


def test_prototype_cli(tmp_path, capsys):
    out = tmp_path / "scores.csv"
    assert prototype_main([str(FIXTURE), str(tmp_path), "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 1 and (tmp_path / "scores_baseline.csv").is_file()
    assert prototype_main([str(tmp_path), "--out", str(out)]) == 1  # no prototype folders


def test_prototype_agrees_with_andrews_own_summary(tmp_path, monkeypatch):
    """Run hpc/prototype_network.py in mock mode and compare our agreement with its summary."""
    spec = importlib.util.spec_from_file_location("prototype_network",
                                                  ROOT / "hpc" / "prototype_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    mod.run(Namespace(agents=14, rounds=3, seed=1, max_new_tokens=50, baseline=True, mock=True))
    (run_dir,) = list((tmp_path / "results").iterdir())
    summary = json.loads((run_dir / "summary.json").read_text())
    net, base = score_prototype_runs([run_dir])
    assert net.iloc[0]["agreement_ratio"] == pytest.approx(summary["final_agreement"])
    assert net.iloc[0]["n_calls"] == summary["network_calls"]
    assert len(base) == 1


# --------------------------------------------------------------------------- analysis
@pytest.fixture(scope="module")
def reference_metrics():
    results = []
    for topo in ("er", "ba", "ws"):
        for n in (14, 28):
            for seed in (0, 1, 2):
                g = assign_roles(generate_graph(topo, n, seed=seed), seed=seed)
                for task in TASK_NAMES:
                    inst = get_task(task).make_instance(g, seed)
                    rid = f"{topo}-{n}-{task}-{seed}"
                    results.append((run_reference(g, inst, relay_error=0.1, seed=seed,
                                                  run_id=rid), inst))
    from neuromesh.evaluation import compute_metrics

    return compute_metrics(*to_frames(results))


def test_analyze_writes_every_table_and_figure(reference_metrics, tmp_path):
    baseline = pd.DataFrame({"task": ["fact_propagation", "consensus", "aggregation"],
                             "fidelity": [1.0, None, None], "agreement_ratio": [None, 1.0, None],
                             "values_complete": [None, None, 0.9]})
    paths = analyze(reference_metrics, tmp_path, baseline)
    for key in ("summary", "fig1", "fig2", "fig4", "summary_md"):
        assert paths[key].is_file(), key
    assert "fig3" in paths  # cost panels: tokens are non-zero in reference runs
    assert (tmp_path / "fig1_scaling.pdf").is_file()  # vector copy for print
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert metrics["average_clustering"].notna().all()  # structural covariates attached
    reg = pd.read_csv(tmp_path / "regression_coefficients.csv")
    assert {"topology_only", "with_covariates"} <= set(reg["model"])
    md = (tmp_path / "analysis_summary.md").read_text()
    assert "Single-agent baseline: 0.900" in md and "| WS |" in md


def test_add_structure_leaves_unknown_topologies_empty():
    df = pd.DataFrame({"topology": ["ring", "er"], "n": [7, 14], "seed": [0, 0]})
    out = add_structure(df)
    assert np.isnan(out.loc[0, "average_clustering"])
    assert out.loc[1, "average_clustering"] >= 0


def test_baseline_means_accepts_older_files():
    old = pd.DataFrame({"task": ["aggregation"] * 2, "partial_accuracy": [1.0, 6 / 7]})
    assert baseline_means(old) == {"aggregation": 0.5}
    assert baseline_means(None) == {}


def test_constant_outcome_regression_is_refused():
    df = pd.DataFrame({"topology": ["er", "ws"] * 5, "n": [14, 28] * 5, "y": 1.0})
    with pytest.raises(ValueError, match="constant"):
        covariate_regression(df, "y")


def test_read_table_and_load_metrics(tmp_path, reference_metrics):
    p = tmp_path / "m.jsonl"
    reference_metrics.head(3).to_json(p, orient="records", lines=True)
    assert len(read_table(p)) == 3
    with pytest.raises(ValueError, match="--runs"):
        load_metrics()


def test_analysis_cli_from_logs(tmp_path):
    g = assign_roles(generate_graph("er", 14, seed=0), seed=0)
    pairs = []
    for task in TASK_NAMES:
        inst = get_task(task).make_instance(g, 0)
        pairs.append((run_reference(g, inst, run_id=task), inst))
    runs, calls = to_frames(pairs)
    runs.to_csv(tmp_path / "runs.csv", index=False)
    calls.to_csv(tmp_path / "calls.csv", index=False)
    out = tmp_path / "out"
    assert analysis.main(["--runs", str(tmp_path / "runs.csv"), "--calls",
                          str(tmp_path / "calls.csv"), "--out", str(out), "--no-pdf"]) == 0
    assert (out / "summary.csv").is_file() and not list(out.glob("*.pdf"))
    # one run per condition: regressions cannot be fitted and say so instead of failing
    assert any("skipped" in p.read_text() for p in out.glob("regression_*.txt"))
