"""CLI: run-one / run manifests / status / report / show-prompt, exit codes, real signals."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from neuromesh.runner.cli import main, parse_slurm_duration
from neuromesh.runner.storage import read_json, read_jsonl

REPO = Path(__file__).resolve().parents[2]
ONE = ["run-one", "--model", "mock", "--task", "consensus", "--topology", "er", "--n", "14",
       "--seed", "0", "--rounds", "8", "--no-fsync", "--quiet"]


def exp_dir(results: Path) -> Path:
    return results / "mock" / "mock_consensus_er_n014_r08_s0"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("MODEL", "RESULTS_DIR", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)


def test_run_one_then_skip(tmp_path, capsys):
    assert main([*ONE, "--results-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert '"completed": 1' in out
    assert main([*ONE, "--results-dir", str(tmp_path)]) == 0
    assert '"skipped": 1' in capsys.readouterr().out
    summary = read_json(exp_dir(tmp_path) / "summary.json")
    assert summary["status"] == "completed" and summary["baseline"]["scores"]["parse_ok"] == 1.0


def test_finished_experiments_skip_without_loading_the_model(tmp_path, capsys, monkeypatch):
    assert main([*ONE, "--results-dir", str(tmp_path)]) == 0

    def must_not_load(*args, **kwargs):
        raise AssertionError("the model must not be loaded for finished experiments")

    monkeypatch.setattr("neuromesh.llm.profiles.make_client", must_not_load)
    assert main([*ONE, "--results-dir", str(tmp_path)]) == 0
    assert "model not loaded" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    assert main([*ONE, "--results-dir", str(tmp_path), "--dry-run"]) == 0
    assert "[new] mock_consensus_er_n014_r08_s0" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


def test_usage_errors(tmp_path, capsys):
    assert main([*ONE[:-4], "--results-dir", str(tmp_path), "--n", "10"]) == 2  # not 7k
    assert main(["run-one", "--task", "consensus", "--topology", "er", "--n", "7",
                 "--results-dir", str(tmp_path)]) == 2  # no model
    assert main([*ONE, "--results-dir", str(tmp_path), "--model", "nope"]) == 2
    assert main([*ONE, "--results-dir", str(tmp_path), "--model", "moonlight16"]) == 2


def test_exhausted_budget_starts_nothing(tmp_path, capsys):
    assert main([*ONE, "--results-dir", str(tmp_path), "--time-budget-min", "0.001"]) == 0
    assert '"not_started": 1' in capsys.readouterr().out
    assert not exp_dir(tmp_path).exists()


def test_incompatible_resume_exit_code(tmp_path, capsys):
    base = [*ONE, "--results-dir", str(tmp_path)]
    assert main(base) == 0
    cfg = read_json(exp_dir(tmp_path) / "config.json")
    cfg["identity"]["prompt_version"] = "an-older-prompt"
    (exp_dir(tmp_path) / "config.json").write_text(json.dumps(cfg))
    assert main(base) == 4
    assert "FORCE_NEW" in capsys.readouterr().out
    assert main([*base, "--force-new"]) == 0


def test_manifest_with_shards_status_and_report(tmp_path, capsys):
    cfg = tmp_path / "small.yaml"
    cfg.write_text("name: small\ntopologies: [er, ba]\nscales: [7, 14]\n"
                   "tasks: [consensus, aggregation]\nseeds: [0]\nrounds: 3\n"
                   "llm: {backend: mock}\n")
    results = tmp_path / "results"
    for part in ("1/2", "2/2"):
        assert main(["run", str(cfg), "--results-dir", str(results), "--shard", part,
                     "--no-fsync", "--quiet"]) == 0
    assert main(["status", str(results)]) == 0
    table = capsys.readouterr().out
    assert "total: completed=8" in table
    assert main(["status", str(results), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 8 and {r["status"] for r in rows} == {"completed"}
    out = tmp_path / "report"
    assert main(["report", str(results), "--out", str(out)]) == 0
    import pandas as pd

    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 8 and set(metrics["evidence"]) == {"mock"}
    # pandas path (compute_metrics) and the GPU-side summary agree
    for _, row in metrics.iterrows():
        summary = read_json(Path(row["dir"]) / "summary.json")
        assert row["total_tokens"] == summary["costs"]["total_tokens"]
        assert row["n_calls"] == summary["costs"]["n_calls"]
        key = summary["primary_metric"]
        assert row[key] == pytest.approx(summary["primary_score"])
    assert list(out.glob("fig_scaling_mock_nm-prompt-*.png"))  # one figure per prompt version
    assert (out / "summary.csv").is_file()


SMALL = "topologies: [er]\nscales: [7]\ntasks: [consensus]\nrounds: 2\n"


def test_several_configs_run_in_order_once_each(tmp_path, capsys):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("name: a\n" + SMALL + "seeds: [0, 1]\nllm: {backend: mock}\n")
    b.write_text("name: b\n" + SMALL + "seeds: [1, 2]\nllm: {backend: mock}\n")
    results = tmp_path / "results"
    base = ["run", str(a), str(b), "--results-dir", str(results)]
    assert main([*base, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "a+b: 3 runs" in out
    assert re.findall(r"_s(\d) ->", out) == ["0", "1", "2"]  # given order, seed 1 only once
    for part in ("1/2", "2/2"):  # shards of the combined list cover it exactly once
        assert main([*base, "--shard", part, "--no-fsync", "--quiet"]) == 0
    capsys.readouterr()
    assert main([*base, "--dry-run"]) == 0
    assert capsys.readouterr().out.count("[completed]") == 3
    assert main(["status", str(results)]) == 0
    assert "total: completed=3" in capsys.readouterr().out


def test_configs_naming_different_models_need_an_explicit_model(tmp_path, capsys):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("name: a\n" + SMALL + "seeds: [0]\nllm: {backend: mock}\n")
    b.write_text("name: b\n" + SMALL + "seeds: [0]\nllm: {backend: hf_local, model: qwen8}\n")
    base = ["run", str(a), str(b), "--results-dir", str(tmp_path), "--dry-run"]
    assert main(base) == 2
    assert "different models" in capsys.readouterr().err
    assert main([*base, "--model", "mock"]) == 0
    assert "a+b: 1 runs" in capsys.readouterr().out  # same experiment in both files


def test_report_secondary_scores_robustness_tables_and_regression(tmp_path):
    results = tmp_path / "results"
    body = ("topologies: [er, ws]\nscales: [7, 14]\ntasks: [fact_propagation, aggregation]\n"
            "seeds: [0, 1]\nrounds: 3\nllm: {backend: mock}\n")
    removal = ("topologies: [er, ws]\nscales: [14]\ntasks: [aggregation]\nseeds: [0, 1]\n"
               "rounds: 3\nremovals: [{mode: random, fraction: 0.2}, {mode: targeted, "
               "fraction: 0.2}]\nllm: {backend: mock}\n")
    for name, text in (("core", body), ("robust", removal)):
        (tmp_path / f"{name}.yaml").write_text(f"name: {name}\n{text}")
    assert main(["run", str(tmp_path / "core.yaml"), str(tmp_path / "robust.yaml"),
                 "--results-dir", str(results), "--no-fsync", "--quiet"]) == 0
    out = tmp_path / "report"
    assert main(["report", str(results), "--out", str(out)]) == 0
    import pandas as pd

    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 16 + 8
    # each run's own graph structure is recorded, also for the damaged graphs (a removal that
    # splits the graph leaves the mean path length undefined, as in structural_metrics)
    intact = metrics[metrics["removal_mode"] == "none"]
    assert intact["average_shortest_path_length"].notna().all()
    assert metrics["input_readout_mean_distance"].notna().all()
    for fig in ("fig_scaling_mock", "fig_process_mock", "fig_aggregation_mock",
                "fig_robustness_mock"):
        assert list(out.glob(f"{fig}_*.png")), fig
    assert "fact_propagation: propagation_delay_t50, with structure" in next(
        out.glob("regression_mock_*.txt")).read_text()
    report = (out / "report.md").read_text()
    assert "Scientifically valid: 24 of 24 finished runs" in report
    assert "**Aggregation: All 7 values at the readout** (`values_complete`)" in report
    assert "| N | ER | WS | single agent |" in report
    assert "| intact |" in report and "| random 20 % |" in report and "| targeted 20 % |" in report
    # run time only per GPU type (the mock records none), never averaged per condition
    assert "## Compute (run time per GPU type)" in report
    assert "| none (mock or CPU) | 14 | random 20 % | 4 | 2 / 2 |" in report  # ER + WS, seeds 0-1
    assert "runs per topology (ER / WS)" in report
    # what each aggregation graph allows: the agents can never do better than that
    agg = metrics[metrics["task"] == "aggregation"]
    assert agg["values_complete_ceiling"].notna().all()
    assert (agg["values_complete"] <= agg["values_complete_ceiling"] + 1e-9).all()
    assert metrics.loc[metrics["task"] != "aggregation", "values_complete_ceiling"].isna().all()
    assert "Readouts that could collect all 7 values in time" in report
    assert "(`hops_to_all_values`)" in report
    assert "gpu" in metrics and metrics["gpu"].isna().all()
    summary = pd.read_csv(out / "summary.csv")
    assert "wall_clock_s" not in set(summary["metric"])


def test_report_keeps_teammates_copies_of_one_condition_apart(tmp_path):
    alice, bob = tmp_path / "alice", tmp_path / "bob"
    for results in (alice, bob):
        assert main([*ONE, "--results-dir", str(results)]) == 0
    out = tmp_path / "merged"
    assert main(["report", str(alice), str(bob), "--out", str(out)]) == 0
    import pandas as pd

    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 2 and metrics["run_id"].nunique() == 2
    assert list(metrics["n_calls"]) == [14 * 8, 14 * 8]  # not pooled into one run
    assert metrics["replicate_of_same_condition"].all()


def test_manifest_deadline_then_resume(tmp_path, capsys):
    cfg = tmp_path / "m.yaml"
    cfg.write_text("name: m\ntopologies: [ws]\nscales: [14]\ntasks: [fact_propagation]\n"
                   "seeds: [0, 1, 2]\nrounds: 4\nllm: {backend: mock}\n")
    args = ["run", str(cfg), "--results-dir", str(tmp_path), "--no-fsync", "--quiet"]
    # 0.02 s per call, ~4 s budget, 2 s margin: stops in the 2nd or 3rd experiment
    assert main([*args, "--mock-delay", "0.02", "--time-budget-min", str(4 / 60),
                 "--safety-margin-s", "2"]) == 0
    first = capsys.readouterr().out
    assert "unfinished" in first
    from neuromesh.runner.status import experiment_state, experiment_status, find_experiments

    dirs = find_experiments(tmp_path)
    assert dirs and {experiment_state(d) for d in dirs} >= {"checkpointed"}
    for d in dirs:  # the fast dry-run state never differs from the full listing
        assert experiment_state(d) == experiment_status(d)["status"]
    assert main(args) == 0
    second = capsys.readouterr().out
    assert '"completed"' in second and "unfinished" not in second
    assert main(["status", str(tmp_path)]) == 0
    assert "total: completed=3" in capsys.readouterr().out


def test_status_of_finished_runs_reads_only_the_summary(tmp_path, monkeypatch):
    from neuromesh.runner import status

    assert main([*ONE, "--results-dir", str(tmp_path)]) == 0
    d = exp_dir(tmp_path)
    calls, _ = read_jsonl(d / "calls.jsonl")
    row = status.experiment_status(d)
    assert row["status"] == "completed" and row["turns_logged"] == len(calls) == 14 * 8
    assert row["valid_turn_rate"] == round(sum(c["parse_ok"] for c in calls) / len(calls), 3)

    def no_logs(*args, **kwargs):
        raise AssertionError("a finished run's calls.jsonl must not be read for a listing")

    monkeypatch.setattr(status, "read_jsonl", no_logs)
    assert status.experiment_status(d) == row


def test_show_prompt_rebuilds_the_logged_prompt(tmp_path, capsys):
    main([*ONE, "--results-dir", str(tmp_path)])
    capsys.readouterr()
    assert main(["show-prompt", str(exp_dir(tmp_path)), "r05-n003"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["matches_log"] is True
    assert [m["role"] for m in shown["messages"]] == ["system", "user", "assistant", "user",
                                                      "assistant", "user"]


def test_check_env_passes_for_mock(tmp_path, capsys):
    assert main(["check-env", "--model", "mock", "--results-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "graph reproducibility: 25/25" in out


def test_parse_slurm_duration():
    assert parse_slurm_duration("44:12") == 44 * 60 + 12
    assert parse_slurm_duration("1:02:03") == 3723
    assert parse_slurm_duration("1-00:00:00") == 86400
    assert parse_slurm_duration("UNLIMITED") is None


# ---------------------------------------------------------------- real signals
def _start(results: Path) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    env.pop("SLURM_JOB_ID", None)
    cmd = [sys.executable, "-m", "neuromesh", *ONE, "--results-dir", str(results),
           "--mock-delay", "0.02"]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)


def _wait_for_calls(results: Path, at_least: int, timeout: float = 30.0) -> None:
    path = exp_dir(results) / "calls.jsonl"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists() and path.read_text().count("\n") >= at_least:
            return
        time.sleep(0.02)
    raise AssertionError("experiment did not make progress")


def _outputs(results: Path):
    calls, torn = read_jsonl(exp_dir(results) / "calls.jsonl")
    summary = read_json(exp_dir(results) / "summary.json")
    return sorted(calls, key=lambda c: c["call_id"]), summary["scores"], summary["final_answers"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGUSR1, signal.SIGKILL])
def test_signal_interruption_then_resume_equals_clean_run(tmp_path, sig):
    clean = tmp_path / "clean"
    delay = ["--mock-delay", "0.02"]  # same reported latency in every segment
    assert main([*ONE, "--results-dir", str(clean), *delay]) == 0
    results = tmp_path / "interrupted"
    proc = _start(results)
    _wait_for_calls(results, 30)
    proc.send_signal(sig)
    output, _ = proc.communicate(timeout=60)
    summary = read_json(exp_dir(results) / "summary.json")
    if sig == signal.SIGKILL:
        assert proc.returncode == -signal.SIGKILL
        assert (exp_dir(results) / "run.lock").exists()  # left behind by the dead writer
    else:
        assert proc.returncode == 0, output
        assert summary["status"] == "checkpointed"
        assert summary["stop_reason"] == f"signal {sig.name}"
        assert not (exp_dir(results) / "run.lock").exists()
    assert main([*ONE, "--results-dir", str(results), *delay]) == 0
    assert read_json(exp_dir(results) / "summary.json")["status"] == "completed"
    assert _outputs(results) == _outputs(clean)
    if sig == signal.SIGKILL:
        assert "no longer running" in (exp_dir(results) / "run.log").read_text()
