"""The whole study matrix (5 topologies x 3 tasks x 5 sizes) through the real runner.

Uses the rule-based mock (no GPU). Every experiment must finish with complete,
reproducible logs whose scores can be recomputed from the files alone.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from neuromesh.evaluation.reference import run_reference
from neuromesh.runner.cli import main
from neuromesh.runner.experiment import build_conditions
from neuromesh.runner.report import load_run
from neuromesh.runner.spec import ExperimentSpec, graph_record, sha256_json
from neuromesh.runner.status import find_experiments
from neuromesh.runner.storage import read_json, read_jsonl
from neuromesh.tasks import get_task

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "mock_matrix.yaml"


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    results = tmp_path_factory.mktemp("matrix")
    assert main(["run", str(CONFIG), "--results-dir", str(results), "--no-fsync",
                 "--quiet"]) == 0
    return results


def test_all_75_experiments_complete(matrix):
    dirs = find_experiments(matrix)
    assert len(dirs) == 75
    combos = set()
    for d in dirs:
        summary = read_json(d / "summary.json")
        spec = read_json(d / "config.json")["spec"]
        combos.add((spec["topology"], spec["task"], spec["n"]))
        assert summary["status"] == "completed" and summary["scientifically_valid"]
        assert summary["validity"]["valid_turn_rate"] == 1.0
        calls, torn = read_jsonl(d / "calls.jsonl")
        ids = {c["call_id"] for c in calls}
        assert not torn and len(ids) == len(calls) == spec["n"] * 10
        assert len(read_jsonl(d / "rounds.jsonl")[0]) == 10
        assert (d / "baseline.json").is_file() and not (d / "checkpoint.json").exists()
    assert len(combos) == 75


def test_logs_alone_reproduce_scores_and_reference_bound(matrix):
    for d in find_experiments(matrix):
        config = read_json(d / "config.json")
        spec = ExperimentSpec(**config["spec"])
        graph, instance = build_conditions(spec)
        assert sha256_json(graph_record(graph)) == config["graph"]["sha256"]
        loaded = load_run(d)
        rescored = get_task(spec.task).score(loaded["instance"], loaded["result"])
        assert rescored == read_json(d / "summary.json")["scores"]
        reference = run_reference(graph, instance, rounds=spec.rounds - 1)
        assert loaded["result"].final_answers == reference.final_answers
