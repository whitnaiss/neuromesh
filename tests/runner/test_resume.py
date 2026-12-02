"""Checkpoint/resume: interrupted runs must equal uninterrupted runs, call for call.

Mandatory cases (plan, Phase 4): interruption (a) at a round boundary, (b) mid-
round, (c) during/after malformed responses, (d) near a deadline; repeated
interruptions; N = 112; corrupted and partial files; incompatible resumes.
"""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import sys

import pytest

from neuromesh.agents import ResumeMismatch
from neuromesh.agents import prompts as prompt_module
from neuromesh.llm import FaultyMockClient, MockLLMClient, get_profile
from neuromesh.runner.experiment import (
    IncompatibleRun,
    RunOptions,
    StopControl,
    experiment_dir,
    run_experiment,
)
from neuromesh.runner.spec import ExperimentSpec
from neuromesh.runner.storage import LockHeld, RunLock, read_json, read_jsonl

MOCK = get_profile("mock")


class Counting:
    """Counts model attempts so we can prove nothing is regenerated."""

    def __init__(self, inner):
        self.inner, self.attempts = inner, 0
        self.weights_id = getattr(inner, "weights_id", "x")

    def generate(self, requests):
        self.attempts += len(requests)
        return self.inner.generate(requests)


class StopAfter(StopControl):
    """Stop once ``turns`` agent turns have completed in this segment."""

    def __init__(self, turns: int):
        super().__init__()
        self.turns, self.seen = turns, 0

    def observe(self, seconds):
        super().observe(seconds)
        self.seen += 1

    def should_stop(self):
        return "test interruption" if self.seen >= self.turns else None


def spec(task="consensus", topology="er", n=14, rounds=6, **kw) -> ExperimentSpec:
    return ExperimentSpec(model="mock", task=task, topology=topology, n=n, seed=1,
                          rounds=rounds, baseline=False, **kw)


def options(tmp_path, **kw) -> RunOptions:
    return RunOptions(results_dir=tmp_path, fsync=False, quiet=True, **kw)


def outputs(exp_dir):
    """Everything that must be identical between an interrupted and a clean run."""
    calls, torn = read_jsonl(exp_dir / "calls.jsonl")
    assert not torn
    ids = [c["call_id"] for c in calls]
    assert len(ids) == len(set(ids)), "duplicated calls"
    summary = read_json(exp_dir / "summary.json")
    rounds, _ = read_jsonl(exp_dir / "rounds.jsonl")
    keep = ("status", "scores", "validity", "costs", "final_answers", "primary_score")
    return (sorted(calls, key=lambda c: c["call_id"]), {k: summary[k] for k in keep}, rounds)


def run_clean(tmp_path, s, client_factory):
    client = Counting(client_factory())
    report = run_experiment(s, MOCK, client, options(tmp_path / "clean"))
    assert report.status == "completed"
    return outputs(report.exp_dir), client.attempts


def run_interrupted(tmp_path, s, client_factory, stops):
    total_attempts, statuses = 0, []
    exp_dir = experiment_dir(tmp_path / "resumed", s, MOCK)
    for turns in [*stops, None]:
        client = Counting(client_factory())
        stop = StopAfter(turns) if turns is not None else StopControl()
        report = run_experiment(s, MOCK, client, options(tmp_path / "resumed"), stop)
        total_attempts += client.attempts
        statuses.append(report.status)
        if report.status == "checkpointed":
            ckpt = read_json(exp_dir / "checkpoint.json")
            assert ckpt["status"] == "checkpointed" and ckpt["round_start"]["round"] >= 1
            assert read_json(exp_dir / "summary.json")["status"] == "checkpointed"
            assert not (exp_dir / "run.lock").exists()
    assert statuses[-1] == "completed"
    assert not (exp_dir / "checkpoint.json").exists()
    segments = read_json(exp_dir / "summary.json")["segments"]
    assert len(segments) == len(statuses)
    return outputs(exp_dir), total_attempts, statuses


CASES = {
    "round_boundary": [14 * 3],
    "mid_round": [14 * 3 + 5],
    "first_call_of_round": [14 * 2 + 1],
    "repeated": [17, 17, 17, 17],
    "every_call_twice": [1, 1],
}


@pytest.mark.parametrize("stops", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("task", ["fact_propagation", "consensus", "aggregation"])
def test_interrupted_run_equals_uninterrupted(tmp_path, task, stops):
    s = spec(task=task, topology="ba")
    clean, clean_attempts = run_clean(tmp_path, s, MockLLMClient)
    resumed, attempts, statuses = run_interrupted(tmp_path, s, MockLLMClient, stops)
    assert resumed == clean
    assert attempts == clean_attempts  # no turn was ever generated twice
    assert statuses.count("checkpointed") == len(stops)


def test_interruption_around_malformed_replies(tmp_path):
    plan = {"r04-n002#0": "invalid_json",                     # recovers on retry
            "r04-n005#0": "wrong_schema", "r04-n005#1": "prose",  # stays invalid
            "r05-n001#0": "truncated", "r05-n001#1": "truncated"}

    def faulty():
        return FaultyMockClient(plan=plan)

    s = spec(rounds=6)
    clean, clean_attempts = run_clean(tmp_path, s, faulty)
    turn = 14 * 3  # round 4 starts here; node 2 is turn +3, node 5 is turn +6
    resumed, attempts, _ = run_interrupted(tmp_path, s, faulty, [turn + 3, 3, 9])
    assert resumed == clean and attempts == clean_attempts
    calls = {c["call_id"]: c for c in resumed[0]}
    assert calls["r04-n002"]["status"] == "ok" and calls["r04-n002"]["retries"] == 1
    assert calls["r04-n005"]["status"] == "invalid_json" and not calls["r04-n005"]["parse_ok"]
    assert calls["r05-n001"]["status"] == "truncated"
    assert resumed[1]["validity"]["valid_turns"] == 14 * 6 - 2


def test_deadline_stops_cleanly_and_resume_finishes(tmp_path):
    clock = {"t": 1000.0}

    class Ticking(MockLLMClient):
        def generate(self, requests):
            clock["t"] += 1.0 * len(requests)
            return super().generate(requests)

    s = spec(rounds=5)
    clean, _ = run_clean(tmp_path, s, MockLLMClient)
    stop = StopControl(deadline=1050.0, safety_margin_s=10.0, clock=lambda: clock["t"])
    first = run_experiment(s, MOCK, Ticking(), options(tmp_path / "resumed"), stop)
    assert first.status == "checkpointed" and "time budget" in first.message
    logged = len(read_jsonl(first.exp_dir / "calls.jsonl")[0])
    assert 35 <= logged <= 41  # stopped about margin seconds before the deadline
    second = run_experiment(s, MOCK, MockLLMClient(), options(tmp_path / "resumed"))
    assert second.status == "completed" and outputs(second.exp_dir) == clean


def test_large_population_resume(tmp_path):
    s = spec(task="aggregation", topology="ws", n=112, rounds=4)
    clean, clean_attempts = run_clean(tmp_path, s, MockLLMClient)
    resumed, attempts, _ = run_interrupted(tmp_path, s, MockLLMClient, [150, 112, 60])
    assert resumed == clean and attempts == clean_attempts == 112 * 4


# ---------------------------------------------------------------- damaged files
def interrupted_dir(tmp_path, turns=30, s=None):
    s = s or spec()
    report = run_experiment(s, MOCK, MockLLMClient(), options(tmp_path / "resumed"),
                            StopAfter(turns))
    assert report.status == "checkpointed"
    return s, report.exp_dir


def finish(tmp_path, s):
    return run_experiment(s, MOCK, MockLLMClient(), options(tmp_path / "resumed"))


def test_garbage_checkpoint_is_rebuilt_from_the_log(tmp_path):
    s, d = interrupted_dir(tmp_path)
    (d / "checkpoint.json").write_text("{not json")
    clean, _ = run_clean(tmp_path, s, MockLLMClient)
    assert finish(tmp_path, s).status == "completed" and outputs(d) == clean
    assert "checkpoint.json unreadable" in (d / "run.log").read_text()


def test_torn_last_line_is_repaired(tmp_path):
    s, d = interrupted_dir(tmp_path)
    with open(d / "calls.jsonl", "a") as f:
        f.write('{"call_id": "r03-n0')  # process killed mid-write
    clean, _ = run_clean(tmp_path, s, MockLLMClient)
    assert finish(tmp_path, s).status == "completed" and outputs(d) == clean
    assert "torn last line: True" in (d / "run.log").read_text()


def test_duplicated_lines_are_removed_not_double_counted(tmp_path):
    s, d = interrupted_dir(tmp_path)
    lines = (d / "calls.jsonl").read_text().splitlines(keepends=True)
    (d / "calls.jsonl").write_text("".join(lines + lines[-3:]))
    clean, _ = run_clean(tmp_path, s, MockLLMClient)
    assert finish(tmp_path, s).status == "completed" and outputs(d) == clean
    assert "duplicates removed: 3" in (d / "run.log").read_text()


def test_corrupt_middle_line_is_refused(tmp_path):
    s, d = interrupted_dir(tmp_path)
    lines = (d / "calls.jsonl").read_text().splitlines(keepends=True)
    lines[5] = "garbage\n"
    (d / "calls.jsonl").write_text("".join(lines))
    with pytest.raises(IncompatibleRun, match="line 6"):
        finish(tmp_path, s)


# ---------------------------------------------------------------- incompatible resumes
def test_changed_decoding_settings_are_refused(tmp_path):
    s, _ = interrupted_dir(tmp_path)
    other = dataclasses.replace(MOCK, max_tokens=999)
    with pytest.raises(IncompatibleRun, match="max_tokens"):
        run_experiment(s, other, MockLLMClient(), options(tmp_path / "resumed"))


def test_changed_prompt_text_is_refused(tmp_path, monkeypatch):
    s, _ = interrupted_dir(tmp_path)
    monkeypatch.setitem(prompt_module.ROLE_DUTY, "visual", "A different duty.")
    with pytest.raises(ResumeMismatch, match="prompt"):
        finish(tmp_path, s)


def test_calls_from_another_experiment_are_refused(tmp_path):
    s, d = interrupted_dir(tmp_path, s=spec(n=14))
    small = spec(n=7)
    target = experiment_dir(tmp_path / "resumed", small, MOCK)
    finish(tmp_path, small)
    (target / "summary.json").unlink()
    (target / "calls.jsonl").write_text((d / "calls.jsonl").read_text())
    with pytest.raises(IncompatibleRun, match="does not belong"):
        finish(tmp_path, small)


# ---------------------------------------------------------------- skip, force-new, locks
def test_completed_experiment_is_skipped_without_model_calls(tmp_path):
    s = spec()
    run_experiment(s, MOCK, MockLLMClient(), options(tmp_path))
    client = Counting(MockLLMClient())
    report = run_experiment(s, MOCK, client, options(tmp_path))
    assert report.skipped and report.status == "completed" and client.attempts == 0


def test_force_new_archives_and_never_deletes(tmp_path):
    s, d = interrupted_dir(tmp_path)
    before = (d / "calls.jsonl").read_text()
    report = run_experiment(s, MOCK, MockLLMClient(), options(tmp_path / "resumed",
                                                              force_new=True))
    assert report.status == "completed"
    archived = [p for p in d.parent.iterdir() if ".archived-" in p.name]
    assert len(archived) == 1 and (archived[0] / "calls.jsonl").read_text() == before
    assert "archived by FORCE_NEW" in (archived[0] / "run.log").read_text()


def write_lock(path, **info):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"token": "someone-else", **info}))


def test_live_lock_blocks_a_second_writer(tmp_path):
    s = spec()
    lock = experiment_dir(tmp_path, s, MOCK) / "run.lock"
    write_lock(lock, host=socket.gethostname(), pid=os.getpid())
    with pytest.raises(LockHeld, match="another process"):
        run_experiment(s, MOCK, MockLLMClient(), options(tmp_path))
    report = run_experiment(s, MOCK, MockLLMClient(), options(tmp_path, force_unlock=True))
    assert report.status == "completed"


def test_lock_of_a_dead_process_is_taken_over(tmp_path):
    proc = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)
    s = spec()
    lock = experiment_dir(tmp_path, s, MOCK) / "run.lock"
    write_lock(lock, host=socket.gethostname(), pid=int(proc.stdout))
    report = run_experiment(s, MOCK, MockLLMClient(), options(tmp_path))
    assert report.status == "completed"
    assert "no longer running" in (lock.parent / "run.log").read_text()


@pytest.mark.parametrize(("active", "taken"), [(False, True), (True, False), (None, False)])
def test_lock_of_a_finished_slurm_job(tmp_path, monkeypatch, active, taken):
    monkeypatch.setattr("neuromesh.runner.storage._slurm_job_active", lambda job: active)
    path = tmp_path / "run.lock"
    write_lock(path, host="compute-node-7", pid=1, slurm_job_id="4242")
    lock = RunLock(path)
    if taken:
        lock.acquire()
        assert "4242" in lock.previous["takeover_reason"]
    else:
        with pytest.raises(LockHeld):
            lock.acquire()


def test_stale_heartbeat_is_taken_over(tmp_path):
    path = tmp_path / "run.lock"
    write_lock(path, host="elsewhere", pid=1)
    old = os.path.getmtime(path) - 3 * 3600
    os.utime(path, (old, old))
    lock = RunLock(path, stale_after_s=3600)
    lock.acquire()
    assert "heartbeat" in lock.previous["takeover_reason"] and lock.still_mine()


def test_writer_stops_if_its_lock_is_taken_over(tmp_path):
    s = spec(rounds=4)

    class Thief(MockLLMClient):
        def generate(self, requests):
            if requests[0].call_id == "r03-n000":
                lock = experiment_dir(tmp_path, s, MOCK) / "run.lock"
                write_lock(lock, host="other", pid=1)
            return super().generate(requests)

    with pytest.raises(LockHeld, match="took over"):
        run_experiment(s, MOCK, Thief(), options(tmp_path))


def test_node_local_storage_is_refused_inside_slurm(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    with pytest.raises(IncompatibleRun, match="node-local"):
        run_experiment(spec(), MOCK, MockLLMClient(), options(tmp_path / "results"))


def test_deadline_margin_covers_a_whole_batch(tmp_path):
    clock = {"t": 0.0}

    class SlowBatches(MockLLMClient):
        """Each call reports a small per-agent share but a long batch time."""

        def generate(self, requests):
            clock["t"] += 60.0  # the whole batch really takes 60 s
            out = super().generate(requests)
            for resp in out:
                resp.latency_s = 1.0 / len(requests)
                resp.extra = {"batch_latency_s": 60.0, "batch_size": len(requests)}
            return out

    stop = StopControl(deadline=200.0, safety_margin_s=1.0, clock=lambda: clock["t"])
    opts = RunOptions(results_dir=tmp_path, fsync=False, quiet=True, batch_size=7)
    report = run_experiment(spec(n=7, rounds=10), MOCK, SlowBatches(), opts, stop)
    # margin = 2 x 60 s batch: stops after round 2 (a per-agent margin of 2 x 8.6 s would
    # only stop after round 4)
    assert report.status == "checkpointed" and report.rounds_completed == 2
    assert stop.margin() >= 120.0
