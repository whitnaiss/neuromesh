"""hpc/run.sbatch and hpc/submit_chain.sh with fake Slurm tools: several configs, LIMIT, and
the opt-in bounded chain (RESUBMIT). Every job really runs the mock model; only sbatch,
squeue and nvidia-smi are fakes, and a wrapper around Python can simulate a failing or a
signalled run."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HPC = REPO / "hpc"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

FAKE_SBATCH = r"""#!/bin/bash
"$REAL_PY" - "$@" <<'PY'
import json, os, sys
with open(os.path.join(os.environ["FAKE_LOG"], "sbatch.jsonl"), "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "RESUBMIT": os.environ.get("RESUBMIT"),
                        "RESUBMIT_ARGS": os.environ.get("RESUBMIT_ARGS")}) + "\n")
PY
case "${FAKE_SBATCH_FAIL:-0}" in
  1) echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1 ;;
  accepted)  # an error message although the job was queued
    echo "afterany:4242(unfulfilled)" > "$FAKE_LOG/deps"
    echo "sbatch: error: Socket timed out on send/recv operation" >&2; exit 1 ;;
  once)
    if [ ! -f "$FAKE_LOG/failed_once" ]; then
      : > "$FAKE_LOG/failed_once"
      echo "sbatch: error: Invalid user for SlurmUser slurm" >&2; exit 1
    fi ;;
esac
echo "$((900 + $(wc -l < "$FAKE_LOG/sbatch.jsonl")));cluster"
"""

FAKE_SQUEUE = r"""#!/bin/bash
[ "${FAKE_SQUEUE_FAIL:-0}" = 1 ] && exit 1
case "$*" in
  *%L*) echo "59:00" ;;
  *%E*) cat "$FAKE_LOG/deps" 2>/dev/null || true ;;
  *) cat "$FAKE_LOG/queue" 2>/dev/null || true ;;
esac
"""

# Stands in for the job's Python. SLURM_JOB_ID is hidden from the real runner because it
# (rightly) refuses results under /tmp inside a Slurm job. FAKE_MAIN replaces the main run:
# rc:N exits with N without running anything; wait records forwarded signals. FAKE_SLOW_CHECK
# delays the listing that follows the main run (to send a signal at that moment).
FAKE_PY = r"""#!/bin/bash
unset SLURM_JOB_ID
main=1
for a in "$@"; do case "$a" in --dry-run|-) main=0 ;; esac; done
if [ "$main" = 1 ]; then
  case "${FAKE_MAIN:-}" in
    rc:*) : > "$FAKE_LOG/main_done"; exit "${FAKE_MAIN#rc:}" ;;
    wait)
      trap 'echo USR1 >> "$FAKE_LOG/signals"; exit 0' USR1
      trap 'echo TERM >> "$FAKE_LOG/signals"; exit 0' TERM
      : > "$FAKE_LOG/started"
      for _ in $(seq 600); do sleep 0.1; done
      exit 0 ;;
  esac
elif [ -n "${FAKE_SLOW_CHECK:-}" ] && [ -f "$FAKE_LOG/main_done" ]; then
  : > "$FAKE_LOG/checking"
  sleep "$FAKE_SLOW_CHECK"
fi
exec "$REAL_PY" "$@"
"""

SMALL = "topologies: [er]\nscales: [7]\ntasks: [consensus]\nrounds: 2\nllm: {backend: mock}\n"


class Chain:
    def __init__(self, root: Path):
        self.root = root
        self.bin = root / "bin"
        self.log = root / "log"
        self.bin.mkdir()
        self.log.mkdir()
        (root / "pydeps").mkdir()
        for name, text in (("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE),
                           ("nvidia-smi", "#!/bin/bash\nexit 0\n"), ("fakepy", FAKE_PY)):
            path = self.bin / name
            path.write_text(text)
            path.chmod(0o755)
        # two configs sharing one experiment (seed 1): three experiments in all
        (root / "a.yaml").write_text("name: a\n" + SMALL + "seeds: [0, 1]\n")
        (root / "b.yaml").write_text("name: b\n" + SMALL + "seeds: [1, 2]\n")

    def env(self, **overrides) -> dict:
        env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": os.environ.get("HOME", str(self.root)),
            "USER": "tester",
            "NEUROMESH_HPC_DIR": str(HPC),
            "NEUROMESH_PYTHON": str(self.bin / "fakepy"),
            "NEUROMESH_PYDEPS": str(self.root / "pydeps"),
            "NEUROMESH_MODULES": "",
            "REAL_PY": sys.executable,
            "FAKE_LOG": str(self.log),
            "MODEL": "mock",
            "CONFIG": "a.yaml,b.yaml",  # relative to the submit folder, like ../configs/...
            "RESULTS_DIR": str(self.root / "results"),
            "BASELINE": "0",
            "SLURM_JOB_ID": "4242",
            "RESUBMIT": "3",
            "RESUBMIT_ARGS": "-t 01:00:00 --exclude=d4046 -J nm-test",
            "RESUBMIT_MIN_RUN_S": "3600",
            "RESUBMIT_RETRY_S": "0",
        }
        env.update(overrides)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, **overrides) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(HPC / "run.sbatch")], cwd=self.root,
                              env=self.env(**overrides), capture_output=True, text=True,
                              timeout=300)

    def popen(self, **overrides) -> subprocess.Popen:
        return subprocess.Popen(["bash", str(HPC / "run.sbatch")], cwd=self.root,
                                env=self.env(**overrides), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def sbatch_calls(self) -> list[dict]:
        path = self.log / "sbatch.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def chain(tmp_path) -> Chain:
    return Chain(tmp_path)


def test_job_submits_one_follow_up_after_progress(chain):
    res = chain.run(LIMIT="1")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "a+b: 1 runs" in res.stdout  # LIMIT=1 of the 3; the check below counts all 3
    assert "3 unfinished experiment(s) at the start" in res.stdout
    assert "2 unfinished experiment(s) (was 3)" in res.stdout
    (call,) = chain.sbatch_calls()
    args = call["args"]
    assert "--dependency=afterany:4242" in args
    assert "--export=ALL,RESUBMIT=2,FORCE_NEW=0,FORCE_UNLOCK=0" in args
    assert args[args.index("-t") + 1] == "01:00:00" and "--exclude=d4046" in args
    assert args[args.index("-J") + 1] == "nm-test"
    assert args[-1] == str(HPC / "run.sbatch")
    assert "submitted follow-up job 901 (it may submit 2 more)" in res.stdout


def test_chain_ends_when_everything_is_finished(chain):
    res = chain.run()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "0 unfinished experiment(s) (was 3)" in res.stdout
    assert "the chain ends here: nothing left to run" in res.stdout
    assert chain.sbatch_calls() == []


def test_no_follow_up_after_a_failure(chain):
    res = chain.run(FAKE_MAIN="rc:5")
    assert res.returncode == 5
    assert "the chain ends here: exit code 5" in res.stdout
    assert chain.sbatch_calls() == []


def test_no_follow_up_without_progress(chain):
    res = chain.run(FAKE_MAIN="rc:0")
    assert res.returncode == 0
    assert "the chain ends here: no progress in this job" in res.stdout
    assert chain.sbatch_calls() == []


def test_locked_experiments_do_not_stop_a_chain_that_is_working(chain):
    # exit code 3 = another job holds some experiments; long enough running counts as progress
    res = chain.run(FAKE_MAIN="rc:3", RESUBMIT_MIN_RUN_S="0")
    assert res.returncode == 3
    assert len(chain.sbatch_calls()) == 1


def test_no_second_follow_up_when_one_is_already_queued(chain):
    (chain.log / "deps").write_text("afterok:4242(unfulfilled)\n")
    res = chain.run(LIMIT="1")
    assert "the chain ends here: a follow-up job is already queued" in res.stdout
    assert chain.sbatch_calls() == []


def test_a_job_waiting_for_another_job_id_is_not_a_follow_up(chain):
    (chain.log / "deps").write_text("afterok:42420(unfulfilled)\nafterany:14242(unfulfilled)\n")
    res = chain.run(LIMIT="1")
    assert len(chain.sbatch_calls()) == 1, res.stdout


def test_unknown_queue_stops_the_chain(chain):
    res = chain.run(LIMIT="1", FAKE_SQUEUE_FAIL="1")
    assert "could not check the queue" in res.stdout
    assert chain.sbatch_calls() == []


def test_refused_sbatch_ends_the_chain_without_failing_the_job(chain):
    res = chain.run(LIMIT="1", FAKE_SBATCH_FAIL="1")
    assert res.returncode == 0
    assert "sbatch refused the follow-up, so the chain ends here" in res.stdout
    assert len(chain.sbatch_calls()) == 2  # tried once more after checking the queue


def test_an_sbatch_error_for_a_job_that_was_queued_is_not_retried(chain):
    res = chain.run(LIMIT="1", FAKE_SBATCH_FAIL="accepted")
    assert res.returncode == 0
    assert "sbatch reported an error, but the follow-up is queued" in res.stdout
    assert len(chain.sbatch_calls()) == 1  # no second follow-up


def test_a_brief_slurm_error_is_retried_once(chain):
    res = chain.run(LIMIT="1", FAKE_SBATCH_FAIL="once")
    assert res.returncode == 0
    assert "submitted follow-up job 902 on the second try" in res.stdout
    assert len(chain.sbatch_calls()) == 2


def test_slurm_warning_after_python_finished_does_not_break_the_chain(chain):
    # Python stops on its own deadline at about the moment Slurm sends USR1
    proc = chain.popen(FAKE_MAIN="rc:0", FAKE_SLOW_CHECK="3", RESUBMIT_MIN_RUN_S="0")
    try:
        deadline = time.time() + 120
        while not (chain.log / "checking").exists():
            assert proc.poll() is None, proc.communicate()
            assert time.time() < deadline, "the listing after the run never started"
            time.sleep(0.05)
        proc.send_signal(signal.SIGUSR1)
        out, err = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out + err
    assert "submitted follow-up job 901" in out
    assert len(chain.sbatch_calls()) == 1


@pytest.mark.parametrize("sig, continues", [(signal.SIGUSR1, True), (signal.SIGTERM, False)])
def test_signals_reach_python_and_only_sigterm_stops_the_chain(chain, sig, continues):
    proc = chain.popen(FAKE_MAIN="wait", RESUBMIT_MIN_RUN_S="0")
    try:
        deadline = time.time() + 120
        while not (chain.log / "started").exists():
            assert proc.poll() is None, proc.communicate()
            assert time.time() < deadline, "the fake run never started"
            time.sleep(0.1)
        proc.send_signal(sig)
        out, err = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert (chain.log / "signals").read_text().split() == [sig.name[3:]], out + err
    assert proc.returncode == 0
    if continues:  # Slurm's time warning: the job checkpoints and the chain goes on
        assert len(chain.sbatch_calls()) == 1, out
    else:  # scancel or the hard time limit
        assert "SIGTERM" in out and chain.sbatch_calls() == []


@pytest.mark.parametrize("overrides", [{"RESUBMIT": None}, {"RESUBMIT": "0"},
                                       {"SLURM_JOB_ID": None}, {"DRY_RUN": "1"}])
def test_without_resubmit_the_job_runs_exactly_as_before(chain, overrides):
    res = chain.run(LIMIT="1", **overrides)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "resubmit:" not in res.stdout
    assert chain.sbatch_calls() == []


def test_bad_values_are_refused(chain):
    res = chain.run(RESUBMIT="many")
    assert res.returncode == 2 and "RESUBMIT must be a whole number" in res.stderr
    res = chain.run(CONFIG="a.yaml,missing.yaml")
    assert res.returncode == 2 and "missing.yaml" in res.stderr
    res = chain.run(CONFIG=None, TASK="consensus", TOPOLOGY="er", LIMIT="1")
    assert res.returncode == 2 and "LIMIT works with CONFIG only" in res.stderr


def run_chain_script(chain: Chain, *args, **overrides) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(HPC / "submit_chain.sh"), *args], cwd=chain.root,
                          env=chain.env(**overrides), capture_output=True, text=True,
                          timeout=60)


def test_submit_chain_starts_a_bounded_chain_with_one_job(chain):
    res = run_chain_script(chain, "-t", "01:00:00", "--exclude=d4046",
                           RESUBMIT="12", RESUBMIT_ARGS=None, SLURM_JOB_ID=None)
    assert res.returncode == 0, res.stdout + res.stderr
    (call,) = chain.sbatch_calls()
    assert call["RESUBMIT"] == "12"
    assert call["RESUBMIT_ARGS"] == "-t 01:00:00 --exclude=d4046"  # reused by the follow-ups
    assert call["args"] == ["--parsable", "-t", "01:00:00", "--exclude=d4046", "run.sbatch"]


def test_submit_chain_refuses_a_fixed_chain_with_resubmit(chain):
    res = run_chain_script(chain, RESUBMIT="12", JOBS="2", SLURM_JOB_ID=None)
    assert res.returncode == 2 and "JOBS=1" in res.stderr
    assert chain.sbatch_calls() == []


def test_submit_chain_without_resubmit_is_unchanged(chain):
    res = run_chain_script(chain, "-t", "01:00:00", RESUBMIT=None, RESUBMIT_ARGS=None,
                           SLURM_JOB_ID=None)
    assert res.returncode == 0, res.stdout + res.stderr
    calls = chain.sbatch_calls()
    assert len(calls) == 2  # JOBS defaults to 2
    assert calls[1]["args"][1] == "--dependency=afterok:901"
    assert all(c["RESUBMIT"] is None for c in calls)
