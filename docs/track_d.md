# Track D — Pipeline & Experiments

Modules: `src/neuromesh/runner/` (experiment identity, storage, resume, manifests, CLI),
`configs/`, `hpc/` (Slurm). Tests: `tests/runner/`. Explorer usage: [`hpc/README.md`](../hpc/README.md).

## 1. Commands

```bash
neuromesh run-one --model mock --task consensus --topology ws --n 14 --seed 0   # one experiment
neuromesh run configs/core.yaml --model qwen8 [--shard 1/4] [--dry-run]       # a manifest
neuromesh status results/                                                      # what is done
neuromesh report results/ --out results/report                                 # tables + figures
neuromesh show-prompt results/<model>/<exp_id> r03-n005                        # exact prompt
neuromesh check-env --model qwen8                                              # can this machine run it?
```

`python -m neuromesh ...` is the same CLI (used on Explorer with `PYTHONPATH=src`).

Exit codes: `0` every experiment ended `completed` / `invalid_output` / `checkpointed` / skipped;
`2` usage error; `3` another writer holds an experiment's lock; `4` a logged run is incompatible
with the current code or settings; `5` failure (model did not load, backend down, crash).

## 2. One experiment directory

`<results>/<model>/<exp_id>/`, e.g. `results/qwen8/qwen8_consensus_ws_n007_r10_s0/`. The id
contains model, task, topology, N, rounds, seed, removal (`_rm-targeted-30`) and any non-default
protocol setting, so the same command always finds the same folder.

| File | Content |
| --- | --- |
| `config.json` | identity (conditions, model + weights fingerprint, decoding, prompt/protocol versions, graph and instance fingerprints), `run_uid`, git revision, packages, host |
| `graph.json`, `instance.json` | the exact graph and task instance (with answer key) |
| `calls.jsonl` | one line per agent turn: every attempt's raw output, status, tokens, latency, seed; accepted state and messages |
| `rounds.jsonl` | per committed round: validity, messages, tokens, task scores so far |
| `baseline.json` | single-agent baseline: same instance, model and decoding |
| `checkpoint.json` | progress and the round-start snapshot (only while incomplete) |
| `summary.json` | status, scores, costs, validity, final answers, segments (one per job) |
| `run.log` | readable events incl. Slurm job ids, lock take-overs, repairs |

## 3. Statuses and validity

`pending` (folder exists, nothing called) → `running` (lock held) → `checkpointed` (stopped by
deadline or signal; resumable) → `completed` or `invalid_output`. `failed` means an error
stopped the run; the log is intact and it resumes.

`completed` needs `valid_turn_rate ≥ 0.8` **and** `final_round_valid_rate ≥ 0.8`
(`--min-valid-rate`). Below that the run is `invalid_output`: it is scored and kept, but excluded
from `summary.csv` and the figures. A Slurm state of `COMPLETED` only means the job exited; always
read `summary.json` or `neuromesh status`.

## 4. Resume, checkpoints, deadlines

* **The call log is the truth.** Each finished agent turn is appended (and `fsync`ed) to
  `calls.jsonl` immediately. Resuming replays every round from the log, without calling the
  model, and checks that each prompt it would send now hashes to the logged one. Only turns not
  yet logged are generated. A completed turn is never regenerated, so tokens and messages are
  never double counted.
* **Synchronous rounds survive interruption:** messages are delivered at round commit, which is
  recomputed from the log, so a crash mid-round cannot expose half a round.
* `checkpoint.json` and `summary.json` are written atomically (temp file + rename). A torn last
  line in `calls.jsonl` (killed mid-write) is dropped and the file repaired; duplicate lines are
  removed; a corrupt line anywhere else stops the run with an error instead of guessing.
* **Incompatible resumes are refused** (exit 4) when the identity differs (decoding, prompt or
  protocol version, graph or instance fingerprint, weights) or a logged prompt no longer
  matches. `--force-new` (`FORCE_NEW=1`) renames the old folder to `<exp_id>.archived-<UTC>` and
  starts over; nothing is ever deleted.
* **Deadlines:** the runner reads the job's remaining time from Slurm (`squeue %L`) or takes
  `--deadline` / `--time-budget-min`, and stops before starting a call when less than
  `max(--safety-margin-s, 2 × slowest call)` remains. `run.sbatch` also asks Slurm for `SIGUSR1`
  180 s before the limit; SIGTERM/SIGUSR1/SIGINT all finish the current call, checkpoint and
  exit 0.
* **One writer per folder:** `run.lock` (created exclusively) records host, pid, Slurm job and a
  heartbeat. It is taken over only when provably stale: the pid is dead (same host), the Slurm
  job is no longer running, or the heartbeat is older than 2 h. A writer whose lock was taken
  stops immediately.
* **Manifests** run experiments in order with one loaded model; each is skipped, resumed or
  started. `--shard I/K` splits a manifest between teammates. A launch where everything is
  already finished exits without loading the model.

Tests: `tests/runner/test_resume.py` (interruptions at round boundaries, mid-round, around
malformed replies, near a deadline, repeated, N = 112, damaged files, incompatible resumes,
locks), `tests/runner/test_cli.py` (real SIGTERM, SIGUSR1 and SIGKILL, then resume), and
`tests/runner/test_matrix.py` (all 75 conditions through the runner).

## 5. Merging results from teammates

Every experiment records `run_uid`, git revision, model weights fingerprint, packages, host and
decoding profile. Teammates can run different shards in their own checkouts and copy their
`results/<model>/` folders into one place. `neuromesh report dirA dirB ...` reads them together.
The same `exp_id` from two people is the same condition. Keep both copies and check `run_uid`
and the fingerprints before treating them as replicates.
