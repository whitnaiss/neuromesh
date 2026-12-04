# NeuroMesh on Explorer — user guide

How to run the NeuroMesh experiments on Northeastern's Explorer cluster (one L40S GPU, 45-minute
jobs), resume them across jobs, check that results are valid, and collect them. Section 12 says
exactly what has been tested and what has not.

Example paths use the account `pitta.a`; replace them with your own. Nothing in the code depends on
a user name or course path.

```text
/courses/CS5130.202710/students/<you>/neuromesh/          repository root
  hpc/run.sbatch            the only launcher you need (experiments + old scripts)
  hpc/setup_runner.sbatch   one-time CPU job: adds pydantic for the experiment runner
  hpc/setup.sbatch          original env + model download (already done; do not re-run)
  hpc/submit_chain.sh       a short chain of jobs for one long experiment
  hpc/nm                    the neuromesh command line (status, show-prompt, check-env)
  hpc/model_pipeline.py     LocalLLM: loads one model on the GPU (used by everything)
  hpc/.runtime/env          Python 3.10 environment (torch, transformers)
  hpc/.runtime/pydeps       pydantic & helpers for the runner (setup_runner.sbatch)
  hpc/models/<name>/        model weights (qwen8, qwen4, deepseek8, moonlight16)
  results/<model>/<experiment id>/   NEW experiment outputs, one folder each
  legacy/                   old prototype outputs and Slurm logs (moved, not deleted)
  configs/                  experiment lists (manifests)
```

---

## 0. Quick start

```bash
ssh explorer
cd /courses/CS5130.202710/students/<you>/neuromesh
git fetch origin && git checkout feat/complete-neuromesh-pipeline && git pull
cd hpc
./nm check-env --model qwen8                       # everything PASS? (CUDA is only checked in jobs)
MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=7 ROUNDS=10 SEED=0 sbatch run.sbatch
squeue -u "$USER"                                  # wait for it
./nm status                                        # completed? valid?
```

Run **the same `sbatch` line again** at any time: a finished experiment is skipped (without even
loading the model), an unfinished one continues where it stopped.

---

## 1. Get the code

```bash
cd /courses/CS5130.202710/students/<you>
git clone https://github.com/whitnaiss/neuromesh.git        # first time only
cd neuromesh
git fetch origin
git checkout feat/complete-neuromesh-pipeline   # until it is merged; later: git checkout main
git pull                                        # update to the latest commit of that branch
git log --oneline -1                            # the commit you are running (recorded in every result)
```

* The repository root is the folder that contains `hpc/`, `src/` and `configs/`. Submit jobs from
  `hpc/` (the familiar way). Submitting `sbatch hpc/run.sbatch` from the root, or with a full path
  from anywhere, also works.
* Checkouts on Explorer only **fetch**; push from your own computer.
* Switching branches never touches untracked files (`hpc/models`, `hpc/.runtime`, `results/`,
  `legacy/`, `*.out`).

---

## 2. One-time setup per checkout

**a. Environment and weights** — already in place in `pitta.a/neuromesh`. A new checkout needs
them once, from a job (never on a login node):

```bash
cd hpc
MODEL=qwen8 sbatch setup.sbatch        # creates hpc/.runtime/env and hpc/models/qwen8
```

Submit `setup.sbatch` **from `hpc/`**. Its header comment says the repository root, but
`run.sbatch` looks for `hpc/.runtime` and `hpc/models`.

**b. Packages for the experiment runner** — once per checkout (CPU job, ~1 minute, ~3 MB):

```bash
cd hpc
sbatch setup_runner.sbatch             # pydantic + helpers -> hpc/.runtime/pydeps, then check-env
cat setup-runner-<jobid>.out           # ends with "check-env: 0 failure(s)" and "Ready."
```

It never changes `.runtime/env`. It uses `module load anaconda3/2024.06` and keeps caches in
`hpc/.runtime/pip`, like `setup.sbatch`. To undo, delete `hpc/.runtime/pydeps`. The old
`prototype_network.py` and `example_agents.py` need neither step b nor pydantic.

**c. Check the checkout** (login node, seconds):

```bash
./nm check-env --model qwen8
```

| Line | Meaning |
| --- | --- |
| `[PASS] pydantic` (and networkx, numpy, yaml) | the runner can start |
| `[PASS] graph reproducibility: 25/25` | this NetworkX/NumPy builds exactly the committed graphs, so results are comparable with other machines |
| `[PASS] model weights` | `hpc/models/qwen8/config.json` exists |
| `[INFO] cuda: not checked outside a Slurm job` | normal on a login node: importing torch there gets the process killed; every GPU job checks the GPU at start |

Login nodes kill heavy processes. `./nm status`, `./nm show-prompt` and `./nm check-env` are light
and fine there (`status` reads a finished run's `summary.json`, not its call log; if a command is
ever `Killed`, simply run it again). Anything that loads a model belongs in a job; the report
(tables and figures) runs on your own computer (§10, "Tables and figures").

**If your paths differ** (e.g. a teammate's environment or weights live elsewhere), point at them
instead of reinstalling, if you can read them:

```bash
export NEUROMESH_PYTHON=/path/to/.runtime/env/bin/python   # interpreter with torch+transformers
export NEUROMESH_MODELS_DIR=/path/to/hpc/models            # folder holding <model>/config.json
export NEUROMESH_PYDEPS=/path/to/.runtime/pydeps           # pydantic folder
```

`run.sbatch` and `./nm` read the same variables. Less common ones: `NEUROMESH_RUNTIME_DIR` (a
whole `.runtime` folder elsewhere; default `hpc/.runtime`), `NEUROMESH_HF_HOME` (Hugging Face
cache; default `.runtime/huggingface`, used offline), `NEUROMESH_MODULES` (modules to load;
default `anaconda3/2024.06`, empty to skip) and `NEUROMESH_HPC_DIR` (the `hpc/` folder, if the
automatic detection fails). Cloning does not copy weights or environments; if you cannot read
someone else's files, run step a and b in your own checkout.

---

## 3. Running experiments: every setting

```bash
cd hpc
MODEL=qwen8 TASK=<task> TOPOLOGY=<topology> N_AGENTS=<N> ROUNDS=10 SEED=<seed> sbatch run.sbatch
```

| Variable | Values | Default |
| --- | --- | --- |
| `MODEL` | `qwen8` (Qwen3-8B, primary), `qwen4` (Qwen3-4B), `deepseek8` (DeepSeek-R1-Distill-Llama-8B, reasoning profile), `moonlight16` (refused unless `ALLOW_UNVALIDATED_MODEL=1`), `mock` (no GPU, rule-based agents) | `qwen8` |
| `TASK` | `fact_propagation`, `consensus`, `aggregation` | required |
| `TOPOLOGY` | `er`, `ws`, `ba`, `modular`, `yeo_sbm` | required |
| `N_AGENTS` | `7`, `14`, `28`, `56`, `112` (any multiple of 7) | `7` |
| `ROUNDS` | synchronous rounds | `10` |
| `SEED` | graph, roles, task instance and removal seed (the study uses `0 1 2`) | `0` |
| `REMOVAL` | `random:0.1`, `random:0.2`, `random:0.3`, `targeted:0.1` … `targeted:0.3` (the study uses 0.1 and 0.3) | none |
| `CONFIG` | a manifest, e.g. `../configs/core.yaml` (instead of TASK/TOPOLOGY), or several in order separated by commas (`a.yaml,b.yaml`; each experiment once) | — |
| `SHARD` | with CONFIG: `I/K` runs every K-th experiment starting at I | — |
| `LIMIT` | with CONFIG: use only the first N experiments of the list (finished ones count too), for quick tests; not useful in a chain | — |
| `RESUBMIT` | `k`: when the job ends it may submit one follow-up job, at most `k` in all (self-continuing chain, §6) | `0` (off) |
| `RESUBMIT_ARGS` | sbatch options for the follow-ups, e.g. `-t 01:00:00 --exclude=d4046` (`submit_chain.sh` sets it) | — |
| `RESUBMIT_MIN_RUN_S` | a follow-up also needs progress: fewer unfinished experiments, or at least this many seconds of running | `1200` |
| `RESULTS_DIR` | where experiment folders go | `<repo>/results` |
| `BASELINE` | `0` skips the single-agent baseline | `1` |
| `FORCE_NEW` | `1`: rename the old folder to `<id>.archived-<time>` and start over | `0` |
| `FORCE_UNLOCK` | `1`: take over a lock you know is dead (see §9) | `0` |
| `MAX_RETRIES` | retries of an invalid reply | `1` |
| `BATCH_SIZE` | agent turns sent to the GPU in one call; `16` measured 2.3× faster than `1` with the same validity (§12). Use one value for a whole study (batching changes bf16 rounding, so single runs can differ like a different seed) | `1` |
| `SAFETY_MARGIN_S` | stop this long before the job's end | `180` |
| `TIME_BUDGET_MIN` | stop after N minutes (otherwise the job's own limit) | — |
| `MIN_VALID_RATE` | valid-reply rate needed for status `completed` | `0.8` |
| `DRY_RUN` | `1`: check settings and print the plan; never uses the GPU | `0` |
| `SCRIPT` | legacy: `prototype_network.py` (default without TASK) or `example_agents.py` | — |

Resources: the defaults are the tested ones (`sharing`, 1×L40S, 2 CPUs, 16 GB, 45 min). Change them
on the sbatch line only if you know you have access, e.g. `sbatch -t 00:30:00 run.sbatch`.

**Validate before using GPU time** (login node, no job):

```bash
MODEL=qwen8 TASK=consensus TOPOLOGY=ws N_AGENTS=14 DRY_RUN=1 bash run.sbatch    # plan + checks
MODEL=qwen8 TASK=consensus TOPOLOGY=ws N_AGENTS=14 sbatch --test-only run.sbatch # Slurm syntax, start estimate
```

**Old scripts are unchanged:** without `TASK`/`TOPOLOGY`/`CONFIG`, `run.sbatch` runs `SCRIPT`
exactly as before (`sbatch run.sbatch` = ring prototype, N=7, 1 round; `queue_remaining.sh` keeps
working). Their output still goes to `hpc/results/` and is not part of the study.

---

## 4. One run per agent size

Each command is one experiment; the first launch creates the folder, repeats resume or skip.
Measured on the L40S at N = 7 (§12): Qwen3-8B needs 1.7–2.9 s per agent turn (consensus is
fastest) and 18 s to load. Larger N means longer prompts at hubs, so per-turn time grows; the
estimates below assume ~3 s.

```bash
MODEL=qwen8 TASK=consensus TOPOLOGY=ws N_AGENTS=7   ROUNDS=10 SEED=0 sbatch run.sbatch  #   70 turns, ~5 min
MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=14  ROUNDS=10 SEED=0 sbatch run.sbatch  #  140 turns, ~10 min
MODEL=qwen8 TASK=fact_propagation TOPOLOGY=yeo_sbm N_AGENTS=28 ROUNDS=10 SEED=1 sbatch run.sbatch  # 280, ~20 min
MODEL=qwen8 TASK=aggregation TOPOLOGY=modular N_AGENTS=56 ROUNDS=10 SEED=1 sbatch run.sbatch        # 560, ~35-45 min
JOBS=2 MODEL=qwen8 TASK=consensus TOPOLOGY=ba N_AGENTS=112 ROUNDS=10 SEED=2 ./submit_chain.sh        # 1120, ~70 min = 2 jobs
```

N = 56 may and N = 112 will need more than one 45-minute job: the experiment checkpoints and the
next job continues (§7). `submit_chain.sh` submits those jobs in one go.

---

## 5. Each topology and task

```bash
# topologies (consensus, N = 14)
for T in er ws ba modular yeo_sbm; do echo "MODEL=qwen8 TASK=consensus TOPOLOGY=$T N_AGENTS=14 SEED=0 sbatch run.sbatch"; done
# tasks (WS, N = 14)
MODEL=qwen8 TASK=fact_propagation TOPOLOGY=ws N_AGENTS=14 SEED=0 sbatch run.sbatch
MODEL=qwen8 TASK=consensus        TOPOLOGY=ws N_AGENTS=14 SEED=0 sbatch run.sbatch
MODEL=qwen8 TASK=aggregation      TOPOLOGY=ws N_AGENTS=14 SEED=0 sbatch run.sbatch
# robustness (aggregation at N = 112, 30% highest-degree removal)
JOBS=2 MODEL=qwen8 TASK=aggregation TOPOLOGY=ba N_AGENTS=112 SEED=0 REMOVAL=targeted:0.3 ./submit_chain.sh
# DeepSeek comparison (reasoning profile: much slower, see §12)
MODEL=deepseek8 TASK=consensus TOPOLOGY=er N_AGENTS=14 ROUNDS=10 SEED=0 sbatch run.sbatch
```

The `for` line only prints the commands: paste them one by one while respecting the job cap
(§6), or put them in a manifest.

---

## 6. Many experiments: manifests, chains and the 4-job cap

Your account has hit `QOSMaxSubmitJobPerUserLimit`: keep **at most 4 jobs pending + running**,
counting every session and dependency-held job. Check with `squeue -u "$USER"` before submitting.

**A manifest in one job** (loads the model once, runs experiments in order, stops cleanly at the
time limit, continues on the next launch):

```bash
MODEL=qwen8 CONFIG=../configs/explorer_smoke.yaml sbatch run.sbatch   # 3 experiments, N = 7
MODEL=qwen8 CONFIG=../configs/core.yaml SHARD=1/4 sbatch run.sbatch   # a quarter of the 180 core runs
```

Write your own manifest by copying `configs/core.yaml` (lists of topologies, scales, tasks,
seeds, optional removals) or listing experiments explicitly:

```yaml
name: my_batch
rounds: 10
experiments:
  - {task: consensus, topology: ws, n: 14, seed: 0}
  - {task: aggregation, topology: ba, n: 112, seed: 0, removal: {mode: targeted, fraction: 0.3}}
llm: {backend: hf_local, model: qwen8}
```

Check it first: `MODEL=qwen8 CONFIG=../configs/my_batch.yaml DRY_RUN=1 bash run.sbatch` lists every
experiment as `[new]`, `[checkpointed]` or `[completed]`.

**A bounded chain** (one long experiment over several jobs):

```bash
JOBS=3 MODEL=qwen8 TASK=consensus TOPOLOGY=ba N_AGENTS=112 SEED=2 ./submit_chain.sh
```

It refuses to exceed `MAX_JOBS=4` (counting your queued jobs). It uses `--dependency=afterok`:
a job that checkpoints in time exits 0, so the next one runs. A crash stops the chain.
`DEPENDENCY=afterany` also continues after a hard TIMEOUT. Without `RESUBMIT` it never
resubmits itself.

**A self-continuing chain (opt-in, for nights without anyone watching).** The submit cap means
a fixed chain holds at most a few hours of work. With `RESUBMIT=k` you submit **one** job, and
every job submits at most **one** follow-up when it ends (same settings, plus the sbatch
options in `RESUBMIT_ARGS`), at most `k` follow-ups in all:

```bash
RESUBMIT=12 MODEL=qwen8 CONFIG=../configs/core.yaml SHARD=1/2 BATCH_SIZE=16 \
  ./submit_chain.sh -t 01:00:00 --exclude=d4046 -J nm-core-1
grep -h "resubmit:" run-*.out | tail     # what each job decided, and why
```

A job submits its follow-up (`--dependency=afterany` on itself) only if **all** of these hold;
otherwise its log says `resubmit: the chain ends here: <reason>`:

* it was not cancelled and did not hit the hard time limit (no SIGTERM);
* Python exited with 0, or 3 (some experiments locked by another job);
* experiments are left, and this job made progress (fewer unfinished experiments, or at least
  `RESUBMIT_MIN_RUN_S`, default 20 minutes, of running);
* no follow-up is already queued for it, and `squeue` answered;
* `sbatch` accepts it (the account's submit cap still applies). After an `sbatch` error the
  job first checks whether the follow-up was queued anyway, and tries once more only if not.

`FORCE_NEW` and `FORCE_UNLOCK` are never passed on. To stop a chain, `scancel` its running or
waiting job. Use `JOBS=1` (the default with `RESUBMIT`).

**Duplicates are harmless but wasteful.** Two jobs for the same experiment never both write: the
second finds `run.lock` and exits with code 3 (§9). The skip check also means a job for a
finished experiment ends in seconds. If an `sbatch` fails, run `squeue -u "$USER"` before trying
again: the job may have been accepted.

**Teammates splitting work:** each runs a different `SHARD` (`1/3`, `2/3`, `3/3`) in their own
checkout; results merge without collisions (§10).

---

## 7. The 45-minute limit, checkpoints and resume

* Every finished agent turn is written to `calls.jsonl` immediately. Messages are delivered only
  when a whole round is finished, so a job ending mid-round cannot leak half a round.
* The runner asks Slurm how much time is left and stops **before** starting a turn when less than
  `max(180 s, 2 × the slowest turn so far)` remains. Slurm also sends `SIGUSR1` 3 minutes before
  the end. Either way the runner writes `checkpoint.json`, sets the status to `checkpointed` and
  exits 0. The `.out` file says `CHECKPOINTED after r/10 rounds ... run the same command again`.
* **To resume** (after a checkpoint, a `TIMEOUT`, a preemption or a crash): submit the same command
  again, or use `submit_chain.sh`. The runner replays the logged turns without calling the model,
  checks each prompt against the log, and continues with the first missing turn. Nothing is
  regenerated or double counted.
* A hard kill can leave `run.lock` behind. The next job sees that the old Slurm job is no longer
  running and takes over. `run.log` records `took over a stale lock`.
* The runner refuses to resume (exit 4) if anything that defines the experiment changed: model
  weights or decoding, prompt or protocol version, graph, task instance. Use `FORCE_NEW=1` to
  archive the old run and start over, or a different `RESULTS_DIR`.

**Verify a resumed run:**

```bash
./nm status                       # status completed, rounds 10/10, turns N*10/N*10, seg = number of jobs
grep segment ../results/qwen8/<id>/run.log      # "segment 2 ... 412 logged turns of 1120"
python3 -c "import json; s=json.load(open('../results/qwen8/<id>/summary.json')); print(s['status'], [(g['slurm_job_id'], g['calls_loaded'], g['calls_made']) for g in s['segments']])"
```

`calls_made` summed over segments equals N × rounds when no turn was repeated.

---

## 8. Monitoring

```bash
squeue -u "$USER"                                   # PENDING / RUNNING (and why pending)
sacct -u "$USER" -X -o JobID,JobName,State,Elapsed,ExitCode -S now-2days
tail -f run-<jobid>.out                             # live progress: one line per committed round
./nm status                                         # every experiment: status, rounds, valid rate, score
./nm status --json > status.json                    # the same as JSON
cat ../results/qwen8/<id>/summary.json              # scores, costs, validity, baseline, segments
scancel <jobid>                                     # only your own job, and only if you mean to
```

A job's `.out` file is in `hpc/` (`run-<jobid>.out`); each experiment's own log is
`results/<model>/<id>/run.log` and records the Slurm job ids that worked on it.

---

## 9. Is the result valid? Troubleshooting

**Slurm `COMPLETED` only means the job exited.** The experiment's truth is `summary.json`:

| `summary.json` status | Meaning | What to do |
| --- | --- | --- |
| `completed` | all rounds done, ≥ 80 % of turns and of final-round turns valid | use it |
| `invalid_output` | all rounds done but too many invalid replies | scored and kept, excluded from summaries; inspect `calls.jsonl` |
| `checkpointed` | stopped early on purpose | run the same command again |
| `failed` | an error stopped it (`error` field, traceback in `run.log`) | fix the cause, run again (it resumes) |
| no summary, `run.lock` fresh | a job is writing it now | wait |

Per-turn statuses in `calls.jsonl` (`summary.json` → `validity.status_counts`): `ok`,
`invalid_json`, `schema_error`, `truncated` (hit the token limit), `empty`, `llm_error`.
`./nm show-prompt ../results/qwen8/<id> r03-n005` prints the exact prompt of one turn.

| Symptom | Cause and fix |
| --- | --- |
| `ERROR: ... missing: pydantic` | run `sbatch setup_runner.sbatch` once (§2b) |
| `ERROR: model qwen8 not found in ...` | weights elsewhere: set `NEUROMESH_MODELS_DIR` (§2) |
| `QOSMaxSubmitJobPerUserLimit` | 4 jobs already queued; wait, do not loop |
| `Invalid user for SlurmUser slurm ... Unable to process configuration file` | brief login-node Slurm fault (seen Dec 2); wait a minute, run `squeue -u "$USER"` before resubmitting |
| exit code 3, `is being written by another process` | a job for the same experiment is running; check `squeue`. `FORCE_UNLOCK=1` only if it is dead |
| exit code 4, `differs from the current configuration` | code, prompt or model changed since the run started; `FORCE_NEW=1` or new `RESULTS_DIR` |
| `CUDA out of memory` in a turn | logged as `llm_error` for that turn; many of them at large N mean contexts are too long |
| context growth | `summary.json` → `costs.max_context_tokens` (hubs read every neighbour's message) |
| job stuck at `Loading checkpoint shards: 0%` for minutes (others load in ~20 s) | that node reads the shared storage very slowly (seen on d4046, Dec 2: 214 s per weight file). `scancel <your job>` and resubmit with `sbatch --exclude=<node> ...` (`submit_chain.sh` passes extra sbatch options on). Nothing is lost: resume continues from the last logged turn. A cancelled job can sit in `COMPLETING` for a while on such a node |
| graph reproducibility FAIL in `check-env` | this NetworkX/NumPy builds different graphs; results are not comparable with other machines |
| job ran but no experiment folder | the deadline was too close to start (`not_started` in the `.out` summary); resubmit |
| `The following generation flags are not valid and may be ignored: ['temperature', 'top_p', 'top_k']` | harmless: Qwen3's default sampling settings are ignored because decoding is greedy (as before) |
| aggregation turns `invalid_json` with `"sum": 20+59+...` in the raw text | the model wrote an arithmetic expression instead of a number (known Qwen3 behaviour, also seen in the baseline); the turn is retried once and otherwise logged as invalid |

---

## 10. Baselines, robustness, seeds, scoring, merging, backup

* **Baseline:** every experiment first asks the same model, with the same decoding, to solve the
  same task instance alone (`baseline.json`, and `summary.json` → `baseline`). `BASELINE=0` skips it.
* **Robustness:** `REMOVAL=random:0.1|0.2|0.3` or `targeted:0.1|0.2|0.3` at N = 112 (floor rule:
  11, 22, 33 nodes). The study runs 10 % and 30 % (`configs/robustness_s012.yaml`, 60 runs);
  `configs/robustness.yaml` is the original 150-run design (three levels, five seeds). Folder
  suffix `_rm-targeted-30`.
* **Seeds:** one experiment per seed (`SEED=0`, `1`, `2`, …) or `seeds: [0, 1, 2]` in a manifest.
* **Scoring:** done in the job (`summary.json` → `scores`, Track C's scorers). Per-round scores are
  in `rounds.jsonl`.
* **Tables and figures** need pandas/matplotlib, which the Explorer env does not have. Copy the
  results to your computer and run the report there:

  ```bash
  # on your computer (use your own rclone remote name, or rsync over the `explorer` ssh alias)
  rclone copy <remote>:/courses/CS5130.202710/students/<you>/neuromesh/results ./results/explorer
  rsync -a explorer:/courses/CS5130.202710/students/<you>/neuromesh/results/ ./results/explorer/
  neuromesh report results/explorer --out results/report      # metrics.csv, summary.csv, figures
  ```

* **Merging teammates' results:** `neuromesh report dirA dirB dirC --out ...` reads several
  folders. Every run records `run_uid`, git commit, weights fingerprint, packages and host. Two
  copies of the same condition stay separate (`replicate_of_same_condition`).
* **Backup / retention:** `results/` is ignored by git; back it up. On Explorer, with an rclone
  remote already configured (here `gdrive:`), `cd hpc && sbatch backup_to_drive.sbatch` copies
  `results/`, the job logs in `hpc/*.out` and the documentation to `gdrive:neuromesh/explorer/`
  from a CPU node (`RCLONE_REMOTE=...`, `RCLONE_DEST=...` to change). It only adds or updates
  files, never deletes, and checks every results file afterwards. Never edit files inside an
  experiment folder; to redo one, use `FORCE_NEW=1`, which archives it.
* **Evidence classes are never mixed:** `mock`, `local-small` (small models on a PC),
  `qwen8`/`qwen4`/`deepseek8`, and the legacy ring prototype in `legacy/`.

---

## 11. Local tests (no GPU, no paid API)

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
pytest            # ~2,800 tests, ~1 min: protocol, engine, resume, signals, full 5x3x5 mock matrix
ruff check .
neuromesh run configs/mock_matrix.yaml --results-dir results/mock   # all 75 conditions, ~5 s
```

The `mock` model is a set of deterministic rule-based agents speaking the real JSON protocol.
They reproduce Track C's reference agents exactly. A real local model can be used through Ollama
(`--model ollama:qwen2.5:7b`, `OLLAMA_HOST=...`); those results are development evidence only.

---

## 12b. Running the Qwen3-8B study (285 runs)

Fixed settings for every study run: `MODEL=qwen8`, prompt v4, `BATCH_SIZE=16`, 10 rounds,
seeds 0–2. Results go to `results/qwen8/`; finished runs are skipped, so the same lines can be
submitted again and again until `./nm status` shows everything `completed`.

| Order | Block | Config | Runs |
| --- | --- | --- | --- |
| 1 | 7–56 agents, 5 shapes × 3 tasks | `configs/core.yaml` | 180 |
| 2 | 112 agents, 5 shapes × 3 tasks (also the 0 % point of the robustness curves) | `configs/n112_s012.yaml` | 45 |
| 3 | robustness: 112 agents, aggregation, 10 % or 30 % removed, random or targeted | `configs/robustness_s012.yaml` | 60 |

**Final design (decided Dec 2, to fit the GPU time):** seeds 3–4 are dropped (the team's
risk plan drops extra seeds before sizes) and the 20 % removal level is skipped. Both removal
types stay, because comparing random failure with hub-first removal is the point of the
robustness experiment. The original full-design manifests are kept but not planned:
`configs/full.yaml` (all five seeds at N = 112, 30 runs more than block 2) and
`configs/robustness.yaml` (three levels, five seeds, 90 runs more than block 3). Blocks 2 and 3
are exact subsets of them (same experiment ids), so if they are ever run, finished runs are
skipped.

```bash
cd hpc
# L40S (sharing): 2 jobs run at once. Two shards, each a chain of 2 jobs = 4 submitted (the cap).
JOBS=2 MODEL=qwen8 CONFIG=../configs/core.yaml SHARD=1/2 BATCH_SIZE=16 ./submit_chain.sh
JOBS=2 MODEL=qwen8 CONFIG=../configs/core.yaml SHARD=2/2 BATCH_SIZE=16 ./submit_chain.sh
# A100 (gpu-short, its own limit of 2 running): a different block, so the two never overlap
MODEL=qwen8 CONFIG=../configs/n112_s012.yaml BATCH_SIZE=16 \
  sbatch -p gpu-short --gres=gpu:a100:1 -t 02:00:00 run.sbatch
./nm status                       # progress; resubmit the same lines when the jobs have ended
```

Never run the **same shard** in two jobs at once (the second one skips every experiment the
first one holds, so it mostly waits). When a block is done, start the next one with the same
pattern.

**Unattended (opt-in, §6):** one self-continuing chain per shard runs all three blocks in order.
The combined list keeps each core shard identical to `core.yaml SHARD=k/2` (180 is even), so
these chains continue exactly where fixed core chains stopped. `MAX_JOBS=6` because
`submit_chain.sh` also counts the jobs waiting in `gpu-short`.

```bash
STUDY=../configs/core.yaml,../configs/n112_s012.yaml,../configs/robustness_s012.yaml
for k in 1 2; do
  RESUBMIT=24 MAX_JOBS=6 MODEL=qwen8 CONFIG=$STUDY SHARD=$k/2 BATCH_SIZE=16 \
    ./submit_chain.sh -t 01:00:00 --exclude=d4046 -J nm-study-$k
done
```

## 12. What has been tested

**Explorer (Dec 2, 2026), this checkout:**

* `setup_runner.sbatch`, job 12328323 (`short`, 11 s): installed the packages; `check-env` 0
  failures; 25/25 graphs identical to the committed fixtures (NetworkX 3.4.2, NumPy 2.2.6).
* `DRY_RUN=1 bash run.sbatch` and `sbatch --test-only run.sbatch` in both modes (scientific and
  legacy): pass.
* GPU job **12328391**: `MODEL=qwen8 CONFIG=../configs/explorer_smoke.yaml sbatch run.sbatch`
  (Qwen3-8B @ `b968826d`, ER, N = 7, all three tasks, 10 rounds, seed 0), node d4047 (L40S),
  Slurm `COMPLETED` in 9 min 39 s; model load 17.8 s. Results in `results/qwen8/`:

  | Experiment | Status | Valid turns | Score | Baseline | s / turn | Tokens | Max context |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | fact_propagation | completed | 70/70 | readout fidelity 1.00 (t50 = 2 rounds, distortion 0) | fidelity 1.00 | 2.86 | 107,815 | 2,094 |
  | consensus | completed | 70/70 | agreement 0.857 (6/7; initial 0.714) | valid vote | 1.67 | 84,270 | 1,717 |
  | aggregation | completed | 64/70 | all 7 values at the readout (`values_complete` 1.00), sum wrong (317 vs 262) → exact 0.00 | exact 1.00 | 2.68 | 101,779 | 2,044 |

  No message was dropped or truncated. The 6 invalid aggregation turns (rounds 2–3) wrote the sum
  as an expression (`"sum": 20+59+24+42+76`); 4 of 10 such first attempts were recovered by the
  retry. The legacy prototype reached ~95 % valid replies with the same model; this run 97.1 %
  over all turns.

* Timing jobs **12333722** (one at a time), **12333723** (`BATCH_SIZE=16`), **12333724**
  (`BATCH_SIZE=16`, N = 56), prompt v4, all COMPLETED: Qwen3-8B on the L40S needs 2.68 s per
  agent turn one at a time and 1.15 s batched (2.3×; 0.7 s per turn for consensus at N = 56),
  628/630 vs 629/630 valid replies. Results in `results/timing/`.
* Account limits (`sacctmgr`): `sharing` runs at most **2 jobs at once** (4 submitted, 1 h);
  `gpu` 4 at once (8 submitted, 8 h, A100/H200); `gpu-short` 2 at once (2 h);
  `gpu-interactive` 2 at once (2 h, the same nodes, meant for interactive sessions);
  `courses-gpu` 2 at once (1 day, P100/V100 only: no bf16, too little memory for the study).
  For an extra H200 job on block 3, use `configs/robustness_s012_interleaved.yaml` (the same
  60 runs, ordered so a job that stops early covers every topology about equally; the GPU type
  still lines up with topology if the other jobs on these runs go topology by topology, as the
  L40S chains did on Dec 3):
  `MODEL=qwen8 CONFIG=../configs/robustness_s012_interleaved.yaml BATCH_SIZE=16 sbatch -p gpu-short --gres=gpu:h200:1 -t 02:00:00 -J nm-robust-h200 run.sbatch`.

**Local PC (RTX 5060 8 GB):**

* Full test suite (2,805 passed): every topology × task × size with the mock, resume after
  interruptions at every point (incl. real SIGTERM/SIGUSR1/SIGKILL), damaged files, locks, N = 112.
* Real model `qwen2.5:7b` via Ollama, current prompt v3: 30-experiment pilot (5 topologies ×
  3 tasks × N = 7, 14), all completed with 100 % valid replies (results in `DOCUMENTATION.md` §6);
  a run interrupted mid-round and resumed was identical, turn for turn, to an uninterrupted run.
* The transformers code path of `model_pipeline.py` (both the Qwen and DeepSeek branches) with
  tiny test models: generation, seeds, finish reasons, forced final answer for reasoning models.

* **Resume across real jobs** (Qwen3-8B study, Dec 2): job 12334897 stopped on Slurm's warning signal
  with 552 of 560 turns of `fact_propagation_er_n056` logged (mid-round 10); the next job in the
  `submit_chain.sh` chain, 12334898, loaded them, generated only the 8 missing turns and completed
  it (560/560 valid). Both chained jobs ended `COMPLETED` (exit 0) with ~42 min of work each.

**Not yet tested on Explorer:** `deepseek8` and `qwen4` with the new runner, `REMOVAL` runs,
`moonlight16` (needs an H100/H200 and approval).
