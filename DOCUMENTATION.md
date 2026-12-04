# NeuroMesh — documentation

This file explains **how the commands work**, what they produce, and **what has been run so far**.
It is the starting point; the detailed references are linked at the end.

* Branch: `feat/complete-neuromesh-pipeline` (not merged into `main`)
* Explorer workplace: `/courses/CS5130.202710/students/pitta.a/neuromesh`
* Everything below was run and checked unless it says otherwise.

---

## 1. What one experiment is

An experiment is one combination of **model × task × topology × number of agents × seed**
(plus the number of rounds, and optionally a node removal). For example
`qwen8_consensus_ws_n014_r10_s0`: Qwen3-8B, consensus, Watts–Strogatz graph, 14 agents, 10 rounds,
seed 0. Running it means:

1. **Build the network.** Generate the graph with mean degree 4 (`generate_graph`) and give every
   agent one of the seven Yeo roles, N/7 agents each (`assign_roles`). For robustness runs, remove
   10/20/30 % of the agents at random or highest-degree first (`remove_nodes`).
2. **Make the task.** The task generator makes a deterministic instance and its answer key: 5
   fictional facts for the Visual agents (fact propagation), a private 0/1 vote per agent
   (consensus), or one secret number per brain network (aggregation).
3. **Baseline.** One call asks the same model to solve the whole task alone, with all the
   information in one prompt (`baseline.json`).
4. **Rounds.** For 10 rounds, every agent gets a prompt (its role, the task, its neighbours, its
   private information, its current state, the messages its neighbours sent last round, and its
   last two rounds) and must answer with one JSON object:
   `{"messages": {"all": "..."}, "state": {...}}`. Replies are checked (valid JSON, right fields,
   messages only to neighbours, at most 80 words). **Only after every agent has answered** are the
   messages delivered, so nobody sees another agent's reply from the same round.
5. **Score.** Track C's scorers compare the final states with the answer key
   (`summary.json`): fidelity for facts, agreement for consensus, accuracy for aggregation.

Every agent turn is written to disk the moment it finishes, which is what makes stopping and
resuming safe (section 4).

---

## 2. The commands and how they work

### 2.1 `sbatch run.sbatch` — run experiments on Explorer

```bash
cd /courses/CS5130.202710/students/pitta.a/neuromesh/hpc
MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=7 ROUNDS=10 SEED=0 sbatch run.sbatch
```

What happens, in order:

1. Slurm gives the job one L40S GPU in `sharing` for at most 45 minutes (the same defaults as
   before) and writes everything the job prints to `hpc/run-<jobid>.out`.
2. The script finds the checkout (it works when submitted from `hpc/`, from the repository root,
   or with a full path), then sets the paths: Python = `hpc/.runtime/env`, weights =
   `hpc/models`, extra packages = `hpc/.runtime/pydeps`, results = `neuromesh/results`.
3. **Checks before using the GPU:** the Python exists, the model's weights exist, and the Python
   can import networkx, numpy, pydantic and pyyaml. If anything is missing it stops with a message
   saying what to do (for example "run `sbatch setup_runner.sbatch` once").
4. It loads `anaconda3/2024.06`, prints the GPU and the time left in the job.
5. **Mode:** if `TASK`/`TOPOLOGY` (or `CONFIG`) are set it starts the experiment runner,
   `python -m neuromesh run-one ...`. Without them it runs the old script (`SCRIPT`, default
   `prototype_network.py`) exactly as before.
6. The runner loads the model once (about 20 s for Qwen3-8B), then for each experiment:
   * already finished → **skipped** (if every experiment is finished it stops before loading the
     model at all);
   * started earlier but unfinished → **resumed** from the first missing agent turn;
   * new → started.
7. Before each agent turn it checks the clock. When less than 3 minutes (or twice the slowest
   turn so far) remain, it saves a checkpoint and exits cleanly with status `checkpointed`.
   Slurm also sends a warning signal 3 minutes before the limit; the runner reacts the same way.
8. At the end it prints a summary line, e.g.
   `NEUROMESH SUMMARY {"completed": 3, "not_started": 0, ...}`.

Useful variations:

```bash
MODEL=qwen8 TASK=aggregation TOPOLOGY=ba N_AGENTS=112 SEED=0 REMOVAL=targeted:0.3 sbatch run.sbatch  # robustness
MODEL=qwen8 CONFIG=../configs/explorer_smoke.yaml sbatch run.sbatch   # several experiments, one job
MODEL=qwen8 CONFIG=../configs/core.yaml,../configs/n112_s012.yaml SHARD=1/2 sbatch run.sbatch  # configs in order
MODEL=qwen8 TASK=consensus TOPOLOGY=ws N_AGENTS=14 DRY_RUN=1 bash run.sbatch    # check only, no job, no GPU
MODEL=qwen8 TASK=consensus TOPOLOGY=ws N_AGENTS=14 sbatch --test-only run.sbatch # Slurm check, no job
FORCE_NEW=1 MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=7 sbatch run.sbatch  # redo: old folder archived
```

All variables (`MODEL`, `TASK`, `TOPOLOGY`, `N_AGENTS`, `ROUNDS`, `SEED`, `REMOVAL`, `CONFIG`,
`SHARD`, `RESULTS_DIR`, `BASELINE`, `FORCE_NEW`, ...) are listed in
[`hpc/README.md` §3](hpc/README.md#3-running-experiments-every-setting).

### 2.2 `sbatch setup_runner.sbatch` — one-time package setup (CPU job)

```bash
cd hpc && sbatch setup_runner.sbatch && cat setup-runner-<jobid>.out
```

It runs on a CPU node of `short`, loads `anaconda3/2024.06`, and uses the existing environment's
pip to put four small packages (pydantic 2.14.4, pydantic-core 2.50.5, annotated-types 0.8.0,
typing-inspection 0.4.5; about 9 MB) into `hpc/.runtime/pydeps`, with the pip cache in
`hpc/.runtime/pip` — the same conventions as `setup.sbatch`. It **does not change**
`hpc/.runtime/env`; `run.sbatch` adds `pydeps` to the Python path only for the experiment runner.
At the end it runs `check-env`. Delete `hpc/.runtime/pydeps` to undo. Needed once per checkout.

### 2.3 `./nm ...` — the NeuroMesh command line on Explorer

`hpc/nm` runs `python -m neuromesh` with this checkout's code and environment. These are light
and fine on a login node:

```bash
cd hpc
./nm status                       # table of all experiments in ../results
./nm status --json                # the same as JSON
./nm check-env --model qwen8      # packages, graph reproducibility, weights (CUDA only inside jobs)
./nm show-prompt ../results/qwen8/qwen8_consensus_er_n007_r10_s0 r03-n002
```

* **`status`** reads each experiment folder and prints its status, rounds done, agent turns
  logged, share of valid replies and main score. It never changes anything.
* **`check-env`** checks the Python packages, regenerates the 25 committed seed-0 graphs and
  compares them edge by edge (so you know this machine builds exactly the same graphs as
  everyone else), checks the results folder is writable, and for a model checks its weights.
  Importing torch is skipped outside jobs because login nodes kill such processes.
* **`show-prompt`** rebuilds, from the logs, the exact prompt a given agent received in a given
  round (`r03-n002` = round 3, agent 2) and confirms it matches the logged fingerprint.

### 2.4 `./submit_chain.sh` — one long experiment over several jobs

```bash
JOBS=2 MODEL=qwen8 TASK=consensus TOPOLOGY=ba N_AGENTS=112 ROUNDS=10 SEED=2 ./submit_chain.sh
```

It counts your jobs in the queue and refuses to go above 4 (`MAX_JOBS`). It then submits `JOBS`
copies of the same command, each waiting for the previous one (`--dependency=afterok`). The first
job runs until its time is nearly up and checkpoints; the second resumes from there. If the
experiment is already finished, later jobs exit within seconds without loading the model. Used
for all the study chains since Dec 2 (with `CONFIG=... SHARD=k/2`).

**Self-continuing chain (opt-in, `RESUBMIT=k`).** Because only 4 jobs may wait in `sharing`, a
fixed chain holds at most about 2 hours of work, so someone has to resubmit after every job.
With `RESUBMIT=k` you submit one job instead, and each job, when it ends, submits the next one
itself, at most `k` times:

```bash
RESUBMIT=12 MODEL=qwen8 CONFIG=../configs/core.yaml SHARD=1/2 BATCH_SIZE=16 \
  ./submit_chain.sh -t 01:00:00 --exclude=d4046 -J nm-core-1
```

A job only submits the next one when that is clearly safe: it was not cancelled, Python did not
fail, work is left, the job made progress, and no next job is waiting already. Otherwise it
writes `resubmit: the chain ends here: <reason>` in its log. `scancel` on the running or waiting
job stops the chain. Tested locally with fake Slurm commands (22 tests) and on Explorer with a
CPU job and the mock model (jobs 12344702 → 12344741, Dec 2): a job can submit its follow-up
from the compute node. The Qwen3-8B study chains use it since Dec 2, 19:05.

### 2.5 `neuromesh report` — tables and figures (on a computer with pandas)

```bash
rsync -a explorer:/courses/CS5130.202710/students/pitta.a/neuromesh/results/ results/explorer/
neuromesh report results/explorer --out results/report
```

It reads every experiment folder and writes `status.csv` (every experiment), `metrics.csv` (one
row per finished run: scores, tokens, validity, baseline, model, prompt version),
`summary.csv` (means and 95 % intervals per condition, valid runs only) and
`runs.jsonl`/`calls.jsonl` in Track C's table format. Per model and prompt version it draws
`fig_scaling_*` (the headline score of each task against N), `fig_process_*` and
`fig_aggregation_*` (secondary scores from the same scorers: rounds until the fact reaches the
readout, fidelity over all agents, unanimity, all 7 values delivered vs. the sum correct),
`fig_robustness_*` once runs with removed agents exist, and `regression_*.txt` (does topology
still matter once each run's graph structure, from its `graph.json`, is controlled for?).
`report.md` lists validity, run time per GPU type (with the number of runs of each topology
every GPU type ran), and every score as a table (N down, topologies across, mean ± sd over
seeds). The scores do not depend on GPU speed (a fixed number of rounds, greedy decoding, no
time limit inside a run), so runs on L40S and H200 are pooled. Seconds are only compared within
one GPU type, and costs across conditions are compared in tokens. Each run's GPU is in
`metrics.csv` (`gpu`). Different models, prompt versions and evidence types (mock, local,
Explorer, legacy) are never pooled.

For aggregation runs `metrics.csv` also records what the run's own graph allows, whatever the
agents do: `values_complete_ceiling` (share of readout agents that could collect all 7 values
within the rounds; a value moves one link per round and round 1 has an empty inbox, so at most
`rounds - 1` links; `values_complete` can never be higher) and `hops_to_all_values` (links a
readout agent needs to reach all 7 values, mean over those that can). `report.md` shows both
for the runs with removed agents, next to the scores: a low score under a low limit means the
graph fell apart; a low score under a high limit means the values got lost on the way.

To compare two copies of the same experiments (for example run on two GPU types):
`python scripts/compare_runs.py <first results dir> <second results dir>` prints, per
experiment, whether graph, task and identity are the same, both sets of scores, and how many
agent replies are identical (read-only, standard library only).

### 2.6 `neuromesh dashboard` — the study page (one HTML file)

```bash
neuromesh dashboard results/explorer-study --check results/gpu-check --out docs/dashboard/index.html
```

It reads the same experiment folders as `neuromesh report` (read-only and with the same loader,
so the numbers agree) and writes one self-contained HTML file of about 0.6 MB. The charts are SVG
drawn by the page's own script, so it needs no plotting library and works offline; only the
Literata font comes from Google Fonts, with fallbacks. The chapters:

* **Opening**: the question, the answer and the key numbers, with a real 7-agent run of each game
  played back round by round from its log. Messages travel along the links, every agent is
  coloured by what it knows, and the panel shows what the readout agent actually wrote and how the
  score is worked out.
* **How it works**: the roles, a round, the three games and how each is scored, with worked
  examples from that run.
* **Five shapes**: the real 56-agent graphs built link by link, with their structure, how many
  links each agent has, and how the structure changes with N.
* **The study**: every run as one square, coloured by headline score, GPU type or valid replies,
  and what the study cost.
* **Results**, one chapter per game: the scores against N, the score after every round, a real
  56-agent run of each shape replayed, and the statistics in words.
* **Breaking the network**: any shape with any damage, drawn as the damaged 112-agent graph on
  the intact layout. Then what the graph allows against what arrived, and the share that got
  through against the links needed.
* **Is it the shape?**: the regression as a forest plot.
* **Checks**: the GPU check (`--check`), which GPU ran which shape, valid replies, the longest
  prompt, and the caveats.
* **All runs**: a searchable, sortable table with a CSV download.

Light and dark themes, a validated colour-blind-safe palette for the five shapes, and the numbers
under every chart. Only one model and prompt version is shown (the one with the most runs).
The builder checks itself: the opening example recomputes every round's score from the agents'
states and stops if it differs from the score the run logged.

### 2.7 `sbatch backup_to_drive.sbatch` — copy everything to Google Drive

```bash
cd hpc && sbatch backup_to_drive.sbatch      # -> gdrive:neuromesh/explorer/
```

It runs on a CPU node of `short`, loads the `rclone/1.72.0` module and uses the already configured
remote `gdrive:`. It copies `results/` (every experiment folder), the job logs `hpc/*.out` and the
documentation (`DOCUMENTATION.md`, `EXPLANATION.md`, `hpc/README.md`, `legacy/README.md`) into
`results/`, `slurm-logs/` and `docs/` on the Drive. It uses `rclone copy`, which only adds or
updates files and **never deletes** anything on the Drive, so running it again just brings the
Drive up to date. It refuses to write into an existing folder it did not create (it leaves a
small marker file the first time). At the end it runs `rclone check` on every results file and
prints the tree of what is on the Drive (`hpc/backup-<jobid>.out`).

### 2.8 Old scripts (unchanged)

`sbatch run.sbatch` without `TASK` still runs the ring prototype (`prototype_network.py`),
`SCRIPT=example_agents.py sbatch run.sbatch` the two-agent demo, and `queue_remaining.sh` keeps
working. Their outputs go to `hpc/results/` and are not study results.

### 2.9 Local commands (your PC, no GPU or paid API needed)

```bash
source .venv/bin/activate
pytest                                   # 2,805 tests, about 1 minute
neuromesh run-one --model mock --task consensus --topology ws --n 14 --seed 0
neuromesh run configs/mock_matrix.yaml   # all 75 conditions with the rule-based mock, ~5 s
OLLAMA_HOST=http://127.0.0.1:11434 neuromesh run configs/local_pilot.yaml   # a small real model via Ollama
```

The `mock` model is a set of rule-based agents that speak the real JSON protocol; it reproduces
Track C's reference agents exactly and is used to test the whole pipeline without a GPU.

---

## 3. What a finished experiment folder contains

`results/<model>/<experiment id>/`, e.g. `results/qwen8/qwen8_consensus_er_n007_r10_s0/`:

| File | What is in it |
| --- | --- |
| `summary.json` | **read this first**: status, scores, share of valid replies, tokens, timing, baseline scores, final answers, one entry per job that worked on it |
| `config.json` | exactly what was run: settings, model and weights revision, prompt version, git commit, packages, machine |
| `calls.jsonl` | one line per agent turn: the model's raw reply (each attempt), whether it was valid, the accepted state and messages, tokens, seconds |
| `rounds.jsonl` | one line per round: valid replies, messages delivered, tokens, scores so far |
| `baseline.json` | the single-agent answer and its scores |
| `graph.json`, `instance.json` | the exact network and task (with answer key) |
| `run.log` | what happened, with times and Slurm job ids |
| `checkpoint.json` | only while unfinished: where to continue |

Status values: `completed` (finished, at least 80 % valid replies), `invalid_output` (finished but
too many invalid replies — kept, flagged, left out of summaries), `checkpointed` (stopped on
purpose, run again), `failed` (an error; run again to resume), `running`, `pending`.
**A Slurm `COMPLETED` only means the job exited — the experiment's status is in `summary.json`.**

---

## 4. How stopping and resuming works

* Each agent turn is appended to `calls.jsonl` as soon as it finishes.
* Running the same command again **replays** the logged turns without calling the model (and
  checks that every rebuilt prompt matches the logged one), then continues with the first missing
  turn. No turn is generated twice, so tokens and messages are never double counted.
* Messages are delivered only when a whole round is complete, so stopping mid-round is safe.
* A job killed without warning may leave `run.lock`; the next job sees the old job is gone and
  takes over.
* If something that defines the experiment changed (model weights, decoding, prompt version,
  graph), resuming is refused with a clear message; `FORCE_NEW=1` archives the old folder (never
  deletes it) and starts again.

---

## 5. What has been run on Explorer (Dec 2–3, 2026)

| When (EST) | What | Result |
| --- | --- | --- |
| 01:40–01:55 | Read-only inspection: queue (empty), job history, the `neuromesh` folder, Python packages, partitions; a temporary separate clone `neuromesh-validation` with `DRY_RUN` and `sbatch --test-only` checks (no job) | found: no pydantic in `.runtime/env`; weights for qwen8, qwen4, deepseek8, moonlight16 present |
| 09:49 | Temporary clone deleted at your request (it only held code and two links) | your env and weights untouched |
| 09:50 | `neuromesh` switched to branch `feat/complete-neuromesh-pipeline` (`git fetch` + `checkout`) | only tracked code files changed |
| 09:50 | 20 old prototype result folders + 29 old Slurm logs **moved** to `neuromesh/legacy/` with a README classifying each run | nothing deleted; copy also on the PC |
| 09:50 | **Job 12328323** `sbatch setup_runner.sbatch` (CPU, `short`, node c0633, ran 09:50:28–09:50:39) | COMPLETED in 11 s: pydantic + 3 helpers in `hpc/.runtime/pydeps`; check-env 0 failures; 25/25 graphs identical |
| 09:52 | **Job 12328391** `MODEL=qwen8 CONFIG=../configs/explorer_smoke.yaml sbatch run.sbatch` (`sharing`, L40S, node d4047, ran 09:53:39–10:03:18) | COMPLETED in 9 min 39 s; 3 experiments, see below |
| 10:06, 10:10 | `git pull` (documentation and a `check-env` fix) | code at `9578d08` |
| 10:08–10:12 | `./nm status`, `./nm check-env --model qwen8` on the login node | work (check-env adjusted not to import torch there, which the login node kills) |
| 12:09, 12:14 | **Jobs 12332123, 12332270** `sbatch backup_to_drive.sbatch` (CPU, `short`) | COMPLETED: results, job logs and docs copied to `gdrive:neuromesh/explorer/`; `rclone check`: 0 differences |
| 13:05 | **Jobs 12333722 / 12333723 / 12333724** timing test, prompt v4: the same 6 experiments (ER, N = 7 and 14, 3 tasks) one agent at a time vs `BATCH_SIZE=16`, plus 2 batched N = 56 consensus runs (`configs/timing_test*.yaml`) | all COMPLETED: 2.68 vs 1.15 s per agent turn (2.3× faster batched), valid replies 628/630 vs 629/630; N = 56 batched 0.7 s per turn |
| 13:36 | **Job 12334357** backup (CPU) | COMPLETED: 136 results files on the Drive, 0 differences |
| 13:55 | Results organised (folders **moved**, nothing deleted): the 8 batched v4 timing runs → `results/qwen8/` (they are study runs: same settings as the study); the 6 one-at-a-time runs stay in `results/timing/seq/`; the 3 prompt-v3 validation runs → `results/validation/prompt-v3/` | `./nm status`: 8 completed study runs |
| 14:00 | **Qwen3-8B study started** (prompt v4, `BATCH_SIZE=16`): core shard 1 = chain **12334895 → 12334896**, core shard 2 = chain **12334897 → 12334898** (`sharing`, L40S); 112 agents seeds 0–2 = **12334899** (`gpu-short`, A100, 2 h) | 12334895 and 12334897 running since 14:01 |
| 14:10 | 12334895 was stuck loading the model on node d4046 (214 s per weight file; other nodes 16 s for all five). Nothing had been run yet, so it and its follow-up 12334896 were cancelled and shard 1 was resubmitted as **12335248** with `--exclude=d4046`; 12334898 was told to avoid d4046 too | no data involved |
| 14:43, 15:00 | First study jobs 12334897 and 12335248 COMPLETED (~42 min each): 10 experiments each, plus one experiment each checkpointed on Slurm's warning signal; follow-up 12334898 resumed `fact_propagation_er_n056` from 552/560 logged turns and completed it | resume across jobs verified |
| ~14:20, ~15:15 | Follow-up jobs (all `afterok`, L40S ones with `--exclude=d4046`): **12335366** (core shard 1, after 12335248); then **12337003** (after 12334898), **12337004** (after 12335366), **12337005** (A100, after 12334899) | at 15:17: 12334898 and 12335366 running, 12334899 waiting for an A100 |
| ~15:30 | **Study design finalised** (your decision): seeds 0–2 only, robustness at 10 % and 30 % removal (random and targeted), 20 % skipped: 180 + 45 + 60 = **285 runs**. `configs/core_s34.yaml` deleted; `configs/robustness_s012.yaml` now 60 runs | see `hpc/README.md` §12b |
| 16:25, 16:48 | 12337003 and 12337004 COMPLETED; from 16:48 nothing was queued on `sharing` (the chains had run out) | core 60/180 at 17:53, all valid |
| 17:55 | Core chains resubmitted with the full 1-hour limit (`-t 01:00:00`, `--exclude=d4046`): **12342900 → 12342901** (shard 1), **12342902 → 12342903** (shard 2) | first two COMPLETED at 18:58 (57 min each, 20 experiments) |
| 18:59 | Plain follow-ups 12344351, 12344352 | cancelled at 19:05 before starting (replaced, see below) |
| 19:04 | `git pull` to `1ea10fe` (several configs per run, opt-in `RESUBMIT`). CPU test on `short` with the mock model, **12344702** (`RESUBMIT=1`): ran 1 of 2 experiments and submitted its own follow-up **12344741** from the compute node, which ran without resubmitting | self-continuing chains work on Explorer |
| 19:05 | **Self-continuing study chains** (your approval): **12344727** `nm-study-1` after 12342901 and **12344728** `nm-study-2` after 12342903, `RESUBMIT=24`, `CONFIG=core.yaml,n112_s012.yaml,robustness_s012.yaml`, `SHARD=1/2` and `2/2`, `BATCH_SIZE=16`, 1 h, `--exclude=d4046`. Each job submits its own next job (at most 24 per chain) through all three blocks | 83/285 completed at 19:05 (core 83/180); shard 1: 100 left, shard 2: 102 left |
| 19:05–22:10 | The chains ran on their own: **12344727 → 12347877 → 12350540** (shard 1) and **12344728 → 12348007** (shard 2), 1 h each; every finished job COMPLETED and submitted its own follow-up (`resubmit:` lines in `hpc/run-<job>.out`) | core 145/180 at 22:10, all completed and valid |
| 21:52 | A100 follow-up **12337005** changed from `afterok` to `afterany` on 12334899 (`scontrol update`): if the A100 job and the L40S chains meet in the 112-agent block, it ends with code 3 (an experiment locked by the other job), which would have stranded an `afterok` follow-up. 12334899 still waits for an A100 (no start estimate) | — |
| 21:52, 22:05 | **Job 12350653** backup (CPU), then **12351176** (`-t 02:00:00`, `afterany` on 12350653) | Google Drive accepts about 14 files per minute; the 1180 new files need more than the default 30-minute limit, so the second job continues the copy (`rclone copy` resumes; nothing is lost) |
| 22:10 | Results copied to the PC (`rsync`, read-only on Explorer) into `results/explorer-study/`; `neuromesh report` run on the 145 finished runs | the report pipeline works on real study data (`results/report-study-partial/`) |
| 22:10–00:00 | Chains continued: **12352857 → 12354152** (shard 1), **12350842 → 12353181 → 12354550** (shard 2). Shard 1 reached the 112-agent block: the first two 112-agent runs (fact propagation, ER, seeds 0 and 2) took 20.5 and 17.4 min on the L40S, so each 1-hour job fits 2–3 of them | 176/285 finished at 00:00 (core 174/180); left: shard 1 about 16 L40S-hours, shard 2 about 20 |
| Dec 3, 00:00 | All partitions the account can use checked (read-only `sacctmgr`, `sinfo`, `scontrol`); see below the table | the only free GPU that suits the study outside `sharing`: one H200 in `gpu-short` |
| Dec 3, 00:02 | **Job 12354651** `nm-robust-h200` (your approval): `gpu-short`, 1×H200, 2 h, `CONFIG=../configs/robustness_s012_interleaved.yaml`, `BATCH_SIZE=16`, no `RESUBMIT`. The config (new; copied to Explorer with `scp`, the checkout itself unchanged) lists the same 60 runs as `robustness_s012.yaml` in seed → removal → topology order, so that whatever the H200 finishes covers all five topologies about equally and the GPU type does not line up with topology (in the end it did partly line up: see the 08:47 row). The L40S chains skip the runs it finishes (same experiment ids; a run is locked while a job works on it) | started 00:36 on d4054; the first run (aggregation, ER, 10 % random removal, 101 agents) took 8.9 min, against about 21–22 min for a 112-agent aggregation run on the L40S, so the H200 is about 2.4× faster |
| Dec 3, 00:52 | Two bounded H200 chains (your approval to run the remaining blocks on the H200 too), both `gpu-short`, 1×H200, 2 h, `BATCH_SIZE=16`, `RESUBMIT=2` (at most 2 follow-ups each; a chain stops by itself when its runs are done). **12355741** `nm-n112-h200`: `CONFIG=n112_s012_interleaved.yaml,robustness_s012_interleaved.yaml` (new config: the same 45 runs as `n112_s012.yaml`, seed → task → topology order). **12355742** `nm-robust-h200`: robustness, `afterany` on 12354651. A test (`sbatch --test-only`) predicted a start about 35 h later in `gpu`, against about 4 h in `gpu-short`, so `gpu` is not used | both pending; the A100 pair 12334899 → 12337005 stays queued |
| Dec 3, 01:12 | **Core block complete**: 180/180 runs, all on the L40S (15.6 GPU-hours) | all scientifically valid; valid replies per run: mean 0.997, lowest 0.943; no message dropped |
| Dec 3, 01:13 | **Job 12356406** backup (CPU, `-t 02:00:00`), after 12351176 reached its 2-hour limit at 00:22 with 1015 of 1027 files copied | — |
| Dec 3, 01:22 | A100 jobs **12334899** and **12337005** cancelled (your decision): they had waited since 14:00 on Dec 2 without starting, they would take one of the 2 `gpu-short` places that the H200 jobs use, and the H200 is faster | never started; nothing lost |
| Dec 3, 01:40 | Results copied to the PC; `neuromesh report` on the 180 core runs → `results/report-core/` (results in `EXPLANATION.md` §12.1) | — |
| Dec 3, 00:55–02:51 | L40S chains continued: **12355795 → 12357115 → 12358274** (shard 1), **12355881 → 12357131 → 12358275** (shard 2), about 57 min each, all COMPLETED | 112-agent runs 18/45, robustness 14/60 at 02:55 |
| Dec 3, 02:33 | **Job 12354651** (H200) stopped itself before its 2-hour limit (Slurm's warning signal: it finishes the current call and saves a checkpoint): 14 robustness runs completed in 1 h 57 min (seed 0: random 10 % and 30 % on all five topologies, targeted 10 % on four); the 15th (Yeo-SBM, targeted 10 %, seed 0) saved after 5 of 10 rounds, and the next job that reaches it continues from there | COMPLETED; 12355742 (its follow-up) and 12355741 still wait for an H200: 55 other jobs wait for one in `gpu-short`, no start estimate |
| Dec 3, 02:49 | **Job 12356406** backup ended FAILED (exit 1) after 1 h 34 min | 756 files (87 MiB) copied; the one error is `calls.jsonl` of a run that was being written at that moment (rclone does not upload a file whose size changes during the copy), and Google's per-minute request limit slowed it down (rclone retried). Nothing is lost: the next backup, after the blocks finish, copies that run |
| Dec 3, 02:51–04:46 | L40S chains continued: **12358274 → 12359971 → 12362259** (shard 1), **12358275 → 12359970 → 12362260** (shard 2), now on d4042 | 112-agent runs 27/45 at 04:57 |
| Dec 3, 04:39 | **Job 12355741** (H200 chain, 112-agent + robustness lists) started on d4055 after about 4 h in the queue; model loaded in 254 s; it skips the runs the L40S finished and took the first open one (fact propagation, Modular, seed 0) | about 1–1.5 min per round on 112 agents, all replies valid; 12355742 still waits |
| Dec 3, 06:41, 07:20 | **12362920** (L40S, shard 2) and **12355741** (H200) ended with exit code 3, which Slurm shows as FAILED: some of their runs were locked because another job was working on them at that moment (`locked` in the job's summary), which is expected when the jobs meet. Both submitted their follow-ups (**12363578**, **12363545**) as designed | 12355741 finished 14 runs in its 2 h |
| Dec 3, 06:28–07:27 | **112-agent block complete**: 45/45 (L40S and H200) | — |
| Dec 3, 07:20 | **Job 12355742** (H200 chain, robustness list) started on d4055, next to 12363545 | robustness 27/60 at 07:27; four GPUs on the last 33 runs |
| Dec 3, 07:38–08:47 | Last L40S jobs: **12364294**, **12364295**, then **12364801 → 12364839** (shard 2) and **12364802** (shard 1). The chains stopped by themselves: 12364802 finished the last 2 runs and ended with "nothing left to run"; 12364839 found only runs that other jobs were writing and ended with "no progress in this job" | — |
| Dec 3, 08:41, 08:44 | H200 jobs **12363545** and **12355742** ended early (code 3: the last open runs were being written by the L40S jobs) and each submitted a follow-up (**12364855**, **12364944**), because runs were still unfinished at that moment | 11 runs each |
| Dec 3, 08:47 | **Study complete: 285/285 runs**, all completed and scientifically valid. 112-agent and robustness blocks (105 runs): valid replies per run mean 0.998, lowest 0.990; 3 messages dropped in 2 runs (`messages_dropped` in `summary.json`). GPU per block: 112 agents 36 L40S + 9 H200, robustness 19 L40S + 41 H200. **The GPU type partly lines up with topology**, because the L40S chains go topology by topology (ER first) and had done most ER, WS and BA runs before the H200 jobs started: 112 agents, H200 runs ER 0, WS 0, BA 0, Modular 3, Yeo-SBM 6 of 9; robustness ER 4, WS 5, BA 10, Modular 11, Yeo-SBM 11 of 12 (see `EXPLANATION.md` §12.4) | — |
| Dec 3, 09:00 | The two H200 follow-ups **12364855** and **12364944** cancelled by Claude while they were still pending: no runs were left, and each would have loaded the model on an H200 (about 5 min) only to skip every run | never started |
| Dec 3, 09:00 | **Job 12365083** backup of the finished study (CPU, `-t 02:00:00`); no job writes into `results/` any more, so no file changes during the copy | started 09:01 |
| Dec 3, 10:34 | Job 12365083 COMPLETED after 1 h 33 min | `rclone check`: **0 differences, 2361 matching results files** on the Drive; Google's per-minute request limit stopped the first attempt, and the second attempt succeeded. The Slurm queue is empty |
| Dec 3, 11:45 | GPU check (your approval): **12367735** (`nm-gpucheck-1`, seeds 0 and 2) and **12367736** (`nm-gpucheck-2`, seed 1), `sharing`, L40S, `-t 01:00:00`, `RESUBMIT=1`, `BATCH_SIZE=16`: the three BA runs with 10 % targeted removal, which all ran on an H200, again on an L40S. `configs/gpu_check_ba_targeted10.yaml` (same settings and experiment ids as the study) was copied into the new folder `results/gpu-check/` on Explorer, which also receives the runs (`RESULTS_DIR`), so the study results and the checkout are not touched. A dry run on the login node listed the runs; a second one was killed by the login node (code 137), which the job itself did not need | both started 11:46 on d4042 |
| Dec 3, 11:50 | Results copied to the PC (`rsync`; the first try was cut off by the login node after 137 MB and resumed); `neuromesh report` on all 285 runs → `results/report-study/`, now with the runs per GPU type and topology and, for aggregation, what each run's graph still allows (results in `EXPLANATION.md` §12.2–12.4) | — |
| Dec 3, 12:15 | GPU check done: **12367735** (28.5 min, 2 runs) and **12367736** (13.3 min, 1 run) COMPLETED; both chains ended by themselves ("nothing left to run"). The 3 runs were copied to the PC (`results/gpu-check/`) and compared with the H200 runs (`scripts/compare_runs.py`): same graph, task instance and experiment identity; in round 1 (identical prompts) 17–31 % of the replies differed, only in the wording of the messages; the runs then took different paths. Readout agents with all 7 values, H200 → L40S: 0.33 → 0.13, 0.07 → 0.13, 0.21 → 0.29 (mean 0.20 → 0.18). The GPU type adds noise like another seed, not a bias (`EXPLANATION.md` §12.4) | the queue is empty |
| Dec 3, 12:25 | Explorer checkout fast-forwarded from `bcb1f4e` to `593a8e6` (your approval; no job running; `git merge --ff-only`). The two configs copied there with `scp` (the same runs as the committed files) were first moved to `results/scp-copies-2026-12-03/`; `hpc/queue_remaining.sh` and `legacy/` (untracked, not from this work) were left as they were. A dry run with the new code lists the three check runs as completed | — |
| Dec 3, 12:25 | **Job 12368402** backup (CPU, `-t 02:00:00`): adds the GPU check runs and the updated docs to the Drive | started 12:26 |
| Dec 3, 12:40 | Job 12368402 ended FAILED after 14 min: its final check could not list one run's folder on the Drive (Google's per-minute request limit) and counted that run's 8 files as missing; the 10:34 backup had checked the same run. **Job 12368996** runs the backup once more | — |
| Dec 3, 13:20 | **Interactive dashboard** (your request): `neuromesh dashboard` (new, `src/neuromesh/viz/`) built `docs/dashboard/index.html` from the 285 runs and the GPU check: 3.3 MB, Plotly from its CDN, light and dark themes, every chart with a table view. New branch `feat/neuromesh-pipeline-and-dashboard` (the pipeline branch plus the dashboard) and a new pull request that replaces #9 | — |
| Dec 3, 13:26 | Job 12368996 backup: `rclone check` **0 differences, 2388 matching results files** (the 285 study runs and the 3 GPU check runs). The job shows FAILED only because its last step, listing what is on the Drive, got a one-off authentication error (401); a one-minute test job (**12369776**, `rclone lsd`) then listed the Drive without problems, so the login works | the queue is empty |
| Dec 3, 16:20 | **The study page rebuilt** (your request): one explainer instead of a chart dashboard, with no Plotly. The charts are SVG drawn by the page itself (`src/neuromesh/viz/story.py` builds the data, `assets/story.*` the page). It opens with a real 7-agent run of each game played round by round, then the shapes, every run, the results, the robustness runs, the statistics and the checks; `docs/dashboard/index.html` rebuilt from the 285 runs and the GPU check. All numbers checked again against the runs' own `summary.json` files | — |
| Dec 3, 20:57 | **DeepSeek-R1-Distill-Llama-8B, 15 runs** (your decision: H200 only, one seed): 28 agents, seed 0, all five shapes and all three games, the same graphs and task instances as the Qwen3-8B runs at 28 agents with seed 0. 28 agents: the smallest size at which Qwen3-8B showed the shape effects clearly, at half the cost of 56. `configs/deepseek_n028_s0.yaml` (copied to `results/deepseek-configs/` on Explorer; the checkout is not touched). Two bounded chains on `gpu-short`, 1×H200, 2 h, `BATCH_SIZE=16`, `RESUBMIT=3`: **12384787** `nm-ds-1` (8 runs) and **12384788** `nm-ds-2` (7 runs); results in `results/deepseek8/`. The first job is the pilot: its first run's valid replies and speed are checked before the chains go on | both pending; about 112 jobs wait in `gpu-short` |
| Dec 3, 22:13 | **DeepSeek pilot looks healthy.** 12384787 started at 21:58 on d4053 (H200), model loaded in 63 s. First run (fact propagation, ER): rounds 1–3 had 28, 27 and 28 of 28 replies valid; replies average about 690 tokens (5 of 84 reached the 1,280-token cap and still gave a valid answer). About 4 min per round, so about 40 min per run and about 10 H200-hours for all 15, slower than the first guess of 20–25 min. Each chain can run 4 jobs (8 h), enough for its 7–8 runs. Early comparison on the same graph: half of the codes reached the readout by round 2 for both models, but Qwen3-8B had 75 % there by round 2 and all by round 3, against 75 % at round 3 for DeepSeek. The PC-side watcher was stopped by Claude Code because the PC ran low on memory; the cluster jobs are not affected | 12384788 pending (priority) |

`setup.sbatch` was not run; `.runtime/env`, the model weights and the Hugging Face cache were not
changed. A brief Slurm configuration error on one login node made one `scancel` and one `sbatch`
fail; the queue was checked afterwards and nothing extra was submitted. Account limits found on
Dec 2: `sharing` runs at most 2 jobs at once (4 submitted); `gpu-short` and `gpu` have their own
limits (see `hpc/README.md` §12).

**Where else the study could run (checked Dec 3, 00:00).** `sharing` has many GPU types, but its
limit of 2 running jobs is taken by the two L40S chains. `gpu-short` (2 h, 2 running) and `gpu`
(8 h, 4 running) share the same nodes: 11 A100s (all busy) and 32 H200s (one free), plus V100s
and T4s. `gpu-interactive` uses those nodes too but is meant for interactive sessions, so it is
not used for batch runs. `courses-gpu` (1 day) has only P100s and V100s. V100, P100 and T4 GPUs
have no bf16 support and 12–32 GB of memory, too little for 16 replies at once at 112 agents, so
they cannot run the study model the way the L40S does. Each run records its GPU in `config.json`.

**Job 12328391 results** (Qwen3-8B, ER graph, 7 agents, 10 rounds, seed 0; `results/qwen8/`):

| Task | Status | Valid replies | Result | Baseline | Seconds per turn | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| fact propagation | completed | 70/70 | readout fidelity 1.00, no distortion, facts reached the readout in 2 rounds (fastest possible) | 1.00 | 2.9 | 107,815 |
| consensus | completed | 70/70 | agreement 0.86 (6 of 7 agents), up from 0.71 at the start; no unanimity | valid vote | 1.7 | 84,270 |
| aggregation | completed | 64/70 | all 7 values reached the readout agent (values complete 1.00) but its sum was wrong (317 instead of 262), so exact accuracy 0.00 | 1.00 | 2.7 | 101,779 |

812 messages were delivered; none were dropped or cut. The 6 invalid aggregation replies wrote the
sum as a formula (`"sum": 20+59+24+42+76`), which is not valid JSON; the retry fixed 4 of 10 such
first attempts. Prompt v4 (Dec 2) added a clearer instruction and a specific retry hint for
this; every later run, including the whole study, uses v4.

**Old prototype runs (now in `neuromesh/legacy/`):** 20 ring-prototype consensus runs from
Nov 24–Dec 1 — 19 complete with some invalid replies (Qwen3-8B 94–96 % valid, Qwen3-4B 90 %,
DeepSeek 34–59 %), 1 interrupted (cancelled job). They are not study results (the ring is not one
of the five topologies).

---

## 6. What has been run locally (PC, RTX 5060)

* **Tests:** 2,805 passed — every topology × task × size with the mock, synchronous delivery,
  privacy, JSON handling, interruptions at every point (including real kill signals), damaged
  files, N = 112.
* **Real small model** (Qwen2.5-7B already installed in Ollama; development evidence, not study
  results), used to develop the prompt before spending GPU time:

  | Folder | Prompt | Runs | What it showed |
  | --- | --- | --- | --- |
  | `results/local-dev` | v1 | 8 | agents invented fact codes ("1234, 5678, …") and they spread (ER N = 14 fidelity 0.00) |
  | `results/local-dev-uninterrupted` | v1 | 1 | a run interrupted mid-round and resumed was identical turn for turn to this uninterrupted copy |
  | `results/local-v2` | v2 | 30 | no more invented codes in round 1, but some agents sent "Passing on the facts I know." without the codes |
  | `results/local-v3` | v3 (current) | 30 | all 30 completed, 100 % valid replies (3,150 turns, 1.3 s per turn); see below |

  Prompt v3, all 5 topologies × 3 tasks at N = 7 and 14, seed 0 (one run per cell, so no
  confidence intervals — a check that everything works, not a finding):

  | Task (score) | N | ER | WS | BA | Modular | Yeo-SBM |
  | --- | --- | --- | --- | --- | --- | --- |
  | fact propagation (readout fidelity) | 7 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
  | | 14 | 1.00 | 1.00 | 0.50 | 1.00 | 1.00 |
  | consensus (agreement) | 7 | 1.00 | 0.71 | 1.00 | 0.57 | 0.57 |
  | | 14 | 1.00 | 0.71 | 0.64 | 0.64 | 0.50 |
  | aggregation (all 7 values at the readout) | 7 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
  | | 14 | 0.00 | 1.00 | 1.00 | 0.00 | 0.00 |

  The small model never got the aggregation **sum** right (exact accuracy 0.00 in all 10 cells) even
  when every value had arrived — the arithmetic failure Track C already saw in the baseline, which
  is why `values_complete` is reported separately.

---

## 7. More detail

* [`hpc/README.md`](hpc/README.md) — the full Explorer guide: every variable, one command per size,
  topology and task, job chains and the 4-job limit, monitoring, troubleshooting, merging results.
* [`docs/track_d.md`](docs/track_d.md) — runner, files, statuses, resume rules.
* [`docs/track_b.md`](docs/track_b.md) — prompts, reply rules, round engine, model settings.
* [`docs/pipeline_audit.md`](docs/pipeline_audit.md) — what existed, what was changed and why,
  known limitations and confounds.
