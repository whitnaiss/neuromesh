# Track C — Tasks & Evaluation (Yutong Dai)

Modules: `src/neuromesh/tasks/`, `src/neuromesh/evaluation/`, `src/neuromesh/baseline/`.
Tests: `tests/tasks/`, `tests/evaluation/`, `tests/baseline/`, fixtures in `tests/fixtures/transcripts/`.

## 1. Tasks

All three implement `contracts.Task` and are looked up with `neuromesh.tasks.get_task(name)`.
Instances are deterministic in `(task, seed, graph topology, n, graph seed)`. All content is
invented, so the model cannot answer from memory and every answer has an exact key.

| Task | Round-0 input | Agent `state` the engine must log | Readout |
| --- | --- | --- | --- |
| `fact_propagation` | Visual agents get 5 fictional facts, e.g. *"The access code of Project Kesoth-17 is 4821."* | `{"facts": {"F1": "4821", ...}}` | Frontoparietal agents |
| `consensus` | Every agent gets a private vote 0/1 (never unanimous at start) | `{"vote": 0}` | all agents |
| `aggregation` | Every agent of network *k* sees that network's secret integer (10–99, distinct) | `{"values": {"visual": 12, ...}, "sum": 345}` | Frontoparietal agents |

`TaskInstance.private_info` holds the round-0 text for each agent; `initial_state` the matching
state; `ground_truth` the answer key (plus `hop_distance` from the nearest Visual agent for fact
propagation, and `networks_present` for aggregation after node removal).

**Notes for Track B (prompts).** The state keys above are the whole interface: the scorer reads
only `CallRecord.state` (per round) and `RunResult.final_answers`. Values may be ints or numeric
strings. A call with `parse_ok = False` counts as an empty state.

## 2. Scores (`Task.score`, one dict per run)

* **Fact Propagation** — `readout_fidelity` (mean fraction of the 5 codes a readout agent holds
  exactly), `network_fidelity` (all agents), `readout_complete`, `distortion_rate` (wrong codes /
  reported codes), `propagation_delay_t50` (first round at which mean readout fidelity ≥ 0.5;
  censored at rounds + 1, with `t50_reached`), `fidelity_hop_<d>` and `fidelity_hop_slope`.
* **Consensus** — `agreement_ratio` (largest vote bloc / all agents; missing or invalid votes count
  as disagreeing), `consensus_reached`, `valid_vote_rate`, `convergence_round` (first unanimous
  round, censored), `initial_majority_share`.
* **Aggregation** — `exact_accuracy` (all 7 values and the sum right), `partial_accuracy` (fraction
  of the 7 values right), `values_complete` (all 7 values right, sum ignored: separates
  integration from arithmetic), `sum_accuracy`, `max_recoverable` (networks with a surviving agent / 7).

## 3. Evaluation (`neuromesh.evaluation`)

* `compute_metrics(runs, calls)` — one row per run. Task scores come from `Task.score` (one
  definition for tests and experiments); cost metrics come from the call log: `n_calls`,
  `prompt_tokens`, `completion_tokens`, `total_tokens`, `tokens_per_agent`, `max_context_tokens`
  (largest prompt of any call), `parse_error_rate`, `retries`, `wall_clock_s`.
* **Log format needed from the runner (Track D):** `runs` = the `RunResult` fields except `calls`,
  **plus an `instance` column holding the `TaskInstance` JSON** (it carries the answer key);
  `calls` = the `CallRecord` fields. `to_frames()` produces exactly this format.
* `summarize()` — mean, 95% t-interval, sd and count per condition (long table).
* `covariate_regression()` — OLS with HC1 robust SEs of a score on log2(N), topology dummies (ER
  reference) and Track A's structural covariates; constant/collinear columns are dropped and listed.
* `plots` — metric vs N per topology with CIs, fidelity vs hop distance, baseline vs network bars.
* `reference.run_reference()` — rule-based agents (no LLM) that follow the same synchronous protocol
  and log in the real format; used to validate the pipeline and as a communication-limited reference.
* `python -m neuromesh.evaluation.pilot --out results/pilot_reference` — runs the whole pipeline
  on all 25 graph conditions x 3 tasks x 5 seeds, ideal and 5%-noise relays (750 runs, ~15 s).

## 4. Single-agent baseline (`neuromesh.baseline`)

`run_baseline(instance, llm)` sends one prompt containing all task information to the same model
and scores the reply with `Task.score_baseline`. It never raises on a bad reply: transport errors
and unparseable answers are scored as failures and logged. Command line:

```bash
python -m neuromesh.baseline --base-url http://localhost:11434 --ollama --model qwen3:8b \
    --seeds 0 1 2 3 4 --n 14 --out results/baseline_n14
```

`--ollama` uses Ollama's native `/api/chat` with thinking disabled (Qwen3's OpenAI-compatible
route ignores `/no_think` and can spend the whole token budget on hidden reasoning). Without it,
any OpenAI-compatible endpoint works (vLLM, hosted APIs). The stand-in HTTP client in
`baseline/http_client.py` should be replaced by Track B's client once it lands.

**On Explorer, same model as the network runs.** `--local qwen8` loads Track D's in-process
`LocalLLM` from `hpc/model_pipeline.py` (Qwen3 thinking off, greedy decoding), so baseline and
network share model, chat template and decoding settings. Run it inside a GPU allocation, with the
package installed in the `hpc` environment (`pip install -e .` from the repository root):

```bash
srun -p sharing --gres=gpu:l40s:1 --mem=16G -t 00:30:00 \
    hpc/.runtime/env/bin/python -m neuromesh.baseline --local qwen8 --hpc-dir hpc \
    --seeds 0 1 2 3 4 --n 14 --out results/baseline_explorer
```

**Aggregation difficulty.** `--agg-low/--agg-high` set the range of the secret values (default
10–99). The first baseline showed recall is easy and the sum is the failure mode (sum correct
5/10, values correct 9/10), so the headline aggregation metric is `values_complete`; rerunning
with `--agg-low 100 --agg-high 999` measures how much harder 3-digit sums are.

## 5. Core analysis for the final report (`neuromesh.evaluation.analysis`)

One command turns the study into every table and figure Track C owns. The usual input is the
`metrics.csv` that `neuromesh report` writes (one row per run, with scores, costs, structure,
GPU and the runner's single-agent baseline for the same instance):

```bash
neuromesh report results/ --out results/report
python -m neuromesh.evaluation.analysis --metrics results/report/metrics.csv \
    --where model=qwen8 --where prompt_version=nm-prompt-v4 --out results/analysis
```

`--runs/--calls` reads the logs instead, and `--baseline FILE ...` uses separate baseline runs
(section 4) in place of the runner's `baseline_*` columns. `--where COLUMN=VALUE` (repeatable)
keeps one model or prompt version, so pilot runs of another model never mix in.

What it does:

* Keeps intact graphs only; node removal is Track A's robustness analysis.
* Attaches Track A's structural covariates (regenerating a run's graph only when the table
  lacks them), writes `summary.csv` (mean, 95% t-interval, sd, runs per task x topology x N).
* Fits two OLS models with HC1 standard errors for each headline metric over N >= 14:
  topology only (`log2(N)` + topology, ER as reference) and with the covariates (average
  shortest path length, average clustering, largest degree, mean input-to-readout distance).
  An effect that survives the second model is not explained by those four properties alone.
  Constant outcomes are reported as such, not fitted.
* Draws the figures as 300-dpi PNG + vector PDF, sized for a report column.

| File | Content |
| --- | --- |
| `fig1_scaling` | 2 x 2: rounds until half the facts arrive, final agreement, all seven values correct, sum correct, vs N per topology; single-agent baseline per N dashed |
| `fig2_topology_effects` | each topology's difference from ER with 95% CIs, topology-only (filled) and with covariates (hollow) |
| `fig3_cost` | total tokens, max per-agent context, wall-clock time vs N (log scale) |
| `fig4_baseline_vs_network` | proportion metrics at the largest N, networks (95% CI) vs one agent |
| `figS_fidelity_vs_hop` | fact fidelity vs hop distance; only drawn when fidelity varies |

Headline metrics: `readout_fidelity`, `propagation_delay_t50`, `agreement_ratio`,
`values_complete`, `sum_accuracy`. Fact fidelity reaches 1.0 in almost every Qwen3-8B run, so
the speed (`propagation_delay_t50`) is what separates the shapes; aggregation is split into
whether the values arrive (`values_complete`) and whether the model adds them up
(`sum_accuracy`). `analysis_summary.md` collects every number the report quotes.

Wall-clock time depends on the GPU each run got (L40S or H200), which partly lines up with
topology in the 112-agent block; read `fig3_cost` time panels with that in mind (tokens do not
depend on the GPU).

## 6. Scoring the Explorer prototype (`neuromesh.evaluation.prototype`)

Track D's `hpc/prototype_network.py` writes one folder per job (`config.json`, `calls.jsonl`,
`rounds.jsonl`, `summary.json`). The adapter converts it to `RunResult`/`TaskInstance` and scores
it with the same Consensus scorer and cost metrics as the main pipeline:

```bash
python -m neuromesh.evaluation.prototype hpc/results/* --out results/prototype_scores.csv
```

As in the prototype, an agent whose reply fails to parse keeps its previous vote; the failure is
counted in `parse_error_rate`. A test runs the prototype in mock mode and checks that our
agreement equals the prototype's own `summary.json`.

## 7. Tests and coverage

Track C tests: `tests/tasks/`, `tests/baseline/`, `tests/evaluation/`, with hand-built fixtures in
`tests/fixtures/transcripts/` and `tests/fixtures/prototype/`. Line coverage of `tasks/`,
`baseline/` and `evaluation/` is 98% (1,496 of 1,522 executable lines, Dec 3, after merging the full pipeline).
