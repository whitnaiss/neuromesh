# Pipeline audit (Dec 2, 2026)

Audit of the repository at `main` @ `bfc9429` before the end-to-end pipeline was built on
branch `feat/complete-neuromesh-pipeline`. It records what existed, what was missing, where the
submitted documents and the code disagree, and the decisions taken. Section 6 is updated with
what was finally implemented.

## 1. What existed

| Module | State at audit | Kind | Decision |
| --- | --- | --- | --- |
| `contracts.py` | Shared pydantic types, frozen v1.0 | interface | **Keep unchanged.** Extra log fields live in the runner's own records; `CallRecord`/`RunResult` are still produced for scoring. |
| `graphs/` (Track A) | 5 generators, balanced roles, removal, metrics; ~2,300 tests | graph-only, complete | **Keep unchanged.** Called only through `generate_graph`, `assign_roles`, `remove_nodes`. |
| `tasks/` (Track C) | 3 tasks, deterministic instances, answer keys, scorers | complete | **Keep unchanged.** The engine writes exactly the state keys the scorers read. |
| `evaluation/` (Track C) | `compute_metrics`, stats, plots, rule-based reference agents, pilot | complete (reference agents only) | **Keep.** Runner output is converted to the existing `runs`/`calls` frame format. |
| `baseline/` (Track C) | `run_baseline` + stdlib HTTP clients | complete | **Keep unchanged.** The runner calls `run_baseline` with the same client and decoding profile as the network. |
| `llm/` (Track B) | Placeholder mock returning empty turns | mock-only stub | **Replace/extend:** rule-based protocol mock, fault injection, Ollama client, adapter for the Explorer `LocalLLM`, model profiles. |
| `agents/` (Track B) | `run_network` raises `NotImplementedError` | missing | **Implement:** prompts, reply validation, synchronous round engine. |
| `runner/` (Track D) | YAML config loader, `--dry-run` only | missing | **Implement:** experiment identity, storage, resume, locking, deadlines, manifests, status/report CLI. |
| `hpc/run.sbatch` | L40S launcher; must be submitted from `hpc/`; `SCRIPT` default = prototype | working (inference-only) | **Extend, backward compatible:** `TASK`/`TOPOLOGY` select the scientific runner; old behaviour unchanged otherwise. |
| `hpc/model_pipeline.py` | `LocalLLM` (transformers, in-process) | working on Explorer | **Keep standalone**, add only optional, backward-compatible features (model-dir override, finish reason, seeds). |
| `hpc/prototype_network.py` | 7-agent ring consensus prototype | legacy smoke test | **Keep as legacy**; not one of the five scientific topologies. |
| `hpc/example_agents.py` | two-agent demo | teaching example | Keep. |
| `hpc/setup.sbatch` | environment + model download | setup | Keep, **never run** during this work. |

Test suite at audit: **2,559 passed, 4 skipped**, `ruff` clean (local `.venv` on top of the `ml`
Conda env).

## 2. Mismatches between submitted documents and the code

1. **Round engine and role prompts.** The progress report says the JSON protocol and seven role
   prompts "are written"; neither was in the repository (`agents/` was a stub). The only real
   protocol was the ring prototype in `hpc/prototype_network.py`, which this work generalises.
2. **Model server.** The progress report describes a FastAPI server with API keys. The repository
   has no server; Explorer inference is in-process (`hpc/model_pipeline.py`). The pipeline keeps the
   in-process design (no web service needed).
3. **Log format.** Documents plan Parquet logs. The Explorer environment created by
   `setup.sbatch` has no `pandas`/`pyarrow`, so experiments write JSON/JSONL
   (`config.json`, `calls.jsonl`, `rounds.jsonl`, `checkpoint.json`, `summary.json`, `run.log`).
   Tables in the `to_frames` format are built afterwards by `neuromesh report`.
4. **Python dependencies on Explorer.** `setup.sbatch` installs only torch/transformers and
   friends. The `neuromesh` package also needs `pydantic` (and `networkx`, `numpy`, `pyyaml`,
   which arrive as torch/transformers dependencies). This must be checked on Explorer, not assumed.
5. **Reference-agent round semantics.** The Track C reference agents read their neighbours'
   *initial* state in round 1, so information can travel R hops in R rounds. LLM agents can only
   read messages sent in the previous round, so round 1 has an empty inbox and information travels
   at most **R − 1 hops** in R rounds (as in the ring prototype). The exact communication-limited
   bound for an R-round LLM run is therefore `run_reference(rounds=R-1)`. The engine test suite
   proves this equivalence; the pilot's "10 rounds suffice" statement used R-hop reach.
6. **Consensus "correctness".** The task contract scores agreement (largest bloc, unanimity,
   convergence round); there is no correct value for the network task. Only the baseline reports
   whether the initial majority was chosen. Scoring is unchanged.
7. **Seeds and study size.** Proposal: 5 seeds everywhere; core sweep: 3 seeds. Final Qwen3-8B
   design (Dec 2, team decision, to fit the GPU time): seeds 0–2 only (the team's risk plan drops
   extra seeds before sizes) and robustness at 10 % and 30 % removal only, random and targeted;
   the intact N = 112 runs are the 0 % point. `core.yaml` 180 + `n112_s012.yaml` 45 +
   `robustness_s012.yaml` 60 = 285 runs. The full-design manifests (`full.yaml`, `robustness.yaml`)
   are unchanged; the reduced blocks are exact subsets of them.

## 3. Known confounds (recorded, not changed)

* Role placement differs by family: randomised per seed for `er`/`ws`/`ba`, fixed by block
  structure for `modular`/`yeo_sbm` (see `graphs/roles.py`). Cross-family comparisons are confounded.
* N = 7 is a boundary case (one agent per network); topology comparisons start at N = 14.
* ER is sampled from the connected ensemble (rejection sampling).
* Hub load: BA hubs reach degree 29 at N = 112, so hub prompts and replies are far longer than
  average. Measured as `max_context_tokens`.
* Graph generation for ER/WS/BA uses NetworkX's random generators, so graphs are reproducible per
  NetworkX version. Each run stores its graph and a fingerprint; `neuromesh check-env` compares
  regenerated graphs with the committed fixtures.

## 4. Protocol decisions taken (flagged, configurable)

* **Reply schema** `{"messages": {...}, "state": {...}}` as in the progress report. Messages to
  non-neighbours are dropped and logged; messages over 80 words are truncated to 80 and logged.
* **Broadcast key.** `"all"` sends one text to every neighbour (a per-neighbour key overrides it).
  Without it a degree-29 hub must write 29 messages per round, which exceeds any reasonable token
  budget and would make BA fail for formatting reasons. Disable with `allow_broadcast: false`.
* **Invalid replies.** No messages are delivered. For scoring, the call counts as an empty state
  (Track C contract) and the final answer is the last round's validated state. For the agent's own
  next prompt, its last valid state is carried forward (as in the prototype).
* **One retry** for invalid output (as planned in the proposal), with a short correction note.
  All attempts, raw outputs and tokens are logged.
* **History:** the last 3 rounds of exchange are visible (2 previous rounds + the current one),
  as chat turns, following the prototype. Previous replies appear as validated JSON (never raw
  reasoning).
* **Transport failures** (server down, timeouts) are not recorded as model answers: the run stops
  and resumes later without having logged them.

## 5. Environments found

* **Local PC:** RTX 5060 Laptop (8 GB, sm_120), 14 GiB RAM, Conda env `ml` with Python 3.12,
  torch 2.14.1+cu130 (CUDA works), numpy/pandas/scipy/networkx/matplotlib; no transformers,
  pydantic, pytest or ruff. No Ollama install on `PATH` and no Hugging Face cache. An existing
  portable Ollama v0.40.17 with `qwen2.5:7b` (Q4_K_M, 4.7 GB) was found in another project and is
  used read-only. Project dev env: `.venv` created with `--system-site-packages` on top of `ml`
  (README setup), so `ml` itself is unchanged.
* **Explorer** (inspected Dec 2, read-only first): live checkout `neuromesh` on `main` @ `bfc9429`
  with weights for `qwen8`, `qwen4`, `deepseek8`, `moonlight16`; env `hpc/.runtime/env` = Python
  3.10.22, torch 2.6.0+cu118, transformers 4.57.6, accelerate 1.15.0, networkx 3.4.2, numpy 2.2.6,
  PyYAML, typing-extensions 4.16.0 — **no pydantic** (needed by `contracts.py`), no pandas/scipy/
  matplotlib (only needed by reports). `/courses` is persistent VAST NFS storage. Partition
  `sharing` (1 h max) has L40S nodes; the account had no jobs queued.
  Changes made there, with the user's approval: the branch was checked out in `neuromesh` (only
  tracked code files change); pydantic and three helpers were installed by a CPU job
  (`setup_runner.sbatch`) into `hpc/.runtime/pydeps`, leaving `env` untouched; the 20 legacy
  prototype result folders and 29 old Slurm logs were **moved** (not deleted) to `neuromesh/legacy/`
  with a classification README. `check-env` there: 25/25 graphs identical to the committed fixtures.
* **Legacy Explorer results** (ring-4 prototype, consensus only, read from a copy): 19 complete runs
  with some invalid replies (Qwen3-8B 94–96 % valid, ~3 s per call; Qwen3-4B 90 %; DeepSeek 34–59 %)
  and 1 interrupted run (cancelled job, no `summary.json`). All Qwen3-8B N = 7 runs ended at the
  prototype's initial 4–3 split (agreement 0.571). Not study results: the ring is not one of the five
  topologies and the prompt/protocol differ.

## 6. Outcome (Dec 2)

* Implemented: `agents/` (prompts v4, reply protocol, synchronous engine), `llm/` (rule-based
  mock, fault injection, Ollama, Explorer `LocalLLM` adapter, model profiles), `runner/` (identity,
  storage, resume, locks, deadlines, manifests, status, report, check-env), `hpc/run.sbatch`
  (backward compatible), `hpc/setup_runner.sbatch`, `hpc/submit_chain.sh`, `hpc/nm`, docs.
  Retained unchanged: `contracts.py`, `graphs/`, `tasks/`, `evaluation/`, `baseline/`,
  `setup.sbatch`, `prototype_network.py`, `example_agents.py`. Extended compatibly:
  `model_pipeline.py`. Two tests of other tracks were updated because they asserted the old
  stubs (`tests/integration` expected `NotImplementedError`; `tests/baseline` used the empty
  placeholder mock).
* Prompt development on a local model found two prompt-induced failures before any GPU time was
  spent (v1: invented fact codes; v2: messages without content); v3 fixed both (§ track_b.md).
* Explorer validation: one Qwen3-8B job (12328391), all three tasks at N = 7 completed with
  97 % valid turns; results and remaining gaps in `hpc/README.md` §12.
* Aggregation replies that wrote the sum as an arithmetic expression (invalid JSON) were fixed by
  prompt v4 (one plain integer, and a retry hint that names the problem); Explorer timing test:
  628/630 valid turns one at a time, 629/630 batched. v4 is frozen for the study.
* Qwen3-8B study started on Dec 2 (285 runs, item 7 above; `hpc/README.md` §12b).
