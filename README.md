# NeuroMesh

**Brain-Inspired Multi-Agent Networks: Effects of Scale and Topology on Collective Information Processing**

CS 5130 (Applied Programming & Data Processing for AI), Fall 2026 · Team NeuroMesh:
Mihir Mathur, Yutong Dai, Armman Jhamb, Andrew Blaze Pitta

We study how agent population size (7 → 112) and network topology (ER, Watts–Strogatz,
Barabási–Albert, modular, Yeo-based SBM) affect information propagation, consensus,
cross-network integration, robustness and cost in networks of open-source LLM agents whose
roles follow the Yeo 7-network brain parcellation.

> **Status (Dec 4):** the full pipeline is implemented and tested: graphs, roles and node removal
> (Track A); tasks, the single-agent baseline, evaluation and the report analysis (Track C); the
> synchronous round engine and model backends (Track B); and the resumable experiment runner with
> Explorer job scripts (Track D). `hpc/` also holds a standalone neighbour-only consensus prototype
> on Qwen3-8B. The Qwen3-8B study (285 runs) is complete.
> **DeepSeek-R1-Distill-Llama-8B** (exploratory): 17 runs on the same graphs, 15 at 28 agents and 2 at
> 112 agents: [`docs/deepseek_28.md`](docs/deepseek_28.md). **Final report:**
> [`final_report_docs/main.pdf`](final_report_docs/main.pdf).
> **Demo:** [`index.html`](index.html) (served by GitHub Pages from the repository root) replays recorded
> runs of Qwen3-8B and DeepSeek-R1-Distill-Llama-8B with 28 and 112 agents round by round, and compares the
> two models' last rounds. Its data comes from the local results: `python scripts/build_site.py`.
> **New here? Read [`EXPLANATION.md`](EXPLANATION.md)** (the project as a story); then
> [`DOCUMENTATION.md`](DOCUMENTATION.md) (how the commands work, what has been run); full Explorer
> guide: [`hpc/README.md`](hpc/README.md). What was changed and why:
> [`docs/pipeline_audit.md`](docs/pipeline_audit.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest            # smoke tests
ruff check .      # lint
neuromesh run configs/pilot.yaml --dry-run
```

## Usage

**Experiments** (any task × topology × size × seed; resumable; one folder per experiment in
`results/<model>/<id>/`):

```bash
neuromesh run-one --model mock --task consensus --topology ws --n 14 --seed 0   # no GPU
neuromesh run configs/mock_matrix.yaml                                         # all 75 conditions, mock
neuromesh status results/                                                      # what is done, valid?
neuromesh report results/ --out results/report                                 # tables and figures
neuromesh dashboard results/ --out docs/dashboard/index.html                   # the study page: one interactive HTML file
# on Explorer (from hpc/):
MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=7 ROUNDS=10 SEED=0 sbatch run.sbatch
```

**Study page** (Qwen3-8B, 285 runs): [docs/dashboard/index.html](docs/dashboard/index.html), one
interactive page that explains the experiment with a real run played round by round, then shows the
five network shapes, every run and every result. Download it and open it in a browser; it works
offline.

Engine and protocol: [docs/track_b.md](docs/track_b.md). Runner, storage, statuses and resume:
[docs/track_d.md](docs/track_d.md).

**Tasks and evaluation without an LLM.** Build a graph, make a task instance, run the rule-based
reference agents and score the run from its logs:

```python
from neuromesh.graphs import generate_graph, assign_roles
from neuromesh.tasks import get_task
from neuromesh.evaluation import compute_metrics, to_frames
from neuromesh.evaluation.reference import run_reference

graph = assign_roles(generate_graph("ws", 28, seed=0), seed=0)
task = get_task("aggregation")              # or "fact_propagation", "consensus"
instance = task.make_instance(graph, seed=0)
result = run_reference(graph, instance)     # rule-based agents, no LLM
runs, calls = to_frames([(result, instance)])
print(compute_metrics(runs, calls)[["topology", "n", "exact_accuracy", "total_tokens"]])
```

**Single-agent baseline** against any OpenAI-compatible endpoint, or Ollama with thinking disabled:

```bash
python -m neuromesh.baseline --base-url http://localhost:11434 --ollama --model qwen3:8b \
    --seeds 0 1 2 3 4 --n 14 --out results/baseline_n14
```

**Evaluation pilot** (750 reference-agent runs on all 25 graph conditions; metrics, 95% CIs,
covariate regression and figures in about 15 s):

```bash
python -m neuromesh.evaluation.pilot --out results/pilot_reference
```

**Core analysis** for the report (Track C): summary tables with 95% CIs, topology-only and
covariate regressions, and four figures as 300-dpi PNG + PDF, from the `metrics.csv` that
`neuromesh report` writes (the single-agent baseline comes from the same runs):

```bash
neuromesh report results/ --out results/report
python -m neuromesh.evaluation.analysis --metrics results/report/metrics.csv \
    --where model=qwen8 --out results/analysis
```

It writes `fig1_scaling` (propagation delay, agreement, all seven values, sum correct vs N),
`fig2_topology_effects` (each shape's difference from ER, with and without structural
covariates), `fig3_cost` and `fig4_baseline_vs_network`, plus `analysis_summary.md` with every
number the report quotes. Logs can also be read directly (`--runs ... --calls ...`), and the
Explorer prototype is scored with `python -m neuromesh.evaluation.prototype hpc/results/*`.

Task definitions, agent state fields, metrics and the log format are in [docs/track_c.md](docs/track_c.md).

## Repository layout and owners

| Path | What | Owner |
| --- | --- | --- |
| `src/neuromesh/contracts.py` | Shared types and interfaces (frozen Nov 1) | Andrew (D), all four approve changes |
| `src/neuromesh/graphs/`, `data/` | Topologies, roles, node removal, structural metrics | Mihir (A) |
| `src/neuromesh/llm/`, `src/neuromesh/agents/` | LLM clients, prompts, message protocol, round engine | Armman (B) |
| `src/neuromesh/tasks/`, `evaluation/`, `baseline/` | Tasks, scoring, metrics, figures, single-agent baseline | Yutong (C) |
| `src/neuromesh/runner/`, `configs/`, `scripts/` | Config, experiment runner, storage, CLI, job scripts | Andrew (D) |
| `tests/<module>/` | Unit tests, owned with their module | each track |
| `tests/integration/` | End-to-end mock test | Mihir (A) |
| `tests/fixtures/` | Shared stubs: graphs (A), llm (B), transcripts (C), logs (D) | per subfolder |

Track docs: [A](docs/track_a.md) · [B](docs/track_b.md) · [C](docs/track_c.md) · [D](docs/track_d.md) ·
[LLM endpoint contract](docs/llm_endpoint.md)

## Key settings

- Mean degree 4 at every scale; N = 7 is a boundary case (topology comparisons from N = 14)
- 10 synchronous rounds, 3-round history, 5 seeds (3 for the core sweep)
- Outputs go to `results/` (git-ignored) as JSON/JSONL per experiment; `neuromesh report` builds
  the tables (CSV/JSONL in the Track C `runs`/`calls` format)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
