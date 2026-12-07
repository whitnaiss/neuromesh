# DeepSeek-R1-Distill-Llama-8B at 28 agents (side experiment)

A side experiment we ran out of interest. It is **not part of the main study or the final report**
and lives on this branch only (Dec 7, 2026). The main study is the 285 Qwen3-8B runs on `main`.

## What was run

| | |
| --- | --- |
| Model | DeepSeek-R1-Distill-Llama-8B, profile `deepseek8` (`src/neuromesh/llm/profiles.py`). It writes out its reasoning before the answer, with up to 1,280 tokens per reply plus an answer budget of 384, and samples at temperature 0.6 and top_p 0.95, as recommended for the model. Qwen3-8B in the main study answers greedily |
| Runs | 28 agents, seed 0, five shapes × three games = 15 runs, 10 rounds, mean degree 4, 3-round history. The graphs, roles and task instances are the same as in the Qwen3-8B runs at 28 agents with seed 0, so the two models can be compared run by run |
| Config | `configs/deepseek_n028_s0.yaml`. On Explorer it was used from `results/deepseek-configs/`, because the checkout there (593a8e6) predates it |
| Jobs | `gpu-short`, 1×H200, `BATCH_SIZE=16`, two bounded chains (`RESUBMIT=3`). Jobs 12384787 (Dec 3, 21:58–23:53), 12384788 (Dec 4, 12:53–14:50), 12389003 (Dec 4, 20:50–22:33) and 12404673 (Dec 5, 00:54–01:41); 6.4 H200-hours in total. Both chains ended by themselves ("nothing left to run") |
| Validity | All 15 runs completed and scientifically valid. Valid replies: 97.9–100 % per run, mean 99.5 % |
| Time and tokens | 12–44 min per run on an H200. Qwen3-8B took 3–8 min for the same runs on an L40S, which in the main study was about 2.4 times slower than an H200. DeepSeek averaged 683 output tokens per call, against 89 for Qwen3-8B; 8.7 M tokens in total, against 6.3 M |
| Results | Explorer `results/deepseek8/`; Drive `neuromesh/explorer/results/deepseek8/` (backed up Dec 7, job 12473200, 0 differences). Tables and figures from `neuromesh report` (`metrics.csv`, `summary.csv`, `report.md`, `fig_*`), with this write-up, in Drive `neuromesh/explorer/results/report-deepseek/` |

## Results, run by run

One run per condition. Q = Qwen3-8B, D = DeepSeek; both on the same graph.

**Fact propagation.** The share of the codes the readout agents hold correctly at the end, and the
rounds until they hold half of them.

| Shape | Codes at readout (Q / D) | Rounds to half (Q / D) |
| --- | --- | --- |
| ER | 1.00 / 1.00 | 2.0 / 2.0 |
| WS | 1.00 / 1.00 | 2.0 / 2.0 |
| BA | 1.00 / 1.00 | 3.0 / 3.0 |
| Modular | 1.00 / 1.00 | 3.0 / 3.0 |
| Yeo-SBM | 1.00 / 1.00 | 3.0 / 3.0 |

**Consensus.** The share of agents holding the majority vote at the end, and whether the vote was
unanimous.

| Shape | Agreement (Q / D) | Unanimous (Q / D) |
| --- | --- | --- |
| ER | 0.86 / 1.00 | no / yes |
| WS | 0.50 / 1.00 | no / yes |
| BA | 0.68 / 1.00 | no / yes |
| Modular | 0.57 / 0.79 | no / no |
| Yeo-SBM | 0.86 / 0.50 | no / no |

**Aggregation.** The share of readout agents with all 7 values, with the right sum, and with both.

| Shape | All 7 values (Q / D) | Sum right (Q / D) | Both (Q / D) |
| --- | --- | --- | --- |
| ER | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| WS | 0.75 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| BA | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Modular | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Yeo-SBM | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |

## How to read it

* These are single runs with one seed and no statistical test. Nothing here says whether topology
  matters for DeepSeek. DeepSeek also samples where Qwen3-8B answers greedily, so a rerun with the
  same seed can come out differently.
* **Aggregation** shows the clearest contrast. DeepSeek gets the sum right at every readout agent
  in all five shapes, which Qwen3-8B never does. This fits the main study's reading that the
  bottleneck there is the model's arithmetic, not the network.
* **Consensus.** DeepSeek's vote was unanimous on ER, WS and BA, but not on Modular (0.79) or
  Yeo-SBM (0.50). Each of those is one run.
* **Fact propagation** came out the same for both models: everything arrives, after the same number
  of rounds. This is consistent with the speed being set by the graph rather than by the model.
* The reasoning costs time: 6–9 times more output per reply (7.7 on average), and runs took 2–9
  times longer (about 4 times in total), even though DeepSeek ran on the faster GPU.

## Reproducing

```bash
cd hpc && RESUBMIT=3 MAX_JOBS=8 MODEL=deepseek8 BATCH_SIZE=16 SHARD=1/2 \
  CONFIG=../configs/deepseek_n028_s0.yaml \
  ./submit_chain.sh -p gpu-short --gres=gpu:h200:1 -t 02:00:00 -J nm-ds-1     # and SHARD=2/2
neuromesh report results/deepseek8 --out results/report-deepseek             # tables and figures (built Dec 7)
```

The numbers above come from each run's `summary.json` (`scores`, `validity`, `costs`, `timing`);
the Qwen3-8B values are from the matching runs in `results/qwen8/`. `neuromesh report` gives the
same numbers. Its `regression_*.txt` fits nothing (one run per condition), and its note on greedy
decoding holds for Qwen3-8B only, since DeepSeek samples. It counts 5.6 H200-hours of model time
inside the runs; the 6.4 hours above are the jobs' wall time, which also counts each job's
start-up, such as loading the model.
