# DeepSeek-R1-Distill-Llama-8B at 28 and 112 agents (exploratory experiment)

An exploratory experiment with a reasoning model of the same size as Qwen3-8B, run on the same graphs,
roles and task instances (seed 0; 15 runs at 28 agents on Dec 3–5, 2026, and two at 112 agents on
Dec 7–8). The final report ([`final_report_docs/main.pdf`](../final_report_docs/main.pdf),
Section 3.4) presents it as preliminary single runs. The main study is the 285 Qwen3-8B runs.

## What was run

| | |
| --- | --- |
| Model | DeepSeek-R1-Distill-Llama-8B, profile `deepseek8` (`src/neuromesh/llm/profiles.py`). It writes out its reasoning before the answer, with up to 1,280 tokens per reply plus an answer budget of 384, and samples at temperature 0.6 and top_p 0.95, as recommended for the model. Qwen3-8B in the main study answers greedily |
| Runs | 28 agents, seed 0, five shapes × three games = 15 runs, 10 rounds, mean degree 4, 3-round history. The graphs, roles and task instances are the same as in the Qwen3-8B runs at 28 agents with seed 0, so the two models can be compared run by run |
| Config | `configs/deepseek_n028_s0.yaml`. On Explorer it was used from `results/deepseek-configs/`, because the checkout there (593a8e6) predates it |
| Jobs | `gpu-short`, 1×H200, `BATCH_SIZE=16`, two bounded chains (`RESUBMIT=3`). Jobs 12384787 (Dec 3, 21:58–23:53), 12384788 (Dec 4, 12:53–14:50), 12389003 (Dec 4, 20:50–22:33) and 12404673 (Dec 5, 00:54–01:41); 6.4 H200-hours in total. Both chains ended by themselves ("nothing left to run") |
| Validity | All 15 runs completed and scientifically valid. Valid replies: 97.9–100 % per run, mean 99.5 % |
| Time and tokens | 12–44 min per run on an H200. Qwen3-8B took 3–8 min for the same runs on an L40S, which in the main study was about 2.4 times slower than an H200. DeepSeek averaged 683 output tokens per call, against 89 for Qwen3-8B; 8.7 M tokens in total, against 6.3 M |
| Results | Explorer `results/deepseek8/`; Drive `neuromesh/explorer/results/deepseek8/` (backed up Dec 7, job 12473200, 0 differences). Tables and figures from `neuromesh report` (`metrics.csv`, `summary.csv`, `report.md`, `fig_*`), with this write-up, in Drive `neuromesh/explorer/results/report-deepseek/` (rebuilt on Dec 8 with all 17 runs) |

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

## 112 agents: two more runs

Added on Dec 8: Yeo-SBM, seed 0, consensus and aggregation. The question was whether DeepSeek's
aggregation result holds at four times the size, and what size does to its consensus. Yeo-SBM
because it is the brain-based shape. The graph, roles and task instances are those of the
Qwen3-8B runs at 112 agents with seed 0; profile and settings are as at 28 agents.

| | |
| --- | --- |
| Config | `configs/deepseek_n112_s0.yaml`; on Explorer it was used from `results/deepseek-configs/` |
| Jobs | `gpu-short`, 1×H200, `BATCH_SIZE=16`, two bounded chains (`RESUBMIT=2`): 12483381 (consensus, Dec 7, 22:24–23:25) and 12483382 (aggregation, Dec 8, 00:09–01:37); 2.5 H200-hours. Both chains ended by themselves |
| Validity | Both completed and scientifically valid. Valid replies: 99.8 % (consensus) and 98.9 % (aggregation) |
| Time and tokens | 59 and 86 min of model time. Qwen3-8B's seed-0 runs at 112 agents also ran on an H200 and took 7 and 12 min, so DeepSeek took 7–9 times as long on the same GPU. 592 and 806 output tokens per call, against 65 and 115 |

Q = Qwen3-8B, D = DeepSeek; both on the same graph with seed 0. Qwen3-8B's seeds 1 and 2 are
other graphs and are given for context only.

**Consensus.** The share of agents holding the majority vote at the end. At the start it is 0.57
(28 agents) and 0.58 (112 agents) for both models. No run ended unanimous.

| Agents | Agreement (Q / D) | Q, seeds 1 and 2 |
| --- | --- | --- |
| 28 | 0.86 / 0.50 | 0.64, 0.79 |
| 112 | 0.62 / 0.90 | 0.53, 0.60 |

**Aggregation.** The share of the readout agents (4 at 28 agents, 16 at 112) with all 7 values,
with the right sum, and with both. Qwen3-8B's seeds 1 and 2 at 112 agents: all 7 values 0.94 and
sum right 0.00 in both.

| Agents | All 7 values (Q / D) | Sum right (Q / D) | Both (Q / D) |
| --- | --- | --- | --- |
| 28 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| 112 | 0.94 / 0.88 | 0.13 / 0.94 | 0.13 / 0.88 |

* Again one run per condition, one seed, no statistical test, and DeepSeek samples.
* **Aggregation.** The contrast holds at 112 agents: 15 of DeepSeek's 16 readout agents get the
  sum right, against 2 of 16 for Qwen3-8B on the same graph and none in its other two seeds.
  Collecting the values works for both models (14 and 15 of 16 hold all 7), so the difference is
  again the arithmetic.
* **Consensus** moves the other way from Qwen3-8B on this graph: DeepSeek's agreement is higher at
  112 agents than at 28 (0.90 against 0.50), while Qwen3-8B's is lower (0.62 against 0.86). With
  one run per size and sampled replies this can be partly chance; it would take more seeds to say
  more.

## Reproducing

```bash
cd hpc
RESUBMIT=3 MAX_JOBS=8 MODEL=deepseek8 BATCH_SIZE=16 SHARD=1/2 CONFIG=../configs/deepseek_n028_s0.yaml \
  ./submit_chain.sh -p gpu-short --gres=gpu:h200:1 -t 02:00:00 -J nm-ds-1       # 28 agents; and SHARD=2/2
RESUBMIT=2 MAX_JOBS=4 MODEL=deepseek8 BATCH_SIZE=16 SHARD=1/2 CONFIG=../configs/deepseek_n112_s0.yaml \
  ./submit_chain.sh -p gpu-short --gres=gpu:h200:1 -t 02:00:00 -J nm-ds112-1    # 112 agents; and SHARD=2/2
cd .. && neuromesh report results/deepseek8 --out results/report-deepseek      # tables and figures (rebuilt Dec 8)
```

The numbers above come from each run's `summary.json` (`scores`, `validity`, `costs`, `timing`);
the Qwen3-8B values are from the matching runs in `results/qwen8/`. `neuromesh report` gives the
same numbers. Its `regression_*.txt` fits nothing (one run per condition), and its note on greedy
decoding holds for Qwen3-8B only, since DeepSeek samples. It counts 5.6 H200-hours of model time
inside the 15 runs at 28 agents and 2.4 inside the two at 112; the 6.4 and 2.5 hours above are the
jobs' wall time, which also counts each job's start-up, such as loading the model.
