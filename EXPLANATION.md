# NeuroMesh, explained

A plain-language walk through the whole project: what question it asks, how an experiment
works from the first message to the final score, what every number means, how the commands
work, and what has been run so far. No background in networks or HPC is assumed.

---

## 0. The short version

We put many copies of an AI language model (an "LLM", like ChatGPT) into a network. Each copy
is an **agent**. An agent can only send short messages to the few agents it is connected to, its
**neighbours**. We give the group a small job, such as passing on some facts, agreeing on a vote,
or adding up numbers that are scattered around, and we watch whether it succeeds.

Then we change two things and see what happens:

* **how many agents there are** (7, 14, 28, 56 or 112), and
* **how they are connected** (five different network shapes).

We also count **how much it costs** (how much text the model had to read and write, and how
long it took), and we compare the group with **one single agent** that gets all the information
at once.

The agents get roles named after the seven big networks of the human brain. That is why the
project is called "brain-inspired" (NeuroMesh).

---

## 1. The question

Most systems where several AI agents work together use just a handful of agents, and every agent
reads every other agent's messages. That does not scale. With 100 agents, everyone reading
everyone means each agent would read 99 messages every round. In a big group, each agent can
only realistically talk to a few others.

As soon as that is true, **the wiring matters**. Who is connected to whom decides how fast
information spreads, whether it gets distorted on the way, and whether some agents get
overloaded. So the research question is:

> **How do the number of agents and the shape of their network affect how well a group of LLM
> agents spreads information, reaches agreement and combines information — and at what cost?**

The project also asks whether adding more agents keeps helping, or whether there is a point where
more agents stop making things better.

An analogy we will keep using: picture a classroom where students may only pass notes to the
students sitting next to them. The **seating plan** is the network. The teacher gives the class a
task and watches whether the class as a whole gets it right.

---

## 2. The agents and their brain roles

The human brain can be divided into seven large functional networks (the "Yeo 7 networks", after
the scientist who mapped them). We borrow their names and give every agent one of them as a role,
with a short duty written into its instructions:

| Role (brain network) | Duty in our experiments |
| --- | --- |
| **Visual** | Gets outside information first and relays it accurately (the *input* agents) |
| Somatomotor | Routes information: passes on what it knows clearly |
| Dorsal attention | Selects what matters: passes on what neighbours report consistently |
| Ventral attention | Verifies: watches for new or conflicting information |
| Limbic | Weighs evidence: prefers stable, well-supported decisions |
| **Frontoparietal** | Integrates everything into the final answer (the *readout* agents) |
| Default mode | Remembers: keeps useful information from earlier rounds |

Every population has exactly the same number of agents per role. With 7 agents there is one of
each, with 14 there are two of each, and so on up to 16 of each at 112. That is why all sizes are
multiples of 7.

We do **not** simulate neurons. The brain only gives us the role names and, for one of the
network shapes, the pattern of connections between the seven groups (section 3).

All agents are copies of **the same model** (for example Qwen3-8B). The only things that make
them different are their role, their position in the network, the private information they start
with, and what they hear from their neighbours.

---

## 3. The five network shapes (topologies)

A **topology** is the seating plan: which agents are connected. We use five shapes. To keep the
comparison fair, every shape has the **same average number of connections per agent: 4**. So
in every network with N agents there are exactly 2 × N links, and only the *arrangement* of the
links differs.

| Shape | Picture it as | What is special |
| --- | --- | --- |
| **ER** (Erdős–Rényi, random) | Friendships formed completely at random | No structure at all; the baseline shape |
| **WS** (Watts–Strogatz, small world) | People in a circle who know their nearest neighbours, plus a few random long-distance friends | Mostly local, so paths can be long (up to 13 steps across 112 agents) |
| **BA** (Barabási–Albert, hubs) | A social network with a few very popular "influencers" | Most agents have few links; a few hubs have many (up to 29 at N = 112) |
| **Modular** | Seven tight groups (one per brain network) with only a few links between groups | Strong clusters, weak bridges |
| **Yeo-SBM** | Like modular, but how strongly the groups connect copies **real human brain wiring** | The 7×7 connection pattern comes from public brain-scan data (Human Connectome Project via the ENIGMA toolbox) |

How the roles are placed differs between shapes. In ER, WS and BA the roles are dealt out at
random, and redrawn for every seed. In Modular and Yeo-SBM, each group *is* one brain network, so
all Visual agents sit in the Visual group, and so on. This matters when we compare results
(section 13).

Things to keep in mind about each shape:

* In **BA**, a hub with 29 neighbours has to read 29 messages every round, so its prompts get
  very long. Messages can spread quickly through hubs, but removing hubs can break the network
  apart.
* In **WS**, information may need many hops to cross the network.
* In **Modular** and **Yeo-SBM**, information has to squeeze through the few links between
  groups.

The **seed** is a number that fixes all the randomness: which links exist, which agent gets
which role, which facts and numbers appear. The same seed always gives exactly the same network
and the same task, which makes every run reproducible. Different seeds give different but
equally valid versions, so we can average over them.

---

## 4. The three games (tasks)

Every task uses **made-up content** (invented project names, random codes and numbers). The model
cannot know the answers from its training, and every answer can be checked exactly.

### 4.1 Fact propagation — the telephone game

Only the **Visual** agents get five invented facts, for example:

> *The access code of Project Vorix-67 is 2206.*
> *The budget code of Project Quenenna-88 is 8694.*

The goal is for the facts to travel through the network, unchanged, until the **Frontoparietal**
(readout) agents know all five codes. It is like the children's game of telephone: does the
message survive the trip, and how fast does it arrive?

### 4.2 Consensus — agreeing on a vote

Every agent starts with a private vote, 0 or 1. The votes are random, and they never all start the
same. The goal is for the **whole network** to end up agreeing on one value, using only
neighbour-to-neighbour messages. It does not matter whether the group picks 0 or 1. What
matters is that everyone ends up with the same vote.

### 4.3 Distributed aggregation — collecting the pieces

Each of the seven brain networks holds one secret number between 10 and 99, and only its own
agents know it. The **Frontoparietal** agents must collect **all seven numbers** and report
their **sum**. Nobody can do this alone. The pieces have to be brought together through the
network, like a group project where everyone holds one piece of the puzzle.

---

## 5. The one-agent comparison (baseline)

For every experiment we also ask **one single agent** (same model, same settings) to solve the
same task with all the information in one prompt. For example: "here are all five facts, report
the codes", or "here are all seven numbers, report them and their sum".

This tells us whether the task itself is hard, or whether the network is what makes it hard:

* single agent succeeds, network fails → the failure comes from **communication**;
* single agent fails too → the task (or the model) is the problem.

---

## 6. How one experiment plays out — a real run

Here is an actual experiment from Explorer: **Qwen3-8B, fact propagation, ER network, 7 agents,
10 rounds, seed 0.**

**Setup.** The program builds the network (7 agents, 14 links) and deals out the roles:
agent 2 is Visual (it gets the facts) and agent 4 is Frontoparietal (the readout). Agent 4
happens to be a direct neighbour of agent 2, so the facts need just **one hop**.

**The prompt.** Every round, every agent receives a prompt with:

* who it is and its role ("You are agent 4 … the Frontoparietal network … you integrate");
* the rules of the task;
* the ids of its neighbours;
* its private information (only the Visual agent has the facts);
* its current state (what it knows so far);
* the messages its neighbours sent in the previous round;
* its last two rounds of conversation, its short-term memory (3 rounds in total).

**The reply.** The agent must answer with one small structured object (JSON). This is agent 2's
real reply in round 1:

```json
{"messages": {"all": "F1=2206; F2=8694; F3=1457; F4=7405; F5=2491"},
 "state":    {"facts": {"F1": "2206", "F2": "8694", "F3": "1457", "F4": "7405", "F5": "2491"}}}
```

* `messages` is what it says and to whom. `"all"` means "send this to all my neighbours". It
  could also address one neighbour by number.
* `state` is what it currently believes. The scorer reads this.

**The post office (synchronous rounds).** No message is delivered right away. The program waits
until **all seven agents have answered round 1**, and only then hands out the messages. In
the classroom picture, everyone writes notes at the same time, the teacher collects them all, and
hands them out at the end of the round. Nobody can read a note written in the same round, so
the order in which agents are asked makes no difference.

**Round 2.** Agent 4 now finds agent 2's message in its prompt and replies:

```json
{"messages": {"all": "I have received F1=2206; F2=8694; F3=1457; F4=7405; F5=2491 from agent 2."},
 "state":    {"facts": {"F1": "2206", "F2": "8694", "F3": "1457", "F4": "7405", "F5": "2491"}}}
```

The readout agent knows all five codes after round 2, the fastest possible. Rounds 3–10 keep
going (agents keep passing things on), and at the end the final states are scored. Here readout
fidelity was **1.00**: every code arrived exactly right.

**Why 10 rounds means at most 9 hops.** In round 1 nobody has received anything yet, so the
first messages arrive in round 2. A fact can therefore travel at most one hop per round after
the first, which is 9 hops in 10 rounds.

### The referee: rules every reply must follow

The program checks every reply:

1. **Is it readable?** One JSON object with `messages` and `state`, and the state has the right
   fields (for example a vote of 0 or 1, or codes for F1–F5).
2. **Messages only to neighbours.** A message to someone who is not a neighbour is dropped (and
   counted).
3. **At most 80 words per message.** Longer messages are cut to 80 words (and counted).

If a reply is not readable, the agent gets **one retry** with a note saying what was wrong. If it
still fails, that turn counts as **"no answer"**: nothing gets delivered, and for scoring the agent
reports nothing that round. (For the agent's own next prompt we keep its last good state, so one
bad reply does not wipe its memory.) Everything is logged: every prompt can be rebuilt, and every
raw reply, retry, word count and timing is saved.

---

## 7. Keeping score — what every number means

### 7.1 "Valid" is not the same as "correct"

This is the most important idea for reading the results.

* **Valid** means the agent followed the reply format, so we can read its answer. It says
  nothing about whether the answer is right.
* **Correct** means the content matches the answer key. *That* is what the experiment
  measures, and it is allowed to be imperfect. How imperfect it is, across shapes and sizes, is
  the result.

A real example from the aggregation run: at the end, the readout agent's reply was perfectly
valid and listed **all seven numbers correctly**. But its message said *"The sum is 243"* and
its state said **317**. The true sum is **262**. So: valid, values correct, sum wrong.

The only thing we try to improve is **validity**, by making the instructions clearer. Unreadable
answers are noise, because they hide what the agent actually thinks. We never help the agents
get the right answer, and every network and size gets exactly the same instructions.

### 7.2 Task scores

**Fact propagation**

| Score | Plain meaning |
| --- | --- |
| `readout_fidelity` | On average, what fraction of the 5 codes the readout agents hold exactly at the end (1.00 = all correct) |
| `network_fidelity` | The same, averaged over all agents |
| `readout_complete` | What fraction of readout agents have all 5 codes right |
| `distortion_rate` | Of all the codes agents reported, the share that were wrong (made-up or garbled) |
| `propagation_delay_t50` | The first round in which readout agents hold, on average, half the codes (lower = faster; 11 = never) |
| `fidelity_hop_1`, `_2`, … | Fidelity of agents 1, 2, … hops away from a Visual agent: how fast quality drops with distance |

**Consensus**

| Score | Plain meaning |
| --- | --- |
| `agreement_ratio` | Size of the largest group voting the same way ÷ all agents (6 of 7 agree = 0.86). Missing or invalid votes count as disagreeing |
| `consensus_reached` | 1 if everyone agrees at the end, otherwise 0 |
| `convergence_round` | First round in which everyone agreed (11 = never) |
| `initial_majority_share` | How lopsided the starting votes were (for context) |

**Aggregation**

| Score | Plain meaning |
| --- | --- |
| `values_complete` | Share of readout agents holding **all 7 numbers** correctly (the sum is ignored). This measures whether the information got together |
| `partial_accuracy` | Share of the 7 numbers the readout agents got right |
| `sum_accuracy` | Share of readout agents with the right sum. This measures arithmetic |
| `exact_accuracy` | All 7 numbers **and** the sum right. The strictest score |
| `max_recoverable` | After removing agents: the share of the 7 networks that still have a surviving agent |

### 7.3 Cost and health scores

| Score | Plain meaning |
| --- | --- |
| `total_tokens` | How much text the model read and wrote in the whole run (tokens are word pieces). This is the "price" |
| `max_context_tokens` | The longest single prompt any agent got (hubs in BA get the longest) |
| seconds per turn | How long one agent's answer took on the GPU |
| `valid_turn_rate` | Share of agent turns with a readable reply |
| status `completed` | Finished, and at least 80 % of replies (and of last-round replies) were valid. The scores are meaningful |
| status `invalid_output` | Finished but too many unreadable replies. Kept, but left out of averages |

### 7.4 The statistics (for the full study)

Each condition (shape × size × task) is repeated with several seeds. Then:

* **averages with 95 % confidence intervals**, which show how sure we can be of each average;
* **figures** of each score against the number of agents, one line per shape;
* **a regression**, which asks whether the shape still matters once simple graph properties
  are accounted for (average path length, clustering, largest number of links, distance from
  input to readout agents).

---

## 8. The study plan

The proposal planned more than the GPU time allows: 5 shapes × 5 sizes × 3 tasks × 5 seeds = 375
runs, plus 150 robustness runs (three removal levels, five seeds), about 525 runs and 297,000
model calls. The account can run only two L40S jobs at once, each for at most an hour, so on
Dec 2 the plan was cut to what can be finished, following the team's own fallback ("drop extra
seeds before sizes"):

* **Main grid:** 5 shapes × 5 sizes (7 to 112 agents) × 3 tasks × **3 seeds (0, 1, 2)** =
  **225 runs** (`configs/core.yaml`: 7–56 agents, 180 runs; `configs/n112_s012.yaml`: 112 agents,
  45 runs).
* **Robustness:** at 112 agents, repeat aggregation after **removing 10 % or 30 %** of the agents
  (11 or 33). Removal is either **random** (agents failing at random) or **targeted** (always
  removing the agent with the most links, like attacking the hubs first). Readout agents are not
  protected; whether the answer survives is exactly what we measure. That is
  5 shapes × 2 types × 2 levels × 3 seeds = **60 runs** (`configs/robustness_s012.yaml`). The 20 %
  level is skipped. The intact 112-agent runs of the main grid are the 0 % point, so every shape
  still gets a curve from 0 to 10 to 30 % removed.
* **Both removal types are kept**, because comparing them is the point: a hub-heavy network (BA)
  should cope with random failures but break when its hubs go first.
* **In total 285 runs with Qwen3-8B, about 152,000 model calls**, half of the original plan.
  Qwen3-4B and DeepSeek-R1-Distill-8B come later, if time allows.

---

## 9. The machinery — how the software is organised

The code lives in `src/neuromesh/` and is split the way the team split the work:

| Part | Folder | What it does |
| --- | --- | --- |
| Networks | `graphs/` (Mihir) | Builds the five shapes, deals out roles, removes agents, measures graph properties |
| Tasks | `tasks/` (Yutong) | Makes the three games and their answer keys, and scores the final states |
| Evaluation | `evaluation/`, `baseline/` (Yutong) | Turns logs into tables, confidence intervals and figures; runs the one-agent baseline |
| Agents | `agents/` | The round engine (the post office), the prompts, the referee that checks replies |
| Models | `llm/` | Talks to a model: the fake "mock" agents, a local model through Ollama, or the GPU model on Explorer |
| Runner | `runner/` | Runs experiments, saves everything, resumes after interruptions, the `neuromesh` command |

**The mock.** For testing we use fake agents that follow the rules perfectly: pass on every fact,
take the local majority vote, add up all known numbers. They speak exactly the same JSON
protocol, so the whole pipeline can be tested in seconds without a GPU. A good sign that the
engine is right: with these perfect agents it reproduces, exactly, an independent rule-based
simulation that Yutong wrote earlier, across all 75 shape × size × task combinations.

There are about 2,800 automatic tests. Among other things, they check that nobody ever sees a
message from the same round, that messages only reach neighbours, that facts never appear
somewhere they could not have travelled to yet, and that resuming gives identical results.

---

## 10. Running it — your laptop and Explorer

### 10.1 Two places to run

* **Your laptop** (RTX 5060, 8 GB). It is good for development: the mock, and a small model
  (Qwen2.5-7B) through Ollama. Its results show that things *work*. They are not the study's
  results.
* **Explorer** (the university cluster). It has a big GPU (NVIDIA L40S, 48 GB) that runs the
  study model **Qwen3-8B** (also Qwen3-4B and DeepSeek-R1-Distill-8B). You do not use the GPU
  directly. You submit a **job** to **Slurm**, the cluster's queue system, which runs it when a
  GPU is free. A job may run for at most **45 minutes**, and you may have at most **4 jobs** in the
  queue at once.

### 10.2 The 45-minute problem and the autosave

A 112-agent experiment needs 112 × 10 = 1,120 agent turns, at about 3 seconds each. That is about
an hour, longer than one job is allowed to run. So the program **autosaves after every single
agent turn**, like a video game saving after every move:

* every finished turn is written to disk immediately;
* when the job is almost out of time, it stops cleanly ("checkpointed");
* the **next job with the same command continues exactly where the last one stopped**. It
  re-reads the saved turns instead of asking the model again, so nothing is done twice and nothing
  is counted twice;
* if a job is killed without warning, the saved turns are still there, and the next job carries on.

This was tested heavily: an interrupted and resumed run produces **exactly** the same result,
turn for turn, as a run that was never interrupted. That held with the mock, with real kill
signals, and with the real model on the laptop.

### 10.3 What happens when you type the command

```bash
cd /courses/CS5130.202710/students/pitta.a/neuromesh/hpc
MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=7 ROUNDS=10 SEED=0 sbatch run.sbatch
```

1. The words before `sbatch` are **settings**: which model, which game, which network shape, how
   many agents, how many rounds, which seed.
2. `sbatch run.sbatch` hands the job to Slurm, which waits for a free L40S GPU (often
   seconds, sometimes longer).
3. When the job starts, `run.sbatch` checks that everything is there: the Python environment, the
   model files, and the needed packages. If something is missing it stops with a clear message
   before wasting GPU time.
4. It starts the NeuroMesh program, which loads the model onto the GPU (about 20 seconds).
5. It looks in `neuromesh/results/qwen8/` for this experiment:
   * **finished** → skip;
   * **half-done** → continue;
   * **new** → start.
6. It plays the 10 rounds, saving every turn, and writes the scores.
7. It prints a short summary into `hpc/run-<jobid>.out`.

Running the **same command again** is always safe: it skips what is finished and continues what
is not.

### 10.4 The other commands

| Command | What it is for |
| --- | --- |
| `./nm status` | Lists every experiment with its status, rounds done, share of valid replies and main score |
| `./nm check-env --model qwen8` | Checks the setup: packages present, the networks are built exactly like on every other computer, model files exist |
| `./nm show-prompt <folder> r03-n002` | Shows exactly what agent 2 saw in round 3 |
| `sbatch setup_runner.sbatch` | One-time setup: adds four small packages the program needs, without touching the existing environment |
| `JOBS=2 ... ./submit_chain.sh` | For long experiments: submits 2 jobs where the second continues the first |
| `CONFIG=../configs/<file>.yaml sbatch run.sbatch` | Runs a list of experiments in one job, loading the model only once |
| `neuromesh report results/ --out report/` | On your computer: turns results into tables and figures |
| `sbatch backup_to_drive.sbatch` | Copies all results, job logs and these documents to Google Drive (`gdrive:neuromesh/explorer/`) from a CPU node; never deletes anything there |
| `pytest` | On your computer: runs the ~2,800 automatic tests (no GPU, no paid service) |

Exact options are in `hpc/README.md`. A step-by-step description of each command is in
`DOCUMENTATION.md`.

### 10.5 What an experiment leaves behind

One folder per experiment, e.g. `results/qwen8/qwen8_consensus_er_n007_r10_s0/`. The name says it
all: model, task, shape, 7 agents, 10 rounds, seed 0.

* `summary.json`: **read this first**. Status, scores, valid-reply share, tokens, times and the
  baseline.
* `calls.jsonl`: every agent turn, including the model's raw reply.
* `rounds.jsonl`: what happened in each round.
* `config.json`, `graph.json`, `instance.json`: exactly what was run (settings, model version,
  network, answer key).
* `baseline.json`: the one-agent answer.
* `run.log`: a diary of the run.

---

## 11. What we actually did — the story of this work

1. **Looked at what existed.** The network code (Mihir) and the games, scoring and baseline
   (Yutong) were finished and tested. The heart of the system, the agents talking in rounds and
   the program that runs experiments, was still empty. On Explorer there was only an early
   7-agent "ring" prototype that played consensus.
2. **Built the missing parts**: the round engine, the reply checker, the prompts, the connection
   to the models, the experiment runner with autosave, and the Explorer job scripts. We wrote the
   tests alongside it.
3. **Proved the engine is right** with the mock: it matches the independent simulation exactly,
   for every shape, size and task, including networks with agents removed.
4. **Proved the autosave works**, by interrupting runs at every possible moment and checking
   that the results were identical.
5. **Tried a real model on the laptop** (Qwen2.5-7B). This found two problems in our
   *instructions*, not in the agents' intelligence:
   * **Version 1:** agents that had received nothing yet *invented* codes like "1234, 5678". They
     copied the shape of the example in the instructions, and the fake codes spread. On ER with 14
     agents, readout fidelity was **0.00**.
   * **Version 2:** we said "if you know nothing, report nothing". Then some agents wrote messages
     like *"Passing on the facts I know."* without the facts themselves. They thought their
     neighbours could see their state.
   * **Version 3:** we said clearly that neighbours only see the message text, and showed what a
     message should contain. Fidelity on the same condition went to **1.00**, with no invented
     codes.
6. **Explorer.**
   * We checked the setup without touching anything and found one missing package (pydantic).
   * A small CPU job added it in 11 seconds.
   * We ran **one GPU job**: Qwen3-8B, 7 agents, all three games, 10 rounds. It finished in
     under 10 minutes.
   * The old prototype results were moved into a `legacy/` folder (nothing deleted). New results
     go to `neuromesh/results/`.
7. **Ran a full local check** of version 3: all 5 shapes × 3 games × 7 and 14 agents, 30 runs,
   100 % valid replies.

---

## 12. What the results so far say — and what they do not

Everything in this section can also be explored on the study page,
[`docs/dashboard/index.html`](docs/dashboard/index.html) (open it in a browser). It explains the
experiment with a real 7-agent run played round by round, builds the five shapes, replays real
runs, and shows every chart with its numbers.

### 12.1 The Qwen3-8B study, core block: 180 runs (finished Dec 3)

All 180 core runs finished on Explorer's L40S GPUs: five network shapes, 7, 14, 28 and 56
agents, the three games and seeds 0, 1 and 2 (15.6 GPU-hours). Every run is scientifically
valid: on average 99.7 % of the agents' replies were valid (lowest run 94.3 %), and no message
was dropped. Tables and figures: `results/report-core/` (`neuromesh report`).

**Does the network shape matter? So far:**

| Game | What we see | Does the shape matter? |
| --- | --- | --- |
| Fact propagation | The codes reach the readout agents exactly in every shape and size (fidelity 1.00; one Yeo-SBM run with 7 agents 0.93) | **Yes, for speed.** On ER, the readout agents hold half of the codes correctly (on average) after about 2 rounds. WS takes 0.4 rounds longer, BA 0.6, Modular 0.7 and Yeo-SBM 0.9 (14–56 agents; every difference p < 0.05, Yeo-SBM p < 0.001) |
| Consensus | Agreement falls as the group grows, by about 0.06 per doubling; at 28 and 56 agents no shape ever became unanimous | **No significant difference found.** We did not find statistically significant differences between topologies in consensus performance (all p > 0.14); the group size matters more |
| Aggregation | All 7 numbers reach the readout agents almost always (0.83–1.00 from 14 agents up), but the network's sum is mostly wrong (0–50 % correct). One agent alone with the same numbers gets 73–80 % right | **No significant difference found.** We did not find statistically significant differences between topologies in aggregation performance; the bottleneck is the model's arithmetic, not the network |

**Why the speed difference is interesting.** The regression (`regression_*.txt`) asks whether
the shape still matters once the measurable structure of each run's own graph is accounted
for: average path length, clustering, the largest hub, and the distance from the input to the
readout agents. Clustering (+1.7 rounds from no clustering to full clustering) and the distance
(+0.6 rounds per hop) explain the WS and BA delays. Modular (+0.5 rounds, p = 0.005) and Yeo-SBM
(+0.7 rounds, p < 0.001) stay slower. So the **group structure itself** slows the spread, probably
because the codes have to cross the few links between groups. This is the brain-like property the project
is about.

**How careful to be:**

* Three seeds per condition, so the intervals are wide; small differences (in consensus, say)
  cannot be seen yet.
* Fact propagation is at its ceiling (everything arrives within 10 rounds), so the speed
  (rounds until the readout agents hold half of the codes correctly) is the measure that
  separates the shapes.
* Many tests were run (8 regressions with several terms each). The Yeo-SBM delay (p < 0.001)
  is strong enough to survive a strict correction for that; the others are hints, not proof.
* In Modular and Yeo-SBM the roles follow the groups (§13), so where the input and readout agents
  sit is part of the shape. The input–readout distance is in the regression for that reason; the
  delay above is what remains after it.

### 12.2 The 112-agent block: 45 runs (finished Dec 3)

The three games on all five shapes with 112 agents, seeds 0, 1 and 2. Every run is
scientifically valid: on average 99.8 % of the replies were valid (lowest run 99.0 %), and 2 of
about 200,000 messages were dropped. Tables and figures for the whole study (285 runs):
`results/report-study/`.

| Game | 112 agents | Together with 14–56 agents |
| --- | --- | --- |
| Fact propagation | Fidelity 1.00 in every shape. Rounds until the readout agents hold half of the codes: ER 2.0, WS 2.7, BA 2.7, Modular 3.0, Yeo-SBM 3.0 | **The same order as before.** Over 14–112 agents (60 runs) every shape is slower than ER (all p < 0.01). Modular (+0.6 rounds) and Yeo-SBM (+0.7 rounds, both p < 0.001) stay slower once the structure of each graph is accounted for |
| Consensus | Agreement 0.58–0.73; no run unanimous | **No significant difference found.** Agreement keeps falling with size (−0.04 per doubling, p = 0.03); we did not find statistically significant differences between topologies in consensus performance (all p > 0.28) |
| Aggregation | All 7 values at 79–98 % of the readout agents; the sums are mostly wrong (2–50 % correct; one agent alone: 67 %) | **No significant difference found.** The arithmetic is still the bottleneck. Slightly fewer readout agents get all 7 values as the group grows (−0.03 per doubling, p < 0.001); we did not find statistically significant differences between topologies |

So at 112 agents the picture of §12.1 holds: the group structure (Modular, Yeo-SBM) slows the
spread of information, and we did not find statistically significant differences between topologies in
consensus or aggregation performance.

### 12.3 Removing agents: 60 runs (finished Dec 3)

The aggregation game with 112 agents, after removing 10 % or 30 % of the agents (11 or 33),
either at random or the best-connected agents first (the links are counted again after each
removal), seeds 0, 1 and 2. Every run is scientifically valid (on average 99.7 % valid replies,
lowest run 99.0 %). Readout agents can be removed too; the scores count the ones that remain.

**What the damaged graph still allows.** For each run the report now also works out, from the
graph alone, how many readout agents could collect all 7 values within the 10 rounds (a value
moves one link per round and round 1 has an empty inbox, so at most 9 links), and how many links
that takes (`values_complete_ceiling` and `hops_to_all_values` in `metrics.csv`). The agents can
never do better than this limit, and no run did. Share of readout agents with all 7 values, with
the limit in brackets:

| Removed | ER | WS | BA | Modular | Yeo-SBM |
| --- | --- | --- | --- | --- | --- |
| none | 0.90 (1.00) | 0.79 (1.00) | 0.98 (1.00) | 0.98 (1.00) | 0.94 (1.00) |
| 10 %, at random | 0.95 (1.00) | 0.51 (1.00) | 0.98 (1.00) | 0.98 (0.98) | 0.63 (0.95) |
| 30 %, at random | 0.67 (0.93) | 0.17 (0.93) | 0.84 (1.00) | 0.72 (0.97) | 0.60 (0.97) |
| 10 %, best-connected first | 0.84 (1.00) | 0.40 (1.00) | **0.20 (0.59)** | 0.71 (0.93) | 0.70 (0.98) |
| 30 %, best-connected first | 0.03 (0.07) | 0.00 (0.42) | 0.00 (0.00) | 0.00 (0.19) | 0.00 (0.00) |

Links a readout agent needs to reach all 7 values, intact → 30 % removed at random: ER 2.4 → 3.0,
WS 3.2 → 4.9, BA 2.2 → 2.5, Modular 3.1 → 4.4, Yeo-SBM 2.6 → 3.3.

**Does the network shape matter? Yes, clearly, and in two different ways.**

* **The graph falls apart.** BA has a few hubs with many links. Removing the best-connected 10 %
  breaks it into many pieces (about 20, counted from the runs' `graph.json`): only 59 % of its
  readout agents can still be reached by all 7 values, and 20 % got them (ER: 84 %). Removed at
  random, the hubs mostly survive, the paths stay short (2.2–2.5 links) and BA is the most robust
  shape (98 % and 84 %). Robust to random failure but fragile when the hubs are attacked: the
  classic result for scale-free networks (Albert, Jeong and Barabási, *Nature* 2000), here for
  a network of language-model agents.
* **The values get lost on the way.** WS never falls apart at 10 % (limit 1.00), yet it loses
  the most: 51 % at 10 % removed at random and 17 % at 30 %. Under random removal its readout
  agents got only 35 % of what their graph allowed, against 84–91 % for ER, BA and Modular.
  Longer paths are part of it: across the 65 runs where the graph still allowed something, the
  more links needed, the smaller the share of the possible readout agents that got all 7 values
  (Spearman −0.65, p < 10⁻⁸), and WS has the longest paths (3.2 links intact, 4.9 at 30 %). But
  Modular needs almost as many links (3.9 against 4.2 on average under random removal) and keeps
  88 %, so length is not the whole story. WS is also by far the most clustered shape (0.34,
  the others 0.04–0.12), and in §12.1 clustering slowed the spread of facts too: in a web of
  triangles much of what an agent hears, its neighbours already know (a guess, not tested).
  Yeo-SBM also loses more than its limit explains (65 % of what its graph allows under random
  removal) with short paths (3.0 links), perhaps because of the few links between its groups
  (also a guess).
* With 30 % of the best-connected agents removed, every shape falls apart (limit at most 0.42)
  and almost nothing gets through.

**How careful to be:** three seeds per condition. The big differences are clear (BA 98 % at
random vs 20 % best-connected first, p = 0.006; ER 84 % vs BA 20 % best-connected first,
p = 0.005; BA 84 % vs WS 17 % at 30 % random, p = 0.01; Welch t-tests on 3 runs each); smaller
ones are not (ER 95 % vs WS 51 % at 10 % random, p = 0.09). The limit, the number of links and
the clustering come from the graph alone; why WS and Yeo-SBM lose values that their graphs would
let through is our reading, not a test. Most of the BA, Modular and Yeo-SBM runs of this block
ran on an H200 (§12.4).

### 12.4 Which GPU ran which shape

The 112-agent and robustness blocks ran on two L40S chains and on H200 GPUs (about 2.4 times
faster per run); the core block ran on the L40S only. GPU speed does not change the scores:
every run has 10 rounds, the model always picks its most likely next word, and nothing inside a
run has a time limit. Each run records its GPU (the report's compute table counts the runs per
GPU type and shape).

**Not balanced.** The H200 jobs went through their lists in an order that mixes the shapes, but
the L40S chains went shape by shape (ER first) and had already done most of the ER, WS and BA
runs when the H200 jobs started, so the H200 got the runs that were left, mostly Modular and
Yeo-SBM:

| Block | ER | WS | BA | Modular | Yeo-SBM |
| --- | --- | --- | --- | --- | --- |
| 112 agents, intact (L40S / H200) | 9 / 0 | 9 / 0 | 9 / 0 | 6 / 3 | 3 / 6 |
| 112 agents, robustness (L40S / H200) | 8 / 4 | 7 / 5 | 2 / 10 | 1 / 11 | 1 / 11 |

Both GPU types run the same model files at the same precision with the same software; the GPU
only changes rounding in the last digits. That is enough to change the wording of some replies
(as batching does, `hpc/README.md`), so a run does not come out word for word the same on the
other GPU, but nothing makes one GPU better or worse at the games. The core block (L40S only)
shows the same shape effects as the 112-agent block.

**The check (Dec 3).** The three BA runs with 10 % best-connected first (all three ran on an
H200) were run again on an L40S, into a separate folder (`results/gpu-check/`;
`configs/gpu_check_ba_targeted10.yaml`). Graphs, roles, values and settings were identical (the
same files, the same experiment identity). The replies were not: already in round 1, where every
prompt is identical, 17–31 % of the replies differed, all 70 of them only in the wording of the
message ("I will share it with my neighbours" against "I will share all values I know with my
neighbours in each round"), never in what the agent knew (`scripts/compare_runs.py`). The neighbours
then read different messages, so the runs took different paths (in round 10 only 15–30 of 101
replies were the same). The scores ended up in the same place:

| Seed | All 7 values at the readout, H200 → L40S | Share of the 7 values right, H200 → L40S |
| --- | --- | --- |
| 0 | 0.33 → 0.13 | 0.61 → 0.59 |
| 1 | 0.07 → 0.13 | 0.43 → 0.48 |
| 2 | 0.21 → 0.29 | 0.48 → 0.48 |
| mean | 0.20 → 0.18 | 0.51 → 0.52 |

The collapse of BA under hub removal (0.98 intact) is the same on both GPUs. A run on the other
GPU differs from its twin about as much as one seed differs from another (sd 0.13 over seeds),
and in no fixed direction. So in this check the GPU type adds noise, like another seed, not a
bias: the comparisons between shapes stand, and with three seeds per condition small differences
stay out of reach (as in §12.1). One condition and three runs; we did not rerun on the same GPU,
so part of this variation may come with any rerun, not only with a different GPU.

### 12.5 Explorer, Qwen3-8B (the study model), 7 agents, ER network, seed 0 (first check, Dec 2)

| Game | Valid replies | Result | One agent alone |
| --- | --- | --- | --- |
| Fact propagation | 70/70 | All codes arrived exactly (fidelity 1.00), as fast as possible | 1.00 |
| Consensus | 70/70 | 6 of 7 agreed (0.86), up from 5 of 7 at the start; never unanimous | valid vote |
| Aggregation | 64/70 | All 7 numbers reached the readout agent, but it added them wrong (317 instead of 262) | everything right |

What happened inside:

* **Consensus — a stubborn minority.** Five agents started with 0 and never changed. Agent 6
  (starting at 1) switched in the last round ("I will adjust my vote to 0 to reach consensus").
  Agent 4 kept 1 the whole time, even while writing that it had "received votes of 0 from agents
  1, 2, 3 and 5".
* **Aggregation — communication worked, arithmetic did not.** Every number got through the network.
  The model just could not add seven two-digit numbers reliably in this setting, even though the
  single agent could. Six replies wrote the sum as a formula (`"sum": 20+59+24+42+76`). That is
  not valid JSON, so they counted as unreadable. This is the next thing to make clearer in the
  instructions.

### 12.6 Laptop, Qwen2.5-7B (small development model), all shapes, 7 and 14 agents

* **Fact propagation:** perfect (1.00) in 9 of 10 conditions; BA with 14 agents reached 0.50.
* **Consensus:** full agreement on ER at both sizes and on BA with 7 agents; 0.50–0.71
  elsewhere, lowest on the clustered shapes (Modular and Yeo-SBM 0.57 at 7 agents, Yeo-SBM 0.50 at
  14). With one seed per cell, such differences may still be luck.
* **Aggregation:** all seven numbers reached the readout in 7 of 10 conditions, but the small model
  **never** got the sum right.
* Interesting behaviour seen along the way: in an early run, agents flipped their votes back and
  forth in lockstep (0,1,0,1, …). Everyone copied the majority of the previous round at the same
  time, a known effect of synchronous voting.

### 12.7 What the early checks did **not** tell us

§12.5 and §12.6 were **checks that the system works**, not the experiment itself:

* one seed and one network per condition, so no averages or confidence intervals;
* only 7 and 14 agents, while the interesting effects of size are expected at 56–112;
* the laptop model is not the study model.

They allowed no conclusion about the network shapes. The core block (§12.1) is the first real
answer; the 112-agent and robustness blocks will test it at the largest size and when agents
are removed.

---

## 13. Honest limitations

* **Role placement differs between shape families.** In Modular and Yeo-SBM the roles follow the
  groups, while in ER, WS and BA they are random. A difference between, say, BA and Yeo-SBM
  could come from the wiring *or* from where the roles sit. Comparisons inside a family (ER vs WS
  vs BA, or Modular vs Yeo-SBM) are clean.
* **7 agents is a special case** (one agent per role), so shape comparisons really start at 14.
* **10 rounds allow at most 9 hops.** Some WS networks with 112 agents are 13 hops across, so far
  agents may never hear the facts. That is reported, not hidden.
* **Hubs are overloaded.** A BA hub reads up to 29 messages per round. This is part of what we
  measure (`max_context_tokens`).
* **The instructions matter.** The prompt is fixed for every condition and versioned. Version v4
  is frozen for the whole study, so results are never tuned afterwards.
* **Random ER networks are redrawn until they are connected.** Every agent can be reached, which
  slightly changes what "random" means.
* **Removing agents was tested on the aggregation game only** (112 agents, 10 % and 30 %).
* **In the two big blocks the GPU type partly lines up with the shape** (most Modular and Yeo-SBM
  runs on an H200, almost all ER, WS and BA runs on an L40S). A check of three runs found that
  the GPU changes the wording of replies and adds noise like another seed, not a bias (§12.4).

---

## 14. What comes next

Done on Dec 2: the clearer aggregation instruction (prompt v4: "the sum must be one plain number,
not a formula"), batching (2.3 times faster), groups up to 56 agents including an experiment
continued across two jobs, and the start of the Qwen3-8B study.

1. ~~Finish the 285 Qwen3-8B runs (§8).~~ Done on Dec 3 at 08:47: all 285 completed and
   scientifically valid (core on the L40S; 112-agent and robustness blocks on two L40S chains and
   H200 jobs; the A100 jobs were cancelled after waiting more than 11 hours). Results: §12.1–12.3.
2. ~~Back up the results to Google Drive.~~ Done on Dec 3, 10:34: all 285 runs on the Drive
   (`gdrive:neuromesh/explorer/`), checked file by file (0 differences).
3. ~~Check that the GPU type does not matter.~~ Done on Dec 3 (§12.4): three H200 runs again on
   the L40S; different wording, the same scores.
4. ~~Tables, confidence intervals and figures for the report.~~ Done: `results/report-study/`
   (`neuromesh report` on all 285 runs), including what each damaged graph still allows.
5. ~~An interactive view of the results.~~ Done: the study page, `docs/dashboard/index.html`
   (`neuromesh dashboard`).
6. If time allows: the same runs with Qwen3-4B, and DeepSeek-R1-Distill-8B (slower, because it
   writes out its reasoning before answering; probably A100 only).

---

## 15. Glossary

| Word | Meaning |
| --- | --- |
| Agent | One copy of the AI model playing one node of the network |
| LLM | Large language model: the AI that reads text and writes text |
| Prompt | The text we give the model before it answers |
| Token | A piece of a word; models read and write in tokens; more tokens = more cost and time |
| JSON | A simple structured text format, `{"key": "value"}` |
| Round | One step in which every agent reads its messages and writes a reply |
| Neighbour | An agent you are directly connected to |
| Hop | One step from an agent to a neighbour |
| Degree | How many neighbours an agent has (average 4 here) |
| Hub | An agent with many neighbours |
| Topology | The shape of the network: who is connected to whom |
| Seed | A number that fixes all randomness, so a run can be repeated exactly |
| Baseline | The same task solved by one single agent with all information |
| Valid reply | A reply in the required format (says nothing about being right) |
| Checkpoint | A saved point from which a stopped run continues |
| Slurm, job | The cluster's queue system; a job is one request to run something on it |
| L40S | The GPU model on Explorer used for this project (48 GB of memory) |
| Mock | Fake rule-following agents used for testing without a GPU |
| Ollama | A program that runs small models on a normal computer |
