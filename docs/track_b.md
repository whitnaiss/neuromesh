# Track B — Agents & LLM

Modules: `src/neuromesh/agents/` (prompts, reply protocol, round engine) and
`src/neuromesh/llm/` (backends and model profiles). Tests: `tests/agents/`, `tests/llm/`.

## 1. One round

For every surviving agent, in round `r` of `R`:

1. **Snapshot.** The engine freezes each agent's state, inbox (messages its neighbours sent in
   round `r − 1`) and history at the start of the round.
2. **Generation.** Each agent's prompt is built from that snapshot only. No agent can see
   another agent's round-`r` reply, whatever the call order or batch size
   (`test_no_same_round_leakage_and_neighbour_only_delivery`).
3. **Commit.** After *every* agent's call for round `r` is done, accepted messages are delivered
   to neighbours only, and states and histories are updated.

Round 1 has an empty inbox, so information travels at most `R − 1` hops in `R` rounds. With the
rule-based mock, an `R`-round engine run equals Track C's `run_reference(rounds=R−1)` exactly, on
all 5 topologies × 3 tasks × 5 sizes and the N = 112 removals
(`tests/agents/test_reference_equivalence.py`).

## 2. Prompts (`agents/prompts.py`, version `nm-prompt-v4`)

**v3** (Dec 2): neighbours receive only message text, never the sender's state; each task gets a
content-bearing message template (v2 agents wrote "Passing on the facts I know." without codes).
**v4** (Dec 2): the aggregation sum must be one plain integer, never a formula (Qwen3-8B wrote
`"sum": 20+59+...`, which is not JSON), and the retry note names the recognised format problem
and asks the agent to keep everything it knows (generic notes made some agents drop values).

**Version history.** `v1` → `v2` (Dec 2): in local Qwen2.5-7B development runs, agents that had
received nothing invented fact codes in round 1 ("1234, 5678, …", the shape of the populated
example state), and the invented codes spread through the network (ER, N = 14: readout fidelity
0.00). `v2` says explicitly that an agent with nothing received reports `{"facts": {}}`, shows
that case first, and never shows a populated example. On the same condition `v2` gave no
round-1 fabrication and readout fidelity 0.80; the remaining errors are measured by
`distortion_rate`. Runs record their prompt version, and resume refuses to mix versions.

* **System message** (fixed for the run): agent id, Yeo role and duty, task rules, neighbour ids,
  the agent's own private information, the reply format and a template example (placeholders,
  never real values, so nothing is anchored or leaked).
* **History:** the last `history_rounds = 3` rounds of exchange are visible, as chat turns
  (2 previous rounds + the current one). Previous replies appear as validated JSON, messages as
  written (`"all"` stays one entry), never raw reasoning.
* **Round message:** `Round r of R.` plus a machine-readable block
  `ROUND_DATA_JSON: {"task", "round", "rounds_total", "you", "neighbors", "your_state",
  "messages_received": [{"from", "text"}], "your_previous_reply_was_valid"}`.
* **Reasoning style** (DeepSeek): the same content; the model is asked to think briefly and then
  output only the JSON object.

Role duties follow the progress report: Visual relays input, Frontoparietal integrates and holds
the answer (it is the readout), Somatomotor routes, Dorsal Attention selects, Ventral Attention
verifies, Limbic weighs evidence, Default Mode remembers.

## 3. Reply protocol (`agents/protocol.py`, version `nm-protocol-v1`)

```json
{"messages": {"all": "<text for every neighbour>", "12": "<private text>"},
 "state": {"vote": 1}}
```

| Status | Meaning |
| --- | --- |
| `ok` | valid reply; its state and messages are used |
| `invalid_json` | no valid JSON object (prose, broken or single-quoted JSON; no repair is attempted) |
| `schema_error` | valid JSON, but not `{"messages": {...}, "state": {...}}` with the task's state fields |
| `truncated` | cut off at the token limit before a valid object was complete |
| `empty` | no text |
| `llm_error` | the backend reported an error for this call (e.g. CUDA out of memory) |

Rules: the **last** object with both keys is used; `<think>` blocks and code fences are
tolerated. Messages to non-neighbours or with unusable keys are dropped, and texts over 80 words
are cut to 80. Both are counted per call. Numeric strings are accepted where Track C's scorers
accept them. A reply with a bad message is still `ok`; only the message is dropped.

**Invalid replies** send nothing. For scoring the call is an empty state for that round (Track C
contract) and the final answer is the last round's validated state. For the agent's own next
prompt, its last valid state is carried forward and it is told its reply was discarded. One
retry (`max_retries = 1`) appends a short correction note; every attempt is logged.

## 4. Backends (`llm/`) and model profiles (`llm/profiles.py`)

| Profile | Backend | Notes |
| --- | --- | --- |
| `mock` | rule-based agents | deterministic, no GPU; reproduces the reference agents |
| `mock-faulty` | mock + 10 % invalid first attempts | exercises retries |
| `qwen8`, `qwen4` | `hf_local` (Explorer `LocalLLM`) | thinking off, greedy, 400 new tokens |
| `deepseek8` | `hf_local` | reasoning style, sampled 0.6/0.95, 1,280 tokens + 384 forced-answer tokens |
| `moonlight16` | `hf_local` | prepared only; refused without `--allow-unvalidated-model` |
| `ollama:<tag>` | Ollama `/api/chat` | local development only (e.g. `ollama:qwen2.5:7b`) |

**Failures are split in two.** Model failures (bad output, CUDA OOM on one prompt) are logged as
invalid calls. Infrastructure failures (server down, crash) raise `LLMInfrastructureError`: the
call is *not* logged and the run stops, so a resume retries it.

**DeepSeek** (`deepseek8`): the adapter splits each reply at the last `</think>`; the reasoning
is kept in the call log (`attempts[].extra.reasoning`) and only the final answer is validated. If
the reasoning uses the whole 1,280-token budget without closing, `</think>` is appended and up
to 384 more tokens are generated for the answer (`extra.forced_answer`). Earlier DeepSeek
prototype replies (0/7 valid) ran out of budget inside the reasoning.
