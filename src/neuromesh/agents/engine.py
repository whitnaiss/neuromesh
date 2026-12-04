"""Synchronous, neighbour-only round engine (Track B).

One round, for every surviving agent ``v``:

1. **Snapshot.** At the start of round ``r`` the engine freezes each agent's
   state, inbox (messages its neighbours sent in round ``r - 1``) and history.
2. **Generation.** Each agent's prompt is built from that snapshot only, so no
   agent can see another agent's round-``r`` reply, whatever the call order or
   batch size. Invalid replies are retried (``max_retries``) with a short note.
3. **Commit.** Only after *every* agent's call for round ``r`` is done are the
   accepted messages delivered (to neighbours only, capped at 80 words) and the
   states and histories updated.

Round 1 has an empty inbox, so information can travel at most ``rounds - 1``
hops (see ``docs/pipeline_audit.md``).

**Two views of an invalid reply.** For *scoring*, a call that fails validation
is an empty state for that round (Track C contract) and sends nothing; the
final answer is the last round's validated state. For the agent's *own next
prompt* its last valid state is carried forward, so one malformed reply does
not erase what it knew.

**Resume.** The engine is deterministic given the call results, so resuming is
replaying: pass the calls already logged as ``cached`` and the engine reuses
them instead of calling the model, after checking that the prompt it would send
now hashes to the logged prompt. A completed call is never regenerated.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import networkx as nx

from neuromesh.agents import prompts, protocol
from neuromesh.contracts import (
    DEFAULT_HISTORY_ROUNDS,
    DEFAULT_ROUNDS,
    MAX_MESSAGE_WORDS,
    CallRecord,
    LLMClient,
    RemovalSpec,
    RunResult,
    TaskInstance,
)
from neuromesh.llm.base import EngineRequest, LLMInfrastructureError
from neuromesh.tasks import get_task


class ResumeMismatch(RuntimeError):
    """Logged calls do not match what this code and configuration would send now."""


@dataclass(frozen=True)
class EngineSettings:
    rounds: int = DEFAULT_ROUNDS
    history_rounds: int = DEFAULT_HISTORY_ROUNDS
    max_message_words: int = MAX_MESSAGE_WORDS
    allow_broadcast: bool = True
    max_retries: int = 1
    max_tokens: int = 400
    temperature: float = 0.0
    prompt_style: str = "standard"  # "standard" | "reasoning"
    batch_size: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be >= 1")
        if self.history_rounds < 1:
            raise ValueError("history_rounds must be >= 1 (1 = current round only)")
        if self.max_retries < 0 or self.batch_size < 1 or self.max_tokens < 1:
            raise ValueError("max_retries >= 0, batch_size >= 1 and max_tokens >= 1 required")
        if self.prompt_style not in ("standard", "reasoning"):
            raise ValueError(f"unknown prompt_style {self.prompt_style!r}")


def call_id(round_index: int, node: int) -> str:
    return f"r{round_index:02d}-n{node:03d}"


def call_seed(base: int, round_index: int, node: int, attempt: int) -> int:
    digest = hashlib.sha256(f"{base}|{round_index}|{node}|{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def canonical_sha256(obj) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class CallResult:
    """One agent's turn in one round, after validation (one line of ``calls.jsonl``)."""

    call_id: str
    round: int
    node_id: int
    role: str
    prompt_sha256: str
    status: str
    error: str | None = None
    state: dict = field(default_factory=dict)
    messages: dict[int, str] = field(default_factory=dict)  # delivered, by recipient
    sent: dict[str, str] = field(default_factory=dict)  # as written ("all" and/or ids)
    dropped: list[str] = field(default_factory=list)
    truncated: int = 0
    broadcast: bool = False
    notes: list[str] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)

    @property
    def parse_ok(self) -> bool:
        return self.status == protocol.OK

    @property
    def retries(self) -> int:
        return max(len(self.attempts) - 1, 0)

    def _total(self, key: str) -> float:
        return sum(a.get(key) or 0 for a in self.attempts)

    @property
    def prompt_tokens(self) -> int:
        return int(self._total("prompt_tokens"))

    @property
    def completion_tokens(self) -> int:
        return int(self._total("completion_tokens"))

    @property
    def latency_s(self) -> float:
        return float(self._total("latency_s"))

    @property
    def max_prompt_tokens(self) -> int:
        return max((int(a.get("prompt_tokens") or 0) for a in self.attempts), default=0)

    def to_record(self) -> dict:
        return {
            "call_id": self.call_id, "round": self.round, "node_id": self.node_id,
            "role": self.role, "status": self.status, "parse_ok": self.parse_ok,
            "error": self.error, "state": self.state,
            "messages": {str(k): v for k, v in sorted(self.messages.items())},
            "sent": self.sent, "dropped": self.dropped, "truncated": self.truncated,
            "broadcast": self.broadcast,
            "notes": self.notes, "retries": self.retries,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "latency_s": round(self.latency_s, 4), "prompt_sha256": self.prompt_sha256,
            "attempts": self.attempts,
        }

    @classmethod
    def from_record(cls, rec: Mapping) -> CallResult:
        return cls(
            call_id=str(rec["call_id"]), round=int(rec["round"]), node_id=int(rec["node_id"]),
            role=str(rec.get("role", "")), prompt_sha256=str(rec["prompt_sha256"]),
            status=str(rec["status"]), error=rec.get("error"), state=dict(rec.get("state") or {}),
            messages={int(k): str(v) for k, v in (rec.get("messages") or {}).items()},
            sent={str(k): str(v) for k, v in (rec.get("sent") or {}).items()},
            dropped=list(rec.get("dropped") or []), truncated=int(rec.get("truncated") or 0),
            broadcast=bool(rec.get("broadcast")), notes=list(rec.get("notes") or []),
            attempts=list(rec.get("attempts") or []),
        )

    def call_records(self, run_id: str) -> list[CallRecord]:
        """One contract ``CallRecord`` per model attempt (the last one carries the state)."""
        out = []
        for i, attempt in enumerate(self.attempts):
            last = i == len(self.attempts) - 1
            ok = last and self.parse_ok
            out.append(CallRecord(
                run_id=run_id, round=self.round, node_id=self.node_id, role=self.role,
                prompt_tokens=int(attempt.get("prompt_tokens") or 0),
                completion_tokens=int(attempt.get("completion_tokens") or 0),
                latency_s=float(attempt.get("latency_s") or 0.0),
                parse_ok=ok, retries=int(i > 0), state=self.state if ok else {},
            ))
        return out


@dataclass
class EngineOutcome:
    completed: bool
    rounds_completed: int
    calls: list[CallResult]
    round_records: list[dict]
    stop_reason: str | None = None
    result: RunResult | None = None
    snapshot: dict | None = None  # round-start snapshot of the round in progress


class RoundEngine:
    """Run one network experiment; see the module docstring for the semantics."""

    def __init__(
        self,
        graph: nx.Graph,
        instance: TaskInstance,
        llm: LLMClient,
        settings: EngineSettings | None = None,
        *,
        run_id: str = "run",
        removal: RemovalSpec | None = None,
        cached: Mapping[str, CallResult] | None = None,
        on_call: Callable[[CallResult], None] | None = None,
        on_round: Callable[[dict], None] | None = None,
        on_round_start: Callable[[int, dict], None] | None = None,
        on_prompts: Callable[[int, dict[int, list[dict]]], None] | None = None,
        should_stop: Callable[[], str | None] | None = None,
    ) -> None:
        self.graph, self.instance, self.llm = graph, instance, llm
        self.settings = settings or EngineSettings()
        self.run_id, self.removal = run_id, removal
        self.cached = dict(cached or {})
        self.on_call, self.on_round = on_call, on_round
        self.on_round_start, self.should_stop = on_round_start, should_stop
        self.on_prompts = on_prompts
        self.task = get_task(instance.task)
        self.nodes = sorted(int(v) for v in graph.nodes)
        self.neighbours = {v: sorted(int(u) for u in graph.neighbors(v)) for v in self.nodes}
        self.roles = {v: str(graph.nodes[v].get("role")) for v in self.nodes}
        missing = [v for v in self.nodes if v not in instance.initial_state]
        if missing:
            raise ValueError(f"instance does not cover graph nodes {missing[:5]}")
        facts = instance.ground_truth.get("facts") if instance.task == "fact_propagation" else None
        self.fact_ids = tuple(sorted(facts)) if isinstance(facts, dict) else ()
        s = self.settings
        self.system = {
            v: prompts.system_prompt(v, self.roles[v], instance.task, self.neighbours[v],
                                     instance.private_info.get(v, ""),
                                     allow_broadcast=s.allow_broadcast,
                                     max_words=s.max_message_words)
            for v in self.nodes
        }

    # ------------------------------------------------------------------ helpers
    def _snapshot(self, r, memory, inbox, history, valid) -> dict:
        snap = {
            "round": r,
            "states": {str(v): memory[v] for v in self.nodes},
            "inbox": {str(v): [[s, t] for s, t in inbox[v]] for v in self.nodes},
            "history": {str(v): [list(h) for h in history[v]] for v in self.nodes},
            "last_valid": {str(v): valid[v] for v in self.nodes},
        }
        snap["sha256"] = canonical_sha256(snap)
        return snap

    def _parse(self, v: int, response) -> protocol.ParsedReply:
        s = self.settings
        return protocol.parse_reply(
            response.text, self.instance.task, self.neighbours[v], fact_ids=self.fact_ids,
            allow_broadcast=s.allow_broadcast, max_words=s.max_message_words,
            finish_reason=getattr(response, "finish_reason", None), error=response.error,
        )

    def _generate(self, r: int, batch: list[int], chats: dict[int, list[dict]],
                  shas: dict[int, str]) -> list[CallResult]:
        """Call the model for ``batch`` (with retries) and validate every reply."""
        s = self.settings
        attempts: dict[int, list[dict]] = {v: [] for v in batch}
        parsed: dict[int, protocol.ParsedReply] = {}
        current = {v: chats[v] for v in batch}
        active = list(batch)
        for attempt in range(s.max_retries + 1):
            requests = [
                EngineRequest(agent_id=v, messages=current[v], max_tokens=s.max_tokens,
                              temperature=s.temperature, seed=call_seed(s.seed, r, v, attempt),
                              call_id=call_id(r, v), round=r, attempt=attempt)
                for v in active
            ]
            responses = self.llm.generate(requests)
            if len(responses) != len(requests):
                raise LLMInfrastructureError(
                    f"backend returned {len(responses)} replies for {len(requests)} requests")
            for req, resp in zip(requests, responses, strict=True):
                v = req.agent_id
                if resp.agent_id != v:
                    raise LLMInfrastructureError("backend returned replies out of order")
                p = self._parse(v, resp)
                parsed[v] = p
                attempts[v].append({
                    "attempt": attempt, "status": p.status, "error": p.error,
                    "raw_text": resp.text, "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "latency_s": round(float(resp.latency_s or 0.0), 4),
                    "finish_reason": getattr(resp, "finish_reason", None), "seed": req.seed,
                    "extra": getattr(resp, "extra", None) or {},
                })
            active = [v for v in active if not parsed[v].ok]
            if not active:
                break
            for v in active:
                raw = attempts[v][-1]["raw_text"] or ""
                note = prompts.retry_note(parsed[v].status, parsed[v].error, raw)
                last = dict(chats[v][-1], content=chats[v][-1]["content"] + note)
                current[v] = chats[v][:-1] + [last]
        out = []
        for v in batch:
            p = parsed[v]
            out.append(CallResult(
                call_id=call_id(r, v), round=r, node_id=v, role=self.roles[v],
                prompt_sha256=shas[v], status=p.status, error=p.error,
                state=p.state if p.ok else {}, messages=p.messages if p.ok else {},
                sent=p.sent if p.ok else {}, dropped=p.dropped, truncated=p.truncated,
                broadcast=p.broadcast,
                notes=p.notes, attempts=attempts[v],
            ))
        return out

    def _round_record(self, r: int, results: list[CallResult], memory: dict,
                      calls_so_far: list[CallResult]) -> dict:
        final = {c.node_id: (c.state if c.parse_ok else {}) for c in results}
        partial = self._run_result(calls_so_far, final, 0.0)
        return {
            "round": r,
            "agents": len(results),
            "valid": sum(c.parse_ok for c in results),
            "invalid": sum(not c.parse_ok for c in results),
            "status_counts": dict(sorted(Counter(c.status for c in results).items())),
            "llm_calls": sum(len(c.attempts) for c in results),
            "retries": sum(c.retries for c in results),
            "messages_delivered": sum(len(c.messages) for c in results if c.parse_ok),
            "messages_dropped": sum(len(c.dropped) for c in results),
            "messages_truncated": sum(c.truncated for c in results),
            "broadcast_replies": sum(c.broadcast for c in results if c.parse_ok),
            "prompt_tokens": sum(c.prompt_tokens for c in results),
            "completion_tokens": sum(c.completion_tokens for c in results),
            "max_prompt_tokens": max((c.max_prompt_tokens for c in results), default=0),
            "inference_s": round(sum(c.latency_s for c in results), 3),
            "scores": self.task.score(self.instance, partial),
            "state_sha256": canonical_sha256({str(v): memory[v] for v in self.nodes}),
        }

    def _run_result(self, calls: list[CallResult], final: dict, wall: float) -> RunResult:
        meta = self.graph.graph
        records = [rec for c in calls for rec in c.call_records(self.run_id)]
        return RunResult(
            run_id=self.run_id, topology=meta.get("topology", "er"),
            n=int(meta.get("n", len(self.nodes))), task=self.instance.task,
            seed=self.instance.seed, removal=self.removal, wall_clock_s=wall,
            calls=records, final_answers=final,
        )

    # ------------------------------------------------------------------ main loop
    def run(self) -> EngineOutcome:
        s = self.settings
        memory = {v: copy.deepcopy(self.instance.initial_state.get(v, {})) for v in self.nodes}
        inbox: dict[int, list[tuple[int, str]]] = {v: [] for v in self.nodes}
        history: dict[int, list[tuple[str, str]]] = {v: [] for v in self.nodes}
        valid = {v: True for v in self.nodes}
        all_calls: list[CallResult] = []
        records: list[dict] = []
        results: dict[int, CallResult] = {}
        for r in range(1, s.rounds + 1):
            users, chats, shas = {}, {}, {}
            for v in self.nodes:
                data = prompts.round_data(self.instance.task, r, s.rounds, v, self.neighbours[v],
                                          memory[v], inbox[v], valid[v])
                users[v] = prompts.round_message(data, s.prompt_style)
                chats[v] = prompts.chat_messages(self.system[v], history[v], users[v])
                shas[v] = prompts.prompt_sha256(chats[v])
            if self.on_prompts:
                self.on_prompts(r, chats)
            results = {}
            todo = []
            for v in self.nodes:
                logged = self.cached.get(call_id(r, v))
                if logged is None:
                    todo.append(v)
                    continue
                if logged.prompt_sha256 != shas[v]:
                    raise ResumeMismatch(
                        f"{call_id(r, v)}: the prompt this code builds differs from the "
                        "logged one (code, prompt or configuration changed since the run "
                        "started); start a new run instead of resuming")
                results[v] = logged
            if todo and s.batch_size > 1:
                # Group prompts of similar length into the same batch (less padding on the
                # GPU). Calls within a round are independent, so order cannot change results.
                todo.sort(key=lambda v: (sum(len(m["content"]) for m in chats[v]), v))
            if todo:
                snapshot = self._snapshot(r, memory, inbox, history, valid)
                if self.on_round_start:
                    self.on_round_start(r, snapshot)
                for i in range(0, len(todo), s.batch_size):
                    reason = self.should_stop() if self.should_stop else None
                    if reason:
                        done = [results[v] for v in self.nodes if v in results]
                        return EngineOutcome(False, r - 1, all_calls + done, records,
                                             stop_reason=reason, snapshot=snapshot)
                    batch = todo[i:i + s.batch_size]
                    for res in self._generate(r, batch, chats, shas):
                        results[res.node_id] = res
                        if self.on_call:
                            self.on_call(res)
            # commit: deliver accepted messages and update memory, only now
            ordered = [results[v] for v in self.nodes]
            all_calls.extend(ordered)
            next_inbox: dict[int, list[tuple[int, str]]] = {v: [] for v in self.nodes}
            for res in ordered:
                if res.parse_ok:
                    memory[res.node_id] = res.state
                    for target, text in res.messages.items():
                        next_inbox[target].append((res.node_id, text))
                valid[res.node_id] = res.parse_ok
                echo = prompts.assistant_echo(memory[res.node_id], res.sent, res.parse_ok)
                kept = s.history_rounds - 1
                history[res.node_id] = ((history[res.node_id] + [(users[res.node_id], echo)])
                                        [-kept:] if kept else [])
            inbox = {v: sorted(msgs) for v, msgs in next_inbox.items()}
            record = self._round_record(r, ordered, memory, all_calls)
            records.append(record)
            if self.on_round:
                self.on_round(record)
        final = {v: (results[v].state if results[v].parse_ok else {}) for v in self.nodes}
        inference = sum(c.latency_s for c in all_calls)
        return EngineOutcome(True, s.rounds, all_calls, records,
                             result=self._run_result(all_calls, final, inference))


def run_network(
    graph: nx.Graph,
    instance: TaskInstance,
    llm: LLMClient,
    rounds: int = DEFAULT_ROUNDS,
    history_rounds: int = DEFAULT_HISTORY_ROUNDS,
) -> RunResult:
    """Contract entry point: run synchronous message passing and return every call.

    No files are written; use :mod:`neuromesh.runner` for logged, resumable runs.
    """
    settings = EngineSettings(rounds=rounds, history_rounds=history_rounds)
    outcome = RoundEngine(graph, instance, llm, settings).run()
    assert outcome.result is not None
    return outcome.result


__all__ = [
    "CallResult",
    "EngineOutcome",
    "EngineSettings",
    "ResumeMismatch",
    "RoundEngine",
    "call_id",
    "call_seed",
    "run_network",
]
