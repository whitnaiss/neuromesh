"""Deterministic rule-based mock: the real protocol without a GPU.

:class:`MockLLMClient` answers every round prompt the way Track C's reference
agents behave (``neuromesh.evaluation.reference``), but it has to work through
the real interface: it only reads the ``ROUND_DATA_JSON`` block of its own
prompt and its neighbours' *message texts*, and it replies with the JSON the
engine validates. So an engine run with this client must reproduce
``run_reference`` exactly (shifted by one round, see ``docs/pipeline_audit.md``);
the test suite checks that on every topology, task and size.

* fact_propagation - keep known facts, adopt facts from messages, broadcast them
* consensus - local majority of own vote and neighbours' votes; ties keep own
* aggregation - merge known values, report their sum, broadcast them

It also answers Track C's single-agent baseline prompts, and returns an empty
turn for any other prompt (the behaviour of the original placeholder).

:class:`FaultyMockClient` wraps it and corrupts chosen calls (invalid JSON,
wrong schema, non-neighbour targets, ...) for failure-handling tests.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable

from neuromesh.agents.prompts import extract_round_data
from neuromesh.contracts import LLMRequest, LLMResponse
from neuromesh.llm.base import ModelResponse

_FACT_LINE = re.compile(r"^(F\d+): .* is (\d+)\.\s*$", re.MULTILINE)
_VOTE_ITEM = re.compile(r"agent (\d+): ([01])")
_VALUE_LINE = re.compile(r"^(\w+) network: \w+ = (-?\d+)\s*$", re.MULTILINE)


def _text_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _decode(text: str) -> dict:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def rule_reply(data: dict) -> dict:
    """The reference-agent update for one round, as a protocol reply."""
    task, own = data["task"], data.get("your_state") or {}
    inbox = [_decode(m["text"]) for m in data.get("messages_received", [])]
    if task == "fact_propagation":
        facts = dict(own.get("facts") or {})
        for msg in inbox:
            for fid, code in (msg.get("facts") or {}).items():
                facts.setdefault(fid, code)
        state: dict = {"facts": dict(sorted(facts.items()))}
    elif task == "consensus":
        vote = int(own.get("vote", 0))
        votes = [vote] + [int(m["vote"]) for m in inbox if m.get("vote") in (0, 1)]
        ones, zeros = sum(votes), len(votes) - sum(votes)
        state = {"vote": vote if ones == zeros else int(ones > zeros)}
    elif task == "aggregation":
        values = dict(own.get("values") or {})
        for msg in inbox:
            for k, v in (msg.get("values") or {}).items():
                values.setdefault(k, v)
        state = {"values": values, "sum": sum(int(v) for v in values.values())}
    else:
        raise ValueError(f"unknown task {task!r}")
    messages = {}
    if data.get("neighbors"):
        messages = {"all": json.dumps(state, sort_keys=True, separators=(",", ":"))}
    return {"messages": messages, "state": state}


def baseline_reply(prompt: str) -> dict | None:
    """Answer Track C's single-agent baseline prompts (None if not one of them)."""
    if "You coordinate a group of agents" in prompt:
        votes = [int(b) for _, b in _VOTE_ITEM.findall(prompt)]
        return {"vote": int(sum(votes) * 2 > len(votes))}
    if "seven brain networks" in prompt and "You are the only agent" in prompt:
        values = {k: int(v) for k, v in _VALUE_LINE.findall(prompt)}
        return {"values": values, "sum": sum(values.values())}
    if "You are the only agent" in prompt:
        facts = dict(_FACT_LINE.findall(prompt))
        if facts:
            return {"facts": facts}
    return None


class MockLLMClient:
    """Rule-based agents behind the ``LLMClient`` interface (no GPU, deterministic)."""

    weights_id = "mock-rule-agents-v1"

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s

    def _one(self, r: LLMRequest) -> ModelResponse:
        prompt = r.messages[-1]["content"] if r.messages else ""
        data = extract_round_data(prompt)
        if data is not None:
            reply = rule_reply(data)
        else:
            reply = baseline_reply(prompt)
            if reply is None:
                reply = {"messages": {}, "state": {}}
        text = json.dumps(reply, sort_keys=True)
        if self.delay_s:
            time.sleep(self.delay_s)
        context = "".join(m.get("content", "") for m in r.messages)
        return ModelResponse(agent_id=r.agent_id, text=text, prompt_tokens=_text_tokens(context),
                             completion_tokens=_text_tokens(text), latency_s=self.delay_s,
                             finish_reason="stop")

    def generate(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        return [self._one(r) for r in requests]

    def describe(self) -> dict:
        return {"backend": "mock", "weights_id": self.weights_id, "delay_s": self.delay_s}


#: How :class:`FaultyMockClient` corrupts a reply, by fault name.
FAULTS: dict[str, Callable[[str, LLMRequest], tuple[str, str | None, str]]] = {
    "invalid_json": lambda text, r: (text[: max(1, len(text) // 2)], None, "stop"),
    "wrong_schema": lambda text, r: (json.dumps({"reply": "I agree"}), None, "stop"),
    "bad_state": lambda text, r: (json.dumps({"messages": {}, "state": {"vote": "maybe",
                                                                         "facts": [1],
                                                                         "values": 3}}),
                                  None, "stop"),
    "prose": lambda text, r: ("I think we should all agree.", None, "stop"),
    "empty": lambda text, r: ("", None, "stop"),
    "truncated": lambda text, r: (text[:-3], None, "length"),
    "error": lambda text, r: ("", "simulated backend error", "stop"),
    "fenced": lambda text, r: (f"Sure! Here is my reply:\n```json\n{text}\n```", None, "stop"),
    "think": lambda text, r: (f"<think>Let me consider my neighbours.</think>\n{text}",
                              None, "stop"),
    "non_neighbor": lambda text, r: (_add_message(text, "999", "hello stranger"), None, "stop"),
    "long_message": lambda text, r: (_add_message(text, "all", " ".join(["word"] * 120)),
                                     None, "stop"),
}


def _add_message(text: str, key: str, value: str) -> str:
    obj = _decode(text)
    obj.setdefault("messages", {})[key] = value
    return json.dumps(obj, sort_keys=True)


class FaultyMockClient:
    """Corrupt selected calls of an inner client, deterministically.

    ``plan`` maps ``"<call_id>"`` or ``"<call_id>#<attempt>"`` to a fault name;
    ``rate`` corrupts that fraction of first attempts (chosen by hashing the
    call id with ``seed``) with ``rate_fault``. Retries are clean unless planned.
    """

    def __init__(self, inner=None, plan: dict[str, str] | None = None, rate: float = 0.0,
                 rate_fault: str = "invalid_json", seed: int = 0) -> None:
        self.inner = inner or MockLLMClient()
        self.plan = dict(plan or {})
        self.rate, self.rate_fault, self.seed = rate, rate_fault, seed
        unknown = set(self.plan.values()) - set(FAULTS) - {None}
        if unknown or rate_fault not in FAULTS:
            raise ValueError(f"unknown fault(s): {sorted(unknown | {rate_fault} - set(FAULTS))}")
        self.weights_id = f"{getattr(self.inner, 'weights_id', 'inner')}+faults"

    def _fault_for(self, r: LLMRequest) -> str | None:
        cid, attempt = getattr(r, "call_id", ""), getattr(r, "attempt", 0)
        if f"{cid}#{attempt}" in self.plan:
            return self.plan[f"{cid}#{attempt}"]
        if attempt == 0 and cid in self.plan:
            return self.plan[cid]
        if attempt == 0 and self.rate > 0 and cid:
            h = int(hashlib.sha256(f"{self.seed}|{cid}".encode()).hexdigest()[:8], 16)
            if h / 0xFFFFFFFF < self.rate:
                return self.rate_fault
        return None

    def generate(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        out = []
        for r, resp in zip(requests, self.inner.generate(requests), strict=True):
            fault = self._fault_for(r)
            if fault:
                text, error, finish = FAULTS[fault](resp.text, r)
                resp = ModelResponse(agent_id=r.agent_id, text=text, error=error,
                                     prompt_tokens=resp.prompt_tokens,
                                     completion_tokens=_text_tokens(text) if text else 0,
                                     latency_s=resp.latency_s, finish_reason=finish,
                                     extra={"injected_fault": fault})
            out.append(resp)
        return out

    def describe(self) -> dict:
        return {"backend": "mock-faulty", "weights_id": self.weights_id, "rate": self.rate,
                "rate_fault": self.rate_fault, "plan": self.plan}


__all__ = ["FAULTS", "FaultyMockClient", "MockLLMClient", "baseline_reply", "rule_reply"]
