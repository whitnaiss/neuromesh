"""Agent reply protocol: find, validate and normalise one agent's JSON reply.

Every round each agent must answer with one JSON object::

    {"messages": {"all": "<text>", "<neighbour id>": "<text>"}, "state": {...}}

``messages`` maps a recipient to the text it receives. ``"all"`` sends one text to
every neighbour; a neighbour's own key overrides ``"all"`` for that neighbour.
``state`` holds the task state that Track C's scorers read (``docs/track_c.md``):

* ``fact_propagation``: ``{"facts": {"F1": "4821", ...}}``
* ``consensus``: ``{"vote": 0 | 1}``
* ``aggregation``: ``{"values": {"visual": 12, ...}, "sum": 345}``

Validation, in order (the first failure decides the status):

1. ``llm_error`` - the backend reported an error for this call.
2. ``empty`` - the reply has no text.
3. Extraction - ``<think>...</think>`` blocks and any text before a final
   ``</think>`` are removed; the **last** JSON object that has both ``messages``
   and ``state`` is used (code fences and surrounding prose are tolerated).
   No parseable object: ``invalid_json`` (or ``truncated`` if the backend says
   the token limit was hit). Objects found but none with both keys:
   ``schema_error``.
4. ``messages`` and ``state`` must be objects, and ``state`` must carry the
   task fields with valid types, else ``schema_error``.

A reply that passes is ``ok``. Problems with individual messages never reject
the reply: messages to non-neighbours or with unusable keys are dropped, and
texts over the word cap are cut to the cap. Every such action is counted, so
nothing is changed silently. No JSON repair (trailing commas, single quotes)
is attempted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from neuromesh.contracts import MAX_MESSAGE_WORDS, YEO7
from neuromesh.tasks._common import as_int

#: Bump when validation rules change; part of every experiment's identity.
PROTOCOL_VERSION = "nm-protocol-v1"

OK = "ok"
LLM_ERROR = "llm_error"
EMPTY = "empty"
INVALID_JSON = "invalid_json"
TRUNCATED = "truncated"
SCHEMA_ERROR = "schema_error"
STATUSES = (OK, LLM_ERROR, EMPTY, INVALID_JSON, TRUNCATED, SCHEMA_ERROR)

#: Keys meaning "send this text to every neighbour".
BROADCAST_KEYS = frozenset({"all", "*", "everyone", "broadcast", "neighbors", "neighbours"})

_AGENT_KEY = re.compile(r"^(?:agent|node|neighbou?r)?[\s_#:-]*(\d+)$", re.IGNORECASE)
_FACT_KEY = re.compile(r"^f[\s_-]?(\d+)$", re.IGNORECASE)
_NETWORK_ALIASES = {"default_mode": "default", "dmn": "default", "fpn": "frontoparietal",
                    "fronto_parietal": "frontoparietal", "somato_motor": "somatomotor",
                    "dorsalattention": "dorsal_attention", "ventralattention": "ventral_attention"}


@dataclass
class ParsedReply:
    """Outcome of validating one reply. ``messages`` maps recipient id -> text."""

    status: str
    error: str | None = None
    state: dict = field(default_factory=dict)
    messages: dict[int, str] = field(default_factory=dict)  # delivered, by recipient
    sent: dict[str, str] = field(default_factory=dict)  # as written: "all" and/or ids
    dropped: list[str] = field(default_factory=list)
    truncated: int = 0
    broadcast: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == OK


# --------------------------------------------------------------------------- extraction
def strip_reasoning(text: str, reasoning: bool = False) -> str:
    """Return the final-answer part of a reply.

    Everything up to the last ``</think>`` is reasoning. Without one, an
    unclosed ``<think>`` starts reasoning that never ended. For a reasoning
    model (``reasoning=True``) whose template opens the think block itself, a
    reply without ``</think>`` has no final answer at all, so ``""`` is returned.
    """
    lower = text.lower()
    close = lower.rfind("</think>")
    if close >= 0:
        return text[close + len("</think>"):]
    if reasoning:
        return ""
    opening = lower.find("<think>")
    return text[:opening] if opening >= 0 else text


def json_objects_at(text: str) -> list[tuple[int, dict]]:
    """``(start, object)`` for every JSON object starting at some ``{``, in order.

    Objects nested inside an earlier match are skipped, so a reply object is
    returned once rather than once per inner brace.
    """
    decoder = json.JSONDecoder()
    found: list[tuple[int, dict]] = []
    end_of_last = -1
    for match in re.finditer(r"\{", text):
        start = match.start()
        if start < end_of_last:
            continue
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found.append((start, obj))
            end_of_last = end
    return found


def json_objects(text: str) -> list[dict]:
    return [obj for _, obj in json_objects_at(text)]


# --------------------------------------------------------------------------- task state
def network_name(key: object) -> str:
    """Normalise a network label: ``"Dorsal Attention"`` -> ``"dorsal_attention"``."""
    name = re.sub(r"[\s\-]+", "_", str(key).strip().lower())
    name = re.sub(r"_?network$", "", name)
    return _NETWORK_ALIASES.get(name, name)


def _code_text(value: object) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def normalise_state(
    task: str, state: dict, fact_ids: tuple[str, ...] = ()
) -> tuple[dict, str, list[str]]:
    """Return ``(normalised_state, error, notes)``; ``error`` is ``""`` when valid.

    ``fact_ids`` are the fact labels of the instance (e.g. F1..F5); only their
    *names* are used, never their values. ``notes`` lists entries that were
    dropped (unknown keys, non-numeric values) so nothing disappears silently.
    """
    notes: list[str] = []
    if task == "fact_propagation":
        facts = state.get("facts")
        if not isinstance(facts, dict):
            return {}, "state.facts must be an object like {\"F1\": \"<code>\"}", notes
        allowed = set(fact_ids)
        out: dict[str, str] = {}
        for key, value in facts.items():
            match = _FACT_KEY.match(str(key).strip())
            fid = f"F{int(match.group(1))}" if match else None
            code = _code_text(value)
            if fid and (not allowed or fid in allowed) and code is not None:
                out[fid] = code
            elif value not in (None, ""):
                notes.append(f"dropped state.facts[{key!r}]")
        return {"facts": dict(sorted(out.items()))}, "", notes
    if task == "consensus":
        vote = as_int(state.get("vote"))
        if vote not in (0, 1):
            return {}, "state.vote must be 0 or 1", notes
        return {"vote": vote}, "", notes
    if task == "aggregation":
        values = state.get("values")
        if not isinstance(values, dict):
            return {}, "state.values must be an object like {\"visual\": <int>}", notes
        known: dict[str, int] = {}
        for key, value in values.items():
            name, number = network_name(key), as_int(value)
            if name in YEO7 and number is not None:
                known[name] = number
            elif value not in (None, ""):
                notes.append(f"dropped state.values[{key!r}]")
        out_state: dict = {"values": {k: known[k] for k in YEO7 if k in known}}
        total = as_int(state.get("sum"))
        if total is not None:
            out_state["sum"] = total
        elif state.get("sum") not in (None, ""):
            notes.append("dropped non-integer state.sum")
        return out_state, "", notes
    raise ValueError(f"unknown task {task!r}")


# --------------------------------------------------------------------------- messages
def _message_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value).strip()


def cap_words(text: str, max_words: int) -> tuple[str, bool]:
    """Cut ``text`` to ``max_words`` whitespace-separated words."""
    words = text.split()
    if len(words) <= max_words:
        return text, False
    return " ".join(words[:max_words]), True


def normalise_messages(
    messages: dict,
    neighbours: list[int] | set[int],
    allow_broadcast: bool = True,
    max_words: int = MAX_MESSAGE_WORDS,
) -> tuple[dict[int, str], list[str], int, bool, dict[str, str]]:
    """Route a ``messages`` object.

    Returns ``(recipient -> text, dropped, n_truncated, broadcast, sent)`` where
    ``sent`` is the accepted messages as the agent wrote them (``"all"`` and/or
    neighbour ids), which is what its own history shows.
    """
    allowed = {int(u) for u in neighbours}
    dropped: list[str] = []
    truncated = 0
    broadcast_text: str | None = None
    direct: dict[int, str] = {}
    for key, value in messages.items():
        text = _message_text(value)
        label = str(key).strip()
        if not text:
            dropped.append(f"{label}: empty text")
            continue
        text, cut = cap_words(text, max_words)
        if label.lower() in BROADCAST_KEYS:
            if not allow_broadcast:
                dropped.append(f"{label}: broadcast disabled")
            elif broadcast_text is None:
                broadcast_text = text
                truncated += int(cut)
            else:
                dropped.append(f"{label}: second broadcast key")
            continue
        match = _AGENT_KEY.match(label)
        if not match:
            dropped.append(f"{label}: not a neighbour id")
            continue
        target = int(match.group(1))
        if target not in allowed:
            dropped.append(f"{label}: not a neighbour")
            continue
        direct[target] = text
        truncated += int(cut)
    routed: dict[int, str] = {}
    sent: dict[str, str] = {}
    if broadcast_text is not None and allowed:
        routed = {u: broadcast_text for u in sorted(allowed)}
        sent["all"] = broadcast_text
    routed.update(direct)
    sent.update({str(k): v for k, v in sorted(direct.items())})
    return dict(sorted(routed.items())), dropped, truncated, broadcast_text is not None, sent


# --------------------------------------------------------------------------- reply
def parse_reply(
    text: str | None,
    task: str,
    neighbours: list[int] | set[int],
    *,
    fact_ids: tuple[str, ...] = (),
    allow_broadcast: bool = True,
    max_words: int = MAX_MESSAGE_WORDS,
    finish_reason: str | None = None,
    error: str | None = None,
    reasoning: bool = False,
) -> ParsedReply:
    """Validate one raw model reply. Never raises on bad model output.

    ``reasoning=True`` is for models whose output is reasoning until ``</think>``
    (DeepSeek-R1 distills): without that tag there is no final answer.
    """
    if error:
        return ParsedReply(LLM_ERROR, error=str(error))
    if not text or not text.strip():
        status = TRUNCATED if finish_reason == "length" else EMPTY
        return ParsedReply(status, error="reply has no text")
    body = strip_reasoning(text, reasoning)
    if reasoning and not body.strip():
        status = TRUNCATED if finish_reason == "length" else INVALID_JSON
        return ParsedReply(status, error="no final answer after the reasoning (missing </think>)")
    found = json_objects_at(body)
    candidates = [o for _, o in found if "messages" in o and "state" in o]
    if not candidates:
        if finish_reason == "length":
            return ParsedReply(TRUNCATED, error="cut off at the token limit before valid JSON")
        # Wrong *shape* only if the reply's first {...} is itself valid JSON; an inner
        # fragment of a broken object does not make the reply valid JSON.
        if found and found[0][0] == body.find("{"):
            return ParsedReply(SCHEMA_ERROR,
                               error='no JSON object with both "messages" and "state"')
        return ParsedReply(INVALID_JSON, error="no valid JSON object found")
    reply = candidates[-1]
    notes = [f"{len(candidates)} reply objects; used the last"] if len(candidates) > 1 else []
    if not isinstance(reply["messages"], dict):
        return ParsedReply(SCHEMA_ERROR, error='"messages" must be an object')
    if not isinstance(reply["state"], dict):
        return ParsedReply(SCHEMA_ERROR, error='"state" must be an object')
    state, problem, state_notes = normalise_state(task, reply["state"], fact_ids)
    if problem:
        return ParsedReply(SCHEMA_ERROR, error=problem)
    routed, dropped, truncated, broadcast, sent = normalise_messages(
        reply["messages"], neighbours, allow_broadcast, max_words
    )
    return ParsedReply(OK, state=state, messages=routed, sent=sent, dropped=dropped,
                       truncated=truncated, broadcast=broadcast, notes=notes + state_notes)


__all__ = [
    "BROADCAST_KEYS",
    "EMPTY",
    "INVALID_JSON",
    "LLM_ERROR",
    "OK",
    "PROTOCOL_VERSION",
    "SCHEMA_ERROR",
    "STATUSES",
    "TRUNCATED",
    "ParsedReply",
    "cap_words",
    "json_objects",
    "network_name",
    "normalise_messages",
    "normalise_state",
    "parse_reply",
    "strip_reasoning",
]
