"""Role prompts, task instructions and the per-round message (Track B).

Every prompt is a pure function of the agent's round-start snapshot: its own
private information, its current state, the messages its neighbours sent in the
previous round, and its last few exchanges. Nothing about other agents' private
information, the answer key or other agents' same-round replies can reach it.

The round data block ``ROUND_DATA_JSON: {...}`` is machine readable on purpose:
real models read it as JSON, and the rule-based mock client parses it.

``PROMPT_VERSION`` is part of every experiment's identity. Change it whenever a
prompt text changes, so a resumed run never mixes prompt versions (resume also
checks a hash of every logged prompt).
"""

from __future__ import annotations

import hashlib
import json
import re

from neuromesh.contracts import INPUT_ROLE, MAX_MESSAGE_WORDS, READOUT_ROLE, YEO7

#: History: v1 (Dec 2) -> v2: in local Qwen2.5-7B runs, agents that had received nothing
#: invented fact codes in round 1 (copying the shape of the populated example state) and the
#: invented codes spread. v2 states that an agent with nothing received reports an empty
#: state and shows that case first in the examples. v1 runs are kept and labelled by version.
#: v2 -> v3: some agents then wrote messages like "Passing on the facts I know." without the
#: codes, as if neighbours could see their state. v3 says that neighbours receive only message
#: text and gives each task a content-bearing message template.
#: v3 -> v4: Qwen3-8B on Explorer sometimes wrote the aggregation sum as a formula
#: ("sum": 20+59+...), which is not JSON, and the generic retry note made some agents answer
#: again with fewer values. v4 asks for the sum as one plain integer, and the retry note names
#: the specific format problem and asks the agent to keep everything it knows.
PROMPT_VERSION = "nm-prompt-v4"
DATA_MARKER = "ROUND_DATA_JSON: "

ROLE_LABEL = {
    "visual": "Visual",
    "somatomotor": "Somatomotor",
    "dorsal_attention": "Dorsal Attention",
    "ventral_attention": "Ventral Attention",
    "limbic": "Limbic",
    "frontoparietal": "Frontoparietal",
    "default": "Default Mode",
}

#: Network duties, task-neutral (progress report: Visual relays input,
#: Frontoparietal integrates and answers, the others route, weigh, verify or remember).
ROLE_DUTY = {
    "visual": "You receive outside input first. Relay what you know accurately to your "
              "neighbours.",
    "somatomotor": "You route information. Pass what you know on to your neighbours clearly.",
    "dorsal_attention": "You select what matters. Pass on the information your neighbours "
                        "report most consistently.",
    "ventral_attention": "You verify. Watch for new or conflicting information and point it "
                         "out to your neighbours.",
    "limbic": "You weigh evidence. Prefer stable, well-supported information and decisions.",
    "frontoparietal": "You integrate. Combine everything your neighbours tell you into the "
                      "final answer, and keep your state complete and correct.",
    "default": "You remember. Keep useful information from earlier rounds and remind your "
               "neighbours of it.",
}

TASK_TITLE = {
    "fact_propagation": "Fact propagation",
    "consensus": "Consensus",
    "aggregation": "Distributed aggregation",
}

TASK_RULES = {
    "fact_propagation": (
        "Five fictional facts, F1 to F5, each with a 4-digit code, start with the Visual "
        "agents. Goal: by the last round every agent, and above all every Frontoparietal "
        "agent, knows all five codes exactly. Keep every fact you know in state.facts. "
        "Only include codes you actually received, from your private information or from a "
        "message; never guess, invent or alter a code. Until you receive a fact, leave it "
        "out: an agent that has received nothing reports {\"facts\": {}}. Pass the facts you "
        "know on to your neighbours."
    ),
    "consensus": (
        "Every agent starts with a private vote, 0 or 1. Goal: by the last round all agents "
        "in the whole network hold the same vote. Keep your current vote in state.vote. Tell "
        "your neighbours your vote and use their messages to decide whether to keep or change "
        "it."
    ),
    "aggregation": (
        "Each of the seven brain networks (" + ", ".join(YEO7) + ") holds one secret integer "
        "that only its own agents know at the start. Goal: by the last round every "
        "Frontoparietal agent knows all seven values and their sum. Keep every value you know "
        "in state.values and the sum of the values you know in state.sum. Write state.sum as "
        "one plain whole number that you have already added up, never as a formula (no + "
        "signs inside the JSON). Only include values you actually received; never guess or "
        "invent a value. Share the values you know with your neighbours."
    ),
}

STATE_FORMAT = {
    "fact_propagation": '"state": {"facts": {"F1": "<code>", ...}} with every fact you know',
    "consensus": '"state": {"vote": <0 or 1>}',
    "aggregation": ('"state": {"values": {"<network>": <integer>, ...}, "sum": <integer>}, '
                    "where sum is a single whole number, not a formula"),
}

#: What a message should carry, per task (neighbours never see the sender's state).
MESSAGE_HINT = {
    "fact_propagation": "<every fact you know, written as F1=<code>; or: no facts yet>",
    "consensus": "<your current vote and, briefly, why>",
    "aggregation": "<every value you know, written as network=<integer>>",
}

#: Example states, shown in this order. The first fact-propagation example is the empty
#: state (see the v2 note on PROMPT_VERSION); no example contains real-looking values.
EXAMPLE_STATES = {
    "fact_propagation": [("before you have received any fact", '{"facts": {}}'),
                         ("after receiving F2", '{"facts": {"F2": "<the code you received>"}}')],
    "consensus": [("", '{"vote": <0 or 1>}')],
    "aggregation": [("", '{"values": {"<network>": <integer>, ...}, "sum": <integer>}')],
}


def _ids(nodes: list[int]) -> str:
    return ", ".join(str(v) for v in nodes)


def system_prompt(
    agent_id: int,
    role: str,
    task: str,
    neighbours: list[int],
    private_info: str,
    *,
    allow_broadcast: bool = True,
    max_words: int = MAX_MESSAGE_WORDS,
) -> str:
    """Instructions an agent keeps for the whole run (its 'system' message)."""
    if neighbours:
        contact = f"Your neighbours are agents {_ids(neighbours)}. Nobody else can hear you."
        first = str(neighbours[0])
        if allow_broadcast:
            routing = (f'Use the key "all" to send one text to every neighbour, or a '
                       f'neighbour\'s id (for example "{first}") for a private message.')
        else:
            routing = f'Use a neighbour\'s id (for example "{first}") as the key.'
    else:
        contact = "You have no neighbours, so nobody can receive your messages."
        routing = 'Use an empty object: "messages": {}.'
    duty = ROLE_DUTY[role]
    if role == INPUT_ROLE and task == "fact_propagation":
        duty += " You are an input agent for this task."
    if role == READOUT_ROLE:
        duty += " Your state is read out as the network's answer."
    hint = MESSAGE_HINT[task]
    example_msgs = f'{{"all": "{hint}"}}' if (neighbours and allow_broadcast) else (
        f'{{"{neighbours[0]}": "{hint}"}}' if neighbours else "{}"
    )
    lines = [
        f"You are agent {agent_id} in a network of AI agents that can only talk to their "
        "direct neighbours.",
        f"Your role: the {ROLE_LABEL[role]} network. {duty}",
        "",
        f"TASK ({TASK_TITLE[task]}): {TASK_RULES[task]}",
        "",
        contact,
    ]
    if private_info:
        lines += ["", f"Private information (only you have it): {private_info}"]
    lines += [
        "",
        "Every round you receive the messages your neighbours sent in the previous round. "
        "Your neighbours cannot see your state: they receive only the text of your messages, "
        "so write the information you want to share into the message itself. "
        "Reply with exactly one JSON object and nothing else:",
        '{"messages": {...}, "state": {...}}',
        f'- "messages": maps a recipient to the text it receives. {routing} '
        f"Each message has at most {max_words} words.",
        f"- {STATE_FORMAT[task]}",
    ]
    for label, state in EXAMPLE_STATES[task]:
        head = f"Example reply ({label}):" if label else "Example reply:"
        lines.append(f'{head} {{"messages": {example_msgs}, "state": {state}}}')
    lines.append("Replace every <...> with real values you know. No markdown, no code fences, "
                 "no text outside the JSON object.")
    return "\n".join(lines)


def round_data(
    task: str,
    round_index: int,
    rounds_total: int,
    agent_id: int,
    neighbours: list[int],
    state: dict,
    inbox: list[tuple[int, str]],
    previous_valid: bool,
) -> dict:
    """The structured part of a round message (also what the mock client reads)."""
    return {
        "task": task,
        "round": round_index,
        "rounds_total": rounds_total,
        "you": agent_id,
        "neighbors": list(neighbours),
        "your_state": state,
        "messages_received": [{"from": s, "text": t} for s, t in inbox],
        "your_previous_reply_was_valid": previous_valid,
    }


def round_message(data: dict, style: str = "standard") -> str:
    """User message for one round, built from :func:`round_data`."""
    r, total = data["round"], data["rounds_total"]
    head = f"Round {r} of {total}."
    if r == 1:
        head += (" No messages yet: this is the first round, so you know only your private "
                 "information.")
    elif r == total:
        head += " This is the last round: your state now is your final answer."
    if not data["your_previous_reply_was_valid"]:
        head += " Your previous reply was invalid and was discarded."
    tail = 'Reply with one JSON object: {"messages": {...}, "state": {...}}.'
    if style == "reasoning":
        tail = ("Think briefly, then after your reasoning output only the JSON object "
                '{"messages": {...}, "state": {...}}.')
    body = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{head}\n{DATA_MARKER}{body}\n{tail}"


def assistant_echo(state: dict, sent: dict[str, str], valid: bool) -> str:
    """What the agent 'said' in a past round, as kept in its history.

    Always the validated, canonical JSON (never raw reasoning), with messages as
    the agent wrote them (``"all"`` stays one entry, so a hub's history does not
    repeat its broadcast once per neighbour). An invalid reply is remembered as
    no messages and the unchanged state, which is what the network received.
    """
    shown = dict(sorted(sent.items())) if valid else {}
    return json.dumps({"messages": shown, "state": state}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def chat_messages(system: str, history: list[tuple[str, str]], user: str) -> list[dict]:
    """``[system, (user, assistant) * history, user]`` in OpenAI chat format."""
    msgs = [{"role": "system", "content": system}]
    for past_user, past_reply in history:
        msgs += [{"role": "user", "content": past_user},
                 {"role": "assistant", "content": past_reply}]
    msgs.append({"role": "user", "content": user})
    return msgs


#: A number followed by an arithmetic operator inside a JSON value, e.g. "sum": 20+59.
_FORMULA = re.compile(r":\s*-?\d+(?:\.\d+)?\s*[+*/]\s*\d")


def retry_note(status: str, error: str | None, raw: str = "") -> str:
    """Appended to the round message when an invalid reply is retried.

    It names the format problem when it can be recognised in the raw reply, and asks the
    agent to keep everything it knows. It never contains task content or answers.
    """
    note = f"\n\nYour last answer could not be used ({error or status})."
    if status == "truncated":
        note += ' It was too long: use the key "all" for one shared message and keep it short.'
    elif _FORMULA.search(raw or ""):
        note += (" It contained a formula where a number belongs: every number in the JSON "
                 "must be one plain whole number that you have already worked out.")
    elif status in ("invalid_json", "schema_error"):
        note += (" It must be exactly one valid JSON object with double quotes, plain numbers "
                 "and no comments.")
    note += " Keep all the information you know; only fix the format."
    return note + ' Reply again with only the JSON object {"messages": {...}, "state": {...}}.'


def prompt_sha256(messages: list[dict]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def extract_round_data(text: str) -> dict | None:
    """Parse the ``ROUND_DATA_JSON`` block of a round message (None if absent)."""
    at = text.rfind(DATA_MARKER)
    if at < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text, at + len(DATA_MARKER))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


__all__ = [
    "DATA_MARKER",
    "PROMPT_VERSION",
    "ROLE_DUTY",
    "ROLE_LABEL",
    "TASK_RULES",
    "assistant_echo",
    "chat_messages",
    "extract_round_data",
    "prompt_sha256",
    "retry_note",
    "round_data",
    "round_message",
    "system_prompt",
]
