"""Reply validation: every malformed shape gets an honest status, nothing silent."""

from __future__ import annotations

import json

import pytest

from neuromesh.agents import protocol as p

NEIGHBOURS = [3, 7, 12]


def reply(state, messages=None):
    return json.dumps({"messages": messages if messages is not None else {"all": "hi"},
                       "state": state})


def parse(text, task="consensus", **kw):
    return p.parse_reply(text, task, NEIGHBOURS, **kw)


# ---------------------------------------------------------------- extraction and status
def test_clean_reply_is_ok_and_broadcast_reaches_every_neighbour():
    r = parse(reply({"vote": 1}, {"all": "I vote 1"}))
    assert r.ok and r.state == {"vote": 1}
    assert r.messages == {3: "I vote 1", 7: "I vote 1", 12: "I vote 1"}
    assert r.sent == {"all": "I vote 1"} and r.broadcast


def test_direct_message_overrides_broadcast_for_that_neighbour():
    r = parse(reply({"vote": 0}, {"all": "x", "7": "private"}))
    assert r.messages == {3: "x", 7: "private", 12: "x"}
    assert r.sent == {"all": "x", "7": "private"}


@pytest.mark.parametrize("wrapper", [
    "```json\n{body}\n```",
    "Sure, here it is: {body} Hope this helps.",
    "<think>I should vote 1. {{\"draft\": 1}}</think>\n{body}",
    "reasoning without an opening tag</think>{body}",
])
def test_fences_prose_and_reasoning_are_tolerated(wrapper):
    body = reply({"vote": 1})
    r = parse(wrapper.format(body=body))
    assert r.ok and r.state == {"vote": 1}


def test_last_complete_reply_object_wins():
    first, second = reply({"vote": 0}), reply({"vote": 1})
    r = parse(f"{first}\nCorrection: {second}")
    assert r.ok and r.state == {"vote": 1} and r.notes


@pytest.mark.parametrize(("text", "status"), [
    ("", p.EMPTY),
    ("   ", p.EMPTY),
    ("I vote one.", p.INVALID_JSON),
    ('{"messages": {"all": "hi"}, "state": {"vote": 1', p.INVALID_JSON),  # cut, no hint
    ('{"vote": 1}', p.SCHEMA_ERROR),                       # missing both keys
    ('{"messages": [], "state": {"vote": 1}}', p.SCHEMA_ERROR),
    ('{"messages": {}, "state": "1"}', p.SCHEMA_ERROR),
    ('{"messages": {}, "state": {"vote": 2}}', p.SCHEMA_ERROR),
    ('{"messages": {}, "state": {"vote": true}}', p.SCHEMA_ERROR),
    ('{"messages": {}, "state": {}}', p.SCHEMA_ERROR),
    ("{'messages': {}, 'state': {'vote': 1}}", p.INVALID_JSON),  # no JSON repair
])
def test_invalid_replies_get_specific_statuses(text, status):
    r = parse(text)
    assert r.status == status and not r.ok and r.error
    assert r.messages == {} and r.state == {}


def test_token_limit_cut_is_reported_as_truncated():
    cut = reply({"vote": 1})[:-5]
    assert parse(cut, finish_reason="length").status == p.TRUNCATED
    assert parse("", finish_reason="length").status == p.TRUNCATED


def test_backend_error_is_llm_error():
    r = parse(reply({"vote": 1}), error="CUDA out of memory")
    assert r.status == p.LLM_ERROR and not r.ok


def test_reasoning_mode_without_closing_tag_has_no_answer():
    draft = "I think the reply is " + reply({"vote": 1})
    assert parse(draft).ok  # default mode: an unclosed draft is not reasoning
    r = parse(draft, reasoning=True, finish_reason="length")
    assert r.status == p.TRUNCATED
    assert parse("<think>" + draft).status == p.INVALID_JSON  # unclosed <think> dropped


# ---------------------------------------------------------------- messages
def test_non_neighbours_and_bad_keys_are_dropped_and_logged():
    r = parse(reply({"vote": 1}, {"3": "ok", "99": "stranger", "bob": "?", "7": ""}))
    assert r.ok and r.messages == {3: "ok"}
    assert len(r.dropped) == 3


@pytest.mark.parametrize("key", ["agent 3", "Agent_3", "node-3", 3, " 3 "])
def test_common_neighbour_key_forms_are_accepted(key):
    text = json.dumps({"messages": {key: "hello"}, "state": {"vote": 0}})
    assert parse(text).messages == {3: "hello"}


def test_messages_are_capped_at_80_words():
    long = " ".join(f"w{i}" for i in range(100))
    r = parse(reply({"vote": 1}, {"all": long, "3": "short"}))
    assert r.ok and r.truncated == 1
    assert len(r.messages[7].split()) == 80 and r.messages[3] == "short"


def test_broadcast_can_be_disabled():
    r = p.parse_reply(reply({"vote": 1}, {"all": "x"}), "consensus", NEIGHBOURS,
                      allow_broadcast=False)
    assert r.ok and r.messages == {} and r.dropped


def test_structured_message_values_become_text():
    r = parse(reply({"vote": 1}, {"all": {"vote": 1}}))
    assert r.messages[3] == '{"vote":1}'


def test_agent_without_neighbours_sends_nothing():
    r = p.parse_reply(reply({"vote": 1}, {"all": "anyone?"}), "consensus", [])
    assert r.ok and r.messages == {} and r.sent == {}


# ---------------------------------------------------------------- task state
def test_consensus_vote_accepts_numeric_strings():
    assert parse(reply({"vote": "1"})).state == {"vote": 1}
    assert parse(reply({"vote": 0.0})).state == {"vote": 0}


def test_fact_state_normalises_keys_and_keeps_only_instance_facts():
    text = reply({"facts": {"f1": 4821, "F 2": "1234", "F9": "5555", "F3": None, "x": "1"}})
    r = p.parse_reply(text, "fact_propagation", NEIGHBOURS,
                      fact_ids=("F1", "F2", "F3", "F4", "F5"))
    assert r.ok and r.state == {"facts": {"F1": "4821", "F2": "1234"}}
    assert len(r.notes) == 2  # F9 and x dropped, visibly


def test_fact_state_must_be_an_object():
    assert parse(reply({"facts": ["4821"]}), "fact_propagation").status == p.SCHEMA_ERROR


def test_aggregation_state_normalises_network_names_and_sum():
    text = reply({"values": {"Visual": "12", "Dorsal Attention": 40, "default mode": 7,
                             "frontoparietal network": 30, "unknown": 5}, "sum": "89"})
    r = parse(text, "aggregation")
    assert r.ok
    assert r.state == {"values": {"visual": 12, "dorsal_attention": 40, "frontoparietal": 30,
                                  "default": 7}, "sum": 89}


def test_aggregation_sum_expression_is_dropped_not_fatal():
    r = parse(reply({"values": {"visual": 12}, "sum": "12+30"}), "aggregation")
    assert r.ok and r.state == {"values": {"visual": 12}} and r.notes


def test_aggregation_values_must_be_an_object():
    assert parse(reply({"values": 3}), "aggregation").status == p.SCHEMA_ERROR


# ---------------------------------------------------------------- retry notes (prompt v4)
def test_retry_note_names_a_formula_and_never_contains_task_content():
    from neuromesh.agents.prompts import retry_note

    raw = '{"messages": {"all": "x"}, "state": {"values": {"visual": 24}, "sum": 24+59}}'
    note = retry_note("invalid_json", "no valid JSON object found", raw)
    assert "formula" in note and "Keep all the information you know" in note
    assert "24" not in note and "59" not in note  # no content from the reply or the task
    assert "formula" not in retry_note("invalid_json", "no valid JSON object found", "prose")
    assert "too long" in retry_note("truncated", "cut off", raw)


def test_aggregation_prompt_asks_for_a_plain_integer_sum():
    from neuromesh.agents.prompts import system_prompt

    text = system_prompt(3, "frontoparietal", "aggregation", [1, 2], "secret")
    assert "never as a formula" in text and "single whole number" in text
