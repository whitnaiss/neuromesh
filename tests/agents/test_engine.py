"""Round engine: synchrony, neighbour-only delivery, privacy, history and failure handling."""

from __future__ import annotations

import json

import pytest

from neuromesh.agents import EngineSettings, RoundEngine, run_network
from neuromesh.agents.prompts import extract_round_data
from neuromesh.contracts import RemovalSpec, RunResult
from neuromesh.graphs import assign_roles, generate_graph, remove_nodes
from neuromesh.llm import FaultyMockClient, MockLLMClient
from neuromesh.llm.base import LLMInfrastructureError, ModelResponse
from neuromesh.tasks import get_task


def make(topology="er", n=14, task="consensus", seed=0):
    graph = assign_roles(generate_graph(topology, n, seed=seed), seed=seed)
    return graph, get_task(task).make_instance(graph, seed)


def prompt_text(request) -> str:
    return "\n".join(m["content"] for m in request.messages)


class Recorder:
    """Wraps a client and keeps every request it was sent."""

    def __init__(self, inner):
        self.inner, self.requests = inner, []

    def generate(self, requests):
        self.requests.extend(requests)
        return self.inner.generate(requests)


class CanaryClient:
    """Valid consensus replies whose broadcast carries a unique, traceable canary."""

    def generate(self, requests):
        return [ModelResponse(agent_id=r.agent_id, text=json.dumps({
            "messages": {"all": canary(r.round, r.agent_id)}, "state": {"vote": 0}}))
            for r in requests]


def canary(round_index: int, node: int) -> str:
    return f"<CANARY r{round_index} n{node}>"


# ---------------------------------------------------------------- synchrony and routing
@pytest.mark.parametrize("topology", ["er", "ws", "ba", "modular", "yeo_sbm"])
def test_no_same_round_leakage_and_neighbour_only_delivery(topology):
    graph, instance = make(topology, 28)
    client = Recorder(CanaryClient())
    RoundEngine(graph, instance, client, EngineSettings(rounds=4, batch_size=5)).run()
    assert len(client.requests) == 28 * 4
    for req in client.requests:
        u, r, text = req.agent_id, req.round, prompt_text(req)
        neighbours = set(graph.neighbors(u))
        for v in graph.nodes:
            for past in range(1, 5):
                seen = canary(past, v) in text
                if past >= r:
                    assert not seen, f"round {r} prompt of {u} saw round-{past} output of {v}"
                elif v not in neighbours and v != u:  # own past messages are in history
                    assert not seen, f"{u} saw a message from non-neighbour {v}"
        inbox = extract_round_data(req.messages[-1]["content"])["messages_received"]
        expected = sorted(neighbours) if r > 1 else []
        assert [m["from"] for m in inbox] == expected
        assert all(m["text"] == canary(r - 1, m["from"]) for m in inbox)


def test_results_do_not_depend_on_batch_size():
    graph, instance = make("ba", 28, "aggregation")
    outs = [RoundEngine(graph, instance, MockLLMClient(),
                        EngineSettings(rounds=6, batch_size=b)).run() for b in (1, 4, 28)]
    records = [[c.to_record() for c in o.calls] for o in outs]
    assert records[0] == records[1] == records[2]


def test_rounds_produce_one_turn_per_agent_and_round():
    graph, instance = make("ws", 14, "fact_propagation")
    result = run_network(graph, instance, MockLLMClient(), rounds=10)
    assert isinstance(result, RunResult)
    assert len(result.calls) == 14 * 10
    assert {(c.round, c.node_id) for c in result.calls} == {
        (r, v) for r in range(1, 11) for v in graph.nodes}
    assert set(result.final_answers) == set(graph.nodes)


# ---------------------------------------------------------------- privacy
@pytest.mark.parametrize("topology", ["er", "ws", "ba", "modular", "yeo_sbm"])
def test_fact_codes_never_reach_an_agent_before_they_could_travel_there(topology):
    graph, instance = make(topology, 56, "fact_propagation", seed=1)
    codes = [f["value"] for f in instance.ground_truth["facts"].values()]
    hops = {int(k): d for k, d in instance.ground_truth["hop_distance"].items()}
    client = Recorder(MockLLMClient())
    RoundEngine(graph, instance, client, EngineSettings(rounds=10)).run()
    arrived = False
    for req in client.requests:
        text = prompt_text(req)
        has_code = any(code in text for code in codes)
        if hops[req.agent_id] > req.round - 1:  # needs more hops than rounds so far
            assert not has_code, f"agent {req.agent_id} saw a code in round {req.round}"
        elif req.round > 1 and hops[req.agent_id] == req.round - 1:
            arrived = arrived or has_code
    assert arrived  # and the ideal relays do deliver as early as possible


def test_private_information_appears_only_in_the_owners_system_prompt():
    graph, instance = make("er", 14, "consensus")
    client = Recorder(CanaryClient())
    RoundEngine(graph, instance, client, EngineSettings(rounds=2)).run()
    for req in client.requests:
        system = req.messages[0]["content"]
        assert instance.private_info[req.agent_id] in system
        assert f"You are agent {req.agent_id} " in system


# ---------------------------------------------------------------- history window
@pytest.mark.parametrize(("history", "expected"), [(3, [2, 4, 6, 6, 6]), (2, [2, 4, 4, 4, 4]),
                                                  (1, [2, 2, 2, 2, 2])])
def test_history_window(history, expected):
    graph, instance = make("er", 7)
    client = Recorder(MockLLMClient())
    RoundEngine(graph, instance, client, EngineSettings(rounds=5, history_rounds=history)).run()
    for r in range(1, 6):
        lengths = {len(q.messages) for q in client.requests if q.round == r}
        assert lengths == {expected[r - 1]}
    roles = [m["role"] for m in client.requests[-1].messages]
    assert roles[0] == "system" and roles[-1] == "user"


# ---------------------------------------------------------------- invalid replies
def test_invalid_reply_sends_nothing_scores_empty_and_keeps_memory():
    graph, instance = make("er", 14, "consensus")
    bad = "r03-n002"
    client = Recorder(FaultyMockClient(plan={f"{bad}#0": "invalid_json",
                                             f"{bad}#1": "invalid_json"}))
    out = RoundEngine(graph, instance, client, EngineSettings(rounds=5)).run()
    call = next(c for c in out.calls if c.call_id == bad)
    assert call.status == "invalid_json" and not call.parse_ok and call.retries == 1
    assert call.messages == {} and call.state == {} and len(call.attempts) == 2
    # nobody hears agent 2 in round 4
    for req in client.requests:
        if req.round == 4 and req.attempt == 0:
            inbox = extract_round_data(req.messages[-1]["content"])["messages_received"]
            assert 2 not in [m["from"] for m in inbox]
    # agent 2 keeps its round-2 state in memory and is told its reply was discarded
    r2 = next(c for c in out.calls if c.call_id == "r02-n002")
    own = next(q for q in client.requests if q.call_id == "r04-n002")
    data = extract_round_data(own.messages[-1]["content"])
    assert data["your_state"] == r2.state and data["your_previous_reply_was_valid"] is False
    # for scoring, both attempts are failed rows with an empty state
    rows = [c for c in out.result.calls if c.round == 3 and c.node_id == 2]
    assert [(c.parse_ok, c.state) for c in rows] == [(False, {}), (False, {})]


def test_retry_recovers_and_both_attempts_are_logged():
    graph, instance = make("er", 14, "consensus")
    client = FaultyMockClient(plan={"r03-n002#0": "prose"})
    out = RoundEngine(graph, instance, client, EngineSettings(rounds=4)).run()
    call = next(c for c in out.calls if c.call_id == "r03-n002")
    assert call.parse_ok and call.retries == 1
    assert [a["status"] for a in call.attempts] == ["invalid_json", "ok"]
    rows = [c for c in out.result.calls if c.round == 3 and c.node_id == 2]
    assert [c.parse_ok for c in rows] == [False, True] and rows[1].retries == 1
    clean = RoundEngine(graph, instance, MockLLMClient(), EngineSettings(rounds=4)).run()
    assert out.result.final_answers == clean.result.final_answers


def test_invalid_final_reply_is_an_empty_final_answer():
    graph, instance = make("er", 14, "consensus")
    client = FaultyMockClient(plan={"r10-n004#0": "empty", "r10-n004#1": "empty"})
    result = RoundEngine(graph, instance, client, EngineSettings(rounds=10)).run().result
    assert result.final_answers[4] == {}
    scores = get_task("consensus").score(instance, result)
    assert scores["valid_vote_rate"] == pytest.approx(13 / 14)


@pytest.mark.parametrize(("fault", "status", "ok"), [
    ("wrong_schema", "schema_error", False), ("bad_state", "schema_error", False),
    ("truncated", "truncated", False), ("error", "llm_error", False),
    ("fenced", "ok", True), ("think", "ok", True), ("non_neighbor", "ok", True),
    ("long_message", "ok", True),
])
def test_fault_kinds_are_classified(fault, status, ok):
    graph, instance = make("er", 14, "aggregation")
    client = FaultyMockClient(plan={"r02-n001#0": fault, "r02-n001#1": fault})
    out = RoundEngine(graph, instance, client, EngineSettings(rounds=2)).run()
    call = next(c for c in out.calls if c.call_id == "r02-n001")
    assert call.status == status and call.parse_ok is ok
    if fault == "non_neighbor":
        assert call.dropped and 999 not in call.messages
    if fault == "long_message":
        assert call.truncated == 1 and all(len(t.split()) <= 80 for t in call.messages.values())


def test_infrastructure_failure_raises_and_logs_nothing_for_that_call():
    graph, instance = make("er", 7)

    class Dies(MockLLMClient):
        def generate(self, requests):
            if any(r.call_id == "r02-n003" for r in requests):
                raise LLMInfrastructureError("server down")
            return super().generate(requests)

    logged = []
    engine = RoundEngine(graph, instance, Dies(), EngineSettings(rounds=3), on_call=logged.append)
    with pytest.raises(LLMInfrastructureError):
        engine.run()
    assert "r02-n003" not in {c.call_id for c in logged}
    assert len(logged) == 7 + 3  # round 1, then agents 0-2 of round 2


def test_reply_count_mismatch_is_an_infrastructure_failure():
    graph, instance = make("er", 7)

    class Short:
        def generate(self, requests):
            return MockLLMClient().generate(requests)[:-1]

    with pytest.raises(LLMInfrastructureError):
        RoundEngine(graph, instance, Short(), EngineSettings(rounds=1, batch_size=7)).run()


# ---------------------------------------------------------------- attacked graphs
def test_engine_runs_on_an_attacked_graph_with_original_ids():
    graph = assign_roles(generate_graph("ba", 112, seed=0), seed=0)
    attacked = remove_nodes(graph, RemovalSpec(mode="targeted", fraction=0.3), seed=0)
    instance = get_task("aggregation").make_instance(attacked, 0)
    out = RoundEngine(attacked, instance, MockLLMClient(), EngineSettings(rounds=3),
                      removal=RemovalSpec(mode="targeted", fraction=0.3)).run()
    assert set(out.result.final_answers) == set(attacked.nodes)
    assert len(attacked) == 112 - 33 and out.result.n == 112
    assert out.result.removal.mode == "targeted"


def test_settings_are_validated():
    for bad in ({"rounds": 0}, {"history_rounds": 0}, {"batch_size": 0},
                {"prompt_style": "chatty"}):
        with pytest.raises(ValueError):
            EngineSettings(**bad)
