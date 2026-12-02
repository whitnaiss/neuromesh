"""The engine + rule-based mock must reproduce Track C's reference agents exactly.

The reference agents (``neuromesh.evaluation.reference``) are an independent
implementation of the synchronous protocol that reads neighbours' states
directly. The engine must get the same results through the real interface:
prompts, JSON replies, validation and message delivery. Because LLM agents only
see messages sent in the *previous* round, engine round ``r`` equals reference
round ``r - 1`` (see ``docs/pipeline_audit.md``).

This covers the full 5 topologies x 3 tasks x 5 sizes matrix and the N = 112
robustness removals.
"""

from __future__ import annotations

import pytest

from neuromesh.agents import EngineSettings, RoundEngine
from neuromesh.contracts import RemovalSpec
from neuromesh.evaluation.reference import run_reference
from neuromesh.graphs import (
    POPULATION_SIZES,
    TOPOLOGIES,
    assign_roles,
    generate_graph,
    remove_nodes,
)
from neuromesh.llm import MockLLMClient
from neuromesh.tasks import TASK_NAMES, get_task

ROUNDS = 10


def compare(graph, instance):
    out = RoundEngine(graph, instance, MockLLMClient(), EngineSettings(rounds=ROUNDS)).run()
    ref = run_reference(graph, instance, rounds=ROUNDS - 1)
    assert out.completed and out.result.final_answers == ref.final_answers
    engine_states = {(c.round, c.node_id): c.state for c in out.calls}
    for rec in ref.calls:
        assert engine_states[(rec.round + 1, rec.node_id)] == rec.state
    assert all(c.parse_ok and c.retries == 0 for c in out.calls)
    task = get_task(instance.task)
    engine_scores = task.score(instance, out.result)
    ref_scores = task.score(instance, ref)
    for key in ("readout_fidelity", "network_fidelity", "distortion_rate", "agreement_ratio",
                "consensus_reached", "exact_accuracy", "partial_accuracy", "values_complete"):
        if key in ref_scores:
            assert engine_scores[key] == pytest.approx(ref_scores[key]), key
    return out


@pytest.mark.parametrize("task", TASK_NAMES)
@pytest.mark.parametrize("n", POPULATION_SIZES)
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_engine_matches_reference_agents(topology, n, task):
    graph = assign_roles(generate_graph(topology, n, seed=2), seed=2)
    out = compare(graph, get_task(task).make_instance(graph, 2))
    assert len(out.calls) == n * ROUNDS
    # every agent broadcast every round, to real neighbours only
    for call in out.calls:
        assert set(call.messages) == set(graph.neighbors(call.node_id))


@pytest.mark.parametrize("mode", ["random", "targeted"])
@pytest.mark.parametrize("fraction", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_engine_matches_reference_after_node_removal(topology, fraction, mode):
    graph = assign_roles(generate_graph(topology, 112, seed=1), seed=1)
    attacked = remove_nodes(graph, RemovalSpec(mode=mode, fraction=fraction), seed=1)
    instance = get_task("aggregation").make_instance(attacked, 1)
    out = compare(attacked, instance)
    assert len(out.calls) == attacked.number_of_nodes() * ROUNDS
