"""Report helpers that need no experiment folders."""
from types import SimpleNamespace

from neuromesh.runner.report import aggregation_reach


def _instance(holders: dict[int, str], readouts: list[int]):
    return SimpleNamespace(
        initial_state={str(node): {"values": {name: 10 + node}} for node, name in holders.items()},
        readout_nodes=readouts,
        ground_truth={"networks_present": sorted(set(holders.values()))})


def test_reach_allows_rounds_minus_one_hops():
    # path 0-1-2-3: the readout (0) holds "a"; "b" is 3 hops away. Round 1 has an empty inbox,
    # so 3 rounds carry a value 2 hops and 4 rounds carry it 3 hops.
    graph = {"nodes": [{"id": i} for i in range(4)], "edges": [[0, 1], [1, 2], [2, 3]]}
    inst = _instance({0: "a", 3: "b"}, [0])
    assert aggregation_reach(graph, inst, rounds=3) == {"values_complete_ceiling": 0.0,
                                                        "hops_to_all_values": None}
    assert aggregation_reach(graph, inst, rounds=4) == {"values_complete_ceiling": 1.0,
                                                        "hops_to_all_values": 3.0}


def test_reach_uses_the_nearest_holder_and_respects_split_graphs():
    # two pieces, {0, 1, 2} and {3, 4}; readouts 0 and 3
    graph = {"nodes": [{"id": i} for i in range(5)], "edges": [[0, 1], [1, 2], [3, 4]]}
    both = _instance({0: "a", 2: "b", 3: "a", 4: "b"}, [0, 3])
    # readout 0: a at 0 hops, b at 2; readout 3: a at 0, b at 1 (its own piece)
    assert aggregation_reach(graph, both, rounds=10) == {"values_complete_ceiling": 1.0,
                                                         "hops_to_all_values": 1.5}
    cut = _instance({0: "a", 2: "b", 3: "a"}, [0, 3])  # no "b" in readout 3's piece
    assert aggregation_reach(graph, cut, rounds=10) == {"values_complete_ceiling": 0.5,
                                                        "hops_to_all_values": 2.0}


def test_reach_of_an_unreadable_graph_is_empty():
    assert aggregation_reach(None, _instance({0: "a"}, [0]), rounds=3) == {}
