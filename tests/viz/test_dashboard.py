"""The study page (neuromesh dashboard): built from a small mock study, no GPU, no network."""
import json
import re
from pathlib import Path

import networkx as nx
import pytest

from neuromesh.runner.cli import main
from neuromesh.viz.data import compare_calls
from neuromesh.viz.network import build_steps, layout, node_value, read_instance

CHAPTERS = ("how", "shapes", "study", "fact", "consensus", "aggregation", "breaking", "why",
            "checks", "runs")


@pytest.fixture(scope="module")
def study(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("study")
    results = tmp / "results"
    intact = ("topologies: [er, ws, modular]\nscales: [7, 14]\n"
              "tasks: [fact_propagation, consensus, aggregation]\nseeds: [0]\nrounds: 3\n"
              "llm: {backend: mock}\n")
    removal = ("topologies: [er, ws, modular]\nscales: [14]\ntasks: [aggregation]\nseeds: [0]\n"
               "rounds: 3\nremovals: [{mode: random, fraction: 0.2}, {mode: targeted, "
               "fraction: 0.2}]\nllm: {backend: mock}\n")
    for name, text in (("core", intact), ("robust", removal)):
        (tmp / f"{name}.yaml").write_text(f"name: {name}\n{text}")
    assert main(["run", str(tmp / "core.yaml"), str(tmp / "robust.yaml"),
                 "--results-dir", str(results), "--no-fsync", "--quiet"]) == 0
    return results


@pytest.fixture(scope="module")
def page(study, tmp_path_factory) -> tuple[str, dict]:
    out = tmp_path_factory.mktemp("page") / "index.html"
    assert main(["dashboard", str(study), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    blob = re.search(r'<script id="nm-data" type="application/json">(.*?)</script>', html, re.S)
    return html, json.loads(blob.group(1).replace("<\\/", "</"))


def test_page_has_every_chapter_and_needs_no_plotting_library(page):
    html, data = page
    for chapter in CHAPTERS:
        assert f'id="{chapter}"' in html, chapter
    assert "plotly" not in html.lower()
    assert "{{" not in html  # every placeholder filled
    for key in ("meta", "example", "shapes", "structure", "degrees", "results", "rounds",
                "replays", "robust", "stats", "costs", "gpu", "validity", "runs"):
        assert key in data, key
    assert data["meta"]["runs"] == 24 and len(data["runs"]) == 24
    assert data["meta"]["valid"] == 24 and data["meta"]["sizes"] == [7, 14]


def test_the_opening_example_is_a_real_run_round_by_round(page):
    _, data = page
    ex = data["example"]
    assert ex["n"] == 7 and ex["topology"] == "er" and len(ex["nodes"]) == 7
    assert set(ex["games"]) == {"fact_propagation", "consensus", "aggregation"}
    for game in ex["games"].values():
        rounds = game["rounds"]
        assert [r["r"] for r in rounds] == [0, 1, 2, 3]
        assert rounds[0]["msgs"] == [] and all(r["msgs"] for r in rounds[1:])
        assert all(0 <= r["score"] <= 1 and len(r["val"]) == 7 for r in rounds)
    # every edge of the drawing is an edge of the run's graph, every message travels one
    edges = {tuple(e) for e in ex["edges"]}
    for game in ex["games"].values():
        for r in game["rounds"]:
            assert all(tuple(sorted(m)) in edges for m in r["msgs"])


def test_shapes_builds_and_replays_use_the_real_graphs(page):
    _, data = page
    n = data["meta"]["demoN"]
    for t, block in data["shapes"].items():
        assert len(block["nodes"]) == n
        last = block["steps"][-1]
        assert {tuple(sorted(e)) for e in last["p"] + last["h"]} == \
            {tuple(e) for e in block["edges"]}, t
        for task in ("fact_propagation", "consensus", "aggregation"):
            rep = data["replays"][task][t]
            assert len(rep["val"]) == len(rep["score"]) == 4
            assert all(len(row) == n for row in rep["val"])
            assert all(0 <= i < len(block["edges"]) for used in rep["used"] for i in used)


def test_robustness_cells_and_damaged_replays(page):
    _, data = page
    rob = data["robust"]
    assert rob["conds"] == ["intact", "random-20", "targeted-20"]
    for t, block in rob["shapes"].items():
        total = len(block["nodes"])
        for key, cell in block["cells"].items():
            rep = cell["replay"]
            assert set(rep["alive"]) <= set(range(total)), (t, key)
            assert all(a in rep["alive"] and b in rep["alive"] for a, b in rep["edges"])
            assert cell["got"] <= cell["limit"] + 1e-9  # no run beats what its graph allows
            if key == "intact":
                assert len(rep["alive"]) == total


def test_data_block_is_strict_json_and_cannot_close_its_script(page):
    html, _ = page
    raw = re.search(r'<script id="nm-data" type="application/json">(.*?)</script>', html,
                    re.S).group(1)
    assert "</" not in raw and "NaN" not in raw and "Infinity" not in raw


def test_dashboard_without_runs_is_a_usage_error(tmp_path):
    (tmp_path / "empty").mkdir()
    assert main(["dashboard", str(tmp_path / "empty"), "--out", str(tmp_path / "x.html")]) == 2


def test_build_steps_end_on_the_real_graph():
    ws = nx.watts_strogatz_graph(20, 4, 0.3, seed=1)
    steps = build_steps(ws, "ws", steps=6)
    assert len(steps) == 7
    lattice = {tuple(sorted((i, (i + d) % 20))) for i in range(20) for d in (1, 2)}
    assert set(map(tuple, steps[0]["plain"])) == lattice and not steps[0]["hot"]
    last = {tuple(sorted(e)) for e in steps[-1]["plain"] + steps[-1]["hot"]}
    assert last == {tuple(sorted(e)) for e in ws.edges}
    ba = nx.barabasi_albert_graph(30, 2, seed=0)
    first, final = build_steps(ba, "ba", steps=5)[0], build_steps(ba, "ba", steps=5)[-1]
    assert len(first["nodes"]) < 30 and len(final["nodes"]) == 30
    assert {tuple(sorted(e)) for e in final["plain"] + final["hot"]} == \
        {tuple(sorted(e)) for e in ba.edges}


def test_layouts_fit_the_frame_and_keep_groups_together():
    g = nx.Graph()
    for c in range(3):
        for i in range(5):
            g.add_node(c * 5 + i, community=c, role="visual")
    g.add_edges_from([(0, 1), (5, 6), (10, 11), (0, 5), (5, 10)])
    pos = layout(g, "modular")
    assert all(-1.0001 <= x <= 1.0001 and -1.0001 <= y <= 1.0001 for x, y in pos.values())
    centre = {c: [sum(pos[c * 5 + i][k] for i in range(5)) / 5 for k in (0, 1)] for c in range(3)}

    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    inside = max(dist(pos[c * 5 + i], centre[c]) for c in range(3) for i in range(5))
    between = min(dist(centre[a], centre[b]) for a in range(3) for b in range(3) if a < b)
    assert inside < between / 2
    assert layout(nx.cycle_graph(8), "ws")[0] == (1.0, 0.0)


def test_node_values_and_compare_calls_read_the_logs(study):
    run = next(p for p in (study / "mock").iterdir()
               if p.name.startswith("mock_aggregation_er_n014") and "_rm-" not in p.name)
    inst = read_instance(run)
    own = {int(k): v for k, v in inst.initial_state.items()}
    assert all(node_value("aggregation", inst, s) == 1 for s in own.values())
    assert node_value("consensus", inst, {"vote": "maybe"}) == -1
    same = compare_calls(run, run)
    assert [r["round"] for r in same] == [1, 2, 3] and all(r["identical"] == 1 for r in same)
