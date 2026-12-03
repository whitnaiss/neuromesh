"""The interactive dashboard: built from a small mock study (no GPU, no network)."""
import json
import re
from pathlib import Path

import networkx as nx
import pytest

pytest.importorskip("plotly")

from neuromesh.runner.cli import main  # noqa: E402
from neuromesh.viz import theme as th  # noqa: E402
from neuromesh.viz.data import compare_calls, read_graph  # noqa: E402
from neuromesh.viz.replay import build_steps, layout, replay_figure  # noqa: E402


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


def _figs(html: str) -> dict:
    blob = re.search(r'<script id="nm-figs" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(blob.group(1).replace("<\\/", "</"))


def test_dashboard_page_has_every_section_and_themed_figures(study, tmp_path):
    out = tmp_path / "dash" / "index.html"
    assert main(["dashboard", str(study), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    for tab in ("overview", "topologies", "replays", "results", "robustness", "statistics",
                "costs", "runs"):
        assert f'id="tab-{tab}"' in html, tab
    figs = _figs(html)
    for fid in ("build-er", "build-ws", "build-modular", "structure", "degrees", "scaling",
                "rounds", "removal", "ceiling", "costs", "validity",
                "replay-fact_propagation-er", "replay-consensus-ws",
                "replay-aggregation-modular"):
        assert fid in figs, fid
    blob = json.dumps(figs)
    # every theme colour is a token the page resolves for light or dark
    for light in th.LIGHT["series"][:5] + [th.LIGHT["surface"], th.LIGHT["grid"]]:
        assert light not in blob, light
    assert "$s0" in blob and "$surface" in blob and "$seq" in blob
    # the replays and builds are animations; the score panel keeps its axis while playing
    replay = figs["replay-aggregation-er"]
    assert len(replay["frames"]) == 4  # start + 3 rounds
    assert replay["layout"]["xaxis2"]["autorange"] is False
    steps = replay["layout"]["sliders"][0]["steps"]
    assert steps[-1]["args"][1]["frame"]["redraw"] is False
    build = figs["build-ws"]
    assert build["layout"]["sliders"][0]["active"] == len(build["frames"]) - 1
    # data text goes in as JSON, never as markup; no stray script end in the data block
    assert "</script" not in re.search(r'id="nm-runs"[^>]*>(.*?)</script>', html, re.S).group(1)
    runs = json.loads(re.search(r'id="nm-runs"[^>]*>(.*?)</script>', html, re.S).group(1))
    assert len(runs) == 24 and {r["task"] for r in runs} == {"Fact propagation", "Consensus",
                                                            "Aggregation"}
    # element ids never clash with the tab anchors (#costs is a tab and a figure)
    assert 'id="costs"' not in html and 'id="fig-costs"' in html


def test_dashboard_without_runs_is_a_usage_error(tmp_path):
    (tmp_path / "empty").mkdir()
    assert main(["dashboard", str(tmp_path / "empty"), "--out", str(tmp_path / "x.html")]) == 2


def test_tokenize_replaces_colours_and_scales():
    spec = {"marker": {"color": th.series(1), "colorscale": th.SEQ_SCALE,
                       "line": {"color": "#FFFFFF"}}, "text": "#1 agent"}
    out = th.tokenize(spec)
    assert out["marker"]["color"] == "$s1" and out["marker"]["colorscale"] == "$seq"
    assert out["marker"]["line"]["color"] == "$surface" and out["text"] == "#1 agent"
    pal = th.palettes()
    assert set(pal) == {"light", "dark"} and pal["dark"]["s0"] == th.DARK["series"][0]
    assert pal["dark"]["seq"][0][1] == th.SEQ[-1]  # dark: zero recedes into the dark surface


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
    ring = layout(nx.cycle_graph(8), "ws")
    assert ring[0] == (1.0, 0.0)


def test_replay_and_compare_calls_read_the_logs(study):
    run = next(p for p in (study / "mock").iterdir()
               if p.name.startswith("mock_aggregation_er_n014") and "_rm-" not in p.name)
    fig = replay_figure(run, "er", "aggregation")
    assert len(fig.frames) == 4 and fig.frames[0].name == "0"
    colours = list(fig.frames[0].data[1].marker.color)
    assert colours == [1.0] * read_graph(run).number_of_nodes()  # round 0: own value only
    same = compare_calls(run, run)
    assert [r["round"] for r in same] == [1, 2, 3] and all(r["identical"] == 1 for r in same)
