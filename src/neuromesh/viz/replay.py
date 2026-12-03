"""Network pictures: how each topology is built, and a real run replayed round by round.

Both are Plotly animations (frames + play button + slider). Node positions stay fixed across
the frames, so only what changes moves: links appearing (building) or what each agent knows
(replay). Replays are read from the run's own logs: ``instance.json`` (round 0),
``calls.jsonl`` (every agent's state and the messages it delivered, per round) and
``rounds.jsonl`` (the run's score after each round), and coloured with the games' own scorers.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import networkx as nx
import plotly.graph_objects as go

from neuromesh.contracts import INPUT_ROLE, TaskInstance
from neuromesh.tasks.aggregation import AggregationTask
from neuromesh.tasks.consensus import ConsensusTask
from neuromesh.tasks.fact_propagation import FactPropagationTask
from neuromesh.viz import theme as th
from neuromesh.viz.data import read_graph, read_rounds

Pos = dict[int, tuple[float, float]]


# ---------------------------------------------------------------------------------- layout
def layout(graph: nx.Graph, topology: str, seed: int = 0) -> Pos:
    """Fixed positions in [-1, 1]: a ring for WS (its construction order), the groups apart
    for Modular and Yeo-SBM, a force layout otherwise."""
    nodes = sorted(graph.nodes)
    if not nodes:
        return {}
    if topology == "ws":
        n = len(nodes)
        return {v: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n))
                for i, v in enumerate(nodes)}
    groups: dict[Any, list[int]] = {}
    if topology in ("modular", "yeo_sbm"):
        for v in nodes:
            key = graph.nodes[v].get("community")
            groups.setdefault(key if key is not None else graph.nodes[v].get("role"), []).append(v)
    if len(groups) > 1:
        # each group on a small ring of its own, the groups on a big ring: links inside a
        # group are short chords, links between groups the long lines
        pos: Pos = {}
        biggest = max(len(m) for m in groups.values())
        for i, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
            angle = 2 * math.pi * i / len(groups) + math.pi / 2
            cx, cy = 0.72 * math.cos(angle), 0.72 * math.sin(angle)
            r = 0.17 * math.sqrt(len(members) / biggest)
            for j, v in enumerate(sorted(members)):
                a = 2 * math.pi * j / len(members) + angle
                pos[v] = (cx + r * math.cos(a), cy + r * math.sin(a))
        return _normalise(pos)
    try:
        raw = nx.kamada_kawai_layout(graph) if nx.is_connected(graph) else \
            nx.spring_layout(graph, seed=seed)
    except Exception:  # noqa: BLE001 - any layout will do
        raw = nx.spring_layout(graph, seed=seed)
    return _normalise({v: (float(x), float(y)) for v, (x, y) in raw.items()})


def group_shapes(graph: nx.Graph, pos: Pos, topology: str, xref: str = "x",
                 yref: str = "y") -> list[dict]:
    """A faint circle around each group (Modular, Yeo-SBM), drawn below the links."""
    if topology not in ("modular", "yeo_sbm"):
        return []
    groups: dict[Any, list[int]] = {}
    for v in graph.nodes:
        if v in pos and graph.nodes[v].get("community") is not None:
            groups.setdefault(graph.nodes[v]["community"], []).append(v)
    shapes = []
    for members in groups.values():
        cx = sum(pos[v][0] for v in members) / len(members)
        cy = sum(pos[v][1] for v in members) / len(members)
        r = max(math.dist((cx, cy), pos[v]) for v in members) + 0.06
        shapes.append(dict(type="circle", xref=xref, yref=yref, x0=cx - r, y0=cy - r,
                           x1=cx + r, y1=cy + r, layer="below",
                           line=dict(color=th.LIGHT["axis"], width=1),
                           fillcolor=th.LIGHT["page"]))
    return shapes


def _normalise(pos: Pos) -> Pos:
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 or 1.0
    return {v: (round((x - cx) / half, 4), round((y - cy) / half, 4)) for v, (x, y) in pos.items()}


def _span(topology: str) -> float:
    """Axis half-range: room for the group outlines of Modular and Yeo-SBM."""
    return 1.22 if topology in ("modular", "yeo_sbm") else 1.12


def _segments(edges, pos: Pos) -> tuple[list, list]:
    xs: list = []
    ys: list = []
    for a, b in edges:
        if a in pos and b in pos:
            xs += [pos[a][0], pos[b][0], None]
            ys += [pos[a][1], pos[b][1], None]
    return xs, ys


def _network_axes(domain_x=(0, 1), domain_y=(0, 1), anchor: str = "y",
                  span: float = 1.12) -> tuple[dict, dict]:
    hidden = dict(showgrid=False, zeroline=False, showticklabels=False, showline=False,
                  ticks="", range=[-span, span], fixedrange=True)
    return (dict(hidden, domain=list(domain_x), anchor=anchor),
            dict(hidden, domain=list(domain_y), scaleanchor="x" if anchor == "y" else None))


def _animation_controls(names: list[str], labels: list[str], prefix: str,
                        duration: int = 700, active: int = 0,
                        from_start: bool = False, redraw: bool = True) -> dict[str, Any]:
    """Play/pause buttons and a slider over the frames (the in-figure animation controls).
    ``from_start``: Play always runs every frame from the first (the figure may open on the
    last one)."""
    # redraw=False for the replays: there a full redraw shifts the score panel against its
    # axis (plotly.js 3); marker colours, links and the round dot still update every frame.
    # The build pictures keep redraw=True, which their captions (layout titles) need.
    anim = dict(frame=dict(duration=duration, redraw=redraw), transition=dict(duration=0),
                fromcurrent=not from_start, mode="immediate")
    play_frames = names if from_start else None
    return dict(
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False, x=0, y=-0.02,
            xanchor="left", yanchor="top", pad=dict(t=0, r=8),
            bgcolor=th.LIGHT["surface"], bordercolor=th.LIGHT["axis"],
            font=dict(color=th.LIGHT["text"], size=12),
            buttons=[dict(label="▶ Play", method="animate", args=[play_frames, anim]),
                     dict(label="❚❚ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False),
                                             mode="immediate", transition=dict(duration=0))])])],
        sliders=[dict(
            active=active, x=0.16, y=-0.02, len=0.84, xanchor="left", yanchor="top",
            pad=dict(t=0, b=0), bgcolor=th.LIGHT["grid"], activebgcolor=th.LIGHT["series"][0],
            bordercolor=th.LIGHT["axis"], tickcolor=th.LIGHT["axis"],
            font=dict(color=th.LIGHT["text2"], size=11),
            currentvalue=dict(prefix=prefix, font=dict(color=th.LIGHT["text"], size=13),
                              xanchor="left"),
            steps=[dict(method="animate", label=lab,
                        args=[[name], dict(mode="immediate",
                                           frame=dict(duration=0, redraw=redraw),
                                           transition=dict(duration=0))])
                   for name, lab in zip(names, labels, strict=True)])])


# ---------------------------------------------------------------------------------- building
def build_steps(graph: nx.Graph, topology: str, steps: int = 10, seed: int = 0) -> list[dict]:
    """How the topology is put together, as ``steps`` + 1 snapshots of (nodes, plain edges,
    highlighted edges, caption). The final snapshot is the graph the agents used."""
    rng = random.Random(seed)
    nodes = sorted(graph.nodes)
    final = {tuple(sorted(e)) for e in graph.edges}
    n = len(nodes)

    def chunks(items: list, k: int) -> list[list]:
        return [items[: round(len(items) * j / k)] for j in range(k + 1)]

    out: list[dict] = []
    if topology == "ws":
        lattice = {tuple(sorted((nodes[i], nodes[(i + d) % n]))) for i in range(n) for d in (1, 2)}
        removed = sorted(lattice - final)
        added = sorted(final - lattice)
        rng.shuffle(removed)
        rng.shuffle(added)
        for j, (rem, add) in enumerate(zip(chunks(removed, steps), chunks(added, steps),
                                           strict=True)):
            plain = sorted(lattice - set(rem))
            out.append({"nodes": nodes, "plain": plain, "hot": list(add),
                        "caption": ("Ring lattice: everyone knows 2 neighbours on each side"
                                    if j == 0 else f"{len(add)} of {len(added)} links rewired "
                                    "into shortcuts")})
    elif topology == "ba":
        core = [v for v in nodes if all(u in graph[v] for u in nodes[: nodes.index(v)])]
        core = nodes[: max(2, len(core))]
        order = nodes[len(core):]
        joined = chunks(order, steps)
        for j, new in enumerate(joined):
            present = set(core) | set(new)
            plain = sorted(e for e in final if e[0] in present and e[1] in present)
            newest = set(new[len(joined[j - 1]):]) if j else set()
            hot = [e for e in plain if e[0] in newest or e[1] in newest]
            plain = [e for e in plain if e not in set(hot)]
            out.append({"nodes": sorted(present), "plain": plain, "hot": hot,
                        "caption": ("A small fully linked core" if j == 0 else
                                    f"{len(present)} agents; newcomers prefer hubs")})
    elif topology in ("modular", "yeo_sbm"):
        group = {v: graph.nodes[v].get("community") for v in nodes}
        inside = sorted(e for e in final if group[e[0]] == group[e[1]])
        between = sorted(e for e in final if group[e[0]] != group[e[1]])
        rng.shuffle(inside)
        rng.shuffle(between)
        half = max(1, steps // 2)
        for j, part in enumerate(chunks(inside, half)):
            out.append({"nodes": nodes, "plain": list(part), "hot": [],
                        "caption": "Links inside each group" if j else "The groups"})
        for part in chunks(between, steps - half)[1:]:
            out.append({"nodes": nodes, "plain": inside, "hot": list(part),
                        "caption": f"{len(part)} links between groups"})
    else:
        edges = sorted(final)
        rng.shuffle(edges)
        for j, part in enumerate(chunks(edges, steps)):
            out.append({"nodes": nodes, "plain": list(part), "hot": [],
                        "caption": ("Agents without links" if j == 0 else
                                    f"{len(part)} random links")})
    return out


def build_figure(graph: nx.Graph, topology: str, steps: int = 10) -> go.Figure:
    """Animated construction of one topology (play button and slider in the figure)."""
    pos = layout(graph, topology)
    snaps = build_steps(graph, topology, steps)

    def traces(snap: dict) -> list[go.Scatter]:
        deg: dict[int, int] = {v: 0 for v in snap["nodes"]}
        for a, b in list(snap["plain"]) + list(snap["hot"]):
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        px, py = _segments(snap["plain"], pos)
        hx, hy = _segments(snap["hot"], pos)
        vs = snap["nodes"]
        return [
            go.Scatter(x=px, y=py, mode="lines", hoverinfo="skip", showlegend=False,
                       line=dict(color=th.LIGHT["text2"], width=0.7)),
            go.Scatter(x=hx, y=hy, mode="lines", hoverinfo="skip", showlegend=False,
                       line=dict(color=th.series(0), width=1.6)),
            go.Scatter(x=[pos[v][0] for v in vs], y=[pos[v][1] for v in vs], mode="markers",
                       showlegend=False, text=[f"agent {v} · {deg[v]} links" for v in vs],
                       hovertemplate="%{text}<extra></extra>",
                       marker=dict(size=[6 + 2.2 * math.sqrt(deg[v]) for v in vs],
                                   color=th.LIGHT["text2"],
                                   line=dict(color=th.LIGHT["surface"], width=1.5))),
        ]

    names = [str(j) for j in range(len(snaps))]
    # open on the finished graph; Play builds it from the first step
    fig = go.Figure(data=traces(snaps[-1]),
                    frames=[go.Frame(name=nm, data=traces(s), traces=[0, 1, 2],
                                     layout=dict(title=dict(text=s["caption"])))
                            for nm, s in zip(names, snaps, strict=True)])
    xa, ya = _network_axes(span=_span(topology))
    fig.update_layout(th.base_layout(
        xaxis=xa, yaxis=ya, height=430, margin=dict(l=8, r=8, t=36, b=64),
        shapes=group_shapes(graph, pos, topology),
        title=dict(text=snaps[-1]["caption"], x=0.01,
                   font=dict(size=13, color=th.LIGHT["text2"])),
        **_animation_controls(names, [str(j) for j in range(len(snaps))], "step ",
                              duration=650, active=len(snaps) - 1, from_start=True)))
    return fig


# ---------------------------------------------------------------------------------- replay
def _node_values(task: str, instance: TaskInstance, state: dict | None) -> tuple[float | None, str]:
    """(colour value, hover line) of one agent's state, scored by the game's own scorer."""
    state = state or {}
    if task == "fact_propagation":
        frac, _reported, wrong = FactPropagationTask().node_fidelity(instance, state)
        total = len(instance.ground_truth["facts"])
        return frac, f"{round(frac * total)} of {total} codes right" + (
            f", {wrong} wrong" if wrong else "")
    if task == "consensus":
        vote = ConsensusTask.vote_of(state)
        return (0.5 if vote is None else float(vote)), (
            "no valid vote" if vote is None else f"votes {vote}")
    partial, sum_ok, _ = AggregationTask().node_scores(instance, state)
    k = round(partial * 7)
    return float(k), f"{k} of 7 values right" + (", sum right" if sum_ok else "")


def _read_calls(exp_dir: Path) -> dict[int, dict[int, dict]]:
    out: dict[int, dict[int, dict]] = {}
    with open(Path(exp_dir) / "calls.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out.setdefault(int(rec["round"]), {})[int(rec["node_id"])] = rec
    return out


ROUND_SCORE = {"fact_propagation": ("readout_fidelity", "Readout agents: codes right"),
               "consensus": ("agreement_ratio", "Agents with the majority vote"),
               "aggregation": ("values_complete", "Readout agents with all 7 values")}


def replay_figure(exp_dir: Path, topology: str, task: str, *, reference: nx.Graph | None = None,
                  title: str = "") -> go.Figure:
    """One run replayed: the network (left) with every agent coloured by what it knows after
    each round, the links that carried a message in that round darker, and the run's score
    (right) with the current round marked. ``reference``: the intact graph, whose layout is
    kept so removed agents show where they were."""
    exp_dir = Path(exp_dir)
    graph = read_graph(exp_dir)
    instance = TaskInstance.model_validate(
        json.loads((exp_dir / "instance.json").read_text(encoding="utf-8")))
    base = reference if reference is not None else graph
    pos = layout(base, topology)
    removed = sorted(set(base.nodes) - set(graph.nodes))
    calls = _read_calls(exp_dir)
    rounds = sorted(calls)
    nodes = sorted(graph.nodes)
    roles = {v: graph.nodes[v].get("role") for v in nodes}
    readout = set(instance.readout_nodes)
    inputs = {v for v in nodes if roles[v] == INPUT_ROLE} if task == "fact_propagation" else set()
    symbol = ["diamond" if v in readout else "square" if v in inputs else "circle" for v in nodes]
    size = [13 if v in readout else 11 if v in inputs else 9 for v in nodes]
    initial = {int(k): v for k, v in instance.initial_state.items()}

    def node_state(r: int) -> tuple[list, list]:
        colors, texts = [], []
        for v in nodes:
            if r == 0:
                st, ok = initial.get(v, {}), True
            else:
                rec = calls.get(r, {}).get(v)
                st, ok = ((rec or {}).get("state") or {}), bool(rec and rec.get("parse_ok"))
            value, line = _node_values(task, instance, st)
            role = roles[v] + (" · readout" if v in readout else " · input" if v in inputs else "")
            colors.append(value)
            texts.append(f"<b>agent {v}</b> · {role}<br>{line}" + ("" if ok else
                                                                     "<br>reply invalid"))
        return colors, texts

    def active(r: int) -> list[tuple[int, int]]:
        if r == 0:
            return []
        out = set()
        for v, rec in calls.get(r, {}).items():
            for target in (rec.get("messages") or {}):
                try:
                    out.add(tuple(sorted((v, int(target)))))
                except ValueError:
                    continue
        return sorted(out)

    key, score_title = ROUND_SCORE[task]
    per_round = [(int(r["round"]), (r.get("scores") or {}).get(key)) for r in read_rounds(exp_dir)]
    xs = [r for r, s in per_round if s is not None]
    ys = [round(float(s), 4) for r, s in per_round if s is not None]

    if task == "consensus":
        marker_scale = dict(colorscale=th.VOTE_SCALE, cmin=0, cmax=1, showscale=False)
    else:
        top = 1 if task == "fact_propagation" else 7
        marker_scale = dict(colorscale=th.SEQ_SCALE, cmin=0, cmax=top, showscale=True,
                            colorbar=dict(orientation="h", x=0.0, xanchor="left", y=1.0,
                                          yanchor="bottom", len=0.34, thickness=8,
                                          title=dict(text=("share of codes right"
                                                           if top == 1 else "values right"),
                                                     side="top",
                                                     font=dict(color=th.LIGHT["text2"],
                                                               size=11)),
                                          tickfont=dict(color=th.LIGHT["text2"], size=10),
                                          outlinewidth=0))

    bx, by = _segments(sorted(tuple(sorted(e)) for e in graph.edges), pos)
    frames, names = [], []
    steps = [0] + rounds
    for r in steps:
        colors, texts = node_state(r)
        ax, ay = _segments(active(r), pos)
        cur = [y for x, y in zip(xs, ys, strict=True) if x == r]
        frames.append(go.Frame(name=str(r), traces=[1, 2, 5], data=[
            go.Scatter(x=ax, y=ay),
            go.Scatter(marker=dict(color=colors), text=texts),
            go.Scatter(x=[r] if cur else [], y=cur),
        ]))
        names.append(str(r))

    colors0, texts0 = node_state(0)
    data = [
        go.Scatter(x=bx, y=by, mode="lines", hoverinfo="skip", showlegend=False,
                   line=dict(color=th.LIGHT["axis"], width=0.8)),
        go.Scatter(x=[], y=[], mode="lines", hoverinfo="skip", name="link used this round",
                   line=dict(color=th.LIGHT["text2"], width=1.4)),
        go.Scatter(x=[pos[v][0] for v in nodes], y=[pos[v][1] for v in nodes], mode="markers",
                   showlegend=False, text=texts0, hovertemplate="%{text}<extra></extra>",
                   marker=dict(color=colors0, size=size, symbol=symbol,
                               line=dict(color=th.LIGHT["surface"], width=1.5), **marker_scale)),
        go.Scatter(x=[pos[v][0] for v in removed if v in pos],
                   y=[pos[v][1] for v in removed if v in pos], mode="markers",
                   name="removed agent", hoverinfo="skip", showlegend=bool(removed),
                   marker=dict(symbol="x-thin", size=7, color=th.LIGHT["axis"],
                               line=dict(color=th.LIGHT["axis"], width=1.5))),
        go.Scatter(x=xs, y=ys, mode="lines+markers", xaxis="x2", yaxis="y2", showlegend=False,
                   line=dict(color=th.topo_color(topology), width=2),
                   marker=dict(size=6, color=th.topo_color(topology)),
                   hovertemplate="round %{x}: %{y:.2f}<extra></extra>"),
        go.Scatter(x=[], y=[], mode="markers", xaxis="x2", yaxis="y2", showlegend=False,
                   hoverinfo="skip",
                   marker=dict(size=13, color=th.topo_color(topology),
                               line=dict(color=th.LIGHT["surface"], width=2))),
    ]
    legend_keys = []
    if task == "consensus":
        for label, color in (("vote 0", th.series(0)), ("vote 1", th.series(1)),
                             ("no valid vote", th.LIGHT["axis"])):
            legend_keys.append(go.Scatter(x=[None], y=[None], mode="markers", name=label,
                                          marker=dict(size=10, color=color)))
    shapes = [("diamond", "readout agent")] + ([("square", "input agent")] if inputs else [])
    for sym, label in shapes:
        legend_keys.append(go.Scatter(x=[None], y=[None], mode="markers", name=label,
                                      marker=dict(size=10, symbol=sym, color=th.LIGHT["text2"])))
    fig = go.Figure(data=data + legend_keys, frames=frames)
    xa, ya = _network_axes(domain_x=(0, 0.62), span=_span(topology))
    axis = th.axis_style()
    fig.update_layout(th.base_layout(
        xaxis=xa, yaxis=ya, height=520, margin=dict(l=8, r=16, t=60, b=70),
        shapes=group_shapes(base, pos, topology),
        # fixed ranges: an animation step must not re-fit the axes around the round dot
        xaxis2=dict(axis, domain=[0.72, 1], anchor="y2", range=[0.5, max(steps) + 0.5],
                    autorange=False, fixedrange=True,
                    title=dict(text="round", font=dict(color=th.LIGHT["text2"], size=12)),
                    dtick=1 if max(steps) <= 10 else None),
        yaxis2=dict(axis, domain=[0.18, 0.86], anchor="x2", range=[-0.03, 1.03],
                    autorange=False, fixedrange=True,
                    title=dict(text=score_title, font=dict(color=th.LIGHT["text2"], size=12))),
        legend=dict(orientation="h", x=0.72, xanchor="left", y=1.0, yanchor="bottom",
                    font=dict(color=th.LIGHT["text2"], size=11)),
        title=dict(text=title, x=0.01, font=dict(size=14, color=th.LIGHT["text"])),
        **_animation_controls(names, [("start" if r == 0 else f"round {r}") for r in steps],
                              "", duration=900, redraw=False)))
    return fig
