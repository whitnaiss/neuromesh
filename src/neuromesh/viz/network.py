"""Graph pictures as plain data: fixed node positions, how each topology is built step by
step, and what every agent knows after each round of a logged run (scored with the games' own
scorers). No plotting library: the page draws these with SVG."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import networkx as nx

from neuromesh.contracts import INPUT_ROLE, TaskInstance
from neuromesh.tasks.aggregation import AggregationTask
from neuromesh.tasks.consensus import ConsensusTask
from neuromesh.tasks.fact_propagation import FactPropagationTask

Pos = dict[int, tuple[float, float]]


# ------------------------------------------------------------------------------- layout
def layout(graph: nx.Graph, topology: str, seed: int = 0) -> Pos:
    """Fixed positions in [-1, 1]: a ring for WS (its construction order), each group on a
    small ring of its own for Modular and Yeo-SBM, a force layout otherwise."""
    nodes = sorted(graph.nodes)
    if not nodes:
        return {}
    if topology == "ws":
        n = len(nodes)
        return {v: (round(math.cos(2 * math.pi * i / n), 4),
                    round(math.sin(2 * math.pi * i / n), 4)) for i, v in enumerate(nodes)}
    groups: dict[Any, list[int]] = {}
    if topology in ("modular", "yeo_sbm"):
        for v in nodes:
            key = graph.nodes[v].get("community")
            groups.setdefault(key if key is not None else graph.nodes[v].get("role"), []).append(v)
    if len(groups) > 1:
        pos: Pos = {}
        biggest = max(len(m) for m in groups.values())
        for i, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
            angle = 2 * math.pi * i / len(groups) + math.pi / 2
            cx, cy = 0.72 * math.cos(angle), 0.72 * math.sin(angle)
            r = 0.17 * math.sqrt(len(members) / biggest)
            for j, v in enumerate(sorted(members)):
                a = 2 * math.pi * j / len(members) + angle
                pos[v] = (cx + r * math.cos(a), cy + r * math.sin(a))
        return normalise(pos)
    try:
        raw = (nx.kamada_kawai_layout(graph) if nx.is_connected(graph)
               else nx.spring_layout(graph, seed=seed))
    except Exception:  # noqa: BLE001 - any layout will do
        raw = nx.spring_layout(graph, seed=seed)
    return normalise({v: (float(x), float(y)) for v, (x, y) in raw.items()})


def normalise(pos: Pos) -> Pos:
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 or 1.0
    return {v: (round((x - cx) / half, 4), round((y - cy) / half, 4)) for v, (x, y) in pos.items()}


def group_circles(graph: nx.Graph, pos: Pos) -> list[list[float]]:
    """[cx, cy, r] of a circle around each group (community) of agents, if there are groups."""
    groups: dict[Any, list[int]] = {}
    for v in graph.nodes:
        if v in pos and graph.nodes[v].get("community") is not None:
            groups.setdefault(graph.nodes[v]["community"], []).append(v)
    out = []
    for members in groups.values():
        cx = sum(pos[v][0] for v in members) / len(members)
        cy = sum(pos[v][1] for v in members) / len(members)
        r = max(math.dist((cx, cy), pos[v]) for v in members) + 0.06
        out.append([round(cx, 4), round(cy, 4), round(r, 4)])
    return out


# ------------------------------------------------------------------------------- building
def build_steps(graph: nx.Graph, topology: str, steps: int = 10, seed: int = 0) -> list[dict]:
    """How the topology is put together, as ``steps`` + 1 snapshots of (nodes, plain links,
    highlighted links, caption). The last snapshot is the graph the agents used."""
    rng = random.Random(seed)
    nodes = sorted(graph.nodes)
    final = {tuple(sorted(e)) for e in graph.edges}
    n = len(nodes)

    def chunks(items: list, k: int) -> list[list]:
        return [items[: round(len(items) * j / k)] for j in range(k + 1)]

    out: list[dict] = []
    if topology == "ws":
        lattice = {tuple(sorted((nodes[i], nodes[(i + d) % n]))) for i in range(n) for d in (1, 2)}
        removed, added = sorted(lattice - final), sorted(final - lattice)
        rng.shuffle(removed)
        rng.shuffle(added)
        for j, (rem, add) in enumerate(zip(chunks(removed, steps), chunks(added, steps),
                                           strict=True)):
            out.append({"nodes": nodes, "plain": sorted(lattice - set(rem)), "hot": list(add),
                        "caption": ("A ring: everyone knows 2 neighbours on each side" if j == 0
                                    else f"{len(add)} of {len(added)} links rewired into "
                                         "shortcuts")})
    elif topology == "ba":
        core = [v for v in nodes if all(u in graph[v] for u in nodes[: nodes.index(v)])]
        core = nodes[: max(2, len(core))]
        joined = chunks(nodes[len(core):], steps)
        for j, new in enumerate(joined):
            present = set(core) | set(new)
            links = sorted(e for e in final if e[0] in present and e[1] in present)
            newest = set(new[len(joined[j - 1]):]) if j else set()
            hot = [e for e in links if e[0] in newest or e[1] in newest]
            out.append({"nodes": sorted(present), "plain": [e for e in links if e not in set(hot)],
                        "hot": hot,
                        "caption": ("A small core, every agent linked to every other" if j == 0
                                    else f"{len(present)} agents: newcomers link to agents that "
                                         "already have many links")})
    elif topology in ("modular", "yeo_sbm"):
        group = {v: graph.nodes[v].get("community") for v in nodes}
        inside = sorted(e for e in final if group[e[0]] == group[e[1]])
        between = sorted(e for e in final if group[e[0]] != group[e[1]])
        rng.shuffle(inside)
        rng.shuffle(between)
        half = max(1, steps // 2)
        for j, part in enumerate(chunks(inside, half)):
            out.append({"nodes": nodes, "plain": list(part), "hot": [],
                        "caption": (f"{len(part)} links inside the groups" if j else
                                    f"{len({group[v] for v in nodes})} groups of agents")})
        for part in chunks(between, steps - half)[1:]:
            out.append({"nodes": nodes, "plain": inside, "hot": list(part),
                        "caption": f"{len(part)} links between the groups"})
    else:
        edges = sorted(final)
        rng.shuffle(edges)
        for j, part in enumerate(chunks(edges, steps)):
            out.append({"nodes": nodes, "plain": list(part), "hot": [],
                        "caption": ("Agents, no links yet" if j == 0 else
                                    f"{len(part)} links, each pair equally likely")})
    return out


# ------------------------------------------------------------------------------- replays
def read_instance(exp_dir: Path) -> TaskInstance:
    return TaskInstance.model_validate(
        json.loads((Path(exp_dir) / "instance.json").read_text(encoding="utf-8")))


def read_calls(exp_dir: Path) -> dict[int, dict[int, dict]]:
    """Every logged call, by round and agent."""
    out: dict[int, dict[int, dict]] = {}
    with open(Path(exp_dir) / "calls.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out.setdefault(int(rec["round"]), {})[int(rec["node_id"])] = rec
    return out


def node_value(task: str, instance: TaskInstance, state: dict | None) -> int:
    """What one agent holds, scored by the game's own scorer: codes right (0-5), the vote
    (0, 1, or -1 for no valid vote), or values right (0-7)."""
    state = state or {}
    if task == "fact_propagation":
        frac, _, _ = FactPropagationTask().node_fidelity(instance, state)
        return round(frac * len(instance.ground_truth["facts"]))
    if task == "consensus":
        vote = ConsensusTask.vote_of(state)
        return -1 if vote is None else int(vote)
    partial, _, _ = AggregationTask().node_scores(instance, state)
    return round(partial * 7)


def states_by_round(task: str, instance: TaskInstance, calls: dict, nodes: list[int]
                    ) -> list[list[int]]:
    """node_value of every agent (in ``nodes`` order) at the start and after each round; a
    reply that failed validation counts as an empty state, as in scoring."""
    initial = {int(k): v for k, v in instance.initial_state.items()}
    rows = [[node_value(task, instance, initial.get(v)) for v in nodes]]
    for r in sorted(calls):
        rows.append([node_value(task, instance, (calls[r].get(v) or {}).get("state")
                                if (calls[r].get(v) or {}).get("parse_ok") else {})
                     for v in nodes])
    return rows


def messages_by_round(calls: dict) -> list[list[tuple[int, int]]]:
    """Delivered messages (sender, recipient) per round; round 0 has none."""
    out: list[list[tuple[int, int]]] = [[]]
    for r in sorted(calls):
        pairs = []
        for v, rec in sorted(calls[r].items()):
            for target in rec.get("messages") or {}:
                try:
                    pairs.append((v, int(target)))
                except ValueError:
                    continue
        out.append(pairs)
    return out


def input_nodes(graph: nx.Graph) -> list[int]:
    return sorted(v for v in graph.nodes if graph.nodes[v].get("role") == INPUT_ROLE)
