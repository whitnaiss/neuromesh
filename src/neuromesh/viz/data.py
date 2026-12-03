"""What the dashboard reads from the results folders (read-only).

Everything comes from the same loader as ``neuromesh report`` (``runner.report.collect``), so the
numbers on the dashboard and in ``report.md`` agree; on top of that it reads each run's
``rounds.jsonl`` (scores after every round) and ``graph.json`` (the graph the agents used).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from neuromesh.runner.report import collect

#: Per-round scores kept from rounds.jsonl, per task.
ROUND_SCORES = {"fact_propagation": ["readout_fidelity", "network_fidelity"],
                "consensus": ["agreement_ratio"],
                "aggregation": ["values_complete", "partial_accuracy"]}


def read_graph(exp_dir: Path) -> nx.Graph:
    """The graph a run used (after any removal), with each agent's role and community."""
    data = json.loads((Path(exp_dir) / "graph.json").read_text(encoding="utf-8"))
    graph = nx.Graph()
    graph.add_nodes_from((int(v["id"]), {"role": v.get("role"), "community": v.get("community")})
                         for v in data["nodes"])
    graph.add_edges_from((int(a), int(b)) for a, b in data["edges"])
    return graph


def read_rounds(exp_dir: Path) -> list[dict]:
    path = Path(exp_dir) / "rounds.jsonl"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def removal_label(mode: str, fraction: float) -> str:
    return "intact" if mode == "none" else f"{mode} {100 * fraction:g} %"


def load_study(roots: list[Path], include_archived: bool = False) -> dict[str, Any]:
    """Metrics of every finished run plus per-round scores; ``metrics`` is None if none."""
    got = collect([Path(r) for r in roots], include_archived)
    metrics = got["metrics"]
    if metrics is None:
        return {"metrics": None, "valid": None, "rounds": pd.DataFrame()}
    metrics = metrics.copy()
    metrics["removal"] = [removal_label(m, f) for m, f in
                          zip(metrics["removal_mode"], metrics["removal_fraction"], strict=True)]
    metrics["block"] = ["robustness" if m != "none" else "intact" for m in metrics["removal_mode"]]
    valid = metrics[metrics["scientifically_valid"]].copy()
    rows = []
    for rec in valid.itertuples(index=False):
        keep = ROUND_SCORES.get(rec.task, [])
        for r in read_rounds(Path(rec.dir)):
            scores = r.get("scores") or {}
            rows.append({"exp_id": rec.exp_id, "task": rec.task, "topology": rec.topology,
                         "n": int(rec.n), "seed": int(rec.seed), "removal": rec.removal,
                         "round": int(r["round"]),
                         **{k: scores.get(k) for k in keep}})
    return {"metrics": metrics, "valid": valid, "rounds": pd.DataFrame(rows)}


def pick_run(valid: pd.DataFrame, **where: Any) -> pd.Series | None:
    """The first valid run matching ``where`` (lowest seed), or None."""
    sel = valid
    for key, value in where.items():
        sel = sel[sel[key] == value]
    if sel.empty:
        return None
    return sel.sort_values(["seed", "exp_id"]).iloc[0]


def demo_size(valid: pd.DataFrame, preferred: int = 56) -> int | None:
    """Group size for the topology demos: ``preferred`` if every topology has it, else the
    largest intact size that every present topology has."""
    intact = valid[valid["removal_mode"] == "none"]
    if intact.empty:
        return None
    sizes = None
    for _, grp in intact.groupby("topology"):
        s = set(int(x) for x in grp["n"])
        sizes = s if sizes is None else sizes & s
    if not sizes:
        return int(intact["n"].max())
    return preferred if preferred in sizes else max(sizes)


def damage(valid: pd.DataFrame) -> pd.DataFrame:
    """For runs with agents removed: pieces of the damaged graph and the share of agents in
    the largest piece (from each run's graph.json)."""
    rows = []
    for rec in valid[valid["removal_mode"] != "none"].itertuples(index=False):
        g = read_graph(Path(rec.dir))
        parts = list(nx.connected_components(g))
        rows.append({"exp_id": rec.exp_id, "topology": rec.topology, "n": int(rec.n),
                     "seed": int(rec.seed), "removal_mode": rec.removal_mode,
                     "removal_fraction": float(rec.removal_fraction),
                     "pieces": len(parts),
                     "largest_share": max(map(len, parts)) / g.number_of_nodes()})
    return pd.DataFrame(rows)


def degree_table(valid: pd.DataFrame, n: int) -> pd.DataFrame:
    """Degree of every agent in the seed-0 (lowest seed) intact graph of each topology."""
    rows = []
    for topology in sorted(set(valid["topology"])):
        run = pick_run(valid[valid["removal_mode"] == "none"], topology=topology, n=n)
        if run is None:
            continue
        g = read_graph(Path(run["dir"]))
        rows += [{"topology": topology, "node": v, "degree": d} for v, d in g.degree()]
    return pd.DataFrame(rows)


def compare_calls(first: Path, second: Path) -> list[dict]:
    """Share of identical agent replies per round between two copies of one experiment
    (as ``scripts/compare_runs.py``), e.g. the same run on two GPU types."""
    def calls(d: Path) -> dict:
        out = {}
        with open(Path(d) / "calls.jsonl", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                out[(int(rec["round"]), int(rec["node_id"]))] = \
                    (rec.get("attempts") or [{}])[-1].get("raw_text")
        return out

    a, b = calls(first), calls(second)
    rows = []
    for r in sorted({k[0] for k in a} & {k[0] for k in b}):
        keys = [k for k in a if k[0] == r and k in b]
        if keys:
            rows.append({"round": r, "identical": sum(a[k] == b[k] for k in keys) / len(keys)})
    return rows
