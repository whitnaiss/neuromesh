"""Write the data of the demo page (``index.html`` at the repository root, for GitHub Pages).

    python scripts/build_site.py      # default result folders; see --help

The page only replays recorded runs; nothing in it is simulated. It takes every run there is for
the two models at 28 and 112 agents on the three wirings (Brain-like = Yeo-SBM, Small-world = WS,
Random = ER) and the two games (consensus, aggregation): Qwen3-8B with seeds 0-2, the study's
three draws, and DeepSeek-R1-Distill-Llama-8B with seed 0 (28 agents: all three wirings; 112
agents: Brain-like only). For each run: what every agent holds after each round, scored with the
game's own scorer (a reply that failed validation counts as empty, as in scoring), and which
messages each round delivered. Every replay's last round is checked against the score its run
logged. The results section uses the runs' logged scores.

Only the JSON between the page's ``nm-data`` script tags is rewritten; the page itself is
written by hand. Read-only on the results.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

from neuromesh.contracts import YEO7
from neuromesh.tasks.aggregation import AggregationTask
from neuromesh.tasks.consensus import ConsensusTask
from neuromesh.viz.network import messages_by_round, read_calls, read_instance

ROOT = Path(__file__).resolve().parents[1]
WIRINGS = ["yeo_sbm", "ws", "er"]
TASKS = ["consensus", "aggregation"]
SIZES = [28, 112]
DATA = re.compile(r'(<script id="nm-data" type="application/json">)(.*?)(</script>)', re.DOTALL)


def recorded(model: str, n: int) -> list[tuple[str, int]]:
    """(wiring, seed) of the runs there are for a model and size."""
    if model == "qwen8":
        return [(w, s) for w in WIRINGS for s in (0, 1, 2)]
    return [(w, 0) for w in (WIRINGS if n == 28 else ["yeo_sbm"])]


def run_dir(root: Path, model: str, task: str, wiring: str, n: int, seed: int) -> Path:
    d = root / f"{model}_{task}_{wiring}_n{n:03d}_r10_s{seed}"
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed" or not s.get("scientifically_valid"):
        raise SystemExit(f"{d.name}: not a completed, valid run")
    return d


def summary(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text(encoding="utf-8"))


def bitset(indices: list[int], size: int) -> str:
    out = bytearray((size + 7) // 8)
    for i in indices:
        out[i >> 3] |= 1 << (i & 7)
    return base64.b64encode(bytes(out)).decode()


def replay(d: Path, task: str, seed: int) -> dict:
    """Agents in ring order (by Yeo network, then id) and, per round, a string with one character
    per agent: its vote (0, 1, or x for no valid vote) or how many of the 7 values it holds
    correctly; for aggregation also whether each readout agent's sum is right. Links are listed
    once (a < b); the messages of a round are a bitset over the directed links, bit 2k for
    a -> b and bit 2k + 1 for b -> a of link k."""
    graph = json.loads((d / "graph.json").read_text(encoding="utf-8"))
    role = {int(node["id"]): node["role"] for node in graph["nodes"]}
    order = sorted(role, key=lambda v: (YEO7.index(role[v]), v))
    ix = {v: i for i, v in enumerate(order)}
    edges = sorted(sorted((ix[int(a)], ix[int(b)])) for a, b in graph["edges"])
    directed = {}
    for k, (a, b) in enumerate(edges):
        directed[(a, b)], directed[(b, a)] = 2 * k, 2 * k + 1
    inst, calls = read_instance(d), read_calls(d)
    readout = sorted(ix[int(v)] for v in inst.readout_nodes)
    initial = {int(k): v for k, v in inst.initial_state.items()}

    def state(r: int, v: int) -> dict:
        if r == 0:
            return initial.get(v) or {}
        rec = calls[r].get(v) or {}
        return (rec.get("state") or {}) if rec.get("parse_ok") else {}

    vals, sums = [], []
    for r in [0, *sorted(calls)]:
        if task == "consensus":
            vote = [ConsensusTask.vote_of(state(r, v)) for v in order]
            vals.append("".join("x" if b is None else str(b) for b in vote))
        else:
            rows = [AggregationTask().node_scores(inst, state(r, v)) for v in order]
            vals.append("".join(str(round(partial * len(YEO7))) for partial, _, _ in rows))
            sums.append("".join(str(int(rows[i][1])) for i in readout))
    msgs = []
    for pairs in messages_by_round(calls):
        ids = [directed.get((ix.get(s), ix.get(t))) for s, t in pairs]
        if None in ids:
            raise SystemExit(f"{d.name}: a message between agents that are not linked")
        msgs.append(bitset(ids, 2 * len(edges)))

    logged, last, n = summary(d)["scores"], vals[-1], len(order)
    if task == "consensus":
        ours = {"agreement_ratio": max(last.count("0"), last.count("1")) / n}
    else:
        ours = {"values_complete": sum(last[i] == "7" for i in readout) / len(readout),
                "sum_accuracy": sums[-1].count("1") / len(readout)}
    for key, value in ours.items():
        if abs(value - logged[key]) > 1e-9:
            raise SystemExit(f"{d.name}: last round gives {key} = {value}, the run logged "
                             f"{logged[key]}")
    out = {"seed": seed, "ids": order, "role": "".join(str(YEO7.index(role[v])) for v in order),
           "edges": [i for e in edges for i in e], "readout": readout, "val": vals, "msg": msgs}
    if task == "aggregation":
        out["sum"] = sums
    return out


def final(d: Path, task: str) -> dict:
    """The run's logged final score, as counts."""
    s = summary(d)
    sc, n = s["scores"], s["n"]
    if task == "consensus":
        return {"count": round(sc["agreement_ratio"] * n), "of": n}
    k = int(sc["n_readout"])
    return {"sum": round(sc["sum_accuracy"] * k), "all7": round(sc["values_complete"] * k), "of": k}


def build(qwen: Path, deepseek: Path) -> dict:
    roots = {"qwen8": qwen, "deepseek8": deepseek}
    runs, results = {}, {}
    for model, root in roots.items():
        for n in SIZES:
            for wiring, seed in recorded(model, n):
                for task in TASKS:
                    d = run_dir(root, model, task, wiring, n, seed)
                    key = f"{model}/{n}/{wiring}/{task}"
                    runs.setdefault(key, []).append(replay(d, task, seed))
                    results.setdefault(key, []).append(final(d, task))
    return {"roles": list(YEO7), "runs": runs, "results": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--qwen", type=Path, default=ROOT / "results/explorer-study/qwen8")
    p.add_argument("--deepseek", type=Path, default=ROOT / "results/explorer-deepseek/deepseek8")
    p.add_argument("--page", type=Path, default=ROOT / "index.html")
    a = p.parse_args()
    data = json.dumps(build(a.qwen, a.deepseek), separators=(",", ":")).replace("</", "<\\/")
    html = a.page.read_text(encoding="utf-8")
    if len(DATA.findall(html)) != 1:
        raise SystemExit(f"{a.page}: expected one nm-data block")
    a.page.write_text(DATA.sub(lambda m: m.group(1) + data + m.group(3), html), encoding="utf-8")
    print(f"{a.page}: wrote {len(data) / 1024:.0f} KB of data")


if __name__ == "__main__":
    main()
