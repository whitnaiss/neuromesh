"""Write the data of the demo page (``index.html`` at the repository root, for GitHub Pages).

    python scripts/build_site.py      # default result folders; see --help

The page only replays recorded runs; nothing in it is simulated. For each wiring (Brain-like =
Yeo-SBM, Small-world = WS, Random = ER) and game (consensus, aggregation) it takes the three
Qwen3-8B runs at 28 agents (seeds 0-2, the study's three draws): what every agent holds after
each round, scored with the game's own scorer (a reply that failed validation counts as empty,
as in scoring), and which messages each round delivered. The results section takes the final
scores of the matching Qwen3-8B and DeepSeek-R1-Distill-Llama-8B runs at 28 and 112 agents.
Every replay's last round is checked against the score its run logged.

Only the JSON between the page's ``nm-data`` script tags is rewritten; the page itself is
written by hand. Read-only on the results.
"""

from __future__ import annotations

import argparse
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
SEEDS = [0, 1, 2]
DATA = re.compile(r'(<script id="nm-data" type="application/json">)(.*?)(</script>)', re.DOTALL)


def run_dir(root: Path, model: str, task: str, wiring: str, n: int, seed: int) -> Path:
    d = root / f"{model}_{task}_{wiring}_n{n:03d}_r10_s{seed}"
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed" or not s.get("scientifically_valid"):
        raise SystemExit(f"{d.name}: not a completed, valid run")
    return d


def scores(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text(encoding="utf-8"))["scores"]


def replay(d: Path, task: str, seed: int) -> dict:
    """Agents in ring order (by Yeo network, then id), links, and per round: each agent's vote
    (0, 1, or -1 for no valid vote) or number of the 7 values it holds correctly, the readout
    agents' sums (aggregation), and the delivered messages as (sender, recipient) pairs."""
    graph = json.loads((d / "graph.json").read_text(encoding="utf-8"))
    role = {int(node["id"]): node["role"] for node in graph["nodes"]}
    order = sorted(role, key=lambda v: (YEO7.index(role[v]), v))
    ix = {v: i for i, v in enumerate(order)}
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
            vals.append([-1 if b is None else b for b in vote])
        else:
            rows = [AggregationTask().node_scores(inst, state(r, v)) for v in order]
            vals.append([round(partial * len(YEO7)) for partial, _, _ in rows])
            sums.append([int(rows[i][1]) for i in readout])
    msgs = [[i for s, t in pairs if s in ix and t in ix for i in (ix[s], ix[t])]
            for pairs in messages_by_round(calls)]

    logged, last = scores(d), vals[-1]
    if task == "consensus":
        ours = {"agreement_ratio": max(last.count(0), last.count(1)) / len(last)}
    else:
        ours = {"values_complete": sum(last[i] == len(YEO7) for i in readout) / len(readout),
                "sum_accuracy": sum(sums[-1]) / len(readout)}
    for key, value in ours.items():
        if abs(value - logged[key]) > 1e-9:
            raise SystemExit(f"{d.name}: last round gives {key} = {value}, the run logged "
                             f"{logged[key]}")
    out = {"seed": seed, "ids": order, "role": [YEO7.index(role[v]) for v in order],
           "edges": sorted(sorted((ix[int(a)], ix[int(b)])) for a, b in graph["edges"]),
           "readout": readout, "val": vals, "msg": msgs}
    if task == "aggregation":
        out["sum"] = sums
    return out


def final(d: Path, task: str) -> dict:
    s = scores(d)
    n = json.loads((d / "summary.json").read_text(encoding="utf-8"))["n"]
    if task == "consensus":
        return {"agree": round(s["agreement_ratio"], 4), "of": n,
                "count": round(s["agreement_ratio"] * n), "unanimous": bool(s["consensus_reached"])}
    k = int(s["n_readout"])
    return {"sum": round(s["sum_accuracy"] * k), "all7": round(s["values_complete"] * k), "of": k}


def final_112(d: Path, task: str) -> dict:
    """Final scores plus the last round itself: every agent's vote in ring order (consensus) or
    whether each readout agent's sum is right (aggregation)."""
    last = replay(d, task, 0)
    out = final(d, task)
    if task == "consensus":
        out.update(role=last["role"], vote=last["val"][-1])
    else:
        out["sums"] = last["sum"][-1]
    return out


def build(qwen: Path, deepseek: Path) -> dict:
    runs = {f"{w}/{t}": [replay(run_dir(qwen, "qwen8", t, w, 28, s), t, s) for s in SEEDS]
            for w in WIRINGS for t in TASKS}
    n28 = {w: {t: {"qwen": final(run_dir(qwen, "qwen8", t, w, 28, 0), t),
                   "deepseek": final(run_dir(deepseek, "deepseek8", t, w, 28, 0), t)}
               for t in TASKS} for w in WIRINGS}
    n112 = {t: {"qwen": final_112(run_dir(qwen, "qwen8", t, "yeo_sbm", 112, 0), t),
                "deepseek": final_112(run_dir(deepseek, "deepseek8", t, "yeo_sbm", 112, 0), t),
                "qwen_other_seeds": [final(run_dir(qwen, "qwen8", t, "yeo_sbm", 112, s), t)
                                     for s in (1, 2)]}
            for t in TASKS}
    return {"roles": list(YEO7), "runs": runs, "results": {"n28": n28, "n112": n112}}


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
