"""Compare two copies of the same experiments, e.g. one run on an H200 and again on an L40S.

    python scripts/compare_runs.py results/explorer-study/qwen8 results/gpu-check/qwen8

For every experiment folder in the second directory it finds the folder with the same name in
the first and prints: whether graph, task instance and experiment identity are the same, the
aggregation scores of both, how many agent replies are identical (the same prompt and the same
reply), and how the round-1 replies differ (round 1 has the same prompt for every agent in both
copies, so a different reply there comes from the computation, not from earlier rounds).
Read-only; standard library only.
"""
import json
import sys
from pathlib import Path


def calls(run: Path) -> dict:
    out = {}
    with open(run / "calls.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[(rec["round"], rec["node_id"])] = rec
    return out


def reply(rec: dict):
    return (rec.get("attempts") or [{}])[-1].get("raw_text")


def compare(first: Path, second: Path) -> None:
    c1 = json.loads((first / "config.json").read_text(encoding="utf-8"))
    c2 = json.loads((second / "config.json").read_text(encoding="utf-8"))
    s1 = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((second / "summary.json").read_text(encoding="utf-8"))
    gpu = lambda c: ((c.get("model_info") or {}).get("gpu") or "no GPU").replace("NVIDIA ", "")  # noqa: E731
    print(f"\n{second.name}: {gpu(c1)} (first) vs {gpu(c2)} (second)")
    same = {f: (first / f).read_bytes() == (second / f).read_bytes()
            for f in ("graph.json", "instance.json")}
    print(f"  same graph: {same['graph.json']}, same task instance: {same['instance.json']}, "
          f"same identity: {c1.get('identity') == c2.get('identity')}")
    for key in sorted(set(s1.get("scores") or {}) & set(s2.get("scores") or {})):
        print(f"  {key:22s} {s1['scores'][key]:.3f} -> {s2['scores'][key]:.3f}")
    a, b = calls(first), calls(second)
    keys = sorted(set(a) & set(b))
    same_prompt = [k for k in keys if a[k].get("prompt_sha256") == b[k].get("prompt_sha256")]
    identical = [k for k in same_prompt if reply(a[k]) == reply(b[k])]
    print(f"  replies {len(keys)}: same prompt {len(same_prompt)}, also the same reply "
          f"{len(identical)}")
    first_round = [k for k in keys if k[0] == 1]
    differ = [k for k in first_round if reply(a[k]) != reply(b[k])]
    same_state = sum(a[k].get("state") == b[k].get("state") for k in differ)
    print(f"  round 1: {len(differ)} of {len(first_round)} replies differ; {same_state} of these "
          "only in the messages (the same state)")
    rounds = sorted({r for r, _ in keys})
    print("  identical replies per round: " + " ".join(
        f"r{r}:{sum(reply(a[k]) == reply(b[k]) for k in keys if k[0] == r)}"
        f"/{sum(1 for k in keys if k[0] == r)}" for r in rounds))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    first, second = Path(argv[1]), Path(argv[2])
    runs = sorted(d for d in second.iterdir() if (d / "summary.json").is_file())
    for run in runs:
        if (first / run.name / "summary.json").is_file():
            compare(first / run.name, run)
        else:
            print(f"\n{run.name}: not in {first}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
