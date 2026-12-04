"""Run the single-agent baseline against a model.

Ollama on a laptop (thinking off via the native API)::

    python -m neuromesh.baseline --base-url http://localhost:11434 --ollama \\
        --model qwen3:8b --seeds 0 1 2 3 4 --out results/baseline

On Explorer, inside a GPU allocation, with the same in-process model as the
network prototype (``hpc/model_pipeline.py``)::

    python -m neuromesh.baseline --local qwen8 --hpc-dir hpc --out results/baseline_explorer

Aggregation difficulty calibration (3-digit instead of 2-digit secret values)::

    python -m neuromesh.baseline ... --tasks aggregation --agg-low 100 --agg-high 999

The instances are built exactly as for the network runs (same graph generator,
same task seed), so baseline and network scores are directly comparable.
Writes ``baseline.csv`` (one row per task x seed) and ``baseline_answers.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from neuromesh.baseline import run_baseline
from neuromesh.baseline.http_client import OllamaNativeClient, OpenAICompatibleClient
from neuromesh.graphs import assign_roles, generate_graph
from neuromesh.tasks import TASK_NAMES, AggregationTask, get_task


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuromesh.baseline", description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--base-url", help="HTTP endpoint, e.g. http://localhost:11434/v1")
    src.add_argument("--local", metavar="MODEL",
                     help="in-process model from hpc/model_pipeline.py (qwen8, qwen4, ...)")
    p.add_argument("--model", help="model name sent to the HTTP endpoint")
    p.add_argument("--hpc-dir", default="hpc", help="folder holding model_pipeline.py")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--tasks", nargs="+", default=list(TASK_NAMES), choices=TASK_NAMES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--n", type=int, default=14, help="graph size the instance is drawn on")
    p.add_argument("--topology", default="er")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--no-think", action="store_true", help="append /no_think (Qwen3)")
    p.add_argument("--ollama", action="store_true",
                   help="use Ollama's native /api/chat with thinking disabled")
    p.add_argument("--agg-low", type=int, default=10, help="smallest aggregation value")
    p.add_argument("--agg-high", type=int, default=99, help="largest aggregation value")
    p.add_argument("--out", default="results/baseline")
    args = p.parse_args(argv)

    if args.local:
        from neuromesh.baseline.local_client import load_local_llm

        llm = load_local_llm(args.local, args.hpc_dir)
        model_name = args.local
    else:
        if not args.model:
            p.error("--model is required with --base-url")
        client_cls = OllamaNativeClient if args.ollama else OpenAICompatibleClient
        llm = client_cls(args.base_url, args.model, api_key_env=args.api_key_env)
        model_name = args.model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = " /no_think" if args.no_think else ""

    rows = []
    with open(out / "baseline_answers.jsonl", "w") as answers:
        for task_name in args.tasks:
            task = (AggregationTask(args.agg_low, args.agg_high) if task_name == "aggregation"
                    else get_task(task_name))
            for seed in args.seeds:
                graph = assign_roles(generate_graph(args.topology, args.n, seed=seed), seed=seed)
                instance = task.make_instance(graph, seed)
                res = run_baseline(instance, llm, args.max_tokens, args.temperature, suffix)
                row = {
                    "task": task_name, "seed": seed, "model": model_name,
                    "n": args.n, "topology": args.topology,
                    "value_range": f"{args.agg_low}-{args.agg_high}"
                    if task_name == "aggregation" else "",
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "latency_s": round(res.latency_s, 3), **res.scores,
                }
                rows.append(row)
                answers.write(json.dumps({**row, "answer_text": res.answer_text}) + "\n")
                print(json.dumps(row), flush=True)

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(out / "baseline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out / 'baseline.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
