"""Command line entry point: ``neuromesh`` (also ``python -m neuromesh``).

::

    neuromesh run-one --model mock --task consensus --topology ws --n 7 --seed 0
    neuromesh run configs/pilot.yaml --model ollama:qwen2.5:7b [--shard 1/2]
    neuromesh run configs/pilot.yaml --dry-run
    neuromesh status results/
    neuromesh report results/ --out results/report
    neuromesh dashboard results/ --out docs/dashboard/index.html
    neuromesh show-prompt results/mock/<exp_id> r03-n005
    neuromesh check-env --model qwen8

Exit codes: 0 every experiment ended completed / invalid_output / checkpointed /
skipped; 2 usage or configuration error; 3 another process holds an experiment's
lock; 4 a logged run is incompatible with the current code or settings; 5 a
failure (model could not load, backend unreachable, unexpected error).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from neuromesh import __version__
from neuromesh.contracts import DEFAULT_ROUNDS
from neuromesh.runner.config import load_config

EXIT_OK, EXIT_USAGE, EXIT_LOCKED, EXIT_INCOMPATIBLE, EXIT_FAILED = 0, 2, 3, 4, 5


# --------------------------------------------------------------------------- arguments
def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _execution_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=_env("MODEL"),
                   help="model profile: mock, qwen8, qwen4, deepseek8, ollama:<tag> (env MODEL)")
    p.add_argument("--results-dir", default=_env("RESULTS_DIR", "results"),
                   help="where experiment folders go (env RESULTS_DIR, default ./results)")
    p.add_argument("--max-retries", type=int, default=1, help="retries per invalid reply")
    p.add_argument("--no-baseline", action="store_true", help="skip the single-agent baseline")
    p.add_argument("--batch-size", type=int, default=1,
                   help="agent turns sent to the backend at once (default 1)")
    p.add_argument("--deadline", type=float, default=None,
                   help="stop by this Unix time (seconds); run.sbatch sets it from Slurm")
    p.add_argument("--time-budget-min", type=float, default=None,
                   help="stop after this many minutes")
    p.add_argument("--safety-margin-s", type=float, default=120.0,
                   help="stop this long before the deadline (at least 2x slowest call)")
    p.add_argument("--force-new", action="store_true",
                   help="archive an existing run of the same experiment and start over")
    p.add_argument("--force-unlock", action="store_true",
                   help="take over run.lock even if its writer looks alive (dangerous)")
    p.add_argument("--allow-unvalidated-model", action="store_true",
                   help="allow profiles marked as not validated (needs approval)")
    p.add_argument("--min-valid-rate", type=float, default=0.8,
                   help="valid-turn rate needed for status completed (else invalid_output)")
    p.add_argument("--mock-delay", type=float, default=0.0, help="seconds per mock call")
    p.add_argument("--ollama-host", default=None, help="Ollama URL (env OLLAMA_HOST)")
    p.add_argument("--ollama-parallel", type=int, default=1, help="concurrent Ollama requests")
    p.add_argument("--models-dir", default=_env("NEUROMESH_MODELS_DIR"),
                   help="folder holding <model>/config.json (Explorer weights)")
    p.add_argument("--hpc-dir", default=_env("NEUROMESH_HPC_DIR"),
                   help="folder holding model_pipeline.py")
    p.add_argument("--no-fsync", action="store_true", help="faster, less crash-safe (tests)")
    p.add_argument("--log-prompts", action="store_true",
                   help="also write every prompt to prompts.jsonl (large)")
    p.add_argument("--quiet", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    from neuromesh.graphs import TOPOLOGIES
    from neuromesh.tasks import TASK_NAMES

    parser = argparse.ArgumentParser(prog="neuromesh", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"neuromesh {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run every experiment of one or more YAML configs, in order")
    run.add_argument("config", nargs="+",
                     help="YAML config(s); several run one after another, each experiment once")
    run.add_argument("--dry-run", action="store_true", help="list runs without executing")
    run.add_argument("--shard", default=None, help="I/K: run every K-th experiment from I")
    run.add_argument("--limit", type=int, default=None, help="run at most this many")
    _execution_args(run)

    one = sub.add_parser("run-one", help="run one experiment")
    one.add_argument("--task", required=True, choices=TASK_NAMES)
    one.add_argument("--topology", required=True, choices=TOPOLOGIES)
    one.add_argument("--n", type=int, required=True, help="agents: 7, 14, 28, 56 or 112")
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    one.add_argument("--removal", default=None, help="e.g. random:0.1 or targeted:0.3")
    one.add_argument("--dry-run", action="store_true", help="validate and show the plan only")
    _execution_args(one)

    st = sub.add_parser("status", help="list experiments and their status")
    st.add_argument("results_dir", nargs="?", default=_env("RESULTS_DIR", "results"))
    st.add_argument("--all", action="store_true", help="include archived runs")
    st.add_argument("--json", action="store_true")

    rep = sub.add_parser("report", help="metrics, summaries and figures from results")
    rep.add_argument("results_dirs", nargs="+")
    rep.add_argument("--out", required=True)
    rep.add_argument("--include-archived", action="store_true")
    rep.add_argument("--legacy", nargs="*", default=[],
                     help="old hpc/results prototype folders to classify (read-only)")

    dash = sub.add_parser("dashboard", help="interactive HTML dashboard of the results (Plotly)")
    dash.add_argument("results_dirs", nargs="+")
    dash.add_argument("--out", required=True, help="HTML file to write")
    dash.add_argument("--check", nargs="*", default=[],
                      help="results folders of reruns to compare with the study (GPU check)")
    dash.add_argument("--include-archived", action="store_true")
    dash.add_argument("--plotly-js", choices=["cdn", "inline"], default="cdn",
                      help="load Plotly from its CDN (small file) or embed it (works offline)")

    sp = sub.add_parser("show-prompt", help="rebuild the exact prompt of one logged call")
    sp.add_argument("exp_dir")
    sp.add_argument("call_id", help="e.g. r03-n005")

    ce = sub.add_parser("check-env", help="check Python packages, graphs, model and storage")
    ce.add_argument("--model", default=_env("MODEL"))
    ce.add_argument("--results-dir", default=_env("RESULTS_DIR", "results"))
    ce.add_argument("--models-dir", default=_env("NEUROMESH_MODELS_DIR"))
    ce.add_argument("--hpc-dir", default=_env("NEUROMESH_HPC_DIR"))
    ce.add_argument("--ollama-host", default=None)
    ce.add_argument("--skip-graphs", action="store_true")
    return parser


# --------------------------------------------------------------------------- helpers
def slurm_seconds_left() -> float | None:
    """Time left in the current Slurm job (``squeue %L``), or None outside Slurm."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True,
                             text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_slurm_duration(out)


def parse_slurm_duration(text: str) -> float | None:
    """``"44:12"``, ``"1:02:03"``, ``"1-00:00:00"`` -> seconds; None if unparseable."""
    text = text.strip()
    if not text or text in ("UNLIMITED", "NOT_SET", "INVALID"):
        return None
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    try:
        parts = [int(x) for x in text.split(":")]
    except ValueError:
        return None
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3:]
    return float(days * 86400 + h * 3600 + m * 60 + s)


def _stop_control(args, started: float):
    from neuromesh.runner.experiment import StopControl

    deadlines = []
    if args.deadline:
        deadlines.append(args.deadline)
    if args.time_budget_min:
        deadlines.append(started + 60.0 * args.time_budget_min)
    if not deadlines:
        left = slurm_seconds_left()
        if left is not None:
            deadlines.append(started + left)
    return StopControl(deadline=min(deadlines) if deadlines else None,
                       safety_margin_s=args.safety_margin_s)


def _install_signals(stop) -> None:
    def handler(signum, frame):  # noqa: ARG001
        name = signal.Signals(signum).name
        if stop.signal_name and signum == signal.SIGINT:
            raise KeyboardInterrupt
        stop.signal_name = name
        print(f"received {name}: finishing the current call, then checkpointing", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGHUP):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):  # not in the main thread
            pass


def _specs(args) -> list:
    from neuromesh.runner.manifest import shard, specs_from_config
    from neuromesh.runner.spec import ExperimentSpec, parse_removal

    common = {"max_retries": args.max_retries, "baseline": not args.no_baseline}
    if args.command == "run-one":
        mode, fraction = parse_removal(args.removal)
        return [ExperimentSpec(model=args.model, task=args.task, topology=args.topology,
                               n=args.n, seed=args.seed, rounds=args.rounds,
                               removal_mode=mode, removal_fraction=fraction, **common)]
    specs, seen = [], set()
    for path in args.config:  # several configs: one list in the given order, no duplicates
        for spec in specs_from_config(load_config(path), args.model, **common):
            if spec not in seen:
                seen.add(spec)
                specs.append(spec)
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        specs = shard(specs, i, k)
    return specs[: args.limit] if args.limit else specs


def _manifest_name(paths: list[str]) -> str:
    return "+".join(load_config(p).name for p in paths)


def _print_plan(specs, profile, results_dir: Path) -> None:
    from neuromesh.runner.experiment import experiment_dir
    from neuromesh.runner.status import experiment_state

    for spec in specs:
        d = experiment_dir(results_dir, spec, profile)
        state = experiment_state(d) if (d / "config.json").exists() else "new"
        print(f"  [{state}] {spec.exp_id(profile)} -> {d}")


def _all_finished(specs, profile, results_dir: Path) -> bool:
    """True if every experiment finished under the *same* identity (checked without the
    model; only the weights fingerprint needs the loaded model and is not compared here).
    Any mismatch returns False so the normal path reports it."""
    from neuromesh.runner.experiment import DONE, build_conditions, experiment_dir
    from neuromesh.runner.spec import (
        graph_record,
        identity,
        identity_diff,
        instance_record,
        sha256_json,
    )
    from neuromesh.runner.storage import read_json

    for spec in specs:
        d = experiment_dir(results_dir, spec, profile)
        if (read_json(d / "summary.json") or {}).get("status") not in DONE:
            return False
        stored = (read_json(d / "config.json") or {}).get("identity") or {}
        graph, instance = build_conditions(spec)
        weights = (stored.get("model") or {}).get("weights_id", "")
        now = identity(spec, profile, weights, sha256_json(graph_record(graph)),
                       sha256_json(instance_record(instance)))
        if identity_diff(stored, now):
            return False
    return True


def _execute(args) -> int:
    from neuromesh.llm.base import LLMInfrastructureError
    from neuromesh.llm.profiles import get_profile, make_client
    from neuromesh.runner.experiment import RunOptions
    from neuromesh.runner.manifest import run_manifest

    started = time.time()
    if args.command == "run" and not args.model:
        configs = [load_config(p) for p in args.config]
        named = sorted({c.llm.profile_name() for c in configs} - {None})
        if len(named) > 1:  # one job loads one model
            print(f"error: the configs name different models ({', '.join(named)}); choose "
                  "one with --model", file=sys.stderr)
            return EXIT_USAGE
        args.model = named[0] if named else None
        if not args.model and args.dry_run:  # config names no model yet: count only
            for cfg in configs:
                print(f"{cfg.name}: {len(cfg.matrix())} runs")
            return EXIT_OK
    if not args.model:
        print("error: choose a model with --model or MODEL=... (mock, qwen8, ollama:<tag>)",
              file=sys.stderr)
        return EXIT_USAGE
    try:
        profile = get_profile(args.model)
        specs = _specs(args)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    results_dir = Path(args.results_dir).resolve()
    if args.command == "run":
        print(f"{_manifest_name(args.config)}: {len(specs)} runs")
    print(f"model {profile.name} ({profile.backend}: {profile.model_id}); results -> "
          f"{results_dir}")
    if args.dry_run:
        _print_plan(specs, profile, results_dir)
        return EXIT_OK
    if not args.force_new and _all_finished(specs, profile, results_dir):
        # e.g. the next job of a chain after the experiment finished: no GPU time wasted
        print(f"all {len(specs)} experiment(s) already finished; nothing to run "
              "(model not loaded)")
        print("NEUROMESH SUMMARY " + json.dumps({"skipped": len(specs), "not_started": 0}))
        return EXIT_OK

    stop = _stop_control(args, started)
    _install_signals(stop)
    if stop.deadline:
        print(f"time budget: stop by {time.strftime('%H:%M:%S', time.localtime(stop.deadline))}"
              f" ({(stop.deadline - started) / 60:.1f} min, margin >= "
              f"{stop.safety_margin_s:.0f}s)", flush=True)
    try:
        llm = make_client(profile, allow_unvalidated=args.allow_unvalidated_model,
                          mock_delay_s=args.mock_delay, ollama_host=args.ollama_host,
                          ollama_parallel=args.ollama_parallel, models_dir=args.models_dir,
                          hpc_dir=args.hpc_dir)
        model_info = llm.describe() if hasattr(llm, "describe") else {}
    except PermissionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (LLMInfrastructureError, FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"FAILED to load model {profile.name}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return EXIT_FAILED
    print(f"model ready in {time.time() - started:.1f}s: {model_info.get('weights_id')}",
          flush=True)
    options = RunOptions(results_dir=results_dir, force_new=args.force_new,
                         force_unlock=args.force_unlock, batch_size=args.batch_size,
                         min_valid_rate=args.min_valid_rate, fsync=not args.no_fsync,
                         log_prompts=args.log_prompts, quiet=args.quiet)
    reports = run_manifest(specs, profile, llm, options, stop, model_info)
    code = EXIT_OK
    counts: dict[str, int] = {}
    severity = {"locked": EXIT_LOCKED, "incompatible": EXIT_INCOMPATIBLE,
                "failed": EXIT_FAILED}
    for r in reports:
        key = "skipped" if r.skipped else r.status
        counts[key] = counts.get(key, 0) + 1
        code = max(code, severity.get(r.status, EXIT_OK))
    not_started = len(specs) - len(reports)
    print("NEUROMESH SUMMARY " + json.dumps({**counts, "not_started": not_started,
                                             "elapsed_s": round(time.time() - started, 1)}))
    for r in reports:
        print(f"  {r.status:<14} {r.message or r.exp_id}")
    if counts.get("checkpointed") or not_started:
        print("Some experiments are unfinished: run the same command again to continue.")
    return code


def _show_prompt(args) -> int:
    from neuromesh.agents.engine import CallResult, EngineSettings, RoundEngine
    from neuromesh.llm.profiles import ModelProfile
    from neuromesh.runner.experiment import build_conditions
    from neuromesh.runner.spec import ExperimentSpec
    from neuromesh.runner.storage import read_json, read_jsonl

    exp_dir = Path(args.exp_dir)
    config = read_json(exp_dir / "config.json")
    if not config:
        print(f"error: {exp_dir} has no config.json", file=sys.stderr)
        return EXIT_USAGE
    spec = ExperimentSpec(**config["spec"])
    profile = ModelProfile(**config["profile"])
    graph, instance = build_conditions(spec)
    records, _ = read_jsonl(exp_dir / "calls.jsonl")
    cached = {r["call_id"]: CallResult.from_record(r) for r in records}
    target_round = int(args.call_id.split("-")[0][1:])
    node = int(args.call_id.split("-n")[1])
    found: dict = {}

    class _Found(Exception):
        pass

    def capture(r, chats):
        if r == target_round:
            found.update(messages=chats[node])
            raise _Found

    class _NoModel:
        def generate(self, requests):
            raise RuntimeError("earlier rounds are not fully logged; cannot rebuild the prompt")

    settings = EngineSettings(rounds=spec.rounds, history_rounds=spec.history_rounds,
                              max_message_words=spec.max_message_words,
                              allow_broadcast=spec.allow_broadcast, max_retries=spec.max_retries,
                              max_tokens=profile.max_tokens, temperature=profile.temperature,
                              prompt_style=profile.prompt_style, seed=spec.seed)
    try:
        RoundEngine(graph, instance, _NoModel(), settings, cached=cached,
                    on_prompts=capture).run()
    except _Found:
        pass
    if not found:
        print(f"error: call {args.call_id} not reached", file=sys.stderr)
        return EXIT_USAGE
    from neuromesh.agents.prompts import prompt_sha256

    logged = cached.get(args.call_id)
    rebuilt = prompt_sha256(found["messages"])
    print(json.dumps({"call_id": args.call_id, "messages": found["messages"],
                      "rebuilt_prompt_sha256": rebuilt,
                      "logged_prompt_sha256": logged.prompt_sha256 if logged else None,
                      "matches_log": bool(logged) and logged.prompt_sha256 == rebuilt},
                     indent=2, ensure_ascii=False))
    return EXIT_OK


def _check_env(args) -> int:
    from neuromesh.runner.checks import run_checks

    return run_checks(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("run", "run-one"):
        return _execute(args)
    if args.command == "status":
        from neuromesh.runner.status import (
            experiment_status,
            find_experiments,
            format_table,
            status_json,
        )

        rows = [experiment_status(d) for d in find_experiments(args.results_dir, args.all)]
        print(status_json(rows) if args.json else format_table(rows))
        return EXIT_OK
    if args.command == "report":
        from neuromesh.runner.report import write_report

        out = write_report([Path(p) for p in args.results_dirs], Path(args.out),
                           include_archived=args.include_archived,
                           legacy=[Path(p) for p in args.legacy])
        print(f"report written to {out}")
        return EXIT_OK
    if args.command == "dashboard":
        try:
            from neuromesh.viz.dashboard import write_dashboard
        except ImportError as exc:
            print(f"the dashboard needs Plotly ({exc}): pip install -e \".[viz]\"",
                  file=sys.stderr)
            return EXIT_USAGE
        try:
            out = write_dashboard([Path(p) for p in args.results_dirs], Path(args.out),
                                  check=[Path(p) for p in args.check] or None,
                                  include_archived=args.include_archived,
                                  plotly_js=args.plotly_js)
        except ValueError as exc:
            print(f"dashboard: {exc}", file=sys.stderr)
            return EXIT_USAGE
        print(f"dashboard written to {out}")
        return EXIT_OK
    if args.command == "show-prompt":
        return _show_prompt(args)
    if args.command == "check-env":
        return _check_env(args)
    parser.print_help()
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
