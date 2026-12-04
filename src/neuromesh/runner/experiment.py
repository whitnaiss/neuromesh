"""Run one experiment end to end, resumably.

Directory ``<results>/<model>/<exp_id>/``:

=================== ===========================================================
``config.json``     identity (conditions, model, decoding, prompt/protocol
                    versions, graph and instance fingerprints), provenance
``graph.json``      the exact graph (nodes, roles, edges) the agents ran on
``instance.json``   the task instance, including its answer key
``calls.jsonl``     one line per agent turn: raw output of every attempt,
                    status, accepted state and messages, tokens, latency
``rounds.jsonl``    one line per committed round: validity, messages, tokens,
                    task scores so far
``baseline.json``   single-agent baseline on the same instance and model
``checkpoint.json`` progress and the round-start snapshot (while incomplete)
``summary.json``    status, scores, costs, validity, segments
``run.log``         human-readable events, including Slurm job ids
``run.lock``        present while a process is writing
=================== ===========================================================

**Statuses** (``summary.json``):

* ``pending`` -- directory created, no agent call made yet
* ``running`` -- a process holds the lock and is working
* ``checkpointed`` -- stopped early (deadline or signal); run the same command again
* ``completed`` -- all rounds done and the replies passed the validity rule
* ``invalid_output`` -- all rounds done but too many replies were invalid for the
  scores to measure the task (still scored and kept, flagged)
* ``failed`` -- stopped by an error; the log is intact and the run can resume

**Resume** (same command): the engine replays every round from the logged calls
(checking each prompt's hash) and only calls the model for turns not yet logged.
A completed experiment is skipped. ``force_new`` renames the old directory to
``<exp_id>.archived-<UTC time>`` (never deletes it) and starts over.
"""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import networkx as nx

from neuromesh.agents.engine import CallResult, EngineSettings, ResumeMismatch, RoundEngine
from neuromesh.agents.prompts import PROMPT_VERSION
from neuromesh.agents.protocol import PROTOCOL_VERSION
from neuromesh.baseline import run_baseline
from neuromesh.contracts import CallRecord, TaskInstance
from neuromesh.graphs import assign_roles, generate_graph, remove_nodes
from neuromesh.llm.profiles import ModelProfile
from neuromesh.runner.spec import (
    ExperimentSpec,
    graph_record,
    identity,
    identity_diff,
    instance_record,
    sha256_json,
)
from neuromesh.runner.storage import (
    CorruptLogError,
    LockHeld,
    RunLock,
    append_jsonl,
    atomic_write_json,
    persistent_storage_warning,
    read_json,
    read_jsonl,
    utc_now,
    write_jsonl,
)
from neuromesh.tasks import get_task

#: Headline metric per task (same as ``neuromesh.evaluation.PRIMARY_METRIC``;
#: repeated here so the GPU job does not need pandas).
PRIMARY_METRIC = {"fact_propagation": "readout_fidelity", "consensus": "agreement_ratio",
                  "aggregation": "exact_accuracy"}
DONE = ("completed", "invalid_output")
REPO_ROOT = Path(__file__).resolve().parents[3]


class IncompatibleRun(RuntimeError):
    """The directory holds a different experiment (or another code version's run)."""


@dataclass
class RunOptions:
    results_dir: Path
    force_new: bool = False
    force_unlock: bool = False
    batch_size: int = 1
    min_valid_rate: float = 0.8
    fsync: bool = True
    checkpoint_every_s: float = 60.0
    log_prompts: bool = False
    quiet: bool = False


@dataclass
class StopControl:
    """Decides when to stop: a deadline (epoch seconds) minus a safety margin, or a signal.

    The margin is the larger of ``safety_margin_s`` and twice the slowest model
    call seen so far, so one slow hub generation cannot run past the deadline.
    """

    deadline: float | None = None
    safety_margin_s: float = 120.0
    signal_name: str | None = None
    clock: Callable[[], float] = time.time
    slowest_call_s: float = 0.0

    def observe(self, seconds: float) -> None:
        self.slowest_call_s = max(self.slowest_call_s, float(seconds))

    def margin(self) -> float:
        return max(self.safety_margin_s, 2.0 * self.slowest_call_s)

    def should_stop(self) -> str | None:
        if self.signal_name:
            return f"signal {self.signal_name}"
        if self.deadline is not None and self.clock() + self.margin() >= self.deadline:
            left = self.deadline - self.clock()
            return f"time budget ({left:.0f}s left, margin {self.margin():.0f}s)"
        return None


@dataclass
class ExperimentReport:
    exp_id: str
    exp_dir: Path
    status: str
    message: str = ""
    skipped: bool = False
    calls_made: int = 0
    rounds_completed: int = 0
    primary: float | None = None
    scores: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def experiment_dir(results_dir: Path, spec: ExperimentSpec, profile: ModelProfile) -> Path:
    return Path(results_dir) / profile.dir_name / spec.exp_id(profile)


def build_conditions(spec: ExperimentSpec) -> tuple[nx.Graph, TaskInstance]:
    """Graph (roles assigned, nodes removed if requested) and task instance for ``spec``."""
    graph = generate_graph(spec.topology, spec.n, mean_degree=spec.mean_degree, seed=spec.seed)
    graph = assign_roles(graph, seed=spec.seed)
    if spec.removal is not None:
        graph = remove_nodes(graph, spec.removal, seed=spec.seed)
    instance = get_task(spec.task).make_instance(graph, spec.seed)
    return graph, instance


def git_info() -> dict:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True,
                                 text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    sha = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"sha": sha or "unknown", "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None}


def environment_info() -> dict:
    packages = {}
    for name in ("neuromesh", "networkx", "numpy", "pydantic", "torch", "transformers",
                 "accelerate"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "host": socket.gethostname(), "packages": packages,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION")}


def cost_metrics(records: list[CallRecord]) -> dict:
    """Pure-Python twin of ``neuromesh.evaluation.cost_metrics`` (same definitions)."""
    if not records:
        return {"n_calls": 0.0, "prompt_tokens": 0.0, "completion_tokens": 0.0,
                "total_tokens": 0.0, "max_context_tokens": 0.0, "parse_error_rate": 0.0,
                "retries": 0.0, "mean_latency_s": 0.0}
    prompt = [float(r.prompt_tokens) for r in records]
    completion = [float(r.completion_tokens) for r in records]
    return {
        "n_calls": float(len(records)),
        "prompt_tokens": sum(prompt),
        "completion_tokens": sum(completion),
        "total_tokens": sum(prompt) + sum(completion),
        "max_context_tokens": max(prompt),
        "parse_error_rate": 1.0 - sum(r.parse_ok for r in records) / len(records),
        "retries": float(sum(r.retries for r in records)),
        "mean_latency_s": sum(r.latency_s for r in records) / len(records),
    }


def validity(calls: list[CallResult], rounds: int, min_rate: float) -> dict:
    """How many agent turns produced a usable reply, and whether that is enough."""
    turns = len(calls)
    valid = sum(c.parse_ok for c in calls)
    final = [c for c in calls if c.round == rounds]
    final_valid = sum(c.parse_ok for c in final)
    rate = valid / turns if turns else 0.0
    final_rate = final_valid / len(final) if final else 0.0
    return {
        "agent_turns": turns,
        "valid_turns": valid,
        "valid_turn_rate": round(rate, 4),
        "final_round_valid_rate": round(final_rate, 4),
        "status_counts": dict(sorted(Counter(c.status for c in calls).items())),
        "llm_calls": sum(len(c.attempts) for c in calls),
        "retries": sum(c.retries for c in calls),
        "turns_valid_after_retry": sum(c.parse_ok and c.retries > 0 for c in calls),
        "messages_delivered": sum(len(c.messages) for c in calls if c.parse_ok),
        "messages_dropped": sum(len(c.dropped) for c in calls),
        "messages_truncated": sum(c.truncated for c in calls),
        "broadcast_replies": sum(c.broadcast for c in calls if c.parse_ok),
        "context_errors": sum(1 for c in calls if c.error and "context" in c.error),
        "rule": f"valid_turn_rate >= {min_rate} and final_round_valid_rate >= {min_rate}",
        "scientifically_valid": rate >= min_rate and final_rate >= min_rate,
    }


class _Log:
    def __init__(self, path: Path, quiet: bool) -> None:
        self.path, self.quiet = path, quiet

    def __call__(self, message: str) -> None:
        line = f"{utc_now()} {message}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if not self.quiet:
            print(line, flush=True)


# --------------------------------------------------------------------------- main entry
def run_experiment(
    spec: ExperimentSpec,
    profile: ModelProfile,
    llm,
    options: RunOptions,
    stop: StopControl | None = None,
    model_info: dict | None = None,
) -> ExperimentReport:
    """Run, resume or skip one experiment. See the module docstring."""
    stop = stop or StopControl()
    exp_id = spec.exp_id(profile)
    exp_dir = experiment_dir(options.results_dir, spec, profile)
    exp_dir.parent.mkdir(parents=True, exist_ok=True)
    warning = persistent_storage_warning(exp_dir)
    if warning and os.environ.get("SLURM_JOB_ID"):
        raise IncompatibleRun(f"refusing to write checkpoints to node-local storage: {warning}")

    if options.force_new and exp_dir.exists():
        archived = _archive(exp_dir, options.force_unlock)
        if not options.quiet:
            print(f"{utc_now()} {exp_id}: previous run moved to {archived.name}", flush=True)

    exp_dir.mkdir(parents=True, exist_ok=True)
    log = _Log(exp_dir / "run.log", options.quiet)
    lock = RunLock(exp_dir / "run.lock")
    lock.acquire(force=options.force_unlock)
    try:
        if lock.previous:
            log(f"{exp_id}: took over a stale lock ({lock.previous['takeover_reason']}): "
                f"{lock.previous}")
        return _run_locked(spec, profile, llm, options, stop, model_info, exp_id, exp_dir,
                           log, lock)
    finally:
        lock.release()


def _archive(exp_dir: Path, force_unlock: bool) -> Path:
    lock = RunLock(exp_dir / "run.lock")
    lock.acquire(force=force_unlock)  # refuses while another writer is active
    stamp = utc_now().replace(":", "").replace("-", "")
    archived = exp_dir.with_name(f"{exp_dir.name}.archived-{stamp}")
    os.rename(exp_dir, archived)
    (archived / "run.lock").unlink(missing_ok=True)
    with open(archived / "run.log", "a", encoding="utf-8") as f:
        f.write(f"{utc_now()} archived by FORCE_NEW; a new run started in {exp_dir.name}\n")
    return archived


def _run_locked(spec, profile, llm, options, stop, model_info, exp_id, exp_dir, log, lock):
    paths = {k: exp_dir / f"{k}.json" for k in ("config", "graph", "instance", "baseline",
                                                 "checkpoint", "summary")}
    calls_path, rounds_path = exp_dir / "calls.jsonl", exp_dir / "rounds.jsonl"
    graph, instance = build_conditions(spec)
    grec, irec = graph_record(graph), instance_record(instance)
    weights_id = getattr(llm, "weights_id", profile.model_id)
    ident = identity(spec, profile, weights_id, sha256_json(grec), sha256_json(irec))

    config = read_json(paths["config"])
    if config is not None:
        diff = identity_diff(config.get("identity", {}), ident)
        if diff:
            raise IncompatibleRun(
                f"{exp_id}: the logged run differs from the current configuration: "
                + "; ".join(diff[:6]) + ". Use FORCE_NEW=1 (--force-new) to archive it and "
                "start over, or RESULTS_DIR=... to write elsewhere.")
    summary = read_json(paths["summary"]) or {}
    if summary.get("status") in DONE:
        msg = f"{exp_id}: already {summary['status']}; skipped (FORCE_NEW=1 to redo)"
        log(msg)
        return ExperimentReport(exp_id, exp_dir, summary["status"], msg, skipped=True,
                                rounds_completed=summary.get("rounds_completed", 0),
                                primary=summary.get("primary_score"),
                                scores=summary.get("scores") or {})
    if config is None:
        config = {
            "exp_id": exp_id, "run_uid": uuid.uuid4().hex, "created_at": utc_now(),
            "identity": ident, "spec": spec.to_dict(), "profile": profile.to_dict(),
            "evidence": profile.evidence, "model_info": model_info or {},
            "engine": {"prompt_version": PROMPT_VERSION, "protocol_version": PROTOCOL_VERSION,
                       "rounds": spec.rounds, "history_rounds": spec.history_rounds,
                       "max_message_words": spec.max_message_words,
                       "allow_broadcast": spec.allow_broadcast,
                       "max_retries": spec.max_retries},
            "graph": {"sha256": ident["graph_sha256"], "n_nodes": graph.number_of_nodes(),
                      "n_edges": graph.number_of_edges(),
                      "mean_degree": graph.graph.get("mean_degree"),
                      "role_assignment": graph.graph.get("role_assignment"),
                      "generator": graph.graph.get("generator_metadata"),
                      "removal": _removal_summary(graph)},
            "instance": {"sha256": ident["instance_sha256"],
                         "readout_nodes": instance.readout_nodes},
            "code": git_info(), "environment": environment_info(),
        }
        atomic_write_json(paths["graph"], grec, options.fsync)
        atomic_write_json(paths["instance"], irec, options.fsync)
        atomic_write_json(paths["config"], config, options.fsync)
        log(f"{exp_id}: new experiment ({graph.number_of_nodes()} agents, "
            f"{graph.number_of_edges()} edges, model {profile.name} [{weights_id}])")

    # ---------------------------------------------------------------- logged calls
    try:
        records, torn = read_jsonl(calls_path)
    except CorruptLogError as exc:
        raise IncompatibleRun(f"{exp_id}: {exc}. Only a torn last line is repaired "
                              "automatically; inspect the file, or use FORCE_NEW=1") from exc
    cached: dict[str, CallResult] = {}
    duplicates = 0
    nodes = set(int(v) for v in graph.nodes)
    for rec in records:
        res = CallResult.from_record(rec)
        if res.node_id not in nodes or not 1 <= res.round <= spec.rounds:
            raise IncompatibleRun(f"{exp_id}: calls.jsonl holds {res.call_id}, which does not "
                                  "belong to this experiment")
        if res.call_id in cached:
            duplicates += 1
            continue
        cached[res.call_id] = res
    if torn or duplicates:
        write_jsonl(calls_path, [c.to_record() for c in cached.values()], options.fsync)
        log(f"{exp_id}: repaired calls.jsonl (torn last line: {torn}, duplicates removed: "
            f"{duplicates})")
    old_checkpoint = read_json(paths["checkpoint"])
    if paths["checkpoint"].exists() and old_checkpoint is None:
        log(f"{exp_id}: checkpoint.json unreadable; rebuilding progress from calls.jsonl")

    segments = list(summary.get("segments") or (old_checkpoint or {}).get("segments") or [])
    segment = {"segment": len(segments) + 1, "started_at": utc_now(),
               "host": socket.gethostname(), "pid": os.getpid(),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "git": git_info(),
               "batch_size": options.batch_size, "calls_loaded": len(cached), "calls_made": 0,
               "lock_takeover": (lock.previous or {}).get("takeover_reason")}
    segments.append(segment)
    log(f"{exp_id}: segment {segment['segment']} on {segment['host']} "
        f"(job {segment['slurm_job_id']}, git {segment['git']['sha'][:10]}); "
        f"{len(cached)} logged turns of {len(nodes) * spec.rounds}")

    # ---------------------------------------------------------------- engine
    round_records: list[dict] = []
    state = {"last_ckpt": 0.0, "snapshot": None, "round": 1}
    logged_ids = set(cached)
    chats_by_round: dict[int, dict] = {}
    started = time.perf_counter()

    def checkpoint(status: str, error: str | None = None) -> None:
        if not lock.still_mine():
            raise LockHeld(f"{exp_id}: another process took over run.lock; stopping")
        segment.update(ended_at=utc_now(), engine_s=round(time.perf_counter() - started, 2))
        atomic_write_json(paths["checkpoint"], {
            "exp_id": exp_id, "status": status, "updated_at": utc_now(),
            "identity_sha256": sha256_json(ident), "rounds_total": spec.rounds,
            "rounds_completed": len(round_records), "current_round": state["round"],
            "calls_logged": len(logged_ids), "calls_total": len(nodes) * spec.rounds,
            "next_call": _next_call(state["round"], nodes, logged_ids, spec.rounds),
            "round_start": state["snapshot"], "segments": segments, "last_error": error,
        }, options.fsync)
        state["last_ckpt"] = time.monotonic()

    def on_round_start(r: int, snapshot: dict) -> None:
        old = (old_checkpoint or {}).get("round_start") or {}
        if old.get("round") == r and old.get("sha256") != snapshot["sha256"]:
            raise ResumeMismatch(f"{exp_id}: round {r} start state differs from the checkpoint")
        state.update(snapshot=snapshot, round=r)
        checkpoint("running")

    def on_call(res: CallResult) -> None:
        append_jsonl(calls_path, res.to_record(), options.fsync)
        if options.log_prompts:
            append_jsonl(exp_dir / "prompts.jsonl", {
                "call_id": res.call_id, "prompt_sha256": res.prompt_sha256,
                "messages": chats_by_round[res.round][res.node_id]}, options.fsync)
        logged_ids.add(res.call_id)
        segment["calls_made"] += 1
        lock.heartbeat()
        # With batching, one GPU call answers many agents: the deadline margin must cover the
        # whole batch, not one agent's share of it.
        batch = max([float((a.get("extra") or {}).get("batch_latency_s") or 0.0)
                     for a in res.attempts] + [0.0])
        stop.observe(max(res.latency_s, batch))
        if time.monotonic() - state["last_ckpt"] >= options.checkpoint_every_s:
            checkpoint("running")

    def on_round(record: dict) -> None:
        round_records.append(record)
        state["round"] = record["round"] + 1
        if segment["calls_made"]:  # skip pure replay of rounds finished earlier
            write_jsonl(rounds_path, round_records, options.fsync)
            log(f"{exp_id}: round {record['round']} committed: {record['valid']}/"
                f"{record['agents']} valid, {record['messages_delivered']} messages, "
                f"{PRIMARY_METRIC[spec.task]}="
                f"{record['scores'].get(PRIMARY_METRIC[spec.task], float('nan')):.3f}")

    def on_prompts(r: int, chats: dict) -> None:
        if options.log_prompts:
            chats_by_round.clear()
            chats_by_round[r] = chats

    settings = EngineSettings(
        rounds=spec.rounds, history_rounds=spec.history_rounds,
        max_message_words=spec.max_message_words, allow_broadcast=spec.allow_broadcast,
        max_retries=spec.max_retries, max_tokens=profile.max_tokens,
        temperature=profile.temperature, prompt_style=profile.prompt_style,
        batch_size=options.batch_size, seed=spec.seed)
    engine = RoundEngine(graph, instance, llm, settings, run_id=exp_id, removal=spec.removal,
                         cached=cached, on_call=on_call, on_round=on_round,
                         on_round_start=on_round_start, on_prompts=on_prompts,
                         should_stop=stop.should_stop)
    try:
        _baseline(spec, profile, llm, instance, paths["baseline"], weights_id, stop, log,
                  options.fsync)
        started = time.perf_counter()
        outcome = engine.run()
    except (ResumeMismatch, LockHeld, IncompatibleRun):
        raise
    except Exception as exc:  # noqa: BLE001 - recorded as an honest "failed" status
        import traceback

        log(traceback.format_exc().rstrip())
        return _fail(exp_id, exp_dir, paths, spec, segments, checkpoint, log, exc, segment)
    if round_records:
        write_jsonl(rounds_path, round_records, options.fsync)

    if not outcome.completed:
        state["snapshot"] = outcome.snapshot or state["snapshot"]
        checkpoint("checkpointed")
        msg = (f"{exp_id}: CHECKPOINTED after {outcome.rounds_completed}/{spec.rounds} rounds "
               f"({outcome.stop_reason}); run the same command again to continue")
        log(msg)
        _write_summary(paths["summary"], {
            "exp_id": exp_id, "status": "checkpointed", "stop_reason": outcome.stop_reason,
            "rounds_completed": outcome.rounds_completed, "rounds_total": spec.rounds,
            "calls_logged": len(logged_ids),
            "calls_total": len(nodes) * spec.rounds, "segments": segments,
            "evidence": profile.evidence, "model": profile.name, "updated_at": utc_now(),
        }, options.fsync)
        return ExperimentReport(exp_id, exp_dir, "checkpointed", msg,
                                calls_made=segment["calls_made"],
                                rounds_completed=outcome.rounds_completed)

    segment.update(ended_at=utc_now(), engine_s=round(time.perf_counter() - started, 2))
    result = outcome.result
    result.wall_clock_s = round(sum(s.get("engine_s") or 0.0 for s in segments), 3)
    task = get_task(spec.task)
    scores = task.score(instance, result)
    check = validity(outcome.calls, spec.rounds, options.min_valid_rate)
    status = "completed" if check["scientifically_valid"] else "invalid_output"
    baseline = read_json(paths["baseline"])
    costs = cost_metrics(result.calls)
    costs["tokens_per_agent"] = costs["total_tokens"] / max(spec.n, 1)
    primary = scores.get(PRIMARY_METRIC[spec.task])
    summary = {
        "exp_id": exp_id, "status": status, "scientifically_valid": check["scientifically_valid"],
        "model": profile.name, "evidence": profile.evidence, "weights_id": weights_id,
        "task": spec.task, "topology": spec.topology, "n": spec.n, "seed": spec.seed,
        "removal": spec.removal.model_dump() if spec.removal else None,
        "agents_alive": len(nodes), "rounds_completed": spec.rounds, "rounds_total": spec.rounds,
        "primary_metric": PRIMARY_METRIC[spec.task], "primary_score": primary,
        "scores": scores, "validity": check, "costs": costs,
        "baseline": ({"scores": baseline.get("scores"),
                      "prompt_tokens": baseline.get("prompt_tokens"),
                      "completion_tokens": baseline.get("completion_tokens"),
                      "latency_s": baseline.get("latency_s")} if baseline else None),
        "timing": {"inference_s": round(sum(c.latency_s for c in outcome.calls), 3),
                   "engine_wall_s": result.wall_clock_s,
                   "first_started_at": segments[0].get("started_at"),
                   "completed_at": utc_now()},
        "final_answers": {str(k): v for k, v in result.final_answers.items()},
        "segments": segments, "updated_at": utc_now(),
    }
    _write_summary(paths["summary"], summary, options.fsync)
    paths["checkpoint"].unlink(missing_ok=True)
    msg = (f"{exp_id}: {status.upper()} {PRIMARY_METRIC[spec.task]}={primary:.3f} "
           f"valid turns {check['valid_turns']}/{check['agent_turns']} "
           f"tokens={costs['total_tokens']:.0f}")
    log(msg)
    return ExperimentReport(exp_id, exp_dir, status, msg, calls_made=segment["calls_made"],
                            rounds_completed=spec.rounds, primary=primary, scores=scores)


def _next_call(r: int, nodes: set[int], logged: set[str], rounds: int) -> str | None:
    from neuromesh.agents.engine import call_id

    if r > rounds:
        return None
    for v in sorted(nodes):
        if call_id(r, v) not in logged:
            return call_id(r, v)
    return None


def _baseline(spec, profile, llm, instance, path, weights_id, stop, log, fsync) -> None:
    """Single-agent baseline on the same instance, model and decoding (once per experiment)."""
    if not spec.baseline or path.exists():
        return
    reason = stop.should_stop()
    if reason:
        log(f"baseline postponed ({reason})")
        return
    res = run_baseline(instance, llm, max_tokens=profile.max_tokens,
                       temperature=profile.temperature)
    stop.observe(res.latency_s)
    atomic_write_json(path, {**res.model_dump(), "model": profile.name,
                             "weights_id": weights_id, "max_tokens": profile.max_tokens,
                             "temperature": profile.temperature, "created_at": utc_now()},
                      fsync)
    log(f"baseline: {res.scores}")


def _removal_summary(graph: nx.Graph) -> dict | None:
    rem = graph.graph.get("removal")
    if not rem:
        return None
    keys = ("strategy", "k", "n_original", "n_surviving", "removed", "readout_surviving",
            "roles_intact", "n_components", "largest_component_size")
    return {k: rem.get(k) for k in keys if k in rem}


def _write_summary(path: Path, summary: dict, fsync: bool) -> None:
    atomic_write_json(path, summary, fsync)


def _fail(exp_id, exp_dir, paths, spec, segments, checkpoint, log, exc, segment):
    error = f"{type(exc).__name__}: {exc}"
    try:
        checkpoint("failed", error)
    except LockHeld:
        raise
    _write_summary(paths["summary"], {
        "exp_id": exp_id, "status": "failed", "error": error, "segments": segments,
        "rounds_total": spec.rounds, "updated_at": utc_now()}, True)
    msg = f"{exp_id}: FAILED ({error}); logged turns are kept, rerun to resume"
    log(msg)
    return ExperimentReport(exp_id, exp_dir, "failed", msg, calls_made=segment["calls_made"])


__all__ = [
    "DONE",
    "PRIMARY_METRIC",
    "ExperimentReport",
    "IncompatibleRun",
    "RunOptions",
    "StopControl",
    "build_conditions",
    "cost_metrics",
    "experiment_dir",
    "run_experiment",
    "validity",
]
