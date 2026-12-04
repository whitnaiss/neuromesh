"""List experiment directories and their honest status (standard library only)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from neuromesh.runner.storage import read_json, read_jsonl

#: A lock whose heartbeat is younger than this counts as a live writer in listings.
LIVE_LOCK_S = 15 * 60


def find_experiments(root: str | Path, include_archived: bool = False) -> list[Path]:
    """Experiment directories (holding ``config.json``) under ``root``, sorted."""
    root = Path(root)
    if (root / "config.json").is_file():
        return [root]
    found = sorted(p.parent for p in root.glob("*/config.json")) + sorted(
        p.parent for p in root.glob("*/*/config.json"))
    out = []
    for d in found:
        if ".archived-" in d.name and not include_archived:
            continue
        if d not in out:
            out.append(d)
    return out


def _state(exp_dir: Path, summary: dict, checkpoint: dict) -> str:
    lock = exp_dir / "run.lock"
    live = lock.is_file() and time.time() - lock.stat().st_mtime < LIVE_LOCK_S
    status = summary.get("status") or checkpoint.get("status") or "pending"
    if live and status not in ("completed", "invalid_output"):
        status = "running"
    return status


def experiment_state(exp_dir: Path) -> str:
    """Only the status word of :func:`experiment_status`; reads no logs, so it is fast."""
    return _state(exp_dir, read_json(exp_dir / "summary.json") or {},
                  read_json(exp_dir / "checkpoint.json") or {})


def experiment_status(exp_dir: Path) -> dict:
    config = read_json(exp_dir / "config.json") or {}
    summary = read_json(exp_dir / "summary.json") or {}
    checkpoint = read_json(exp_dir / "checkpoint.json") or {}
    status = _state(exp_dir, summary, checkpoint)
    check = summary.get("validity") or {}
    if status in ("completed", "invalid_output") and "agent_turns" in check:
        # finished: the summary already holds the counts, so the call log is not read
        # (reading every calls.jsonl got the listing killed on a busy login node)
        logged, valid = check["agent_turns"], check.get("valid_turns", 0)
    else:
        try:
            calls, _ = read_jsonl(exp_dir / "calls.jsonl")
        except Exception:  # noqa: BLE001 - listing must never crash on a bad file
            calls = []
        logged, valid = len(calls), sum(1 for c in calls if c.get("parse_ok"))
    spec = config.get("spec") or {}
    total = checkpoint.get("calls_total") or summary.get("calls_total")
    if total is None and summary.get("validity"):
        total = summary["validity"]["agent_turns"]
    return {
        "exp_id": config.get("exp_id", exp_dir.name), "dir": str(exp_dir),
        "archived": ".archived-" in exp_dir.name, "status": status,
        "model": (config.get("profile") or {}).get("name"), "evidence": config.get("evidence"),
        "task": spec.get("task"), "topology": spec.get("topology"), "n": spec.get("n"),
        "seed": spec.get("seed"), "rounds_total": spec.get("rounds"),
        "rounds_completed": summary.get("rounds_completed",
                                        checkpoint.get("rounds_completed", 0)),
        "turns_logged": logged, "turns_total": total,
        "valid_turn_rate": round(valid / logged, 3) if logged else None,
        "primary_metric": summary.get("primary_metric"),
        "primary_score": summary.get("primary_score"),
        "scientifically_valid": summary.get("scientifically_valid"),
        "segments": len(summary.get("segments") or checkpoint.get("segments") or []),
        "updated_at": summary.get("updated_at") or checkpoint.get("updated_at"),
        "error": summary.get("error") or checkpoint.get("last_error"),
    }


def format_table(rows: list[dict]) -> str:
    if not rows:
        return "no experiments found"
    head = ["status", "exp_id", "rounds", "turns", "valid", "score", "seg", "updated"]
    lines = []
    for r in rows:
        score = r["primary_score"]
        lines.append([
            r["status"] + (" (archived)" if r["archived"] else ""), r["exp_id"],
            f"{r['rounds_completed']}/{r['rounds_total']}",
            f"{r['turns_logged']}/{r['turns_total'] or '?'}",
            "-" if r["valid_turn_rate"] is None else f"{r['valid_turn_rate']:.2f}",
            "-" if score is None else f"{r['primary_metric']}={score:.3f}",
            str(r["segments"]), r["updated_at"] or "-",
        ])
    widths = [max(len(head[i]), *(len(x[i]) for x in lines)) for i in range(len(head))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    tally = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return "\n".join([fmt.format(*head)] + [fmt.format(*x) for x in lines] + [f"total: {tally}"])


def status_json(rows: list[dict]) -> str:
    return json.dumps(rows, indent=2)


__all__ = ["experiment_status", "find_experiments", "format_table", "status_json"]
