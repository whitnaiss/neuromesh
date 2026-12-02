"""Crash-safe files for experiment directories.

* :func:`atomic_write_json` -- write to a temporary file in the same folder,
  ``fsync``, then ``os.replace``: a reader sees the old file or the new one,
  never half of one.
* :func:`append_jsonl` / :func:`read_jsonl` -- the call log is append-only. A
  process killed mid-write can leave a torn *last* line; the reader drops it
  (and :func:`repair_jsonl` rewrites the file without it). A corrupt line in the
  *middle* is never silently skipped: it raises :class:`CorruptLogError`.
* :class:`RunLock` -- one writer per experiment directory (see its docstring).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


class CorruptLogError(RuntimeError):
    """A log line other than the last one is unreadable."""


class LockHeld(RuntimeError):
    """Another live process is writing to this experiment directory."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: str | Path, text: str, fsync: bool = True) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    os.replace(tmp, path)
    if fsync:
        _fsync_dir(path.parent)


def atomic_write_json(path: str | Path, obj, fsync: bool = True) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False)
                      + "\n", fsync)


def read_json(path: str | Path) -> dict | None:
    """Parsed JSON object, or None if the file is missing or unreadable."""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def append_jsonl(path: str | Path, record: dict, fsync: bool = True) -> None:
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> tuple[list[dict], bool]:
    """``(records, torn_tail)``. A torn final line is dropped; a bad middle line raises."""
    path = Path(path)
    if not path.is_file():
        return [], False
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.split("\n")
    records: list[dict] = []
    torn = False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise json.JSONDecodeError("not an object", line, 0)
        except json.JSONDecodeError as exc:
            is_last = all(not rest.strip() for rest in lines[i + 1:])
            if is_last and not raw.endswith("\n"):
                torn = True
                break
            raise CorruptLogError(f"{path}: line {i + 1} is not valid JSON ({exc})") from exc
        records.append(rec)
    return records, torn


def write_jsonl(path: str | Path, records: list[dict], fsync: bool = True) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in records)
    atomic_write_text(path, text, fsync)


def repair_jsonl(path: str | Path, records: list[dict], fsync: bool = True) -> None:
    """Rewrite ``path`` with only ``records`` (used after a torn final line)."""
    write_jsonl(path, records, fsync)


def persistent_storage_warning(path: str | Path) -> str | None:
    """Warn if ``path`` looks like node-local scratch that vanishes after a job."""
    p = str(Path(path).resolve())
    local = [os.environ.get(k) for k in ("TMPDIR", "SLURM_TMPDIR")] + ["/tmp", "/dev/shm",
                                                                       "/local", "/scratch/local"]
    for prefix in filter(None, local):
        prefix = str(Path(prefix).resolve()) if Path(prefix).exists() else prefix
        if p == prefix or p.startswith(prefix.rstrip("/") + "/"):
            return (f"{path} is on node-local temporary storage ({prefix}); checkpoints there "
                    "are lost when the job ends")
    return None


# --------------------------------------------------------------------------- lock
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _slurm_job_active(job_id: str) -> bool | None:
    """True/False from ``squeue``; None when Slurm cannot be asked."""
    try:
        out = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"], capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        # squeue errors for job ids it no longer knows: the job is gone.
        return False if "Invalid job id" in (out.stderr or "") else None
    # Only states in which the holder can still be writing count as active.
    return out.stdout.strip() in {"RUNNING", "CONFIGURING", "SUSPENDED", "SIGNALING", "RESIZING"}


class RunLock:
    """``run.lock``: created with ``O_EXCL``; holds host, pid, Slurm job id and a token.

    A lock left behind by a dead writer is taken over when it is provably stale:

    * same host and the pid is gone (local runs, Ctrl-C, crashes), or
    * it names a Slurm job that ``squeue`` no longer lists as running (the
      usual case after a ``TIMEOUT``), or
    * its heartbeat (file mtime, refreshed after every call) is older than
      ``stale_after_s``.

    Otherwise :class:`LockHeld` is raised. ``force=True`` takes the lock anyway
    (only for a writer you know is dead).
    """

    def __init__(self, path: str | Path, stale_after_s: float = 2 * 3600) -> None:
        self.path = Path(path)
        self.stale_after_s = stale_after_s
        self.token = f"{socket.gethostname()}:{os.getpid()}:{time.time_ns()}"
        self.held = False
        self.previous: dict | None = None

    def _info(self) -> dict:
        return {"token": self.token, "host": socket.gethostname(), "pid": os.getpid(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "started_at": utc_now()}

    def _create(self) -> bool:
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self._info(), f)
            f.flush()
            os.fsync(f.fileno())
        return True

    def stale_reason(self, other: dict | None) -> str | None:
        try:
            age = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return "lock vanished"
        if not other:
            return "unreadable lock file" if age > 60 else None
        if other.get("host") == socket.gethostname() and isinstance(other.get("pid"), int):
            if not _pid_alive(other["pid"]):
                return f"pid {other['pid']} on this host is no longer running"
        job = other.get("slurm_job_id")
        if job and job != os.environ.get("SLURM_JOB_ID"):
            active = _slurm_job_active(str(job))
            if active is False:
                return f"Slurm job {job} is no longer running"
        if age > self.stale_after_s:
            return f"heartbeat is {age / 60:.0f} min old"
        return None

    def acquire(self, force: bool = False) -> None:
        if self._create():
            self.held = True
            return
        other = read_json(self.path)
        reason = "forced by the user" if force else self.stale_reason(other)
        if reason is None:
            raise LockHeld(
                f"{self.path.parent.name} is being written by another process "
                f"({json.dumps(other)}). Wait for it, or use FORCE_UNLOCK=1 / --force-unlock "
                "if you are sure it is dead.")
        self.previous = {**(other or {}), "takeover_reason": reason}
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        if not self._create():
            raise LockHeld(f"{self.path} was re-created by another process during takeover")
        self.held = True

    def still_mine(self) -> bool:
        info = read_json(self.path)
        return bool(info) and info.get("token") == self.token

    def heartbeat(self) -> None:
        if self.held:
            try:
                os.utime(self.path)
            except FileNotFoundError:
                pass

    def release(self) -> None:
        if self.held and self.still_mine():
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        self.held = False


__all__ = [
    "CorruptLogError",
    "LockHeld",
    "RunLock",
    "append_jsonl",
    "atomic_write_json",
    "atomic_write_text",
    "persistent_storage_warning",
    "read_json",
    "read_jsonl",
    "repair_jsonl",
    "utc_now",
    "write_jsonl",
]
