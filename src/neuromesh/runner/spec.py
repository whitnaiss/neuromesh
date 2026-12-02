"""Experiment identity: what one run is, its stable id, and what must match on resume.

``exp_id`` is stable and readable, e.g. ``qwen8_consensus_ws_n007_r10_s0`` or
``qwen8_aggregation_ba_n112_r10_s2_rm-targeted-30``. The same conditions always
give the same id, so a repeated launch finds the same directory and resumes it.
Each execution also gets a random ``run_uid`` (in ``config.json``), so results
from teammates who ran the same condition can be merged without collisions.

:func:`identity` lists everything a resumed run must share with the logged
one: conditions, model and decoding profile, prompt and protocol versions, and
fingerprints of the generated graph and task instance.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import networkx as nx

from neuromesh.agents.prompts import PROMPT_VERSION
from neuromesh.agents.protocol import PROTOCOL_VERSION
from neuromesh.contracts import (
    DEFAULT_HISTORY_ROUNDS,
    DEFAULT_MEAN_DEGREE,
    DEFAULT_ROUNDS,
    MAX_MESSAGE_WORDS,
    RemovalSpec,
    TaskInstance,
)
from neuromesh.graphs import POPULATION_SIZES, TOPOLOGIES
from neuromesh.llm.profiles import ModelProfile
from neuromesh.tasks import TASK_NAMES

IDENTITY_SCHEMA = "neuromesh-experiment-v1"


@dataclass(frozen=True)
class ExperimentSpec:
    model: str
    task: str
    topology: str
    n: int
    seed: int
    rounds: int = DEFAULT_ROUNDS
    removal_mode: str | None = None
    removal_fraction: float | None = None
    history_rounds: int = DEFAULT_HISTORY_ROUNDS
    mean_degree: float = DEFAULT_MEAN_DEGREE
    max_message_words: int = MAX_MESSAGE_WORDS
    allow_broadcast: bool = True
    max_retries: int = 1
    baseline: bool = True

    def __post_init__(self) -> None:
        problems = []
        if self.task not in TASK_NAMES:
            problems.append(f"task must be one of {', '.join(TASK_NAMES)}")
        if self.topology not in TOPOLOGIES:
            problems.append(f"topology must be one of {', '.join(TOPOLOGIES)}")
        if self.n < 7 or self.n % 7:
            problems.append(f"n must be a multiple of 7 (study sizes: {POPULATION_SIZES})")
        if self.seed < 0:
            problems.append("seed must be >= 0")
        if self.rounds < 1:
            problems.append("rounds must be >= 1")
        if (self.removal_mode is None) != (self.removal_fraction is None):
            problems.append("removal needs both a mode and a fraction")
        if self.removal_mode is not None:
            RemovalSpec(mode=self.removal_mode, fraction=self.removal_fraction)
        if problems:
            raise ValueError("; ".join(problems))

    @property
    def removal(self) -> RemovalSpec | None:
        if self.removal_mode is None:
            return None
        return RemovalSpec(mode=self.removal_mode, fraction=self.removal_fraction)

    def exp_id(self, profile: ModelProfile) -> str:
        base = (f"{profile.dir_name}_{self.task}_{self.topology}_n{self.n:03d}"
                f"_r{self.rounds:02d}_s{self.seed}")
        if self.removal_mode:
            base += f"_rm-{self.removal_mode}-{round(100 * self.removal_fraction):02d}"
        # Non-default protocol settings get a suffix so variants never share a directory.
        if self.history_rounds != DEFAULT_HISTORY_ROUNDS:
            base += f"_h{self.history_rounds}"
        if self.max_message_words != MAX_MESSAGE_WORDS:
            base += f"_w{self.max_message_words}"
        if not self.allow_broadcast:
            base += "_nobc"
        if self.max_retries != 1:
            base += f"_try{self.max_retries}"
        if self.mean_degree != DEFAULT_MEAN_DEGREE:
            base += f"_k{self.mean_degree:g}"
        return base

    def to_dict(self) -> dict:
        return asdict(self)


def parse_removal(text: str | None) -> tuple[str | None, float | None]:
    """``"random:0.1"``, ``"targeted:30"`` or ``"targeted-30"`` -> ``(mode, fraction)``."""
    if not text or text.lower() in ("none", "0", ""):
        return None, None
    mode, _, value = text.replace("-", ":").partition(":")
    fraction = float(value)
    if fraction >= 1:
        fraction /= 100.0
    RemovalSpec(mode=mode, fraction=fraction)
    return mode, fraction


def sha256_json(obj) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def graph_record(graph: nx.Graph) -> dict:
    """Nodes (with role/community) and edges, sorted: what the agents actually ran on."""
    nodes = [{"id": int(v), "role": d.get("role"), "community": d.get("community")}
             for v, d in sorted(graph.nodes(data=True))]
    edges = sorted(sorted((int(u), int(v))) for u, v in graph.edges())
    return {"nodes": nodes, "edges": edges}


def instance_record(instance: TaskInstance) -> dict:
    return json.loads(instance.model_dump_json())


def identity(spec: ExperimentSpec, profile: ModelProfile, weights_id: str,
             graph_sha: str, instance_sha: str) -> dict:
    # The baseline flag does not change any network call, so it may differ on resume.
    conditions = {k: v for k, v in spec.to_dict().items() if k != "baseline"}
    return {
        "schema": IDENTITY_SCHEMA,
        "exp_id": spec.exp_id(profile),
        "spec": conditions,
        "model": {"name": profile.name, "backend": profile.backend,
                  "model_id": profile.model_id, "weights_id": weights_id,
                  "decoding": profile.decoding()},
        "prompt_version": PROMPT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "graph_sha256": graph_sha,
        "instance_sha256": instance_sha,
    }


def identity_diff(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Human-readable list of differing identity fields."""
    out = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += identity_diff(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}: logged={a!r} now={b!r}")
    return out


__all__ = [
    "IDENTITY_SCHEMA",
    "ExperimentSpec",
    "graph_record",
    "identity",
    "identity_diff",
    "instance_record",
    "parse_removal",
    "sha256_json",
]
