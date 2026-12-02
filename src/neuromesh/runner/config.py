"""Experiment configuration: a YAML file expands into a list of experiments.

Two forms, which may be combined:

* a **matrix** (the original format): ``topologies`` x ``scales`` x ``tasks`` x
  ``seeds`` x ``removals``;
* an explicit **list**: ``experiments: [{task: consensus, topology: ws, n: 7, seed: 0}, ...]``
  (keys not given default to the file-level values).

``llm.model`` names a model profile (``mock``, ``qwen8``, ``ollama:qwen2.5:7b`` ...);
the command line can override it.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from neuromesh.contracts import (
    DEFAULT_HISTORY_ROUNDS,
    DEFAULT_MEAN_DEGREE,
    DEFAULT_ROUNDS,
    RemovalSpec,
    TaskName,
    Topology,
)


class LLMSettings(BaseModel):
    backend: str = "mock"  # mock | openai_compatible (historical) | hf_local | ollama
    model: str = "TBD-after-pilot"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.7
    max_tokens: int = 300
    max_concurrency: int = 64

    def profile_name(self) -> str | None:
        """The model profile this block names, or None if it names none yet."""
        if self.backend == "mock":
            return "mock"
        if self.model and self.model != "TBD-after-pilot":
            return self.model
        return None


class ExperimentConfig(BaseModel):
    name: str
    topologies: list[Topology] = Field(default_factory=list)
    scales: list[int] = Field(default_factory=list)
    tasks: list[TaskName] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=list)
    rounds: int = DEFAULT_ROUNDS
    mean_degree: float = DEFAULT_MEAN_DEGREE
    history_rounds: int = DEFAULT_HISTORY_ROUNDS
    removals: list[RemovalSpec] = Field(default_factory=list)
    experiments: list[dict] = Field(default_factory=list)
    llm: LLMSettings = Field(default_factory=LLMSettings)

    def matrix(self) -> list[dict]:
        """Every (topology, n, task, seed, removal) combination to run."""
        removals: list[RemovalSpec | None] = list(self.removals) or [None]
        rows = [
            {"topology": t, "n": n, "task": k, "seed": s, "removal": r}
            for t, n, k, s, r in itertools.product(
                self.topologies, self.scales, self.tasks, self.seeds, removals
            )
        ]
        for item in self.experiments:
            removal = item.get("removal")
            if isinstance(removal, dict):
                removal = RemovalSpec(**removal)
            rows.append({"topology": item["topology"], "n": int(item["n"]),
                         "task": item["task"], "seed": int(item.get("seed", 0)),
                         "removal": removal,
                         **{k: item[k] for k in ("rounds",) if k in item}})
        return rows


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        return ExperimentConfig.model_validate(yaml.safe_load(f))
