"""Model profiles: one place for every model-specific setting.

The experiment engine, graphs, tasks and scoring are shared by all models; a
profile only says which backend to load, how to prompt (``standard`` or
``reasoning``) and how to decode. Every profile setting is written into each
experiment's ``config.json`` and is part of its resume identity.

========== ========== ============================================ ==================
name       backend    model                                        evidence class
========== ========== ============================================ ==================
mock       mock       rule-based agents (no GPU)                   mock
qwen8      hf_local   Qwen/Qwen3-8B, thinking off, greedy          qwen8 (primary)
qwen4      hf_local   Qwen/Qwen3-4B, thinking off, greedy          qwen4
deepseek8  hf_local   DeepSeek-R1-Distill-Llama-8B, reasoning      deepseek8
moonlight16 hf_local  Moonlight-16B-A3B-Instruct (not validated)   moonlight16
ollama:TAG ollama     any model already pulled into local Ollama   local-small
========== ========== ============================================ ==================

``moonlight16`` is prepared only: it needs an H100/H200 and explicit approval,
so :func:`make_client` refuses it unless ``allow_unvalidated=True``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelProfile:
    name: str
    backend: str  # mock | mock-faulty | hf_local | ollama
    model_id: str
    evidence: str
    prompt_style: str = "standard"
    temperature: float = 0.0
    top_p: float | None = None
    max_tokens: int = 400
    answer_budget: int | None = None  # reasoning models: tokens for a forced final answer
    num_ctx: int | None = None  # Ollama context window
    validated: bool = True
    notes: str = ""

    def decoding(self) -> dict:
        """Decoding settings recorded in every experiment's identity."""
        return {"temperature": self.temperature, "top_p": self.top_p,
                "do_sample": self.temperature > 0, "max_tokens": self.max_tokens,
                "answer_budget": self.answer_budget, "num_ctx": self.num_ctx,
                "prompt_style": self.prompt_style}

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def dir_name(self) -> str:
        """Filesystem-safe name: ``ollama:qwen2.5:7b`` -> ``ollama-qwen2.5-7b``."""
        return re.sub(r"[^A-Za-z0-9._-]+", "-", self.name).strip("-")


PROFILES: dict[str, ModelProfile] = {
    "mock": ModelProfile(
        "mock", "mock", "mock-rule-agents-v1", "mock",
        notes="deterministic rule-based agents; pipeline tests only"),
    "mock-faulty": ModelProfile(
        "mock-faulty", "mock-faulty", "mock-rule-agents-v1+faults", "mock",
        notes="mock with 10% of first attempts corrupted (invalid JSON); retry handling"),
    "qwen8": ModelProfile(
        "qwen8", "hf_local", "Qwen/Qwen3-8B", "qwen8",
        notes="primary study model; enable_thinking=False, greedy decoding"),
    "qwen4": ModelProfile(
        "qwen4", "hf_local", "Qwen/Qwen3-4B", "qwen4",
        notes="enable_thinking=False, greedy decoding"),
    "deepseek8": ModelProfile(
        "deepseek8", "hf_local", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "deepseek8",
        prompt_style="reasoning", temperature=0.6, top_p=0.95, max_tokens=1280,
        answer_budget=384,
        notes="reasoning model: instructions in the user turn, sampled (0.6/0.95 as "
              "recommended), reasoning split at </think> and logged, forced final answer "
              "after 1280 tokens"),
    "moonlight16": ModelProfile(
        "moonlight16", "hf_local", "moonshotai/Moonlight-16B-A3B-Instruct", "moonlight16",
        validated=False,
        notes="optional future comparison; needs H100/H200 and explicit approval; "
              "trust_remote_code=True"),
}

OLLAMA_PREFIX = "ollama:"
DEFAULT_OLLAMA_CTX = 16384


def get_profile(name: str) -> ModelProfile:
    """Look up a profile; ``ollama:<tag>`` builds one for a local Ollama model."""
    if name in PROFILES:
        return PROFILES[name]
    if name.startswith(OLLAMA_PREFIX) and len(name) > len(OLLAMA_PREFIX):
        tag = name[len(OLLAMA_PREFIX):]
        return ModelProfile(name, "ollama", tag, "local-small", num_ctx=DEFAULT_OLLAMA_CTX,
                            notes="local development model via Ollama; not a study model")
    choices = ", ".join([*PROFILES, "ollama:<tag>"])
    raise KeyError(f"unknown model {name!r}; choose one of: {choices}")


def make_client(profile: ModelProfile, *, allow_unvalidated: bool = False,
                mock_delay_s: float = 0.0, ollama_host: str | None = None,
                ollama_parallel: int = 1, models_dir: str | None = None,
                hpc_dir: str | None = None):
    """Create (and for GPU models, load) the client for ``profile``."""
    if not profile.validated and not allow_unvalidated:
        raise PermissionError(
            f"model {profile.name!r} is not validated ({profile.notes}); pass "
            "--allow-unvalidated-model only with explicit approval")
    if profile.backend == "mock":
        from neuromesh.llm.mock_client import MockLLMClient
        return MockLLMClient(delay_s=mock_delay_s)
    if profile.backend == "mock-faulty":
        from neuromesh.llm.mock_client import FaultyMockClient, MockLLMClient
        return FaultyMockClient(MockLLMClient(delay_s=mock_delay_s), rate=0.1)
    if profile.backend == "ollama":
        from neuromesh.llm.ollama import OllamaClient
        return OllamaClient(profile.model_id, ollama_host, num_ctx=profile.num_ctx or
                            DEFAULT_OLLAMA_CTX, top_p=profile.top_p, parallel=ollama_parallel)
    if profile.backend == "hf_local":
        from neuromesh.llm.local_hf import LocalHFClient
        return LocalHFClient(profile.name, top_p=profile.top_p,
                             answer_budget=profile.answer_budget,
                             reasoning=profile.prompt_style == "reasoning",
                             hpc_dir=hpc_dir, models_dir=models_dir)
    raise ValueError(f"unknown backend {profile.backend!r}")


__all__ = ["OLLAMA_PREFIX", "PROFILES", "ModelProfile", "get_profile", "make_client"]
