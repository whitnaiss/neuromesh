"""Run the baseline with the in-process model used on Explorer (``hpc/model_pipeline.py``).

Track D's ``LocalLLM`` loads one model on the GPU and exposes
``generate_with_stats(messages, max_new_tokens)``. This adapter wraps any object
with that method as a ``contracts.LLMClient``, so the single-agent baseline runs
on exactly the same model, chat template and decoding settings as the network
prototype (Qwen3 thinking disabled, greedy decoding).
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

from neuromesh.contracts import LLMRequest, LLMResponse


class GenerateWithStatsClient:
    """Adapter: ``generate_with_stats(messages, max_new_tokens) -> dict`` to ``LLMClient``."""

    def __init__(self, backend) -> None:
        if not hasattr(backend, "generate_with_stats"):
            raise TypeError("backend must provide generate_with_stats(messages, max_new_tokens)")
        self.backend = backend

    def _one(self, r: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        try:
            out = self.backend.generate_with_stats(r.messages, max_new_tokens=r.max_tokens)
        except Exception as exc:  # noqa: BLE001 - a failed call is logged, never fatal
            return LLMResponse(agent_id=r.agent_id, text="",
                               error=f"{type(exc).__name__}: {exc}")
        text = out.get("text") or ""
        ct = int(out.get("completion_tokens", 0))
        return LLMResponse(
            agent_id=r.agent_id, text=text,
            prompt_tokens=int(out.get("prompt_tokens", 0)), completion_tokens=ct,
            latency_s=float(out.get("latency_seconds", time.perf_counter() - start)),
            error="empty reply: token budget used up (hidden reasoning?)"
            if not text.strip() and ct >= r.max_tokens else None,
        )

    def generate(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        return [self._one(r) for r in requests]


def load_local_llm(model_name: str, hpc_dir: str | Path = "hpc") -> GenerateWithStatsClient:
    """Import ``LocalLLM`` from ``hpc_dir/model_pipeline.py`` and load ``model_name``."""
    hpc_dir = Path(hpc_dir).resolve()
    if not (hpc_dir / "model_pipeline.py").is_file():
        raise FileNotFoundError(f"{hpc_dir}/model_pipeline.py not found; pass --hpc-dir")
    if str(hpc_dir) not in sys.path:
        sys.path.insert(0, str(hpc_dir))
    module = importlib.import_module("model_pipeline")
    return GenerateWithStatsClient(module.LocalLLM(model_name))
