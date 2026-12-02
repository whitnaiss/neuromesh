"""In-process Hugging Face backend: the Explorer ``LocalLLM`` as an ``LLMClient``.

``hpc/model_pipeline.py`` stays the single implementation of model loading and
decoding (it is what already worked on the L40S). This adapter imports it from
the repository's ``hpc/`` folder (or ``NEUROMESH_HPC_DIR``) and adds what the
experiment engine needs:

* per-request decoding settings and seeds;
* **reasoning models** (DeepSeek-R1 distills): the reply is split at the last
  ``</think>``; the reasoning is logged in ``extra["reasoning"]`` and only the
  final answer is validated. If the reasoning used the whole token budget
  without closing, ``</think>`` is appended and up to ``answer_budget`` more
  tokens are generated for the final answer (``extra["forced_answer"]``);
* CUDA out-of-memory on one prompt is a logged model failure; any other
  exception is an infrastructure failure (the run stops without logging it).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from neuromesh.contracts import LLMRequest, LLMResponse
from neuromesh.llm.base import LLMInfrastructureError, ModelResponse

THINK_CLOSE = "</think>"


def find_hpc_dir(hpc_dir: str | Path | None = None) -> Path:
    """The folder holding ``model_pipeline.py``: argument, env var, or ``<repo>/hpc``."""
    candidates = [hpc_dir, os.environ.get("NEUROMESH_HPC_DIR"),
                  Path(__file__).resolve().parents[3] / "hpc"]
    for c in candidates:
        if c and (Path(c) / "model_pipeline.py").is_file():
            return Path(c).resolve()
    raise FileNotFoundError("hpc/model_pipeline.py not found; set NEUROMESH_HPC_DIR")


def load_model_pipeline(hpc_dir: str | Path | None = None) -> ModuleType:
    path = find_hpc_dir(hpc_dir) / "model_pipeline.py"
    if "model_pipeline" in sys.modules and getattr(sys.modules["model_pipeline"], "__file__",
                                                   None) == str(path):
        return sys.modules["model_pipeline"]
    spec = importlib.util.spec_from_file_location("model_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    sys.modules["model_pipeline"] = module
    return module


def split_reasoning(text: str) -> tuple[str, str | None]:
    """``(answer, reasoning)``: everything up to the last ``</think>`` is reasoning."""
    at = text.lower().rfind(THINK_CLOSE)
    if at < 0:
        return text, None
    return text[at + len(THINK_CLOSE):].strip(), text[:at].replace("<think>", "").strip()


class LocalHFClient:
    """Sequential in-process generation with one loaded model shared by all agents."""

    backend = "hf_local"

    def __init__(self, model_name: str, *, top_p: float | None = None,
                 answer_budget: int | None = None, reasoning: bool = False,
                 hpc_dir: str | Path | None = None, models_dir: str | Path | None = None,
                 llm=None) -> None:
        self.model_name, self.top_p = model_name, top_p
        self.reasoning, self.answer_budget = reasoning, answer_budget
        if llm is None:
            llm = load_model_pipeline(hpc_dir).LocalLLM(model_name, models_dir=models_dir)
        self.llm = llm

    def _call(self, method, *args, **kwargs) -> dict | None:
        """Run one generation; ``None`` means CUDA ran out of memory twice."""
        for attempt in range(2):
            try:
                return method(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - classified below
                if type(exc).__name__ != "OutOfMemoryError":
                    raise LLMInfrastructureError(f"{type(exc).__name__}: {exc}") from exc
                torch = getattr(self.llm, "torch", None)
                if torch is not None:
                    torch.cuda.empty_cache()
                if attempt == 1:
                    return None
        return None

    def _decoding(self, r: LLMRequest) -> dict:
        return {"temperature": r.temperature, "top_p": self.top_p, "seed": r.seed}

    def _one(self, r: LLMRequest) -> ModelResponse:
        out = self._call(self.llm.generate_with_stats, r.messages, r.max_tokens,
                         **self._decoding(r))
        if out is None:
            return ModelResponse(agent_id=r.agent_id, text="", error="CUDA out of memory")
        return self._respond(r, out)

    def _respond(self, r: LLMRequest, out: dict) -> ModelResponse:
        """One raw generation -> response: forced final answer and reasoning split."""
        decoding = self._decoding(r)
        text = out["text"]
        finish = out.get("finish_reason")
        prompt_tokens, completion = int(out["prompt_tokens"]), int(out["completion_tokens"])
        latency = float(out["latency_seconds"])
        extra: dict = {}
        if "batch_latency_seconds" in out:
            extra.update(batch_latency_s=float(out["batch_latency_seconds"]),
                         batch_size=int(out["batch_size"]))
        if (self.reasoning and self.answer_budget and THINK_CLOSE not in text.lower()
                and finish == "length"):
            prefix = f"{text}\n{THINK_CLOSE}\n\n"
            cont = self._call(self.llm.continue_with_stats, r.messages, prefix,
                              self.answer_budget, **decoding)
            if cont is not None:
                extra.update(forced_answer=True,
                             forced_answer_prompt_tokens=int(cont["prompt_tokens"]),
                             forced_answer_tokens=int(cont["completion_tokens"]))
                text = prefix + cont["text"]
                completion += int(cont["completion_tokens"])
                latency += float(cont["latency_seconds"])
                finish = cont.get("finish_reason")
        answer, thoughts = split_reasoning(text)
        if thoughts is not None:
            extra["reasoning"] = thoughts
        elif self.reasoning:
            extra["reasoning"], answer = text, ""  # reasoning never closed: no answer
        return ModelResponse(agent_id=r.agent_id, text=answer, prompt_tokens=prompt_tokens,
                             completion_tokens=completion, latency_s=round(latency, 4),
                             finish_reason=finish, extra=extra)

    def generate(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        """One GPU call for the whole batch when possible, else one request at a time.

        The engine sends ``batch_size`` agents of one round together; they all share the
        token limit and temperature. If the batch does not fit in GPU memory, the same
        requests are answered one by one instead.
        """
        uniform = len({(r.max_tokens, r.temperature) for r in requests}) == 1
        if len(requests) > 1 and uniform and hasattr(self.llm, "generate_batch_with_stats"):
            outs = self._call(self.llm.generate_batch_with_stats, [r.messages for r in requests],
                              requests[0].max_tokens, **self._decoding(requests[0]))
            if outs is not None:
                return [self._respond(r, o) for r, o in zip(requests, outs, strict=True)]
        return [self._one(r) for r in requests]

    def describe(self) -> dict:
        info = {"backend": self.backend, "model": self.model_name,
                "reasoning": self.reasoning, "answer_budget": self.answer_budget}
        if hasattr(self.llm, "describe"):
            info.update(self.llm.describe())
        repo = info.get("repo", self.model_name)
        info["weights_id"] = f"hf:{repo}@{info.get('weights_revision', 'unknown')}"
        return info

    @property
    def weights_id(self) -> str:
        return self.describe()["weights_id"]


__all__ = ["LocalHFClient", "find_hpc_dir", "load_model_pipeline", "split_reasoning"]
