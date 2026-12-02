"""Request/response types shared by every backend.

``EngineRequest`` and ``ModelResponse`` *extend* the frozen contract types, so
any ``contracts.LLMClient`` still accepts them and may still return plain
``LLMResponse`` objects; the engine reads the extra fields with ``getattr``.

Two kinds of failure are kept apart on purpose:

* **Model failures** (bad JSON, empty or truncated text, CUDA out of memory on
  one prompt) are part of the experiment. The backend returns a response, and
  the engine logs the call as invalid.
* **Infrastructure failures** (server unreachable, timeouts, crashes) are not
  model behaviour. The backend raises :class:`LLMInfrastructureError`; the
  runner stops *without* logging the call, so a later resume retries it.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from neuromesh.contracts import LLMRequest, LLMResponse


class EngineRequest(LLMRequest):
    """An :class:`LLMRequest` with routing metadata for logging and fault injection."""

    call_id: str = ""
    round: int = 0
    attempt: int = 0


class ModelResponse(LLMResponse):
    """An :class:`LLMResponse` plus why generation stopped and backend extras."""

    finish_reason: str | None = None  # "stop" | "length" | None (unknown)
    extra: dict[str, Any] = Field(default_factory=dict)


class LLMInfrastructureError(RuntimeError):
    """The backend could not answer at all (not a model failure)."""


__all__ = ["EngineRequest", "LLMInfrastructureError", "ModelResponse"]
