"""Ollama backend (native ``/api/chat``), standard library only.

Used for local development with a model already pulled into Ollama, e.g.
``ollama:qwen2.5:7b``. Results from it are development evidence, not the
study's Qwen3-8B results.

Notes measured or documented for honest logging:

* ``options.num_ctx`` is always sent. Ollama silently drops the start of a
  prompt that does not fit, so a reply whose prompt filled the window is
  returned with an error instead of being accepted.
* Ollama reuses the KV cache of a shared prompt prefix and then reports only
  the newly evaluated tokens in ``prompt_eval_count``. Sequential calls for
  different agents share almost no prefix, but a retry of the same agent does,
  so prompt tokens of retries can be under-reported. ``extra.prompt_chars``
  is logged as a cross-check.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from neuromesh.contracts import LLMRequest, LLMResponse
from neuromesh.llm.base import LLMInfrastructureError, ModelResponse

DEFAULT_HOST = "http://127.0.0.1:11434"
RETRY_HTTP = {429, 500, 502, 503, 504}


def _normalise_host(host: str | None) -> str:
    host = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip().rstrip("/")
    return host if host.startswith(("http://", "https://")) else f"http://{host}"


class OllamaClient:
    """Sequential (or ``parallel``-threaded) calls to one Ollama model."""

    backend = "ollama"

    def __init__(self, model: str, host: str | None = None, *, num_ctx: int = 16384,
                 timeout_s: float = 600.0, think: bool | None = None,
                 keep_alive: str = "30m", top_p: float | None = None, retries: int = 2,
                 parallel: int = 1) -> None:
        self.model, self.host = model, _normalise_host(host)
        self.num_ctx, self.timeout_s, self.think = num_ctx, timeout_s, think
        self.keep_alive, self.top_p = keep_alive, top_p
        self.retries, self.parallel = retries, max(1, parallel)
        self._weights_id: str | None = None

    # ------------------------------------------------------------------ http
    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.host + path, data=data, method="POST" if data else "GET",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode())

    def _post_with_retries(self, path: str, payload: dict) -> dict:
        last = ""
        for attempt in range(self.retries + 1):
            try:
                return self._request(path, payload)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                last = f"HTTP {exc.code}: {detail}"
                if exc.code not in RETRY_HTTP:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                time.sleep(2.0 * (attempt + 1))
        raise LLMInfrastructureError(f"Ollama at {self.host} failed: {last}")

    # ------------------------------------------------------------------ calls
    def _one(self, r: LLMRequest) -> ModelResponse:
        options: dict = {"temperature": r.temperature, "num_predict": r.max_tokens,
                         "num_ctx": self.num_ctx}
        if r.seed is not None:
            options["seed"] = r.seed
        if self.top_p is not None:
            options["top_p"] = self.top_p
        payload: dict = {"model": self.model, "messages": r.messages, "stream": False,
                         "keep_alive": self.keep_alive, "options": options}
        if self.think is not None:
            payload["think"] = self.think
        started = time.perf_counter()
        body = self._post_with_retries("/api/chat", payload)
        elapsed = time.perf_counter() - started
        message = body.get("message") or {}
        text = message.get("content") or ""
        prompt_tokens = int(body.get("prompt_eval_count") or 0)
        completion_tokens = int(body.get("eval_count") or 0)
        done_reason = body.get("done_reason")
        finish = "length" if done_reason == "length" else ("stop" if done_reason else None)
        extra = {"done_reason": done_reason,
                 "prompt_chars": sum(len(m.get("content", "")) for m in r.messages),
                 "load_duration_s": round((body.get("load_duration") or 0) / 1e9, 3),
                 "eval_duration_s": round((body.get("eval_duration") or 0) / 1e9, 3)}
        if message.get("thinking"):
            extra["reasoning"] = message["thinking"]
        error = None
        if prompt_tokens + r.max_tokens >= self.num_ctx:
            error = (f"context window full ({prompt_tokens} prompt tokens, num_ctx="
                     f"{self.num_ctx}); Ollama may have truncated the prompt")
        latency = (body.get("total_duration") or 0) / 1e9 or elapsed
        return ModelResponse(agent_id=r.agent_id, text=text, prompt_tokens=prompt_tokens,
                             completion_tokens=completion_tokens, latency_s=round(latency, 4),
                             error=error, finish_reason=finish, extra=extra)

    def generate(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        if self.parallel == 1 or len(requests) == 1:
            return [self._one(r) for r in requests]
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            return list(pool.map(self._one, requests))

    # ------------------------------------------------------------------ provenance
    def describe(self) -> dict:
        info: dict = {"backend": self.backend, "model": self.model, "host": self.host,
                      "num_ctx": self.num_ctx, "think": self.think, "parallel": self.parallel}
        try:
            info["ollama_version"] = self._request("/api/version").get("version")
            tags = self._request("/api/tags").get("models", [])
            match = next((m for m in tags if m.get("name") == self.model
                          or m.get("model") == self.model), None)
            if match:
                info["digest"] = match.get("digest")
                info["size_bytes"] = match.get("size")
                info["details"] = match.get("details")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise LLMInfrastructureError(f"Ollama not reachable at {self.host}: {exc}") from exc
        if not info.get("digest"):
            raise LLMInfrastructureError(
                f"model {self.model!r} is not available in Ollama at {self.host} "
                "(check `ollama list`; this project never pulls models automatically)")
        self._weights_id = f"ollama:{self.model}@{info['digest']}"
        info["weights_id"] = self._weights_id
        return info

    @property
    def weights_id(self) -> str:
        if self._weights_id is None:
            self.describe()
        return str(self._weights_id)


__all__ = ["OllamaClient"]
