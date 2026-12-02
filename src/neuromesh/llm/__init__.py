"""Track B: LLM clients. All follow ``neuromesh.contracts.LLMClient``.

* :class:`MockLLMClient` / :class:`FaultyMockClient` -- rule-based agents, no GPU
* :class:`~neuromesh.llm.ollama.OllamaClient` -- local development via Ollama
* :class:`~neuromesh.llm.local_hf.LocalHFClient` -- Explorer ``LocalLLM`` (transformers)
* :mod:`.profiles` -- per-model backend, prompt style and decoding settings
"""

from neuromesh.contracts import LLMClient, LLMRequest, LLMResponse
from neuromesh.llm.base import EngineRequest, LLMInfrastructureError, ModelResponse
from neuromesh.llm.mock_client import FaultyMockClient, MockLLMClient
from neuromesh.llm.profiles import PROFILES, ModelProfile, get_profile, make_client

__all__ = [
    "PROFILES",
    "EngineRequest",
    "FaultyMockClient",
    "LLMClient",
    "LLMInfrastructureError",
    "LLMRequest",
    "LLMResponse",
    "MockLLMClient",
    "ModelProfile",
    "ModelResponse",
    "get_profile",
    "make_client",
]
