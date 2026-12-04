"""Track B: role prompts, JSON message protocol, synchronous round engine.

* :mod:`.prompts` -- role duties, task instructions, the per-round message
* :mod:`.protocol` -- reply extraction and validation (neighbour-only, 80 words)
* :mod:`.engine` -- :class:`RoundEngine` and the contract entry point :func:`run_network`
"""

from __future__ import annotations

from neuromesh.agents.engine import (
    CallResult,
    EngineOutcome,
    EngineSettings,
    ResumeMismatch,
    RoundEngine,
    run_network,
)

__all__ = [
    "CallResult",
    "EngineOutcome",
    "EngineSettings",
    "ResumeMismatch",
    "RoundEngine",
    "run_network",
]
