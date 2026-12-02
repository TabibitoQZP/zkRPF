"""Dispatch proof-server operations to proof-specific modules."""

from __future__ import annotations

from typing import Any

from .config import ProofConfig
from .proof2.config import Proof2HashConfig
from .proof2 import runner as proof2_runner
from .proof3.config import Proof3HashConfig
from .proof3 import runner as proof3_runner


def make_context(config: ProofConfig) -> Any:
    return _runner(config).make_context(config)


def make_fake_request(config: ProofConfig, task_id: int) -> dict[str, Any]:
    return _runner(config).make_fake_request(config, task_id)


def prove(context: Any, config: ProofConfig, payload: dict[str, Any]) -> dict[str, Any]:
    return _runner(config).prove(context, config, payload)


def _runner(config: ProofConfig) -> Any:
    if isinstance(config, Proof2HashConfig):
        return proof2_runner
    if isinstance(config, Proof3HashConfig):
        return proof3_runner
    raise TypeError(f"unsupported config type: {type(config)!r}")


__all__ = ["make_context", "make_fake_request", "prove"]
