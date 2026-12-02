"""Proof server configuration dispatch."""

from __future__ import annotations

from typing import Any

from .proof2 import Proof2HashConfig
from .proof3 import Proof3HashConfig


ProofConfig = Proof2HashConfig | Proof3HashConfig


def config_from_dict(row: dict[str, Any]) -> ProofConfig:
    proof = row["proof"]
    values = {key: value for key, value in row.items() if key != "proof"}
    if proof == "proof2_hash":
        return Proof2HashConfig(**values)
    if proof == "proof3_hash":
        return Proof3HashConfig(**values)
    raise ValueError(f"unsupported proof kind: {proof!r}")


__all__ = [
    "Proof2HashConfig",
    "Proof3HashConfig",
    "ProofConfig",
    "config_from_dict",
]
