"""Proof 3 server configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


ProofMode = Literal["raw", "pca"]


@dataclass(frozen=True)
class Proof3HashConfig:
    mode: ProofMode
    batch_size: int
    slots: int
    raw_dim: int
    depth: int
    reduced_dim: int = 0
    bind_reduced_vectors: bool = True

    @property
    def proof(self) -> str:
        return "proof3_hash"

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["proof"] = self.proof
        return row
