"""Proof 2 context creation and request execution."""

from __future__ import annotations

from typing import Any

from .config import Proof2HashConfig
from .fake import make_fake_request


def make_context(config: Proof2HashConfig) -> Any:
    import zkrpf_plonky2

    if config.mode == "raw":
        return zkrpf_plonky2.Proof2HashRawContext(
            config.batch_size,
            config.slots,
            config.raw_dim,
            config.depth,
        )
    return zkrpf_plonky2.Proof2HashPcaContext(
        config.batch_size,
        config.slots,
        config.raw_dim,
        config.reduced_dim,
        config.depth,
        config.bind_reduced_vectors,
    )


def prove(context: Any, config: Proof2HashConfig, payload: dict[str, Any]) -> dict[str, Any]:
    if config.mode == "raw":
        return context.prove(
            payload["valids"],
            payload["payloads"],
            payload["raw_vectors"],
            payload["projection_vectors"],
            payload["thresholds"],
            payload["threshold_payloads"],
            payload["route_bits"],
            payload["dummy_payload"],
            payload["alpha"],
            payload["betas"],
        )
    return context.prove(
        payload["valids"],
        payload["payloads"],
        payload["raw_vectors"],
        payload["reduced_vectors"],
        payload["projection_vectors"],
        payload["thresholds"],
        payload["threshold_payloads"],
        payload["route_bits"],
        payload["dummy_payload"],
        payload["alpha"],
        payload["betas"],
    )


__all__ = ["make_context", "make_fake_request", "prove"]
