"""Proof 3 context creation and request execution."""

from __future__ import annotations

from typing import Any

from .config import Proof3HashConfig
from .fake import make_fake_request


def make_context(config: Proof3HashConfig) -> Any:
    import zkrpf_plonky2

    if config.mode == "raw":
        return zkrpf_plonky2.Proof3HashRawContext(
            config.batch_size,
            config.slots,
            config.raw_dim,
            config.depth,
        )
    return zkrpf_plonky2.Proof3HashPcaContext(
        config.batch_size,
        config.slots,
        config.raw_dim,
        config.reduced_dim,
        config.depth,
        config.bind_reduced_vectors,
    )


def prove(context: Any, config: Proof3HashConfig, payload: dict[str, Any]) -> dict[str, Any]:
    if config.mode == "raw":
        return context.prove(
            payload["query"],
            payload["valids"],
            payload["payloads"],
            payload["raw_vectors"],
            payload["projection_vectors"],
            payload["thresholds"],
            payload["threshold_payloads"],
            payload["path_bits"],
            payload["route_siblings"],
            payload["bucket_siblings"],
            payload["pad_distance"],
        )
    return context.prove(
        payload["query"],
        payload["pca_matrix"],
        payload["mean"],
        payload["routing_query"],
        payload["model_commitment"],
        payload["accepted_roots"],
        payload["valids"],
        payload["payloads"],
        payload["raw_vectors"],
        payload["reduced_vector_hashes"],
        payload["projection_vectors"],
        payload["thresholds"],
        payload["threshold_payloads"],
        payload["path_bits"],
        payload["route_siblings"],
        payload["bucket_siblings"],
        payload["pad_distance"],
    )


__all__ = ["make_context", "make_fake_request", "prove"]
