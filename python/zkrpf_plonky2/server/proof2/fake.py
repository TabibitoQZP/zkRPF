"""Deterministic fake data for Proof 2 hash contexts."""

from __future__ import annotations

from typing import Any

from .config import Proof2HashConfig


def make_fake_request(config: Proof2HashConfig, task_id: int) -> dict[str, Any]:
    common = _common(config, task_id)
    if config.mode == "raw":
        return {
            **common,
            "projection_vectors": [[[1] + [0] * (config.raw_dim - 1) for _ in range(config.depth)] for _ in range(config.batch_size)],
            "betas": _betas(config.raw_dim),
        }
    from ..pca_fixture import project
    reduced = [[project(config.raw_dim, config.reduced_dim, tuple(x)) for x in bucket] for bucket in common['raw_vectors']]
    common['thresholds'] = [[max(z[0] for z in reduced[b]) + 1 if bit == 0 else min(z[0] for z in reduced[b])
                             for bit in common['route_bits'][b]] for b in range(config.batch_size)]
    # Right ties must compare above (theta,p); use p=0 for strictly positive real IDs.
    common['threshold_payloads'] = _matrix(config.batch_size, config.depth, 0)
    return {
        **common,
        "reduced_vectors": reduced,
        "projection_vectors": [[[1] + [0] * (config.reduced_dim - 1) for _ in range(config.depth)] for _ in range(config.batch_size)],
        "betas": _betas(config.raw_dim + config.reduced_dim),
    }


def _common(config: Proof2HashConfig, task_id: int) -> dict[str, Any]:
    offset = task_id * config.batch_size * config.slots
    return {
        "valids": _matrix(config.batch_size, config.slots, 1),
        "payloads": [
            [offset + bucket * config.slots + idx + 1 for idx in range(config.slots)]
            for bucket in range(config.batch_size)
        ],
        "raw_vectors": [
            [
                _small_vector(offset + bucket * config.slots + idx, config.raw_dim)
                for idx in range(config.slots)
            ]
            for bucket in range(config.batch_size)
        ],
        # Nonzero projections. Alternate strict-left, strict-right, and payload-tie cuts.
        # Payload boundary above every ID sends all tied records left without membership claims.
        "thresholds": [[3 if (level + task_id) % 2 == 0 else -3 for level in range(config.depth)] for _ in range(config.batch_size)],
        "threshold_payloads": _matrix(config.batch_size, config.depth, offset + config.batch_size * config.slots + 1),
        "route_bits": [[(level + task_id) % 2 for level in range(config.depth)] for _ in range(config.batch_size)],
        "dummy_payload": 0,
        "alpha": 5,
    }


def _small_vector(idx: int, dim: int) -> list[int]:
    return [((idx + 3 * j) % 5) - 2 for j in range(dim)]


def _betas(dim: int) -> list[int]:
    return [13 + ((7 * j) % 97) for j in range(dim)]


def _matrix(rows: int, cols: int, value: int) -> list[list[int]]:
    return [[value for _ in range(cols)] for _ in range(rows)]


def _tensor3(outer: int, rows: int, cols: int, value: int) -> list[list[list[int]]]:
    return [_matrix(rows, cols, value) for _ in range(outer)]
