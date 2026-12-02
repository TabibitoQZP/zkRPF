"""Deterministic fake data for Proof 3 hash contexts."""

from __future__ import annotations

from typing import Any

from .config import Proof3HashConfig


def make_fake_request(config: Proof3HashConfig, task_id: int) -> dict[str, Any]:
    common = _common(config, task_id)
    if config.mode == "raw":
        return {
            **common,
            "projection_vectors": [[[1] + [0] * (config.raw_dim - 1) for _ in range(config.depth)] for _ in range(config.batch_size)],
        }
    from ..pca_fixture import model, project, hash_fields, accepted_roots
    w, mean, digest = model(config.raw_dim, config.reduced_dim)
    zq = project(config.raw_dim, config.reduced_dim, tuple(common['query']))
    common['thresholds'] = [[zq[0] + 1 if bit == 0 else zq[0] for bit in path] for path in common['path_bits']]
    payload = {
        **common,
        "pca_matrix": w, "mean": mean, "model_commitment": digest, "routing_query": zq,
        "reduced_vector_hashes": [[hash_fields(project(config.raw_dim, config.reduced_dim, tuple(x))) for x in bucket]
                                  for bucket in common['raw_vectors']],
        "projection_vectors": [[[1] + [0] * (config.reduced_dim - 1) for _ in range(config.depth)] for _ in range(config.batch_size)],
    }
    payload['accepted_roots'] = accepted_roots(payload)
    return payload


def _common(config: Proof3HashConfig, task_id: int) -> dict[str, Any]:
    offset = task_id * config.batch_size * config.slots
    return {
        "query": [0 for _ in range(config.raw_dim)],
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
        "thresholds": [[1 if (level + task_id) % 2 == 0 else 0 for level in range(config.depth)] for _ in range(config.batch_size)],
        "threshold_payloads": _matrix(config.batch_size, config.depth, 1),
        "path_bits": [[(level + task_id) % 2 for level in range(config.depth)] for _ in range(config.batch_size)],
        "route_siblings": [
            [17 + task_id + level for level in range(config.depth)]
            for _ in range(config.batch_size)
        ],
        "bucket_siblings": [
            [31 + task_id + level for level in range(config.depth)]
            for _ in range(config.batch_size)
        ],
        "pad_distance": 1_000_000,
    }


def _small_vector(idx: int, dim: int) -> list[int]:
    return [((idx + 3 * j) % 5) - 2 for j in range(dim)]


def _matrix(rows: int, cols: int, value: int) -> list[list[int]]:
    return [[value for _ in range(cols)] for _ in range(rows)]


def _tensor3(outer: int, rows: int, cols: int, value: int) -> list[list[list[int]]]:
    return [_matrix(rows, cols, value) for _ in range(outer)]
