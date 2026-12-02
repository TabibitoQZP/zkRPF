"""Shared deterministic dense encoded map for circuit costs, not a trained PCA model.

The same nonzero map/mean is used by P1/P2/P3. ANN quality is not measured here.
"""
from functools import lru_cache
import zkrpf_plonky2 as native

FIELD = 0xffffffff00000001

def hash_fields(values):
    return native.hash_scalar([v % FIELD for v in values])

@lru_cache(None)
def model(raw_dim, reduced_dim):
    w = [[((r * 13 + j * 7 + (r * j) % 11) % 5) - 2 for j in range(raw_dim)] for r in range(reduced_dim)]
    mean = [(j % 3) - 1 for j in range(raw_dim)]
    return w, mean, native.pca_model_commitment(w, mean)

@lru_cache(64)
def project(raw_dim, reduced_dim, x):
    w, mean, _ = model(raw_dim, reduced_dim)
    return native.pca_project(w, mean, list(x))

def accepted_roots(payload):
    """Fixture publisher computes roots BEFORE proving; production uses audited roots."""
    roots = []
    for b, ids in enumerate(payload['payloads']):
        leaves = [hash_fields([v, pi, hash_fields(x), hz]) for v, pi, x, hz in zip(
            payload['valids'][b], ids, payload['raw_vectors'][b], payload['reduced_vector_hashes'][b])]
        bucket = hash_fields(leaves)
        path = payload['path_bits'][b]
        route = hash_fields(path)
        for level in reversed(range(len(path))):
            bit = path[level]
            sibling = payload['bucket_siblings'][b][level]
            bucket = hash_fields([bucket, sibling] if bit == 0 else [sibling, bucket])
            a = hash_fields(payload['projection_vectors'][b][level])
            parameter = hash_fields([a, payload['thresholds'][b][level], payload['threshold_payloads'][b][level]])
            sibling = payload['route_siblings'][b][level]
            route = hash_fields([parameter, route, sibling] if bit == 0 else [parameter, sibling, route])
        roots.append([bucket, route])
    return roots
