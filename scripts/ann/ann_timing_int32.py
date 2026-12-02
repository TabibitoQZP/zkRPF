"""Replay the integer RQ1 timing suite with int32 raw-space squared distances."""
import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import integer_quality as rq


def read_json(path):
    return json.loads(path.read_text())


def base_projection(base, model):
    weights, mean = model
    features = np.empty((len(base), len(weights)), dtype=np.int64)
    for offset in range(0, len(base), 8192):
        block = base[offset:offset + 8192].astype(np.int64) - mean
        features[offset:offset + len(block)] = rq.exact_dot(block, weights.T)
    return features


def rerank_int32(base, q, ids):
    ids = np.unique(ids[ids >= 0])
    diff = base[ids].astype(np.int32) - q.astype(np.int32)
    dist = np.einsum('ij,ij->i', diff, diff, dtype=np.int32)
    order = np.lexsort((ids, dist))
    return ids[order], dist[order]


def query_top100(forest, depth, base, query, model):
    feature = query.astype(np.int64)
    if model is not None:
        weights, mean = model
        feature = weights @ (feature - mean)
    pieces = []
    first_leaf = (1 << depth) - 1
    for nodes, buckets in forest:
        node = 0
        for _ in range(depth):
            direction, threshold, _ = nodes[node]
            node = 2 * node + 1 + int(int(feature @ direction) >= threshold)
        pieces.append(buckets[node - first_leaf])
    ids, distances = rerank_int32(base, query, np.concatenate(pieces))
    return ids[:100].copy(), distances[:100].copy()


def measure(run, original, variant, seed, shape, identity):
    name = f'{variant}-seed{seed}-shape{shape}'
    baseline = original / 'cases' / name
    ref = read_json(baseline / 'result.json')
    assert ref['source_sha256'] == identity['rq1_sha256']
    assert ref['input_manifest_sha256'] == identity['input_manifest_sha256']
    pred_path = baseline / 'predictions.npz'
    assert rq.digest(pred_path) == ref['predictions_sha256']
    with np.load(pred_path) as pred:
        ref_ids, ref_dist = pred['ids_zero_based'], pred['distances']
    cached_base, cached_query, _, _, _, model = rq.load_case(original / 'cache', variant)
    base, queries = np.array(cached_base), np.array(cached_query)
    assert base.dtype == queries.dtype == np.uint8
    assert base.shape[1] * 255**2 <= np.iinfo(np.int32).max
    trees, depth, capacity = rq.SHAPES[shape]
    assert (trees, depth, capacity, len(base), len(queries)) == tuple(ref[k] for k in ('L','H','S','n','queries'))

    start = perf_counter()
    features = base if model is None else base_projection(base, model)
    projected = perf_counter()
    empty_queries = np.empty((0, features.shape[1]), dtype=features.dtype)
    forest = []
    for tree in range(trees):
        nodes, buckets, _, _ = rq.build_tree(features, empty_queries, depth, capacity, seed, tree, model)
        forest.append((nodes, buckets))
    built = perf_counter()
    print(f'{name}: built in {built-start:.2f}s, serving {len(queries)} queries', flush=True)

    times = np.empty(len(queries), dtype=np.int64)
    ids_out, dist_out = np.empty_like(ref_ids), np.empty_like(ref_dist)
    for qi, q in enumerate(queries):
        tick = perf_counter_ns()
        ids, distances = query_top100(forest, depth, base, q, model)
        times[qi] = perf_counter_ns() - tick
        ids_out[qi], dist_out[qi] = ids, distances
    np.testing.assert_array_equal(ids_out, ref_ids)
    np.testing.assert_array_equal(dist_out, ref_dist)
    timing_path = run / f'{name}.csv'
    with timing_path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['query_id', 'query_ns'])
        writer.writerows(enumerate(times))
    row = dict(name=name, variant=variant, seed=seed, trees=trees, queries=len(times),
               base_projection_s=(projected-start if model is not None else 0.0),
               init_s=built-start, mean_query_ms=float(times.mean()/1e6),
               exact_top100_matches=len(times), timings_sha256=rq.digest(timing_path),
               identity=identity)
    rq.save_json(run / f'{name}.json', row)
    return row


def main(run, original, seeds, shapes, variants):
    run.mkdir(parents=True, exist_ok=True)
    original_status = read_json(original / 'status.json')
    identity = dict(distance_dtype='int32', script_sha256=rq.digest(Path(__file__)), rq1_sha256=rq.digest(Path(rq.__file__)),
                    input_manifest_sha256=rq.digest(original / 'cache/manifest.json'),
                    numpy=np.__version__, python=sys.version, cpus=sorted(os.sched_getaffinity(0)))
    assert identity['rq1_sha256'] == original_status['ann_source_sha256']
    assert identity['input_manifest_sha256'] == original_status['input_manifest_sha256']
    assert len(identity['cpus']) == 1
    assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
    states = []
    status = dict(total=len(seeds)*len(shapes)*len(variants), complete=0, phase='running', active=None, identity=identity)
    try:
        for seed in seeds:
            for shape in shapes:
                for variant in variants:
                    name = f'{variant}-seed{seed}-shape{shape}'
                    status['active'] = name
                    rq.save_json(run / 'status.json', status)
                    path = run / f'{name}.json'
                    if path.exists():
                        row = read_json(path)
                        assert row['identity'] == identity
                        assert row['timings_sha256'] == rq.digest(run / f'{name}.csv')
                    else:
                        row = measure(run, original, variant, seed, shape, identity)
                    states.append(row)
                    status['complete'] = len(states)
                    totals = []
                    for key in sorted({(r['variant'], r['trees']) for r in states}):
                        rows = [r for r in states if (r['variant'], r['trees']) == key]
                        totals.append(dict(variant=key[0], L=key[1], seeds=len(rows),
                                           mean_init_s=statistics.mean(r['init_s'] for r in rows),
                                           mean_query_ms=statistics.mean(r['mean_query_ms'] for r in rows),
                                           queries=sum(r['queries'] for r in rows)))
                    rq.save_json(run / 'summary.json', totals)
                    print(f"{name}: verified, mean query {row['mean_query_ms']:.3f} ms", flush=True)
        status.update(phase='complete', active=None)
    except BaseException as exc:
        status.update(phase='failed', error=repr(exc))
        raise
    finally:
        rq.save_json(run / 'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('--seed', type=int, choices=range(5))
    parser.add_argument('--shape', type=int, choices=range(4))
    parser.add_argument('--variant', choices=['sift', 'gist', 'gist_pca'])
    args = parser.parse_args()
    main(args.run, args.original, range(5) if args.seed is None else [args.seed],
         [0,3,1,2] if args.shape is None else [args.shape],
         ['sift','gist','gist_pca'] if args.variant is None else [args.variant])
