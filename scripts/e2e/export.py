"""Export seed-0 integer RQ1 trees and the independent query oracle."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ann'))
import integer_quality as rq
from ann_timing_int32 import rerank_int32

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['smoke', 'full'])
parser.add_argument('out', type=Path)
parser.add_argument('--rq1', type=Path, help='Integer quality run including cache and cases')
args = parser.parse_args()
full = args.mode == 'full'
if full and args.rq1 is None:
    parser.error('full requires --rq1')
out, original = args.out, args.rq1
n, l, h, s, b, w, nq = ((1000000,8,10,1024,8,8192,10) if full
                         else (225,2,2,64,2,64,2))
out.mkdir(parents=True, exist_ok=True)
if original is None:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (n, 128), dtype=np.uint8)
    queries = rng.integers(0, 256, (nq, 128), dtype=np.uint8)
else:
    base, queries, _, _, _, _ = rq.load_case(original / 'cache', 'sift')
    base, queries = base[:n], queries[:nq]
assert base.shape == (n,128) and base.dtype == queries.dtype == np.uint8
if full:
    case = original / 'cases/sift-seed0-shape0'
    baseline = json.loads((case / 'result.json').read_text())
    assert rq.digest(case / 'predictions.npz') == baseline['predictions_sha256']
    tree_ref = json.loads((case / 'progress.json').read_text())['tree_stats']
base.tofile(out / 'vectors.u8')
trees, candidates = [], [[] for _ in queries]
for t in range(l):
    nodes, buckets, selected, _ = rq.build_tree(base, queries, h, s, 0, t)
    fingerprint = hashlib.sha256()
    with (out / f'nodes-{t}.bin').open('wb') as f:
        for a, theta, cut in nodes:
            blob = np.r_[a,theta,cut].astype('<i8').tobytes()
            f.write(blob)
            fingerprint.update(blob)
    slots = np.zeros((1 << h, s), dtype='<u4')
    for leaf, ids in enumerate(buckets):
        slots[leaf,:len(ids)] = ids + 1
        fingerprint.update(ids.astype('<i4').tobytes())
    if full:
        assert fingerprint.hexdigest() == tree_ref[t]['index_sha256']
    slots.tofile(out / f'buckets-{t}.bin')
    trees.append(selected.tolist())
    for i, leaf in enumerate(selected):
        candidates[i].append(buckets[leaf])
    print('exported tree', t, fingerprint.hexdigest(), flush=True)
oracle = []
if full:
    with np.load(case / 'predictions.npz') as historical:
        ref_ids = historical['ids_zero_based'][:nq]
        ref_distances = historical['distances'][:nq]
for i, parts in enumerate(candidates):
    ids, distances = rerank_int32(base, queries[i], np.concatenate(parts))
    if full:
        np.testing.assert_array_equal(ids[:100], ref_ids[i])
        np.testing.assert_array_equal(distances[:100], ref_distances[i])
    oracle.append((ids[:100]+1).tolist())
spec = dict(n=n,l=l,h=h,s=s,b=b,w=w,d=128,queries=queries.tolist())
for name, value in [('spec',spec),('selected',trees),('oracle',oracle)]:
    rq.save_json(out / f'{name}.json',value)
