#!/usr/bin/env python3
"""RQ1: integer witness semantics, original TEXMEX ground truth.

Float64 BLAS is only an exact integer arithmetic backend: every dot product
has an absolute-sum bound below 2**53. No rounded floating routing scores.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

SHAPES = [(8, 10, 1024), (16, 11, 512), (32, 12, 256), (64, 13, 128)]


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def vecs(path, integer=False):
    d = int(np.fromfile(path, dtype='<i4', count=1)[0])
    dtype = '<i4' if integer else '<f4'
    mm = np.memmap(path, mode='r', dtype=dtype).reshape(-1, d + 1)
    assert np.all(mm[:, :1].view('<i4') == d)
    return mm[:, 1:]


def encode(x, dataset):
    assert np.isfinite(x).all()
    if dataset == 'sift':
        assert np.all((x >= 0) & (x <= 255)) and np.all(x == np.rint(x))
        return x.astype(np.uint8)
    # One public fixed map for base/query/learn; no query-fitted min/max.
    return np.rint(np.clip(x.astype(np.float64), 0, 1) * 255).astype(np.uint8)


def exact_dot(x, w):
    """Integer operands, absolute partial sums <2**53, hence exact binary64."""
    x = np.asarray(x)
    w = np.asarray(w)
    assert np.all(w == np.trunc(w))
    xmax = int(np.max(np.abs(x))) if x.size else 0
    wsums = np.sum(np.abs(w), axis=0, dtype=np.float64)
    assert xmax * float(np.max(wsums)) < 2**53
    out = np.asarray(x, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
    assert np.isfinite(out).all() and np.all(out == np.trunc(out))
    return out.astype(np.int64)


def prepare(data, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'encoding': {'sift': 'identity uint8, validated',
                            'gist': 'round_ties_even(255*clip(x,0,1))'}, 'files': {}}
    for dataset in ['sift', 'gist']:
        for kind in (['base', 'query'] if dataset == 'sift' else ['base', 'query', 'learn']):
            src = data / dataset / f'{dataset}_{kind}.fvecs'
            x = vecs(src)
            path = out / f'{dataset}_{kind}.npy'
            encoded = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=x.shape)
            minimum, maximum, clipped = math.inf, -math.inf, 0
            for start in range(0, len(x), 8192):
                block = x[start:start+8192]
                minimum, maximum = min(minimum, float(block.min())), max(maximum, float(block.max()))
                clipped += int(np.count_nonzero((block < 0) | (block > (1 if dataset == 'gist' else 255))))
                encoded[start:start+len(block)] = encode(block, dataset)
            encoded.flush()
            manifest['files'][path.name] = dict(shape=list(x.shape), minimum=minimum, maximum=maximum,
                clipped_values=clipped, source_sha256=digest(src), encoded_sha256=digest(path))
            print('encoded', path.name, flush=True)
        gt = vecs(data / dataset / f'{dataset}_groundtruth.ivecs', True)
        np.save(out / f'{dataset}_gt.npy', gt)
    # PCA is learned on the independently supplied encoded GIST learn set.
    learn = np.load(out / 'gist_learn.npy', mmap_mode='r')
    sums = np.zeros(learn.shape[1], dtype=np.float64)
    cross = np.zeros((learn.shape[1], learn.shape[1]), dtype=np.float64)
    for start in range(0, len(learn), 8192):
        block = learn[start:start+8192].astype(np.float64)
        sums += block.sum(axis=0)
        cross += block.T @ block
    mean = sums / len(learn)
    eig, axes = np.linalg.eigh(cross / len(learn) - np.outer(mean, mean))
    axes = axes[:, -128:][:, ::-1].T.copy()
    for row in axes:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    wi = np.rint(axes * 256).astype(np.int64)
    mu = np.rint(mean).astype(np.int64)
    np.savez(out / 'gist_pca_model.npz', w=wi, mean=mu, float_components=axes,
             float_mean=mean, eigenvalues=eig[::-1], scale=256)
    for kind in ['base', 'query']:
        x = np.load(out / f'gist_{kind}.npy', mmap_mode='r')
        z = np.lib.format.open_memmap(out / f'gist_pca_{kind}.npy', mode='w+',
                                    dtype=np.int64, shape=(len(x), 128))
        for start in range(0, len(x), 8192):
            centered = x[start:start+8192].astype(np.int64) - mu
            z[start:start+len(centered)] = exact_dot(centered, wi.T)
        z.flush()
    manifest['pca'] = dict(dim=128, matrix_scale=256, direction_scale=32,
        model_sha256=digest(out / 'gist_pca_model.npz'),
        relation='z=W_int*(x_int-mean_int), no division or rounding', learn_rows=len(learn))
    save_json(out / 'manifest.json', manifest)


def route_bound_squared(model):
    if model is None:
        return None
    w, mean = model
    # ||W||_2^2 <= max absolute row sum of W W^T; integer conservative bound.
    gram = w @ w.T
    spectral_squared_bound = int(np.abs(gram).sum(axis=1).max())
    raw_norm_squared = sum(int(v)**2 for v in np.maximum(mean, 255-mean))
    return spectral_squared_bound * raw_norm_squared


def split(ids, scores):
    order = np.lexsort((ids, scores))
    mid = len(ids) // 2
    if len(ids) == 0:
        return ids, ids, 0, 0
    theta, cut = int(scores[order[mid]]), int(ids[order[mid]]) + 1
    left, right = ids[order[:mid]], ids[order[mid:]]
    predicate = (scores < theta) | ((scores == theta) & (ids + 1 < cut))
    assert np.array_equal(np.sort(ids[predicate]), np.sort(left))
    return left, right, theta, cut


def build_tree(features, queries, depth, capacity, seed, tree, model=None):
    rng = np.random.default_rng(np.random.SeedSequence([seed, tree]))
    nodes, buckets = [None] * (2**depth - 1), [None] * 2**depth
    leaves = np.zeros(len(queries), dtype=np.int32)
    bound2, rejected = route_bound_squared(model), 0

    def rec(ids, qids, level, prefix):
        nonlocal rejected
        if level == depth:
            assert len(ids) <= capacity
            buckets[prefix] = ids
            leaves[qids] = prefix
            return
        while True:
            a = np.rint(rng.standard_normal(features.shape[1], dtype=np.float32).astype(np.float64)
                        * (256 if model is None else 32)).astype(np.int64)
            safe = (255 * int(np.abs(a).sum()) < 2**30 if model is None else
                    sum(int(t)**2 for t in a) * bound2 < (2**30)**2)
            if safe and np.any(a):
                break
            rejected += 1
        scores = exact_dot(features[ids], a) if len(ids) else np.empty(0, dtype=np.int64)
        left, right, theta, cut = split(ids, scores)
        qs = exact_dot(queries[qids], a) if len(qids) else np.empty(0, dtype=np.int64)
        assert -(2**31) <= -theta < 2**31  # invalid slots compare zero before gating
        for s in (scores, qs):
            assert np.all((s-theta >= -(2**31)) & (s-theta < 2**31))
        node = (1 << level) - 1 + prefix
        nodes[node] = (a, theta, cut)
        rec(left, qids[qs < theta], level+1, prefix*2)
        rec(right, qids[qs >= theta], level+1, prefix*2+1)

    rec(np.arange(len(features), dtype=np.int32), np.arange(len(queries), dtype=np.int32), 0, 0)
    return nodes, buckets, leaves, rejected


def rerank(base, q, ids):
    ids = np.unique(ids[ids >= 0])
    diff = base[ids].astype(np.int64) - q.astype(np.int64)
    dist = np.einsum('ij,ij->i', diff, diff, dtype=np.int64)
    order = np.lexsort((ids, dist))
    return ids[order], dist[order]


def quality(pred, gt, k):
    recall = np.mean([len(set(row[:k]) & set(truth[:k])) / k for row, truth in zip(pred, gt)])
    hit = np.mean([int(truth[0] in row[:k]) for row, truth in zip(pred, gt)])
    return {'recall': float(recall), 'hit': float(hit)}


def load_case(cache, variant):
    dataset = 'sift' if variant == 'sift' else 'gist'
    base = np.load(cache / f'{dataset}_base.npy', mmap_mode='r')
    query = np.load(cache / f'{dataset}_query.npy', mmap_mode='r')
    gt = np.load(cache / f'{dataset}_gt.npy', mmap_mode='r')
    if variant == 'gist_pca':
        m = np.load(cache / 'gist_pca_model.npz')
        model = (m['w'], m['mean'])
        features = np.load(cache / 'gist_pca_base.npy', mmap_mode='r')
        qfeatures = np.load(cache / 'gist_pca_query.npy', mmap_mode='r')
    else:
        features, qfeatures, model = base, query, None
    return base, query, gt, features, qfeatures, model


def run_case(cache, out, variant, seed, shape):
    l, h, s = SHAPES[shape]
    out.mkdir(parents=True, exist_ok=True)
    result = out / 'result.json'
    if result.exists():
        print('already complete', out, flush=True)
        return
    base, query, gt, features, qfeatures, model = load_case(cache, variant)
    assert len(base) == 1_000_000 and len(query) == (10000 if variant == 'sift' else 1000)
    identity = dict(source_sha256=digest(Path(__file__)),
                    input_manifest_sha256=digest(cache / 'manifest.json'),
                    variant=variant, seed=seed, L=l, H=h, S=s)
    progress_path = out / 'progress.json'
    candidates_path = out / 'candidates.npy'
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        assert progress['identity'] == identity, 'refuse resume with changed source/input'
        candidates = np.load(candidates_path, mmap_mode='r+')
        tree_stats = progress['tree_stats']
        assert candidates.shape == (len(query), l*s)
    else:
        candidates = np.lib.format.open_memmap(candidates_path, mode='w+', dtype=np.int32,
                                               shape=(len(query), l*s))
        candidates[:] = -1
        tree_stats = []
    start = time.monotonic()
    for tree in range(len(tree_stats), l):
        tick = time.monotonic()
        nodes, buckets, leaves, rejected = build_tree(features, qfeatures, h, s, seed, tree, model)
        for qi, leaf in enumerate(leaves):
            ids = buckets[leaf]
            candidates[qi, tree*s:tree*s+len(ids)] = ids
        hist = np.bincount([len(b) for b in buckets]).tolist()
        fp = hashlib.sha256()
        for a, theta, cut in nodes:
            fp.update(a.astype('<i8').tobytes())
            fp.update(np.array([theta, cut], dtype='<i8').tobytes())
        for ids in buckets:
            fp.update(ids.astype('<i4').tobytes())
        tree_stats.append(dict(tree=tree, seconds=time.monotonic()-tick, occupancy_histogram=hist,
                               rejected_directions=rejected, index_sha256=fp.hexdigest()))
        candidates.flush()
        save_json(progress_path, dict(identity=identity, trees_done=tree+1, trees_total=l, tree_stats=tree_stats))
        print(variant, seed, l, 'tree', tree+1, 'seconds', round(time.monotonic()-tick, 2), flush=True)
        del nodes, buckets
    build_route_seconds = sum(t['seconds'] for t in tree_stats)
    predictions = np.full((len(query), 100), -1, dtype=np.int32)
    distances = np.full((len(query), 100), base.shape[1]*255**2+1, dtype=np.int64)
    unique_counts = []
    for qi, q in enumerate(query):
        ids, ds = rerank(base, q, candidates[qi])
        n = min(100, len(ids))
        predictions[qi, :n], distances[qi, :n] = ids[:n], ds[:n]
        unique_counts.append(len(ids))
        if qi % 500 == 0:
            print('rerank', qi, '/', len(query), flush=True)
    np.savez_compressed(out / 'predictions.npz', ids_zero_based=predictions, distances=distances,
                        unique_candidates=np.array(unique_counts))
    save_json(result, dict(variant=variant, seed=seed, L=l, H=h, S=s, n=len(base), queries=len(query),
        k={str(k): quality(predictions, gt, k) for k in [1,10,100]},
        build_and_route_seconds=build_route_seconds, current_attempt_seconds=time.monotonic()-start,
        mean_unique_candidates=float(np.mean(unique_counts)), trees=tree_stats,
        predictions_sha256=digest(out / 'predictions.npz'),
        input_manifest_sha256=digest(cache / 'manifest.json'),
        source_sha256=digest(Path(__file__)),
        gt='original TEXMEX benchmark ground truth, zero-based',
        proof_semantics='positive IDs; strict (score,ID) split; query equality right; raw integer L2; unique merge'))


def fixture(cache, out, variant):
    base, query, _, features, qfeatures, model = load_case(cache, variant)
    # Deliberately not divisible by leaf count: exercise canonical padding.
    x, q, z, zq = base[:7], query[:1], features[:7], qfeatures[:1]
    l, h, s = 2, 2, 2
    values = [int(model is not None), len(x), x.shape[1], z.shape[1], l, h, s]
    values.extend(x.ravel().tolist()); values.extend(q.ravel().tolist())
    if model is not None:
        values.extend(model[0].ravel().tolist()); values.extend(model[1].tolist())
        values.extend(z.ravel().tolist()); values.extend(zq.ravel().tolist())
    pieces = []
    for tree in range(l):
        nodes, buckets, leaves, _ = build_tree(z, zq, h, s, 0, tree, model)
        for a, theta, cut in nodes:
            values.extend(a.tolist()); values.extend([theta, cut])
        for ids in buckets:
            values.extend((ids+1).tolist() + [0]*(s-len(ids)))
        values.append(int(leaves[0]))
        pieces.extend(buckets[leaves[0]].tolist())
    ids, ds = rerank(x, q[0], np.array(pieces))
    values.extend((ids+1).tolist()+[0]*(l*s-len(ids)))
    values.extend(ds.tolist()+[x.shape[1]*255**2+1]*(l*s-len(ds)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(' '.join(map(str, values))+'\n')


def self_test():
    assert np.array_equal(encode(np.array([[0,.5,1,-1,2]], dtype=np.float32),'gist'), [[0,128,255,0,255]])
    rng = np.random.default_rng(5)
    x = rng.integers(-100000,100000,(19,17),dtype=np.int64)
    w = rng.integers(-1000,1000,(17,9),dtype=np.int64)
    assert np.array_equal(exact_dot(x,w), x@w)
    ids = np.array([3,1,2,0])
    left,right,t,p = split(ids,np.ones(4,dtype=np.int64)*4)
    assert list(left)==[0,1] and list(right)==[2,3] and (t,p)==(4,3)
    x = rng.integers(0,256,(7,8),dtype=np.uint8)
    q = x[:2]
    for model in [None,(rng.integers(-4,5,(3,8)),np.ones(8,dtype=np.int64)*128)]:
        z,zq = (x,q) if model is None else ((x.astype(np.int64)-model[1])@model[0].T,
                                           (q.astype(np.int64)-model[1])@model[0].T)
        nodes,buckets,leaves,_=build_tree(z,zq,2,2,1,0,model)
        assert sorted(np.concatenate(buckets).tolist()) == list(range(7))
        assert [len(v) for v in buckets]==[1,2,2,2]
        for leaf, bucket in enumerate(buckets):
            for i in bucket:
                node=0
                for level in range(2):
                    a,t,p=nodes[node]; score=int(z[i].astype(np.int64)@a)
                    bit=int((score,int(i)+1)>=(t,p))
                    assert bit == ((leaf>>(1-level))&1)
                    node=2*node+1+bit
        for i,leaf in enumerate(leaves):
            node=0
            for level in range(2):
                a,t,_=nodes[node];bit=int(int(zq[i].astype(np.int64)@a)>=t)
                node=2*node+1+bit
            assert node-3==leaf
    ids,ds=rerank(np.array([[0,0],[1,0],[0,1]],dtype=np.uint8),np.array([0,0]),np.array([2,1,1,-1]))
    assert ids.tolist()==[1,2] and ds.tolist()==[1,1]
    assert quality(np.array([[3,2]]),np.array([[2,7]]),2)=={'recall':.5,'hit':1.0}
    print('integer conformance unit checks passed',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare','run','fixture','test'])
    p.add_argument('--data',type=Path,default=Path('/home/zipengqiu/zkRPF/data'))
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--variant',choices=['sift','gist','gist_pca'],default='sift')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--shape',type=int,default=0)
    args=p.parse_args()
    if args.action=='test': self_test()
    elif args.action=='prepare': prepare(args.data,args.cache)
    elif args.action=='fixture': fixture(args.cache,args.out,args.variant)
    else: run_case(args.cache,args.out,args.variant,args.seed,args.shape)
