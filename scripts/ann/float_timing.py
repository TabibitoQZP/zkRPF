"""Time the archived floating-point RQ1 implementation on a resident forest."""
import argparse
import csv
import hashlib
import json
import os

from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import gist_pca_rpf as pca
import rpf_grid as rpf
import run_quality as old


VARIANTS = {'sift': 'float', 'gist': 'float', 'gist_pca': 'pca_128d', 'gist_random': 'random_128d'}


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    # Fit the public model offline with the archived Python/BLAS settings.
    mean, weights, explained, count = pca.fit_pca(pca.pca_source_path(DATA, 'learn'), 128, None, 8192)
    assert count == 500000
    random = [old.random_orthonormal_map(960, 128, seed) for seed in range(5)]
    tmp = MODEL.with_name('public_maps.tmp.npz')
    np.savez(tmp, mean=mean, weights=weights, explained=explained, random=np.stack(random))
    tmp.replace(MODEL)
    write_json(ROOT/'model.json', dict(rows=count, numpy=np.__version__, sha256=sha(MODEL),
                                       explained=float(explained[-1])))


def reference(variant, L, h, seed):
    dataset = 'sift' if variant == 'sift' else 'gist'
    experiment = 'e1a' if variant in ('sift','gist') else 'e1b'
    with QUALITY.open() as f:
        row, = [r for r in csv.DictReader(f) if
                (r['experiment'].lower().replace('-', ''), r['dataset'], r['variant'],
                 int(r['tables']), int(r['depth']), int(r['seed'])) ==
                (experiment, dataset, VARIANTS[variant], L, h, seed)]
    assert (int(row['tables']), int(row['depth']), int(row['seed'])) == (L,h,seed)
    pred = Path(row['prediction_path'])
    return row, pred


def run_case(variant, L, h, seed, name, identity):
    row, pred = reference(variant, L, h, seed)
    expected = np.load(pred)
    dataset = row['dataset']
    raw_base, raw_queries, gt = rpf.load_dataset(DATA, dataset, None)
    base, queries = np.array(raw_base), np.array(raw_queries)
    assert len(base) == 1000000 and expected.shape == (len(queries), 100)
    assert len(queries) == (10000 if dataset == 'sift' else 1000)
    mean = weights = None
    with np.load(MODEL) as model:
        if variant == 'gist_pca':
            mean, weights = model['mean'], model['weights']
            assert abs(float(model['explained'][-1]) - float(row['pca_explained_variance'])) < 1e-8
        elif variant == 'gist_random':
            weights = model['random'][seed]

    start = perf_counter()
    features = base if weights is None else old.transform_linear(base, weights, 8192, mean)
    projected = perf_counter()
    index = rpf.build_float_index(features, L, h, seed, None)
    built = perf_counter()
    print(f'{name}: build {built-start:.3f}s; serving {len(queries)} queries', flush=True)
    query_ns = np.empty(len(queries), dtype=np.int64)
    found = np.empty_like(expected)
    for qi, q in enumerate(queries):
        tick = perf_counter_ns()
        route = q
        if weights is not None:
            route = (q if mean is None else q - mean) @ weights.T
        candidates = index.candidates(route)
        ids, distances = rpf.exact_topk(base, q, candidates, 100, return_distances=True)
        query_ns[qi] = perf_counter_ns() - tick
        found[qi] = ids
        if qi in (0, len(queries)//2, len(queries)-1):
            assert np.array_equal(ids, rpf.exact_topk(base, q, candidates, 100))
            assert np.all(distances[1:] >= distances[:-1])

    # Compare all queries. A different FP kernel/BLAS thread count can change
    # borderline decisions. Keep actual outputs and flag differences for review.
    exact = int(np.all(found == expected, axis=1).sum())
    sets_equal = int(np.all(np.sort(found, axis=1) == np.sort(expected, axis=1), axis=1).sum())
    recall = sum(len(set(a) & set(b[:100])) for a,b in zip(found, gt)) / (100*len(queries))
    hit = float(np.any(found == gt[:, :1], axis=1).mean())
    dest = ROOT/'cases'
    times = dest/f'{name}.csv'
    answers = dest/f'{name}.npy'
    np.save(answers, found)
    with times.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id','query_ns'])
        writer.writerows(enumerate(query_ns))
    result = dict(name=name, variant=variant, L=L, seed=seed, queries=len(queries),
                  mean_query_ms=float(query_ns.mean())/1e6, init_s=built-start,
                  base_projection_s=projected-start if weights is not None else 0,
                  exact_top100_matches=exact, unordered_top100_matches=sets_equal,
                  recall100=recall, hit100=hit, archived_recall100=float(row['recall@100']),
                  archived_hit100=float(row['hit@100']), reference_sha256=sha(pred),
                  timings_sha256=sha(times), answers_sha256=sha(answers), identity=identity)
    write_json(dest/f'{name}.json', result)
    print(f'{name}: {result["mean_query_ms"]:.3f} ms/query, {exact}/{len(queries)} identical', flush=True)
    return result


def main(seeds, shapes, variants):
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) == 1 and os.environ['OPENBLAS_NUM_THREADS'] == '1'
    assert sha(MODEL) == json.loads((ROOT/'model.json').read_text())['sha256']
    identity = dict(cpus=cpus, numpy=np.__version__, model=sha(MODEL),
                    sources={p.name:sha(p) for p in (Path(__file__), Path(rpf.__file__), Path(pca.__file__), Path(old.__file__))})
    dest = ROOT/'cases'
    dest.mkdir(exist_ok=True)
    state = dict(phase='running', completed=0, total=len(seeds)*len(shapes)*len(variants), review=[], identity=identity)
    rows = []
    try:
        for seed in seeds:
            for L, h in shapes:
                for variant in variants:
                    name = f'{variant}-seed{seed}-L{L}'
                    state['active'] = name
                    write_json(ROOT/'status.json', state)
                    path = dest/f'{name}.json'
                    if path.exists():
                        r = json.loads(path.read_text())
                        assert r['identity'] == identity
                        assert r['timings_sha256'] == sha(dest/f'{name}.csv')
                        assert r['answers_sha256'] == sha(dest/f'{name}.npy')
                    else:
                        r = run_case(variant,L,h,seed,name,identity)
                    if r['exact_top100_matches'] != r['queries']:
                        state['review'].append(name)
                    rows.append(r)
                    state['completed'] = len(rows)
                    write_json(ROOT/'summary.json', rows)
        state.update(phase='complete', active=None)
    except BaseException as exc:
        state.update(phase='failed', error=repr(exc))
        raise
    finally:
        write_json(ROOT/'status.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--quality', type=Path, required=True, help='raw.csv from run_quality.py')
    parser.add_argument('--seed', type=int, choices=range(5))
    parser.add_argument('--trees', type=int, choices=[8,16,32,64])
    parser.add_argument('--variant', choices=VARIANTS)
    args = parser.parse_args()
    DATA, QUALITY, ROOT = args.data, args.quality, args.out
    ROOT.mkdir(parents=True, exist_ok=True)
    MODEL = ROOT / 'public_maps.npz'
    if args.action == 'prepare':
        prepare()
    else:
        shapes = [(8,10),(64,13),(16,11),(32,12)]
        main(range(5) if args.seed is None else [args.seed],
             [s for s in shapes if args.trees in (None, s[0])],
             VARIANTS if args.variant is None else [args.variant])
