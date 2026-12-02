"""Run the single-worker or matched multi-worker proof measurements."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import relations_base_runner as base
import run_p1_hash_suite as raw_p1
import run_pca_suite as pca
import run_relations_suite as raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['raw', 'pca', 'workers'])
    parser.add_argument('--out', type=Path, default=Path('results/proofs'))
    parser.add_argument('--threads', type=int, default=256, help='total Rayon thread budget')
    parser.add_argument('--case', help='run one exact case ID')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    base.CODE = Path(__file__).resolve().parents[2]
    base.PY = sys.executable
    raw_jobs = raw_p1.queue() + raw.queue()
    pca_jobs = pca.queue()
    jobs = {'raw': raw_jobs, 'pca': pca_jobs, 'workers': raw_jobs + pca_jobs}[args.suite]
    jobs = [j for j in jobs if ('_R' in j['id']) == (args.suite == 'workers')]
    if args.case:
        jobs = [j for j in jobs if j['id'] == args.case]
        if not jobs:
            parser.error('unknown case in this suite')
    if args.list:
        for j in jobs:
            print(j['id'])
        return
    available = sorted(os.sched_getaffinity(0))
    if not 1 <= args.threads <= len(available):
        parser.error(f'--threads must be in 1..{len(available)} on this host')
    if any(args.threads % j.get('workers', 1) for j in jobs):
        parser.error('--threads must be divisible by each selected worker count')
    os.sched_setaffinity(0, available[:args.threads])
    revision = subprocess.check_output(['git', '-C', base.CODE, 'rev-parse', 'HEAD'], text=True).strip()
    for job in jobs:
        dest = args.out.resolve() / job['id']
        dest.mkdir(parents=True, exist_ok=True)
        command = [arg.replace('{output}', str(dest)) for arg in job['argv']]
        threads = args.threads // job.get('workers', 1)
        run = dict(revision=revision, command=command, threads_per_worker=threads,
                   cpus=available[:args.threads])
        done = dest / 'complete.json'
        if done.exists():
            if json.loads(done.read_text()) != run:
                parser.error(f'{dest} holds a different configuration')
            continue
        env = dict(os.environ, RAYON_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        print(job['id'], flush=True)
        subprocess.run(command, env=env, check=True)
        tmp = done.with_suffix('.tmp')
        tmp.write_text(json.dumps(run, indent=2) + '\n')
        tmp.replace(done)


if __name__ == '__main__':
    main()
