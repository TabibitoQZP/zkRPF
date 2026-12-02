#!/usr/bin/env python3
"""Resumable RQ1 queue. Gate all full-data cases on three actual ZK audits."""
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(sys.argv[1]).resolve()
CACHE = RUN / 'cache'
ANN = ROOT / 'scripts/ann/integer_quality.py'
BIN = Path(os.environ.get('CARGO_TARGET_DIR', ROOT / 'rust_plonky2/target')) / 'release/examples/ann_integer_audit'
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           RAYON_NUM_THREADS='64')
LOCK = threading.Lock()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, log):
    with open(log, 'a') as f:
        f.write('\nSTART '+now()+' '+repr(list(map(str,args)))+'\n'); f.flush()
        subprocess.run(list(map(str,args)), env=ENV, stdout=f, stderr=subprocess.STDOUT, check=True)


def resources():
    mem = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return dict(available_gib=int(mem['MemAvailable'].split()[0])/1024**2,
                disk_free_gib=shutil.disk_usage(RUN).free/1024**3)


def case(variant, seed, shape):
    name = f'{variant}-seed{seed}-shape{shape}'
    out = RUN/'cases'/name
    with LOCK:
        state['active'].append(name); write_json(RUN/'status.json',state)
    try:
        r=resources()
        if r['available_gib'] < 64 or r['disk_free_gib'] < 15:
            raise RuntimeError('insufficient resources: '+repr(r))
        run([sys.executable,ANN,'run','--cache',CACHE,'--out',out,
             '--variant',variant,'--seed',seed,'--shape',shape], RUN/'logs'/f'{name}.log')
        result=json.loads((out/'result.json').read_text())
        assert result['source_sha256']==state['ann_source_sha256']
        assert result['input_manifest_sha256']==state['input_manifest_sha256']
        with LOCK:
            state['completed'].append(name)
    except Exception as exc:
        with LOCK:
            state['failed'][name]=repr(exc)
    finally:
        with LOCK:
            state['active'].remove(name); state['updated']=now(); write_json(RUN/'status.json',state)


if __name__ == '__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    (RUN/'logs').mkdir(exist_ok=True)
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    state=dict(started=now(),commit=commit,ann_source_sha256=sha(ANN),
               audit_binary_sha256=sha(BIN),input_manifest_sha256=sha(CACHE/'manifest.json'),
               phase='preflight',completed=[],active=[],failed={},workers=3,total=60,
               numpy_version=subprocess.check_output([sys.executable,'-c','import numpy;print(numpy.__version__)'],text=True).strip())
    write_json(RUN/'status.json',state)
    run([sys.executable,ANN,'test','--cache',CACHE],RUN/'unit-check.log')
    for variant in ['sift','gist','gist_pca']:
        fixture=RUN/'fixtures'/f'{variant}.txt'
        run([sys.executable,ANN,'fixture','--cache',CACHE,'--out',fixture,'--variant',variant],RUN/f'fixture-{variant}.log')
        run([BIN,fixture],RUN/f'audit-{variant}.log')
    state['phase']='quality'; state['preflight_passed']=now(); write_json(RUN/'status.json',state)
    # Three independent processes; single BLAS thread avoids small-node oversubscription.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(case,variant,seed,shape) for seed in range(5)
                 for shape in range(4) for variant in ['sift','gist','gist_pca']]
        for future in futures: future.result()
    state['phase']='complete' if not state['failed'] else 'failed'
    state['finished']=now(); write_json(RUN/'status.json',state)
    print(json.dumps(state,indent=2),flush=True)
    sys.exit(bool(state['failed']))
