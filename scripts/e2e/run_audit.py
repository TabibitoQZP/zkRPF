"""Run one worker, archive compressed proofs, independently verify, then score."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['smoke', 'full'])
parser.add_argument('run', type=Path)
parser.add_argument('--rq1', type=Path, help='Integer quality run for real SIFT inputs')
parser.add_argument('--binary', type=Path)
args = parser.parse_args()
if args.mode == 'full' and args.rq1 is None:
    parser.error('full requires --rq1')
repo = Path(__file__).resolve().parents[2]
target = Path(os.environ.get('CARGO_TARGET_DIR', repo / 'rust_plonky2/target'))
binary = (args.binary or target / 'release/examples/sift_e2e').resolve(strict=True)
run = args.run.resolve()
run.mkdir(exist_ok=True, parents=True)
lock = (run / 'queue.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.environ.setdefault('RAYON_NUM_THREADS', str(min(256, len(os.sched_getaffinity(0)))))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def save(p,obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2)+'\n')
    tmp.replace(p)

def record_failure(exc_type, value, traceback):
    status = run/'status.json'
    previous = read(status) if status.exists() else {}
    previous.update(failed=True, error=str(value), updated=time.time())
    save(status,previous)
    sys.__excepthook__(exc_type,value,traceback)

sys.excepthook = record_failure

def stage(root, phase, fn):
    marker=root/'metrics'/f'stage-{phase}.json'
    if marker.exists():
        return
    print(root.name, phase, time.ctime(), flush=True)
    save(run/'status.json',dict(dataset=root.name,phase=phase,pid=os.getpid(),updated=time.time()))
    start=time.monotonic()
    fn()
    save(marker, dict(wall_s=time.monotonic()-start,completed=time.time()))

def audit(mode):
    root=run/mode
    root.mkdir(exist_ok=True)
    request = dict(mode=mode, rq1=str(args.rq1.resolve()) if args.rq1 else None)
    private = root/'private'
    if not private.exists():
        staging = root/'exporting'
        command = [sys.executable, Path(__file__).with_name('export.py'), mode, staging]
        if args.rq1:
            command.extend(['--rq1', args.rq1])
        subprocess.run(command, check=True)
        save(staging/'source.json', request)
        staging.rename(private)
    if read(private/'source.json') != request:
        raise ValueError('Use a fresh output directory for a different input')
    for folder in ('public','metrics','keys','certificate','verifier'):
        (root/folder).mkdir(exist_ok=True)
    spec=root/'public/spec.json'
    if not spec.exists():
        shutil.copy(root/'private/spec.json',spec)
    assert read(spec)==read(root/'private/spec.json')
    s=read(spec)
    def invoke(phase,path=root):
        usage=root/'metrics'/f'usage-{phase}.txt'
        subprocess.run(['/usr/bin/time','-f','%e %M','-o',usage,binary,path,phase],check=True)
    stage(root,'prep',lambda:invoke('prep'))
    stage(root,'keys',lambda:invoke('keys'))
    pins={str(p.relative_to(root)):digest(p) for p in [spec,root/'public/setup.json',*(root/'keys').glob('*.vk')]}
    pins['executable']=digest(binary)
    anchor=root/'trust-anchor.json'
    if anchor.exists():
        assert read(anchor)==pins
    else:
        save(anchor,pins)
    for phase in ('1','2','3','4'):
        stage(root,phase,lambda:invoke(phase))
    assert all(digest(root/p)==v for p,v in pins.items() if p!='executable')
    view=root/'verifier'
    for folder in ('public','keys','certificate'):
        if not (view/folder).exists():
            (view/folder).symlink_to(root/folder,target_is_directory=True)
    invoke('verify',view)
    accepted=read(view/'accepted.json')
    assert accepted['answers']==read(root/'private/oracle.json')
    counts=[(s['n']+s['w']-1)//s['w'],s['l']*(2**s['h']//s['b']),len(s['queries'])*s['l'],len(s['queries'])]
    totals=[]
    for rel,count in enumerate(counts,1):
        files=sorted((root/'certificate').glob(f'p{rel}-*.proof'))
        entries=[read(root/'metrics'/(p.stem+'.json')) for p in files]
        assert len(files)==count and all(e['proof_bytes']==p.stat().st_size for e,p in zip(entries,files))
        totals.append(dict(relation=rel,proofs=count,bytes=sum(e['proof_bytes'] for e in entries),
                           prove_s=sum(e['prove_s'] for e in entries),stage_s=read(root/'metrics'/f'stage-{rel}.json')['wall_s']))
    save(root/'result.json',dict(dataset=mode,config=dict(s,queries=len(s['queries'])),proofs=totals,
         construction_verify_s=accepted['construction_verify_s'],query_verify_s=accepted['query_verify_s'],
         index=accepted['index'],oracle_matched_queries=len(accepted['answers']),trusted=pins))
    print('COMPLETE',mode,totals,flush=True)
audit(args.mode)
save(run/'status.json',dict(phase='complete',updated=time.time()))
