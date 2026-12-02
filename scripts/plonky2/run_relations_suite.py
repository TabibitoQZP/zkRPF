"""Resumable raw P2/P3/P4 evaluation; deliberately excludes ANN, PCA and unchanged P1."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess

import relations_base_runner as base

base.CODE = Path(__file__).resolve().parents[2]
base.NATIVE = base.CODE / 'python/zkrpf_plonky2/_native.cpython-312-x86_64-linux-gnu.so'
base_provenance = base.provenance
base_validate = base.validate


def queue():
    jobs = []
    def server(proof, dim, tables, depth, slots, batch, workers, requests, repeat=None):
        dataset = 'sift_raw' if dim == 128 else 'gist_raw'
        name = f'{proof}_{dataset}_L{tables}_H{depth}_S{slots}_B{batch}_W{workers}'
        start = 0
        if repeat is not None:
            name += f'_R{repeat}'
            start = repeat * 64
        argv = [base.PY, base.CODE/'scripts/plonky2/run_server_benchmark.py',
                '--case-name', name, '--proof', proof, '--mode', 'raw', '--raw-dim', dim,
                '--reduced-dim', 0, '--tables', tables, '--depth', depth, '--slots', slots,
                '--batch-size', batch, '--workers', workers, '--requests', requests,
                '--repeats', 1, '--task-id-start', start, '--start-method', 'spawn',
                '--setup-timeout-s', 7200, '--output-dir', '{output}']
        return dict(id=name, family='server', argv=list(map(str,argv)), expected_rows=requests,
                    rayon_threads=256//workers, timeout_seconds=14400, workers=workers,
                    batch_size=batch, task_id_start=start)
    for tables,depth,slots in [(8,10,1024),(64,13,128)]:
        name = f'p4_L{tables}_H{depth}_S{slots}'
        argv = [base.PY,base.CODE/'scripts/plonky2/run_proof1_proof4_benchmark.py',
                '--case-name',name,'--proof','proof4_merge','--tables',tables,
                '--depth',depth,'--slots',slots,'--repeats',8,'--output-dir','{output}']
        jobs.append(dict(id=name,family='direct',argv=list(map(str,argv)),expected_rows=8,
                         rayon_threads=256,timeout_seconds=14400))
    for batch in [1,2,4,8]:
        for tables,depth,slots in [(64,13,128),(8,10,1024)]:
            for dim in [128,960]:
                for proof in ['proof2_hash','proof3_hash']:
                    jobs.append(server(proof,dim,tables,depth,slots,batch,1,8))
    rng = random.Random(20261108)
    blocks = [(proof,dim,l,h,s) for proof in ['proof2_hash','proof3_hash']
              for dim in [128,960] for l,h,s in [(8,10,1024),(64,13,128)]]
    for repeat in range(3):
        order = blocks.copy(); rng.shuffle(order)
        for proof,dim,l,h,s in order:
            workers = [1,2,4,8]; rng.shuffle(workers)
            for w in workers:
                jobs.append(server(proof,dim,l,h,s,1,w,64,repeat))
    assert len(jobs) == 130 and len({j['id'] for j in jobs}) == 130
    assert sum(j['expected_rows'] for j in jobs) == 6416
    return jobs


def provenance():
    p = base_provenance()
    p['suite_runner_sha256'] = base.digest(Path(__file__))
    names = subprocess.check_output(['git','-C',str(base.CODE),'ls-files','-z'],text=True)
    tree = hashlib.sha256()
    for name in sorted(filter(None,names.split('\0'))):
        path = base.CODE/name
        if path.is_file(): tree.update(name.encode()+b'\0'+path.read_bytes()+b'\0')
    p['tracked_tree_sha256'] = tree.hexdigest()
    return p


def prepare():
    jobs, p = queue(), provenance()
    fingerprint = hashlib.sha256(json.dumps(dict(jobs=jobs,provenance=p),sort_keys=True).encode()).hexdigest()
    path = base.ROOT/'manifest.json'
    if path.exists():
        previous = json.loads(path.read_text())
        assert previous['fingerprint'] == fingerprint, 'Source, binary or queue changed; use a new run directory'
        return previous
    m = dict(created_at=base.now(),fingerprint=fingerprint,provenance=p,jobs=jobs,total_jobs=len(jobs),
             method='ZK enabled. Raw P2/P3: B=1/2/4/8 with 8 requests; matched W=1/2/4/8 '
                    'with 64 requests and three launches, total Rayon budget 256. P4: two shapes x 8 repeats.',
             resource_policy=dict(max_case_rss_gib=800,min_available_memory_gib=64,min_free_disk_gib=10))
    base.write_json(path,m)
    return m


def rows(path):
    with path.open() as f: return list(csv.DictReader(f))


def validate(job,output):
    hashes = base_validate(job,output)
    if job['family'] == 'server':
        req,setup,summary = [rows(output/f) for f in ['requests.csv','setup.csv','summary.csv']]
        assert len(setup) == job['workers'] and len(summary) == 1
        assert all(r['zero_knowledge'].lower() == 'true' for r in setup)
        assert {int(r['worker_id']) for r in setup} == set(range(job['workers']))
        assert sorted(int(r['request_id']) for r in req) == list(range(job['expected_rows']))
        assert sorted(int(r['task_id']) for r in req) == list(range(job['task_id_start'],job['task_id_start']+job['expected_rows']))
        assert all(int(r['workers']) == job['workers'] and int(r['batch_size']) == job['batch_size'] for r in req)
        for field in ['prove_ms','verify_ms','proof_bytes']:
            assert math.isclose(sum(float(r[field]) for r in req)/len(req),float(summary[0]['request_'+field+'_mean']),rel_tol=1e-12)
    return hashes


def preflight(pilot=False):
    os.sched_setaffinity(0,range(256))
    manifest = prepare()
    selected = [next(j for j in queue() if j['family']=='server' and j['id'].startswith(p+'_gist_raw_L8') and j['batch_size']==1 and j['workers']==1) for p in ['proof2_hash','proof3_hash']]
    selected.append(queue()[0])
    for original in selected:
        j = dict(original)
        folder = base.ROOT/('pilot' if pilot else 'preflight')/j['id']
        folder.mkdir(parents=True,exist_ok=True)
        argv = [x.replace('{output}',str(folder)) for x in j['argv']]
        changes = {'--repeats':'1'}
        if j['family']=='server':
            changes['--requests']='1' if pilot else '4'
            j['expected_rows']=1 if pilot else 4
            if not pilot:
                changes.update({'--workers':'2','--slots':'4','--depth':'2','--tables':'2','--raw-dim':'8'})
                j['workers']=2; j['rayon_threads']=128
        else:
            j['expected_rows']=1
            if not pilot: changes.update({'--tables':'2','--slots':'4','--depth':'2'})
        for flag,value in changes.items(): argv[argv.index(flag)+1]=value
        with (folder/'run.log').open('w') as log:
            subprocess.run(argv,cwd=base.CODE,env=base.environment(j['rayon_threads']),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
        hashes = validate(j,folder)
        base.write_json(folder/'PASS.json',dict(time=base.now(),csv_sha256=hashes))
        print('PASS '+j['id'],flush=True)
    base.write_json(base.ROOT/('pilot.json' if pilot else 'preflight.json'),dict(passed=True,time=base.now(),fingerprint=manifest['fingerprint']))


base.queue,base.provenance,base.prepare,base.validate = queue,provenance,prepare,validate

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args(); base.ROOT=args.run_dir; base.ROOT.mkdir(parents=True,exist_ok=True)
    if args.prepare_only:
        m=prepare(); print(json.dumps(dict(total=m['total_jobs'],fingerprint=m['fingerprint'])))
    elif args.smoke or args.pilot: preflight(args.pilot)
    else:
        m=prepare()
        for name in ['preflight.json','pilot.json']:
            passed=json.loads((base.ROOT/name).read_text())
            assert passed['passed'] and passed['fingerprint']==m['fingerprint']
        try: base.run()
        except Exception as exc:
            base.emit('queue_error',error=repr(exc))
            base.write_json(base.ROOT/'status.json',dict(state='error',time=base.now(),error=repr(exc)))
            raise
