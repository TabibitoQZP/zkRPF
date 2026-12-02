"""PCA supplement: hash-bound P1 + bound-z P2 + public-query P3; resumable."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

import run_relations_suite as shared
base = shared.base

def queue():
    jobs = []
    def direct(n):
        name = f'p1_pca_bound_D960_d128_N{n}'
        argv = [base.PY, base.CODE/'scripts/plonky2/run_proof1_proof4_benchmark.py',
                '--case-name',name,'--proof','proof1_pca','--records',n,'--raw-dim',960,
                '--reduced-dim',128,'--repeats',8,'--output-dir','{output}']
        return dict(id=name,family='direct',argv=list(map(str,argv)),expected_rows=8,
                    rayon_threads=256,timeout_seconds=14400,records=n,raw_dim=960,reduced_dim=128)
    def server(proof,l,h,s,b,w,requests,repeat=None):
        name = f'{proof}_pca_D960_d128_L{l}_H{h}_S{s}_B{b}_W{w}'
        start = 0 if repeat is None else 64*repeat
        if repeat is not None: name += f'_R{repeat}'
        argv = [base.PY,base.CODE/'scripts/plonky2/run_server_benchmark.py',
                '--case-name',name,'--proof',proof,'--mode','pca','--raw-dim',960,'--reduced-dim',128,
                '--tables',l,'--depth',h,'--slots',s,'--batch-size',b,'--bind-reduced-vectors',
                '--workers',w,'--requests',requests,'--repeats',1,'--task-id-start',start,
                '--start-method','spawn','--setup-timeout-s',7200,'--output-dir','{output}']
        return dict(id=name,family='server',argv=list(map(str,argv)),expected_rows=requests,
                    rayon_threads=256//w,timeout_seconds=14400,workers=w,batch_size=b,
                    task_id_start=start,proof=proof,raw_dim=960,reduced_dim=128)
    jobs.append(direct(64))
    for batch in [1,2,4,8]:
        for l,h,s in [(64,13,128),(8,10,1024)]:
            for proof in ['proof2_hash','proof3_hash']:
                jobs.append(server(proof,l,h,s,batch,1,8))
    jobs.extend(direct(n) for n in [8,16,32,128,256])
    rng = random.Random(20261109)
    blocks = [(p,l,h,s) for p in ['proof2_hash','proof3_hash'] for l,h,s in [(8,10,1024),(64,13,128)]]
    for repeat in range(3):
        order = blocks.copy(); rng.shuffle(order)
        for p,l,h,s in order:
            workers = [1,2,4,8]; rng.shuffle(workers)
            jobs.extend(server(p,l,h,s,1,w,64,repeat) for w in workers)
    assert len(jobs) == 70 and sum(j['expected_rows'] for j in jobs) == 3248
    return jobs

def provenance():
    result = shared.provenance()
    result['pca_runner_sha256'] = base.digest(Path(__file__))
    return result

def prepare():
    jobs,p = queue(),provenance()
    fingerprint = hashlib.sha256(json.dumps(dict(jobs=jobs,provenance=p),sort_keys=True).encode()).hexdigest()
    path = base.ROOT/'manifest.json'
    if path.exists():
        result = json.loads(path.read_text())
        assert result['fingerprint'] == fingerprint, 'Frozen source/binary/queue changed'
        return result
    result = dict(created_at=base.now(),fingerprint=fingerprint,provenance=p,jobs=jobs,
        total_jobs=70,total_proofs=3248,
        method='ZK=true; D=960,d=128. P1 N=8/16/32/64/128/256 x8; P2/P3 L8,S1024,H10 and '
               'L64,S128,H13 B=1/2/4/8 x8; matched 64-request W=1/2/4/8 x3 launches. CPU affinity 0-255.',
        resource_policy=dict(max_case_rss_gib=800,min_available_memory_gib=64,min_free_disk_gib=10))
    base.write_json(path,result)
    return result

def validate(job,output):
    hashes = shared.validate(job,output)
    path = output/('requests.csv' if job['family']=='server' else 'raw.csv')
    with path.open() as f: rows = list(csv.DictReader(f))
    assert all(int(r['raw_dim']) == job['raw_dim'] and int(r['reduced_dim']) == job['reduced_dim'] for r in rows)
    if job['family'] == 'direct':
        assert all(int(r['records']) == job['records'] and int(r['public_inputs']) == job['raw_dim']+job['reduced_dim']+9 for r in rows)
        assert all(float(r['owner_commit_ms']) > 0 for r in rows)
    else:
        assert all(r['bind_reduced_vectors'].lower() == 'true' for r in rows)
        if job['proof'] == 'proof3_hash':
            assert all(int(r['public_inputs']) == job['raw_dim']+job['reduced_dim']+2+3*job['batch_size'] for r in rows)
    return hashes

def preflight(pilot=False):
    os.sched_setaffinity(0,range(256))
    m = prepare()
    selected = [queue()[0]] + [next(j for j in queue() if j.get('proof') == p and '_L8_' in j['id'] and j['batch_size']==1) for p in ['proof2_hash','proof3_hash']]
    for original in selected:
        job = dict(original)
        folder = base.ROOT/('pilot' if pilot else 'preflight')/job['id']; folder.mkdir(parents=True,exist_ok=True)
        argv = [s.replace('{output}',str(folder)) for s in job['argv']]
        changes = {'--repeats':'1'}
        job['expected_rows'] = 1
        if job['family'] == 'server':
            changes['--requests'] = '1'
            if not pilot:
                changes.update({'--requests':'4','--workers':'2','--slots':'4','--depth':'2','--tables':'2'})
                job.update(workers=2,expected_rows=4,rayon_threads=128)
        elif not pilot:
            changes['--records']='4'; job['records']=4
        if not pilot:
            changes.update({'--raw-dim':'8','--reduced-dim':'3'})
            job.update(raw_dim=8,reduced_dim=3)
        for flag,value in changes.items(): argv[argv.index(flag)+1]=value
        with (folder/'run.log').open('w') as log:
            subprocess.run(argv,cwd=base.CODE,env=base.environment(job['rayon_threads']),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
        hashes = validate(job,folder)
        base.write_json(folder/'PASS.json',dict(time=base.now(),csv_sha256=hashes))
        print('PASS '+job['id'],flush=True)
    base.write_json(base.ROOT/('pilot.json' if pilot else 'preflight.json'),dict(passed=True,time=base.now(),fingerprint=m['fingerprint']))

base.queue,base.provenance,base.prepare,base.validate = queue,provenance,prepare,validate

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args(); base.ROOT=args.run_dir; base.ROOT.mkdir(parents=True,exist_ok=True)
    if args.smoke or args.pilot: preflight(args.pilot)
    else:
        m=prepare()
        for name in ['preflight.json','pilot.json']:
            passed=json.loads((base.ROOT/name).read_text())
            assert passed['passed'] and passed['fingerprint']==m['fingerprint']
        try: base.run()
        except Exception as exc:
            base.write_json(base.ROOT/'status.json',dict(state='error',time=base.now(),error=repr(exc)))
            raise
