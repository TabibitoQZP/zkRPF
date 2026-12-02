"""Sequential, resumable paper experiment queue. Runs inside detached tmux."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE = Path('/home/zipengqiu/zkRPF-zk-paper-20261007')
ORIGINAL = Path('/home/zipengqiu/zkRPF')
PY = ORIGINAL / 'rust_plonky2/.venv/bin/python'
ANN_PY = ORIGINAL / '.venv/bin/python'
NATIVE = CODE / 'python/zkrpf_plonky2/_native.cpython-312-x86_64-linux-gnu.so'
BASE_COMMIT = '55a26502b9bf5be6f69a80828976a0aa4a236232'
stop = False

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def emit(event, **data):
    row = {"time": now(), "event": event, **data}
    print(json.dumps(row), flush=True)
    with (ROOT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')

def queue():
    jobs = []
    def add(name, family, argv, expected, threads=256):
        jobs.append(dict(id=name, family=family, argv=[str(x) for x in argv],
                         expected_rows=expected, rayon_threads=threads,
                         timeout_seconds=86400))
    def direct(name, proof, flags, repeats=8):
        add(name, 'direct', [PY, CODE/'scripts/plonky2/run_proof1_proof4_benchmark.py',
            '--case-name', name, '--proof', proof, *flags, '--repeats', repeats,
            '--output-dir', '{output}'], repeats)
    # First obtain the main chunk-size results, then its granularity sweep.
    for chunk in (8192, 1024, 2048, 4096):
        for dataset, dim in [('sift_raw',128), ('gist_raw',960), ('gist_pca_concat',1088)]:
            direct(f'p1_{dataset}_N{chunk}', 'proof1_vector', ['--records', chunk, '--dim', dim])
    for tables, depth, slots in [(8,10,1024), (64,13,128)]:
        direct(f'p4_L{tables}_H{depth}_S{slots}', 'proof4_merge',
               ['--tables',tables,'--depth',depth,'--slots',slots])
    configs = [('sift_raw','raw',128,0), ('gist_raw','raw',960,0), ('gist_pca','pca',960,128)]
    for batch in (1,2,4,8):
        for tables,depth,slots in [(64,13,128),(8,10,1024)]:
            for dataset,mode,raw,reduced in configs:
                for proof in ('proof2_hash','proof3_hash'):
                    name=f'{proof}_{dataset}_L{tables}_H{depth}_S{slots}_B{batch}_W1'
                    add(name, 'server', [PY, CODE/'scripts/plonky2/run_server_benchmark.py',
                        '--case-name',name,'--proof',proof,'--mode',mode,'--raw-dim',raw,
                        '--reduced-dim',reduced,'--tables',tables,'--depth',depth,'--slots',slots,
                        '--batch-size',batch,'--workers',1,'--requests',8,'--repeats',1,
                        '--start-method','spawn','--setup-timeout-s',7200,'--output-dir','{output}'],8)
    for tables,depth,slots in [(64,13,128),(8,10,1024)]:
        for dataset,mode,raw,reduced in configs:
            for proof in ('proof2_hash','proof3_hash'):
                name=f'{proof}_{dataset}_L{tables}_H{depth}_S{slots}_B1_W8'
                add(name,'server',[PY,CODE/'scripts/plonky2/run_server_benchmark.py',
                    '--case-name',name,'--proof',proof,'--mode',mode,'--raw-dim',raw,
                    '--reduced-dim',reduced,'--tables',tables,'--depth',depth,'--slots',slots,
                    '--batch-size',1,'--workers',8,'--requests',64,'--repeats',1,
                    '--start-method','spawn','--setup-timeout-s',7200,'--output-dir','{output}'],64,32)
    for chunk in (8,16,32,64):
        direct(f'p1_pca_relation_N{chunk}', 'proof1_pca',
               ['--records',chunk,'--raw-dim',960,'--reduced-dim',128],3)
    # Recompute ANN results too; independent seed/shape jobs provide checkpoints.
    for seed in range(5):
        for tables,depth in [(8,10),(16,11),(32,12),(64,13)]:
            for experiment,dataset,expected in [('e1a','sift',2),('e1a','gist',2),('e1b','gist',3)]:
                name=f'ann_{experiment}_{dataset}_seed{seed}_L{tables}_H{depth}'
                add(name,'ann',[ANN_PY,CODE/'scripts/ann/run_quality.py',
                    '--data-dir',ORIGINAL/'data','--experiments',experiment,'--datasets',dataset,
                    '--seeds',seed,'--budget-start-tables',tables,'--budget-start-depth',depth,
                    '--budget-recursions',0,'--ks','1,10,50,100','--max-query',0,
                    '--prediction-k',100,'--quantization-scale',256,'--routing-dim',128,
                    '--routing-map-variants','vanilla,random,pca','--pca-source','learn',
                    '--pca-fit-rows',0,'--batch-rows',8192,
                    '--output-dir','{output}','--predictions-dir','{output}/predictions'],expected,32)
    assert len(jobs) == 138 and len({j['id'] for j in jobs}) == 138
    return jobs

def environment(threads=256):
    env = os.environ.copy()
    env.update(PYTHONPATH=str(CODE/'python'), PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', PYTHONNOUSERSITE='1', RAYON_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS='32', OMP_NUM_THREADS='32', MKL_NUM_THREADS='32')
    return env

def provenance():
    commit=subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip()
    assert not subprocess.check_output(['git','-C',str(CODE),'status','--porcelain','--untracked-files=no'])
    probe=json.loads(subprocess.check_output([str(PY),'-c',
        'import json; import zkrpf_plonky2._native as n; print(json.dumps(dict(zero_knowledge=n.zero_knowledge_enabled(),module=n.__file__)))'],env=environment(),text=True))
    assert probe['zero_knowledge'] is True and Path(probe['module']).resolve() == NATIVE.resolve()
    return dict(base_commit=BASE_COMMIT, experiment_commit=commit, native_sha256=digest(NATIVE),
                runner_sha256=digest(Path(__file__)), zero_knowledge=True, native_module=probe['module'],
                cpu_affinity=list(range(256)), total_rayon_budget=256, ann_blas_threads=32)

def prepare():
    jobs=queue()
    p=provenance()
    fingerprint=hashlib.sha256(json.dumps(dict(provenance=p,jobs=jobs),sort_keys=True).encode()).hexdigest()
    path=ROOT/'manifest.json'
    if path.exists():
        manifest=json.loads(path.read_text())
        # Keep the original run identifier when only the orchestration script
        # changes. Preserve both script hashes; proof binary/commands must match.
        old=dict(manifest['provenance'])
        new=dict(p)
        old_runner=old.pop('runner_sha256')
        new_runner=new.pop('runner_sha256')
        assert old==new and manifest['jobs']==jobs, 'Source/binary/queue changed; use a new run directory'
        if old_runner!=new_runner:
            manifest.setdefault('runner_revisions',[]).append(dict(time=now(),old_sha256=old_runner,
                new_sha256=new_runner,reason='Orchestration-only update; proof binary and job commands unchanged'))
            manifest['provenance']=p
            write_json(path,manifest)
        return manifest
    datasets=[]
    import struct
    for path in sorted((ORIGINAL/'data').glob('*/*vecs')):
        with path.open('rb') as f:
            dimension=struct.unpack('<i',f.read(4))[0]
        datasets.append(dict(path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,
                             dimension=dimension,records=path.stat().st_size//(4*(dimension+1))))
    manifest=dict(created_at=now(),fingerprint=fingerprint,provenance=p,jobs=jobs,datasets=datasets,
        total_jobs=len(jobs),
        resource_policy=dict(max_case_rss_gib=800,min_available_memory_gib=64,min_free_disk_gib=10),
        method='Per-proof benchmarks: direct 8 repeats, batch B=1/2/4/8 with 8 requests, '
        'parallel W=1/2/4/8 with 64 requests.')
    write_json(ROOT/'manifest.json',manifest)
    return manifest

def validate(job,output):
    path=output/('requests.csv' if job['family']=='server' else 'raw.csv')
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==job['expected_rows'], (len(rows),job['expected_rows'])
    assert (output/('aggregate.csv' if job['family']=='server' else 'summary.csv')).stat().st_size>0
    if job['family']!='ann':
        assert all(r.get('verified','').lower()=='true' for r in rows)
        assert all(r.get('zero_knowledge','').lower()=='true' for r in rows)
    else:
        assert all(int(r['query_count'])>0 and int(r['base_count'])==1000000 for r in rows)
        assert all(int(r['bucket_count_mismatch'])==0 for r in rows)
    return {p.name:digest(p) for p in output.glob('*.csv')}

def resources(pgid):
    rss=0
    for line in subprocess.check_output(['ps','-eo','pgid=,rss='],text=True).splitlines():
        group,size=line.split()
        if int(group)==pgid:
            rss+=int(size)*1024
    mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
    return rss,mem['MemAvailable'],shutil.disk_usage(ROOT).free

def kill_group(process):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:
            os.killpg(process.pid,sig)
        except ProcessLookupError:
            return
        if sig==signal.SIGTERM:
            time.sleep(2)
    process.wait()

def request_stop(signum,frame):
    global stop
    stop=True

def run():
    lock=(ROOT/'runner.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,request_stop)
    os.sched_setaffinity(0,range(256))
    manifest=prepare()
    fingerprint=manifest['fingerprint']
    done=[]
    failed=[]
    write_json(ROOT/'pid.json',dict(pid=os.getpid(),started_at=now()))
    emit('queue_start',jobs=len(manifest['jobs']),fingerprint=fingerprint)
    for job in manifest['jobs']:
        if stop:
            break
        assert provenance()==manifest['provenance'], 'Source or native binary changed during run'
        folder=ROOT/'results'/job['id']
        marker=folder/'DONE.json'
        if marker.exists():
            saved=json.loads(marker.read_text())
            assert saved['fingerprint']==fingerprint
            output=Path(saved['output'])
            assert validate(job,output)==saved['csv_sha256']
            done.append(job['id'])
            continue
        attempt=1
        while (folder/f'attempt-{attempt}').exists():
            attempt+=1
        output=folder/f'attempt-{attempt}'
        output.mkdir(parents=True)
        argv=[s.replace('{output}',str(output)) for s in job['argv']]
        write_json(output/'RUN.json',dict(job=job,argv=argv,fingerprint=fingerprint,zero_knowledge=True))
        emit('case_start',id=job['id'],attempt=attempt,output=str(output))
        start=time.monotonic()
        reason=None
        with (output/'run.log').open('w') as log:
            process=subprocess.Popen(argv,cwd=CODE,env=environment(job['rayon_threads']),
                                     stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while process.poll() is None:
                    rss,available,free=resources(process.pid)
                    elapsed=time.monotonic()-start
                    write_json(ROOT/'status.json',dict(state='running',time=now(),total=len(manifest['jobs']),
                        completed=len(done),failed=failed,active=job['id'],attempt=attempt,child_pid=process.pid,
                        elapsed_seconds=elapsed,case_rss_gib=rss/2**30,available_memory_gib=available/2**30,
                        free_disk_gib=free/2**30,output=str(output)))
                    if stop: reason='interrupted'
                    elif rss>800*2**30 or available<64*2**30: reason='memory_limit'
                    elif free<10*2**30: reason='disk_limit'
                    elif elapsed>job['timeout_seconds']: reason='timeout'
                    if reason:
                        kill_group(process)
                        break
                    time.sleep(5)
            except BaseException:
                kill_group(process)
                raise
        result=dict(id=job['id'],attempt=attempt,returncode=process.returncode,reason=reason,
                    elapsed_seconds=time.monotonic()-start,time=now(),output=str(output),fingerprint=fingerprint)
        if process.returncode==0 and reason is None:
            try:
                result['csv_sha256']=validate(job,output)
                write_json(marker,result)
                done.append(job['id'])
                emit('case_complete',**result)
                continue
            except Exception as exc:
                result['reason']='validation: '+repr(exc)
        failed.append(job['id'])
        write_json(output/'FAILED.json',result)
        emit('case_failed',**result)
    state='stopped' if stop else ('complete_with_failures' if failed else 'complete')
    write_json(ROOT/'status.json',dict(state=state,time=now(),total=len(manifest['jobs']),
        completed=len(done),failed=failed,active=None))
    emit('queue_end',state=state,completed=len(done),failed=failed)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.prepare_only:
        print(json.dumps(prepare(),indent=2))
    else:
        try:
            run()
        except Exception as exc:
            emit('queue_error',error=repr(exc))
            write_json(ROOT/'status.json',dict(state='error',time=now(),error=repr(exc)))
            raise
