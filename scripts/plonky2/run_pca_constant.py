#!/usr/bin/env python3
"""Fixed-model P1 evaluation; one chunk size per fresh process, ZK on."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import struct
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
BIN=ROOT/'target/release/examples/pca_constant_bench'
BENCH_ENV=dict(os.environ,RAYON_NUM_THREADS='256',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def prepare(run,cache):
    import numpy as np
    run.mkdir(parents=True,exist_ok=True)
    m=np.load(cache/'gist_pca_model.npz');w=m['w'];mu=m['mean']
    x=np.load(cache/'gist_base.npy',mmap_mode='r')[:2048]
    fixture=run/'fixture.bin'
    with fixture.open('wb') as f:
        f.write(struct.pack('<QQQQ',0x5649535441503143,len(x),x.shape[1],w.shape[0]))
        for a in [mu,w,x]:f.write(np.asarray(a,dtype='<i8').tobytes())
    manifest=dict(created=now(),fixture_sha256=sha(fixture),model_sha256=sha(cache/'gist_pca_model.npz'),
        ann_input_manifest_sha256=sha(cache/'manifest.json'),raw_dim=x.shape[1],reduced_dim=w.shape[0],
        records=len(x),matrix_zero_fraction=float(np.mean(w==0)),matrix_unique_coefficients=len(np.unique(w)),
        encoding='same encoded GIST base and PCA model as integer RQ1',
        fixed='constant W and mean; native precomputed C_map fixed in circuit; unchanged centered dot products',
        generic='proof1_pca_bound_gadget with W/mean witness targets and model hash in circuit')
    dump(run/'inputs.json',manifest)
    print(json.dumps(manifest,indent=2),flush=True)


def check_csv(path,mode,n,reps):
    rows=list(csv.DictReader(path.open()))
    assert len(rows)==reps
    assert [int(r['iteration']) for r in rows]==list(range(reps))
    for r in rows:
        assert r['mode']==mode and int(r['chunk'])==n
        assert r['zero_knowledge']=='true' and r['verified']=='true'
        assert int(r['raw_dim'])==960 and int(r['reduced_dim'])==128
    for key in ['logical_gates','degree_bits','public_inputs','model_commitment','vk_digest']:
        assert len({r[key] for r in rows})==1,(key,'changed across chunks')
    return rows


def compare(run,n,reps,folder='results'):
    a=check_csv(run/folder/f'generic-N{n}.csv','generic',n,reps)
    b=check_csv(run/folder/f'fixed-N{n}.csv','fixed',n,reps)
    for x,y in zip(a,b):
        for key in ['chunk_commitment','model_commitment','product','public_digest','public_inputs']:
            assert x[key]==y[key],(n,key)
    def summary(rows):
        result={key:int(rows[0][key]) for key in ['logical_gates','degree_bits','public_inputs']}
        for key in ['prep_ms','synthesis_ms','build_ms','prove_ms','compress_ms','verify_ms','wall_ms','proof_bytes']:
            values=[float(r[key]) for r in rows]
            result[key]=dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else 0)
        result['peak_rss_gib']=max(int(r['peak_rss_kb']) for r in rows)/1048576
        result['vk_digest']=rows[0]['vk_digest']
        return result
    sa,sb=summary(a),summary(b)
    return dict(chunk=n,repetitions=reps,public_inputs_identical=True,generic=sa,fixed=sb,
        prove_ratio=sb['prove_ms']['mean']/sa['prove_ms']['mean'],
        peak_rss_ratio=sb['peak_rss_gib']/sa['peak_rss_gib'])


def run_one(run,mode,n,reps,folder='results'):
    directory=run/folder;directory.mkdir(exist_ok=True)
    name=f'{mode}-N{n}';out=directory/(name+'.csv')
    log=directory/(name+'.log')
    # Keep interrupted samples for audit; resume only skips fully validated jobs.
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for existing in [out,log,directory/(name+'-telemetry.jsonl')]:
        if existing.exists():existing.rename(existing.with_name(existing.name+'.incomplete-'+stamp))
    command=['taskset','-c','0-255',str(BIN),str(run/'fixture.bin'),mode,str(n),str(reps),str(out)]
    with log.open('w') as handle, (directory/(name+'-telemetry.jsonl')).open('w') as telemetry:
        handle.write('START '+now()+' '+repr(command)+'\n');handle.flush()
        process=subprocess.Popen(command,env=BENCH_ENV,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.monotonic()
        try:
            while process.poll() is None:
                info=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
                available=int(info['MemAvailable'].split()[0])/1048576
                proc=Path(f'/proc/{process.pid}/status')
                rss=0
                try:
                    status=dict(line.split(':',1) for line in proc.read_text().splitlines())
                    rss=int(status.get('VmRSS','0').split()[0])/1048576
                except FileNotFoundError:pass
                telemetry.write(json.dumps(dict(time=now(),pid=process.pid,rss_gib=rss,available_gib=available))+'\n');telemetry.flush()
                if rss>700 or available<64 or time.monotonic()-started>4*3600:
                    raise RuntimeError('resource/time guard')
                time.sleep(2)
            assert process.returncode==0,(name,process.returncode)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise
    rows=check_csv(out,mode,n,reps)
    dump(directory/(name+'.done.json'),dict(completed=now(),sha256=sha(out),proofs=len(rows),wall_s=time.monotonic()-started))


def suite(run):
    assert (run/'preflight.json').exists()
    preflight=json.loads((run/'preflight.json').read_text())
    assert preflight['mode']=='fixed' and preflight['verified']
    binary_hash=sha(BIN);fixture_hash=sha(run/'fixture.bin')
    identity=dict(binary_sha256=binary_hash,fixture_sha256=fixture_hash,
                  commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                  modes=['fixed'],chunks=[8,16,32,64,128,256],repetitions=8)
    plan=[('fixed',n) for n in identity['chunks']]
    state=dict(started=now(),phase='running',total=len(plan),proofs_per_job=8,completed=[],failed=[],active=None,**identity)
    previous=run/'identity.json'
    if previous.exists():assert json.loads(previous.read_text())==identity,'changed experiment identity'
    else:dump(previous,identity)
    dump(run/'status.json',state)
    try:
        for mode,n in plan:
            name=f'{mode}-N{n}';state['active']=name;dump(run/'status.json',state)
            done=run/'results'/(name+'.done.json');csvpath=run/'results'/(name+'.csv')
            if done.exists():
                assert sha(csvpath)==json.loads(done.read_text())['sha256'];check_csv(csvpath,mode,n,8)
            else:run_one(run,mode,n,8)
            state['completed'].append(name)
            summary=[]
            for size in [8,16,32,64,128,256]:
                if (run/'results'/f'fixed-N{size}.done.json').exists():
                    rows=check_csv(run/'results'/f'fixed-N{size}.csv','fixed',size,8)
                    result=dict(chunk=size,mode='fixed',repetitions=8)
                    for key in ['logical_gates','degree_bits','public_inputs']:
                        result[key]=int(rows[0][key])
                    for key in ['prep_ms','synthesis_ms','build_ms','prove_ms','compress_ms','verify_ms','wall_ms','proof_bytes']:
                        values=[float(r[key]) for r in rows]
                        result[key]=dict(mean=statistics.mean(values),sd=statistics.stdev(values))
                    result['peak_rss_gib']=max(int(r['peak_rss_kb']) for r in rows)/1048576
                    summary.append(result)
            dump(run/'summary.json',summary)
            state['updated']=now();dump(run/'status.json',state)
        state['phase']='complete';state['active']=None;state['finished']=now();dump(run/'status.json',state)
    except BaseException as exc:
        state['phase']='failed';state['failed'].append(dict(job=state['active'],error=repr(exc)));dump(run/'status.json',state);raise
    print(json.dumps(state,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','preflight','run']);p.add_argument('run',type=Path)
    p.add_argument('--cache',type=Path,default=Path('/home/zipengqiu/vista-runs/ann-integer-20261120/cache'))
    args=p.parse_args();run=args.run.resolve()
    if args.action=='prepare':prepare(run,args.cache)
    elif args.action=='preflight':
        run_one(run,'fixed',8,1,'preflight')
        rows=check_csv(run/'preflight'/'fixed-N8.csv','fixed',8,1)
        result=dict(mode='fixed',verified=True,completed=now(),sample=rows[0])
        dump(run/'preflight.json',result);print(json.dumps(result,indent=2))
    else:suite(run)
