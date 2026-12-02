"""Hash-bound raw P1, serialized after the existing relations queue.

Build/test and benchmarks wait for the predecessor's successful completion and
hold its runner lock throughout, so a resumed predecessor cannot overlap.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import relations_base_runner as base

base.CODE = Path(__file__).resolve().parents[2]
base.NATIVE = base.CODE / 'python/zkrpf_plonky2/_native.cpython-312-x86_64-linux-gnu.so'
original_provenance = base.provenance
original_validate = base.validate


def queue():
    jobs = []
    for chunk in (8192, 1024, 2048, 4096):
        for dataset, dim in [('sift_raw', 128), ('gist_raw', 960)]:
            name = f'p1_hash_{dataset}_N{chunk}'
            argv = [base.PY, base.CODE/'scripts/plonky2/run_proof1_proof4_benchmark.py',
                    '--case-name', name, '--proof', 'proof1_vector', '--records', chunk,
                    '--dim', dim, '--repeats', 8, '--output-dir', '{output}']
            jobs.append(dict(id=name, family='direct', argv=list(map(str, argv)),
                             expected_rows=8, rayon_threads=256, timeout_seconds=14400,
                             records=chunk, dim=dim))
    return jobs


def provenance():
    p = original_provenance()
    p['p1_runner_sha256'] = base.digest(Path(__file__))
    return p


def prepare():
    jobs, p = queue(), provenance()
    fingerprint = hashlib.sha256(json.dumps(dict(jobs=jobs, provenance=p), sort_keys=True).encode()).hexdigest()
    path = base.ROOT/'manifest.json'
    if path.exists():
        m = json.loads(path.read_text())
        assert m['fingerprint'] == fingerprint, 'Source, binary or queue changed'
        return m
    m = dict(created_at=base.now(), fingerprint=fingerprint, provenance=p, jobs=jobs,
             total_jobs=len(jobs), total_proofs=64,
             method='Raw SIFT/GIST dimensions 128/960; chunks 1024/2048/4096/8192; '
                    '8 independent invocations each, ZK enabled, CPU affinity 0-255, 256 Rayon threads.',
             resource_policy=dict(max_case_rss_gib=800, min_available_memory_gib=64, min_free_disk_gib=10))
    base.write_json(path, m)
    return m


def validate(job, output):
    hashes = original_validate(job, output)
    with (output/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert sorted(int(r['repeat_idx']) for r in rows) == list(range(job['expected_rows']))
    assert all(int(r['records']) == job['records'] and int(r['dim']) == job['dim'] for r in rows)
    assert all(int(r['public_inputs']) == job['dim'] + 7 and float(r['owner_commit_ms']) > 0 for r in rows)
    return hashes


base.queue, base.provenance, base.prepare, base.validate = queue, provenance, prepare, validate


def wait_for_predecessor(parent):
    # A lock is stronger than a stale status file after machine suspension.
    while True:
        lock = (parent/'runner.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
        else:
            try:
                status = json.loads((parent/'status.json').read_text())
                if status['state'] == 'complete' and not status['failed'] and status['completed'] == status['total']:
                    return lock
            except (FileNotFoundError, ValueError, KeyError):
                pass
            lock.close()
        base.write_json(base.ROOT/'status.json', dict(state='waiting_for_predecessor', time=base.now(), predecessor=str(parent), total=8, completed=0))
        time.sleep(30)


def build_and_check():
    env = base.environment(16)
    env.update(CARGO_TARGET_DIR=str(base.CODE/'target'), PYO3_PYTHON=str(base.PY), RUSTC_BOOTSTRAP='1')
    cargo = '/home/zipengqiu/.cargo/bin/cargo'
    base.write_json(base.ROOT/'status.json', dict(state='building_and_testing', time=base.now()))
    logdir = base.ROOT/'validation'; logdir.mkdir(exist_ok=True)
    for name, args in [('tests', [cargo, 'test', '--locked', '--release', '--no-default-features', '--', '--test-threads=1']),
                       ('build', [cargo, 'build', '--locked', '--release', '--features', 'python'])]:
        with (logdir/(name+'.log')).open('w') as log:
            subprocess.run(args, cwd=base.CODE/'rust_plonky2', env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=7200)
    import shutil
    shutil.copyfile(base.CODE/'target/release/libzkrpf_plonky2.so', base.NATIVE)
    manifest = prepare()
    job = dict(queue()[0], records=4, dim=8, expected_rows=1)
    folder = logdir/'smoke'; folder.mkdir(exist_ok=True)
    argv = [s.replace('{output}', str(folder)) for s in job['argv']]
    for key, value in [('--records','4'),('--dim','8'),('--repeats','1')]:
        argv[argv.index(key)+1] = value
    with (folder/'run.log').open('w') as log:
        subprocess.run(argv, cwd=base.CODE, env=base.environment(256), stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    hashes = validate(job, folder)
    base.write_json(logdir/'PASS.json', dict(time=base.now(), passed=True, fingerprint=manifest['fingerprint'], csv_sha256=hashes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args()
    base.ROOT = args.run_dir; base.ROOT.mkdir(parents=True, exist_ok=True)
    launcher_lock = (base.ROOT/'launcher.lock').open('a')
    fcntl.flock(launcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base.write_json(base.ROOT/'submission.json', dict(submitted_at=base.now(), code=str(base.CODE),
                    commit=subprocess.check_output(['git','-C',str(base.CODE),'rev-parse','HEAD'],text=True).strip(),
                    predecessor=str(args.after), jobs=queue(), total_jobs=8, total_proofs=64))
    try:
        predecessor_lock = wait_for_predecessor(args.after)
        os.sched_setaffinity(0, range(256))
        assert not subprocess.check_output(['git','-C',str(base.CODE),'status','--porcelain','--untracked-files=no'])
        passed = base.ROOT/'validation/PASS.json'
        if passed.exists():
            assert json.loads(passed.read_text())['fingerprint'] == prepare()['fingerprint']
        else:
            build_and_check()
        base.run()
    except Exception as exc:
        base.write_json(base.ROOT/'status.json', dict(state='error', time=base.now(), error=repr(exc)))
        raise
