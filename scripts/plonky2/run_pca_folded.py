#!/usr/bin/env python3
"""Run folded PCA P1 on disjoint chunks of the encoded GIST RQ1 data."""
import argparse
import hashlib
import json
import os
import statistics
import struct
import subprocess
from pathlib import Path

import numpy as np

from run_pca_constant import ROOT, check_csv, dump, now


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(data)
        return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["cache", "binary", "run"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=256)
    args = parser.parse_args()
    chunk, reps = args.chunk, args.reps
    assert chunk > 0 and reps > 0 and args.threads > 0
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    raw = run / "raw.csv"
    if raw.exists():
        raise FileExistsError(raw)
    cache = args.cache
    manifest = json.loads((cache / "manifest.json").read_text())
    base = cache / "gist_base.npy"
    model = cache / "gist_pca_model.npz"
    model_sha = sha256(model)
    base_sha = sha256(base)
    assert model_sha == manifest["pca"]["model_sha256"]
    assert base_sha == manifest["files"][base.name]["encoded_sha256"]
    with np.load(model) as archive:
        mean, w = archive["mean"], archive["w"]
    x = np.load(base, mmap_mode="r")[:chunk * reps]
    assert x.shape == (chunk * reps, 960) and w.shape == (128, 960)
    known_z = np.load(cache / "gist_pca_base.npy", mmap_mode="r")
    boundary = [0, len(x)-1]
    assert np.array_equal((x[boundary].astype(np.int64) - mean) @ w.T, known_z[boundary])
    fixture = run / "fixture.bin"
    with fixture.open("wb") as out:
        out.write(struct.pack("<4Q", 0x5649535441503143, len(x), x.shape[1], len(w)))
        for a in [mean, w]:
            np.asarray(a, dtype="<i8").tofile(out)
        for offset in range(0, len(x), 1024):
            np.asarray(x[offset:offset+1024], dtype="<i8").tofile(out)
    cpus = sorted(os.sched_getaffinity(0))[:args.threads]
    assert len(cpus) == args.threads
    env = dict(os.environ, RAYON_NUM_THREADS=str(len(cpus)), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    binary = args.binary.resolve()
    dump(run / "inputs.json", dict(started=now(), chunk=chunk, repetitions=reps, records=len(x),
        base_sha256=base_sha, model_sha256=model_sha, fixture_sha256=sha256(fixture),
        commit=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
        binary_sha256=sha256(binary), cpus=cpus, workers=1, zero_knowledge=True))
    command = ["/usr/bin/time", "-v", "-o", str(run / "usage.txt"), "taskset", "-c",
               ",".join(map(str, cpus)), str(binary), str(fixture), "folded", str(chunk), str(reps), str(raw)]
    print(now(), "starting", chunk, "x", reps, flush=True)
    subprocess.run(command, env=env, check=True)
    rows = check_csv(raw, "folded", chunk, reps)
    assert len({r["chunk_commitment"] for r in rows}) == reps
    assert int(rows[0]["public_inputs"]) == 960 + 8
    summary = dict(completed=now(), repetitions=reps, chunk=chunk, zero_knowledge=True,
                   verified=len(rows), raw_sha256=sha256(raw),
                   peak_rss_gib=max(int(r["peak_rss_kb"]) for r in rows)/1048576)
    for name in ["logical_gates", "degree_bits", "public_inputs"]:
        summary[name] = int(rows[0][name])
    for name in ["prep_ms", "synthesis_ms", "build_ms", "prove_ms", "compress_ms", "verify_ms", "proof_bytes", "wall_ms"]:
        values = [float(r[name]) for r in rows]
        summary[name] = dict(mean=statistics.mean(values), sd=statistics.stdev(values) if reps > 1 else 0,
                             min=min(values), max=max(values))
    dump(run / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
