# VISTA paper experiments

## Build on Linux

Install Git, [uv](https://docs.astral.sh/uv/), [rustup](https://rustup.rs/), a C linker, GNU time and `taskset`. Run the commands below from the repository root in the same shell.

```sh
git clone https://github.com/TabibitoQZP/zkRPF.git
cd zkRPF
uv sync --frozen --python 3.12
. .venv/bin/activate
export CARGO_TARGET_DIR="$PWD/target"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
maturin develop --locked --release -m rust_plonky2/Cargo.toml --features python
cargo build --locked --release --manifest-path rust_plonky2/Cargo.toml --examples
```

## Quick check

```sh
RAYON_NUM_THREADS=4 python scripts/e2e/run_audit.py smoke results/audit
```

This creates a 225-record fixture, proves P1–P4, verifies the serialized certificates in a separate process, and checks both answers against plaintext search. See `results/audit/smoke/result.json`.

## RQ1 — Retrieval quality and single-core timing

```sh
python scripts/download_datasets.py --datasets sift,gist
python scripts/ann/integer_quality.py prepare --data data --cache results/integer/cache
python scripts/ann/run_integer_suite.py results/integer
python scripts/ann/run_quality.py --data-dir data --output-dir results/float-quality \
    --predictions-dir results/float-quality/predictions

cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python scripts/ann/ann_timing_int32.py results/int32-time results/integer
python scripts/ann/float_timing.py prepare --data data --out results/float-time --quality results/float-quality/raw.csv
taskset -c "$cpu" python scripts/ann/float_timing.py run --data data --out results/float-time \
    --quality results/float-quality/raw.csv
```

Integer recall and hit rates are in `results/integer/cases/*/result.json`. Floating-point quality is in `results/float-quality/summary.csv`. Each timing directory contains `summary.json` and per-query CSV files.

## RQ2–RQ4 — Construction, queries and PCA

```sh
python scripts/plonky2/paper_sweep.py raw
python scripts/plonky2/paper_sweep.py pca
python scripts/plonky2/paper_sweep.py workers
python scripts/plonky2/run_pca_folded.py results/integer/cache \
    "$CARGO_TARGET_DIR/release/examples/pca_constant_bench" results/folded --chunk 8192 --reps 8
```

`raw` runs P1–P4 at the SIFT and GIST dimensions. `pca` runs explicit-projection P1 and PCA P2/P3. `workers` runs the matched 1/2/4/8-worker trials. Use `--list` and `--case ID` to select one configuration. The sweeps and folded P1 default to the paper's 256-thread budget. Pass `--threads N` for a smaller machine. The largest proof cases need over 100 GiB of RAM. Per-case CSV files are under `results/proofs/`, and folded P1 writes `results/folded/raw.csv` and `summary.json`.

## Full SIFT1M certificate

Start from the integer cache prepared above. To run only the required SIFT quality configuration and the full audit:

```sh
python scripts/ann/integer_quality.py run --cache results/integer/cache --variant sift --seed 0 --shape 0 \
    --out results/integer/cases/sift-seed0-shape0
RAYON_NUM_THREADS=256 python scripts/e2e/run_audit.py full results/audit --rq1 results/integer
```

The run covers all 1,000,000 records and the first ten queries. Resume an interrupted run with the same command. See `results/audit/full/result.json` for counts and timings and `results/audit/full/verifier/accepted.json` for the certified answers.
