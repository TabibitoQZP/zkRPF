#!/usr/bin/env python3
"""Evaluate a PCA-routing RPF variant on GIST.

This is an exploratory script. The RPF is built and queried in a public PCA
routing space, while exact reranking still uses the original GIST vectors.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rpf_grid as rpf  # noqa: E402


def iter_fvec_batches(
    path: Path,
    max_rows: int | None,
    batch_rows: int,
) -> tuple[int, int, object]:
    rows, dim = rpf.vector_file_shape(path)
    used_rows = min(rows, max_rows) if max_rows is not None else rows
    mmap = np.memmap(path, dtype=np.float32, mode="r", shape=(used_rows, dim + 1))

    def batches():
        for start in range(0, used_rows, batch_rows):
            end = min(start + batch_rows, used_rows)
            yield np.asarray(mmap[start:end, 1:], dtype=np.float32)

    return used_rows, dim, batches()


def pca_source_path(data_dir: Path, source: str) -> Path:
    if source == "learn":
        path = data_dir / "gist" / "gist_learn.fvecs"
    elif source == "base":
        path = data_dir / "gist" / "gist_base.fvecs"
    else:
        raise ValueError(f"unknown PCA source: {source}")
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def fit_pca(
    path: Path,
    components: int,
    max_rows: int | None,
    batch_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    rows, dim, batches = iter_fvec_batches(path, max_rows, batch_rows)
    if components <= 0 or components > dim:
        raise ValueError(f"PCA components must be in [1,{dim}]")

    total = np.zeros(dim, dtype=np.float64)
    seen = 0
    for batch in batches:
        total += batch.astype(np.float64, copy=False).sum(axis=0)
        seen += batch.shape[0]
    if seen == 0:
        raise ValueError("PCA fit source is empty")
    mean = total / float(seen)

    cov = np.zeros((dim, dim), dtype=np.float64)
    _, _, batches = iter_fvec_batches(path, max_rows, batch_rows)
    for batch in batches:
        centered = batch.astype(np.float64, copy=False) - mean
        cov += centered.T @ centered
    cov /= float(max(1, seen - 1))

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    selected = eigvecs[:, :components].T.astype(np.float32, copy=False)
    total_var = float(eigvals.sum())
    explained = (
        np.cumsum(eigvals[:components]) / total_var
        if total_var > 0.0
        else np.zeros(components, dtype=np.float64)
    )
    return mean.astype(np.float32), selected, explained, rows


def transform_features(
    data: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
    batch_rows: int,
) -> np.ndarray:
    out = np.empty((data.shape[0], components.shape[0]), dtype=np.float32)
    comp_t = components.T.astype(np.float32, copy=False)
    mean = mean.astype(np.float32, copy=False)
    for start in range(0, data.shape[0], batch_rows):
        end = min(start + batch_rows, data.shape[0])
        out[start:end] = (data[start:end].astype(np.float32, copy=False) - mean) @ comp_t
    return out


def evaluate_with_routing(
    index: rpf.RPFIndex,
    routing_queries: np.ndarray,
    distance_base: np.ndarray,
    distance_queries: np.ndarray,
    groundtruth: np.ndarray,
    ks: list[int],
    prediction_k: int,
) -> tuple[dict[str, float], np.ndarray]:
    max_k = max(ks)
    rank_k = max(max_k, prediction_k)
    recall = {k: 0.0 for k in ks}
    hit = {k: 0.0 for k in ks}
    candidate_counts = []
    predictions = np.full((routing_queries.shape[0], prediction_k), -1, dtype=np.int32)

    for q_idx, routing_query in enumerate(routing_queries):
        candidates = index.candidates(routing_query)
        candidate_counts.append(int(candidates.size))
        top = rpf.exact_topk(
            distance_base,
            distance_queries[q_idx],
            candidates,
            rank_k,
        )
        copy_count = min(prediction_k, top.size)
        if copy_count:
            predictions[q_idx, :copy_count] = top[:copy_count]
        top_sets = {k: set(map(int, top[:k])) for k in ks}
        for k in ks:
            gt_k = set(map(int, groundtruth[q_idx, :k]))
            recall[k] += len(top_sets[k] & gt_k) / float(k)
            hit[k] += float(int(groundtruth[q_idx, 0]) in top_sets[k])

    count = float(routing_queries.shape[0])
    metrics: dict[str, float] = {
        "avg_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
        "median_candidates": float(np.median(candidate_counts)) if candidate_counts else 0.0,
        "min_candidates": float(np.min(candidate_counts)) if candidate_counts else 0.0,
        "max_candidates": float(np.max(candidate_counts)) if candidate_counts else 0.0,
    }
    for k in ks:
        metrics[f"recall@{k}"] = recall[k] / count if count else 0.0
        metrics[f"hit@{k}"] = hit[k] / count if count else 0.0
    return metrics, predictions


def prediction_path(
    root: Path,
    pca_dim: int,
    tables: int,
    depth: int,
    seed: int,
    query_count: int,
    prediction_k: int,
) -> Path:
    name = (
        f"gist_pca{pca_dim}_L{tables}_h{depth}_seed{seed}_"
        f"q{query_count}_top{prediction_k}.npy"
    )
    return root / "gist" / name


def result_fieldnames(ks: list[int]) -> list[str]:
    fields = [
        "dataset",
        "base_count",
        "padded_count",
        "query_count",
        "original_dim",
        "routing_dim",
        "pca_source",
        "pca_fit_rows",
        "pca_fit_s",
        "pca_transform_s",
        "pca_explained_variance",
        "budget_step",
        "tables",
        "depth",
        "bucket_capacity",
        "candidate_budget",
        "buckets_per_table",
        "total_buckets",
        "avg_bucket_size",
        "build_s",
        "query_s",
        "avg_candidates",
        "median_candidates",
        "min_candidates",
        "max_candidates",
        "prediction_k",
        "prediction_path",
    ]
    for k in ks:
        fields.extend([f"recall@{k}", f"hit@{k}"])
    return fields


def write_row(
    writer: csv.DictWriter,
    stdout_writer: csv.DictWriter,
    out,
    row: dict[str, object],
) -> None:
    writer.writerow(row)
    out.flush()
    stdout_writer.writerow(row)
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PCA-routing RPF on GIST.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pca-dims", default="128")
    parser.add_argument("--pca-source", choices=["learn", "base"], default="learn")
    parser.add_argument("--pca-fit-rows", type=int, default=0, help="0 means all source rows.")
    parser.add_argument("--batch-rows", type=int, default=8192)
    parser.add_argument("--budget-start-tables", type=int, default=8)
    parser.add_argument("--budget-start-depth", type=int, default=10)
    parser.add_argument("--budget-recursions", type=int, default=4)
    parser.add_argument("--ks", default="10,100")
    parser.add_argument("--max-query", type=int, default=0, help="0 means all queries.")
    parser.add_argument("--prediction-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/rpf_gist_pca_budget.csv")
    parser.add_argument("--predictions-dir", default="results/rpf_predictions_pca")
    args = parser.parse_args()

    if args.batch_rows <= 0:
        raise SystemExit("--batch-rows must be positive")
    if args.prediction_k <= 0:
        raise SystemExit("--prediction-k must be positive")

    data_dir = Path(args.data_dir)
    pca_dims = rpf.parse_int_list(args.pca_dims)
    if not pca_dims or min(pca_dims) <= 0:
        raise SystemExit("--pca-dims must contain positive integers")
    max_pca_dim = max(pca_dims)
    max_query = rpf.none_if_nonpositive(args.max_query)
    ks = rpf.parse_int_list(args.ks)
    if not ks or min(ks) <= 0:
        raise SystemExit("--ks must contain positive integers")

    base, queries, gt = rpf.load_dataset(data_dir, "gist", max_query)
    if gt.shape[1] < max(ks):
        raise ValueError(f"GIST groundtruth only has {gt.shape[1]} neighbors")

    pca_path = pca_source_path(data_dir, args.pca_source)
    fit_rows = rpf.none_if_nonpositive(args.pca_fit_rows)
    pca_start = time.perf_counter()
    mean, components, explained, actual_fit_rows = fit_pca(
        pca_path,
        max_pca_dim,
        fit_rows,
        args.batch_rows,
    )
    pca_fit_s = time.perf_counter() - pca_start

    transform_start = time.perf_counter()
    routing_base_full = transform_features(base, mean, components, args.batch_rows)
    routing_queries_full = transform_features(queries, mean, components, args.batch_rows)
    pca_transform_s = time.perf_counter() - transform_start

    configs = rpf.parameter_configs(
        [],
        [],
        args.budget_start_tables,
        args.budget_start_depth,
        args.budget_recursions,
    )
    padded_count = rpf.next_power_of_two(base.shape[0])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions_dir = Path(args.predictions_dir)

    with output.open("w", newline="") as out:
        fieldnames = result_fieldnames(ks)
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        stdout_writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        stdout_writer.writeheader()

        for pca_dim in pca_dims:
            routing_base = routing_base_full[:, :pca_dim]
            routing_queries = routing_queries_full[:, :pca_dim]
            explained_ratio = float(explained[pca_dim - 1])

            for tables, depth, budget_step in configs:
                build_start = time.perf_counter()
                index = rpf.build_float_index(
                    routing_base,
                    tables,
                    depth,
                    args.seed,
                    None,
                )
                build_s = time.perf_counter() - build_start

                query_start = time.perf_counter()
                metrics, predictions = evaluate_with_routing(
                    index,
                    routing_queries,
                    base,
                    queries,
                    gt,
                    ks,
                    args.prediction_k,
                )
                query_s = time.perf_counter() - query_start

                pred_path = prediction_path(
                    predictions_dir,
                    pca_dim,
                    tables,
                    depth,
                    args.seed,
                    queries.shape[0],
                    args.prediction_k,
                )
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(pred_path, predictions)

                buckets_per_table = 1 << depth
                bucket_capacity = padded_count // buckets_per_table
                candidate_budget = tables * bucket_capacity
                row = {
                    "dataset": "gist",
                    "base_count": base.shape[0],
                    "padded_count": padded_count,
                    "query_count": queries.shape[0],
                    "original_dim": base.shape[1],
                    "routing_dim": pca_dim,
                    "pca_source": args.pca_source,
                    "pca_fit_rows": actual_fit_rows,
                    "pca_fit_s": pca_fit_s,
                    "pca_transform_s": pca_transform_s,
                    "pca_explained_variance": explained_ratio,
                    "budget_step": budget_step,
                    "tables": tables,
                    "depth": depth,
                    "bucket_capacity": bucket_capacity,
                    "candidate_budget": candidate_budget,
                    "buckets_per_table": buckets_per_table,
                    "total_buckets": tables * buckets_per_table,
                    "avg_bucket_size": base.shape[0] / float(buckets_per_table),
                    "build_s": build_s,
                    "query_s": query_s,
                    **metrics,
                    "prediction_k": args.prediction_k,
                    "prediction_path": str(pred_path),
                }
                write_row(writer, stdout_writer, out, row)


if __name__ == "__main__":
    main()
