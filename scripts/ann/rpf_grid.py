#!/usr/bin/env python3
"""Grid-search random projection forest ANN parameters on TEXMEX datasets."""

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np


DATASET_FILES = {
    "sift": {
        "base": "sift_base.fvecs",
        "query": "sift_query.fvecs",
        "groundtruth": "sift_groundtruth.ivecs",
    },
    "gist": {
        "base": "gist_base.fvecs",
        "query": "gist_query.fvecs",
        "groundtruth": "gist_groundtruth.ivecs",
    },
}


@dataclass(frozen=True)
class Projection:
    dims: np.ndarray | None
    weights: np.ndarray
    threshold: float
    quantized: bool = False


@dataclass
class RPFTable:
    depth: int
    nodes: list[Projection | None]
    buckets: list[np.ndarray]


@dataclass
class RPFIndex:
    tables: list[RPFTable]

    def candidates(self, query: np.ndarray) -> np.ndarray:
        pieces = []
        for table in self.tables:
            leaf = route_query(table, query)
            bucket = table.buckets[leaf]
            if bucket.size:
                pieces.append(bucket)
        if not pieces:
            return np.empty(0, dtype=np.int32)
        return np.unique(np.concatenate(pieces).astype(np.int32, copy=False))


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def parse_str_list(value: str) -> list[str]:
    return [part.strip().lower() for part in value.split(",") if part.strip()]


def none_if_nonpositive(value: int | None) -> int | None:
    if value is None or value <= 0:
        return None
    return value


def next_power_of_two(value: int) -> int:
    if value <= 0:
        raise ValueError("value must be positive")
    return 1 << (value - 1).bit_length()


def vector_file_shape(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        dim = int(np.fromfile(handle, dtype=np.int32, count=1)[0])
    row_bytes = 4 * (dim + 1)
    size = path.stat().st_size
    if size % row_bytes != 0:
        raise ValueError(f"{path} has invalid fvecs/ivecs size for dim={dim}")
    return size // row_bytes, dim


def load_fvecs(path: Path, max_rows: int | None = None) -> np.ndarray:
    rows, dim = vector_file_shape(path)
    rows = min(rows, max_rows) if max_rows is not None else rows
    mmap = np.memmap(path, dtype=np.float32, mode="r", shape=(rows, dim + 1))
    return np.asarray(mmap[:, 1:], dtype=np.float32)


def load_ivecs(path: Path, max_rows: int | None = None) -> np.ndarray:
    rows, dim = vector_file_shape(path)
    rows = min(rows, max_rows) if max_rows is not None else rows
    mmap = np.memmap(path, dtype=np.int32, mode="r", shape=(rows, dim + 1))
    return np.asarray(mmap[:, 1:], dtype=np.int32)


def dataset_paths(data_dir: Path, dataset: str) -> dict[str, Path]:
    if dataset not in DATASET_FILES:
        raise ValueError(f"unknown dataset: {dataset}")
    root = data_dir / dataset
    paths = {name: root / filename for name, filename in DATASET_FILES[dataset].items()}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing dataset files; run scripts/download_datasets.py first: "
            + ", ".join(missing)
        )
    return paths


def projection_nnz_values(specs: list[str], dim: int) -> list[int | None]:
    values: list[int | None] = []
    for spec in specs:
        if spec == "dense":
            values.append(None)
        elif spec == "auto":
            values.append(max(1, int(math.ceil(math.sqrt(dim)))))
        else:
            value = int(spec)
            if value <= 0:
                raise ValueError("projection nnz must be positive, auto, or dense")
            values.append(min(value, dim))
    return values


def make_projection(
    rng: np.random.Generator,
    dim: int,
    nnz: int | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    if nnz is None or nnz >= dim:
        weights = rng.standard_normal(dim, dtype=np.float32)
        return None, weights

    dims = rng.choice(dim, size=nnz, replace=False).astype(np.int32)
    dims.sort()
    weights = rng.standard_normal(nnz, dtype=np.float32)
    return dims, weights


def quantize_weights(weights: np.ndarray, scale: int) -> np.ndarray:
    return np.rint(weights.astype(np.float64) * float(scale)).astype(np.int64)


def project_rows(
    base: np.ndarray,
    rows: np.ndarray,
    dims: np.ndarray | None,
    weights: np.ndarray,
    quantized: bool = False,
) -> np.ndarray:
    if rows.size == 0:
        return np.empty(0, dtype=np.int64 if quantized else np.float32)
    dtype = np.float64 if quantized else np.float32
    if dims is None:
        scores = np.asarray(base[rows], dtype=dtype) @ weights.astype(dtype, copy=False)
    else:
        selected = base[rows[:, None], dims[None, :]]
        scores = np.asarray(selected, dtype=dtype) @ weights.astype(dtype, copy=False)
    if quantized:
        return np.rint(scores).astype(np.int64)
    return np.asarray(scores, dtype=np.float32)


def project_query(query: np.ndarray, projection: Projection) -> float:
    if projection.dims is None:
        score = np.asarray(query, dtype=np.float64) @ projection.weights.astype(
            np.float64, copy=False
        )
    else:
        score = np.asarray(query[projection.dims], dtype=np.float64) @ projection.weights.astype(
            np.float64, copy=False
        )
    if projection.quantized:
        return float(np.rint(score))
    return float(score)


def heap_node(level: int, prefix: int) -> int:
    return (1 << level) - 1 + prefix


def subtree_leaf_range(depth: int, level: int, prefix: int) -> tuple[int, int]:
    span = 1 << (depth - level)
    start = prefix * span
    return start, start + span


def score_order(scores: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.lexsort((indices.astype(np.int64, copy=False), scores))


def split_by_count(
    indices: np.ndarray,
    scores: np.ndarray,
    left_count: int,
    quantized: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    if indices.size == 0:
        return indices, np.empty(0, dtype=np.int32), 0.0

    order = score_order(scores, indices)
    left_count = max(0, min(int(left_count), indices.size))
    left = indices[order[:left_count]]
    right = indices[order[left_count:]]

    if left_count == 0:
        boundary = scores[order[0]]
        return left, right, float(int(boundary) if quantized else boundary)
    if left_count == indices.size:
        boundary = scores[order[-1]]
        return left, right, float(int(boundary) if quantized else boundary)

    left_max = scores[order[left_count - 1]]
    right_min = scores[order[left_count]]
    if quantized:
        left_value = int(left_max)
        right_value = int(right_min)
        threshold = left_value + (right_value - left_value) // 2
        return left, right, float(threshold)

    if left_max == right_min:
        threshold = float(left_max)
    else:
        threshold = float((float(left_max) + float(right_min)) / 2.0)
    return left, right, threshold


def table_leaf_counts(table: RPFTable) -> np.ndarray:
    return np.asarray([bucket.size for bucket in table.buckets], dtype=np.int64)


def index_bucket_count_mismatch(reference: RPFIndex, candidate: RPFIndex) -> int:
    mismatch = 0
    for ref_table, cand_table in zip(reference.tables, candidate.tables):
        ref_counts = table_leaf_counts(ref_table)
        cand_counts = table_leaf_counts(cand_table)
        mismatch += int(np.abs(ref_counts - cand_counts).sum())
    return mismatch


def build_float_table(
    base: np.ndarray,
    depth: int,
    rng: np.random.Generator,
    projection_nnz: int | None,
) -> RPFTable:
    dim = base.shape[1]
    internal_nodes = (1 << depth) - 1
    leaf_count = 1 << depth
    nodes: list[Projection | None] = [None] * internal_nodes
    buckets = [np.empty(0, dtype=np.int32) for _ in range(leaf_count)]
    stack = [(0, 0, np.arange(base.shape[0], dtype=np.int32))]

    while stack:
        level, prefix, indices = stack.pop()
        if level == depth:
            buckets[prefix] = indices
            continue

        dims, weights = make_projection(rng, dim, projection_nnz)
        scores = project_rows(base, indices, dims, weights)
        left_count = indices.size // 2
        left, right, threshold = split_by_count(indices, scores, left_count)

        nodes[heap_node(level, prefix)] = Projection(dims=dims, weights=weights, threshold=threshold)
        stack.append((level + 1, (prefix << 1) | 1, right))
        stack.append((level + 1, prefix << 1, left))

    return RPFTable(depth=depth, nodes=nodes, buckets=buckets)


def build_zk_aligned_table(
    base: np.ndarray,
    float_table: RPFTable,
    scale: int,
) -> RPFTable:
    depth = float_table.depth
    internal_nodes = (1 << depth) - 1
    leaf_count = 1 << depth
    target_counts = table_leaf_counts(float_table)
    nodes: list[Projection | None] = [None] * internal_nodes
    buckets = [np.empty(0, dtype=np.int32) for _ in range(leaf_count)]
    stack = [(0, 0, np.arange(base.shape[0], dtype=np.int32))]

    while stack:
        level, prefix, indices = stack.pop()
        if level == depth:
            buckets[prefix] = indices
            continue

        node_idx = heap_node(level, prefix)
        float_projection = float_table.nodes[node_idx]
        if float_projection is None:
            raise ValueError(f"missing float projection at node {node_idx}")

        weights = quantize_weights(float_projection.weights, scale)
        scores = project_rows(
            base,
            indices,
            float_projection.dims,
            weights,
            quantized=True,
        )
        left_start, left_end = subtree_leaf_range(depth, level + 1, prefix << 1)
        left_count = int(target_counts[left_start:left_end].sum())
        left, right, threshold = split_by_count(
            indices,
            scores,
            left_count,
            quantized=True,
        )

        nodes[node_idx] = Projection(
            dims=float_projection.dims,
            weights=weights,
            threshold=threshold,
            quantized=True,
        )
        stack.append((level + 1, (prefix << 1) | 1, right))
        stack.append((level + 1, prefix << 1, left))

    return RPFTable(depth=depth, nodes=nodes, buckets=buckets)


def build_float_index(
    base: np.ndarray,
    tables: int,
    depth: int,
    seed: int,
    projection_nnz: int | None,
) -> RPFIndex:
    rng = np.random.default_rng(seed)
    return RPFIndex(
        tables=[build_float_table(base, depth, rng, projection_nnz) for _ in range(tables)]
    )


def build_zk_aligned_index(
    base: np.ndarray,
    float_index: RPFIndex,
    scale: int,
) -> RPFIndex:
    return RPFIndex(
        tables=[build_zk_aligned_table(base, table, scale) for table in float_index.tables]
    )


def route_query(table: RPFTable, query: np.ndarray) -> int:
    prefix = 0
    for level in range(table.depth):
        node = table.nodes[heap_node(level, prefix)]
        if node is None:
            prefix <<= 1
            continue
        goes_right = project_query(query, node) >= node.threshold
        prefix = (prefix << 1) | int(goes_right)
    return prefix


def exact_topk(base: np.ndarray, query: np.ndarray, candidates: np.ndarray, k: int, *, return_distances=False):
    if candidates.size == 0:
        ids = np.empty(0, dtype=np.int32)
        return (ids, np.empty(0, dtype=np.float32)) if return_distances else ids
    vectors = np.asarray(base[candidates], dtype=np.float32)
    diff = vectors - query
    distances = np.einsum("ij,ij->i", diff, diff, optimize=True)
    take = min(k, candidates.size)
    if take == candidates.size:
        order = np.argsort(distances, kind="stable")
    else:
        rough = np.argpartition(distances, take - 1)[:take]
        order = rough[np.argsort(distances[rough], kind="stable")]
    selected = order[:take]
    ids = candidates[selected]
    return (ids, distances[selected]) if return_distances else ids


def evaluate(
    index: RPFIndex,
    base: np.ndarray,
    queries: np.ndarray,
    groundtruth: np.ndarray,
    ks: list[int],
    prediction_k: int,
) -> tuple[dict[str, float], np.ndarray]:
    max_k = max(ks)
    rank_k = max(max_k, prediction_k)
    recall = {k: 0.0 for k in ks}
    hit = {k: 0.0 for k in ks}
    candidate_counts = []
    predictions = np.full((queries.shape[0], prediction_k), -1, dtype=np.int32)

    for q_idx, query in enumerate(queries):
        candidates = index.candidates(query)
        candidate_counts.append(int(candidates.size))
        top = exact_topk(base, query, candidates, rank_k)
        copy_count = min(prediction_k, top.size)
        if copy_count:
            predictions[q_idx, :copy_count] = top[:copy_count]
        top_sets = {k: set(map(int, top[:k])) for k in ks}

        for k in ks:
            gt_k = set(map(int, groundtruth[q_idx, :k]))
            recall[k] += len(top_sets[k] & gt_k) / float(k)
            hit[k] += float(int(groundtruth[q_idx, 0]) in top_sets[k])

    count = float(queries.shape[0])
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


def prediction_output_path(
    predictions_dir: Path,
    dataset: str,
    version: str,
    quantization_scale: int | None,
    tables: int,
    depth: int,
    nnz: int | None,
    seed: int,
    query_count: int,
    prediction_k: int,
) -> Path:
    nnz_tag = "dense" if nnz is None else str(nnz)
    scale_tag = "none" if quantization_scale is None else str(quantization_scale)
    filename = (
        f"{dataset}_v{version}_qscale{scale_tag}_L{tables}_h{depth}_pn{nnz_tag}_"
        f"seed{seed}_q{query_count}_top{prediction_k}.npy"
    )
    return predictions_dir / dataset / filename


def load_dataset(
    data_dir: Path,
    dataset: str,
    max_query: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = dataset_paths(data_dir, dataset)
    base = load_fvecs(paths["base"])
    queries = load_fvecs(paths["query"], max_query)
    gt = load_ivecs(paths["groundtruth"], max_query)
    return base, queries, gt


def result_fieldnames(ks: list[int]) -> list[str]:
    fields = [
        "dataset",
        "base_count",
        "padded_count",
        "query_count",
        "dim",
        "projection_version",
        "quantization_scale",
        "budget_step",
        "tables",
        "depth",
        "bucket_capacity",
        "candidate_budget",
        "buckets_per_table",
        "total_buckets",
        "avg_bucket_size",
        "budget_utilization",
        "projection_nnz",
        "bucket_count_mismatch",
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


def validate_versions(versions: list[str]) -> list[str]:
    allowed = {"float", "zk"}
    invalid = sorted(set(versions) - allowed)
    if invalid:
        raise SystemExit(
            "--projection-versions may only contain float and/or zk; invalid: "
            + ",".join(invalid)
        )
    if not versions:
        raise SystemExit("--projection-versions must not be empty")
    return versions


def validate_scales(scales: list[int]) -> list[int]:
    if not scales or min(scales) <= 0:
        raise SystemExit("--quantization-scales must contain positive integers")
    return scales


def parameter_configs(
    tables_values: list[int],
    depth_values: list[int],
    budget_start_tables: int | None,
    budget_start_depth: int | None,
    budget_recursions: int | None,
) -> list[tuple[int, int, int | None]]:
    budget_args = [budget_start_tables, budget_start_depth, budget_recursions]
    if any(value is not None for value in budget_args):
        if any(value is None for value in budget_args):
            raise SystemExit(
                "--budget-start-tables, --budget-start-depth, and "
                "--budget-recursions must be provided together"
            )
        assert budget_start_tables is not None
        assert budget_start_depth is not None
        assert budget_recursions is not None
        if budget_start_tables <= 0:
            raise SystemExit("--budget-start-tables must be positive")
        if budget_start_depth < 0:
            raise SystemExit("--budget-start-depth must be nonnegative")
        if budget_recursions < 0:
            raise SystemExit("--budget-recursions must be nonnegative")
        return [
            (budget_start_tables * (1 << step), budget_start_depth + step, step)
            for step in range(budget_recursions + 1)
        ]

    return [
        (tables, depth, None)
        for tables, depth in product(tables_values, depth_values)
    ]


def write_result_row(
    writer: csv.DictWriter,
    stdout_writer: csv.DictWriter,
    out,
    predictions_dir: Path,
    dataset: str,
    base: np.ndarray,
    padded_count: int,
    queries: np.ndarray,
    gt: np.ndarray,
    index: RPFIndex,
    ks: list[int],
    prediction_k: int,
    version: str,
    quantization_scale: int | None,
    budget_step: int | None,
    tables: int,
    depth: int,
    nnz: int | None,
    seed: int,
    build_s: float,
    bucket_count_mismatch: int,
) -> None:
    query_start = time.perf_counter()
    metrics, predictions = evaluate(index, base, queries, gt, ks, prediction_k)
    query_s = time.perf_counter() - query_start
    prediction_path = prediction_output_path(
        predictions_dir,
        dataset,
        version,
        quantization_scale,
        tables,
        depth,
        nnz,
        seed,
        queries.shape[0],
        prediction_k,
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(prediction_path, predictions)

    buckets_per_table = 1 << depth
    if padded_count % buckets_per_table == 0:
        bucket_capacity = padded_count // buckets_per_table
    else:
        bucket_capacity = padded_count / float(buckets_per_table)
    candidate_budget = tables * bucket_capacity
    budget_utilization = (
        metrics["avg_candidates"] / candidate_budget if candidate_budget else 0.0
    )

    row = {
        "dataset": dataset,
        "base_count": base.shape[0],
        "padded_count": padded_count,
        "query_count": queries.shape[0],
        "dim": base.shape[1],
        "projection_version": version,
        "quantization_scale": "" if quantization_scale is None else quantization_scale,
        "budget_step": "" if budget_step is None else budget_step,
        "tables": tables,
        "depth": depth,
        "bucket_capacity": bucket_capacity,
        "candidate_budget": candidate_budget,
        "buckets_per_table": buckets_per_table,
        "total_buckets": tables * buckets_per_table,
        "avg_bucket_size": base.shape[0] / float(buckets_per_table),
        "budget_utilization": budget_utilization,
        "projection_nnz": "dense" if nnz is None else nnz,
        "bucket_count_mismatch": bucket_count_mismatch,
        "build_s": build_s,
        "query_s": query_s,
        **metrics,
        "prediction_k": prediction_k,
        "prediction_path": str(prediction_path),
    }
    writer.writerow(row)
    out.flush()
    stdout_writer.writerow(row)
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RPF hyperparameters on SIFT/GIST.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--datasets", default="sift,gist")
    parser.add_argument("--tables", default="8,16")
    parser.add_argument("--depths", default="13,14,15")
    parser.add_argument("--ks", default="10")
    parser.add_argument(
        "--projection-nnz",
        default="dense",
        help="Comma-separated projection sparsity: auto,dense,or integer nnz.",
    )
    parser.add_argument(
        "--projection-versions",
        default="float,zk",
        help="Comma-separated versions to evaluate: float,zk.",
    )
    parser.add_argument(
        "--quantization-scales",
        default="256",
        help="Comma-separated scales for zk-aligned projections.",
    )
    parser.add_argument(
        "--budget-start-tables",
        type=int,
        default=None,
        help="Initial L for fixed-budget sweep. Enables budget sweep when set.",
    )
    parser.add_argument(
        "--budget-start-depth",
        type=int,
        default=None,
        help="Initial H for fixed-budget sweep. Enables budget sweep when set.",
    )
    parser.add_argument(
        "--budget-recursions",
        type=int,
        default=None,
        help="Number of L*=2,H+=1 recursions after the initial point.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-query", type=int, default=1000, help="0 means all queries.")
    parser.add_argument("--output", default="results/rpf_grid.csv")
    parser.add_argument("--prediction-k", type=int, default=100)
    parser.add_argument("--predictions-dir", default="results/rpf_predictions")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    datasets = parse_str_list(args.datasets)
    tables_values = parse_int_list(args.tables)
    depth_values = parse_int_list(args.depths)
    ks = parse_int_list(args.ks)
    projection_specs = parse_str_list(args.projection_nnz)
    projection_versions = validate_versions(parse_str_list(args.projection_versions))
    quantization_scales = validate_scales(parse_int_list(args.quantization_scales))
    max_query = none_if_nonpositive(args.max_query)

    if not ks or min(ks) <= 0:
        raise SystemExit("--ks must contain positive integers")
    if args.prediction_k <= 0:
        raise SystemExit("--prediction-k must be positive")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions_dir = Path(args.predictions_dir)
    fieldnames = result_fieldnames(ks)
    configs = parameter_configs(
        tables_values,
        depth_values,
        args.budget_start_tables,
        args.budget_start_depth,
        args.budget_recursions,
    )

    with output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        stdout_writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        stdout_writer.writeheader()

        for dataset in datasets:
            base, queries, gt = load_dataset(data_dir, dataset, max_query)
            padded_count = next_power_of_two(base.shape[0])
            max_k = max(ks)
            if base.shape[0] < max_k:
                raise ValueError(
                    f"{dataset} base_count={base.shape[0]} "
                    f"is smaller than max(k)={max_k}"
                )
            if queries.shape[0] == 0:
                raise ValueError(f"{dataset} query set is empty")
            if gt.shape[1] < max_k:
                raise ValueError(f"{dataset} groundtruth only has {gt.shape[1]} neighbors")

            nnz_values = projection_nnz_values(projection_specs, base.shape[1])
            for (tables, depth, budget_step), nnz in product(configs, nnz_values):
                build_start = time.perf_counter()
                float_index = build_float_index(base, tables, depth, args.seed, nnz)
                float_build_s = time.perf_counter() - build_start

                if "float" in projection_versions:
                    write_result_row(
                        writer,
                        stdout_writer,
                        out,
                        predictions_dir,
                        dataset,
                        base,
                        padded_count,
                        queries,
                        gt,
                        float_index,
                        ks,
                        args.prediction_k,
                        "float",
                        None,
                        budget_step,
                        tables,
                        depth,
                        nnz,
                        args.seed,
                        float_build_s,
                        0,
                    )

                if "zk" in projection_versions:
                    for scale in quantization_scales:
                        build_start = time.perf_counter()
                        zk_index = build_zk_aligned_index(base, float_index, scale)
                        zk_build_s = time.perf_counter() - build_start
                        mismatch = index_bucket_count_mismatch(float_index, zk_index)
                        if mismatch != 0:
                            raise RuntimeError(
                                "zk-aligned bucket counts do not match float profile: "
                                f"dataset={dataset}, tables={tables}, depth={depth}, "
                                f"scale={scale}, mismatch={mismatch}"
                            )
                        write_result_row(
                            writer,
                            stdout_writer,
                            out,
                            predictions_dir,
                            dataset,
                            base,
                            padded_count,
                            queries,
                            gt,
                            zk_index,
                            ks,
                            args.prediction_k,
                            "zk",
                            scale,
                            budget_step,
                            tables,
                            depth,
                            nnz,
                            args.seed,
                            zk_build_s,
                            mismatch,
                        )


if __name__ == "__main__":
    main()
