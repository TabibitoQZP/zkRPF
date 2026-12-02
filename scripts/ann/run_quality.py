#!/usr/bin/env python3
"""Run Experiment 1 ANN quality evaluations with seed-level 95% CIs."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gist_pca_rpf as pca_eval  # noqa: E402
import rpf_grid as rpf  # noqa: E402


def ci95(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ANN quality for E1-A float/zk alignment and E1-B GIST "
            "routing-map ablations."
        )
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--experiments", default="e1a,e1b")
    parser.add_argument("--datasets", default="sift,gist", help="E1-A datasets.")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--budget-start-tables", type=int, default=8)
    parser.add_argument("--budget-start-depth", type=int, default=10)
    parser.add_argument("--budget-recursions", type=int, default=3)
    parser.add_argument("--ks", default="1,10,50,100")
    parser.add_argument("--max-query", type=int, default=0, help="0 means all queries.")
    parser.add_argument("--prediction-k", type=int, default=100)
    parser.add_argument("--quantization-scale", type=int, default=256)
    parser.add_argument("--routing-dim", type=int, default=128)
    parser.add_argument(
        "--routing-map-variants",
        default="vanilla,random,pca",
        help="E1-B variants for GIST: vanilla,random,pca.",
    )
    parser.add_argument("--pca-source", choices=["learn", "base"], default="learn")
    parser.add_argument("--pca-fit-rows", type=int, default=0, help="0 means all source rows.")
    parser.add_argument("--batch-rows", type=int, default=8192)
    parser.add_argument("--output-dir", default="results/ann_quality_e1")
    parser.add_argument("--predictions-dir", default="results/ann_quality_e1_predictions")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.budget_start_tables <= 0:
        raise SystemExit("--budget-start-tables must be positive")
    if args.budget_start_depth < 0:
        raise SystemExit("--budget-start-depth must be nonnegative")
    if args.budget_recursions < 0:
        raise SystemExit("--budget-recursions must be nonnegative")
    if args.quantization_scale <= 0:
        raise SystemExit("--quantization-scale must be positive")
    if args.routing_dim <= 0:
        raise SystemExit("--routing-dim must be positive")
    if args.prediction_k <= 0:
        raise SystemExit("--prediction-k must be positive")
    if args.batch_rows <= 0:
        raise SystemExit("--batch-rows must be positive")


def configs(args: argparse.Namespace) -> list[tuple[int, int, int]]:
    return [
        (
            step,
            args.budget_start_tables * (1 << step),
            args.budget_start_depth + step,
        )
        for step in range(args.budget_recursions + 1)
    ]


def metric_names(ks: list[int]) -> list[str]:
    names = ["avg_candidates", "median_candidates", "min_candidates", "max_candidates"]
    for k in ks:
        names.extend([f"recall@{k}", f"hit@{k}"])
    return names


RAW_FIELDS = [
    "experiment",
    "dataset",
    "variant",
    "routing_map",
    "routing_dim",
    "seed",
    "base_count",
    "padded_count",
    "query_count",
    "original_dim",
    "budget_step",
    "tables",
    "depth",
    "bucket_capacity",
    "candidate_budget",
    "projection_version",
    "quantization_scale",
    "bucket_count_mismatch",
    "pca_source",
    "pca_fit_rows",
    "pca_explained_variance",
    "build_s",
    "query_s",
    "prediction_k",
    "prediction_path",
]


SUMMARY_KEYS = [
    "experiment",
    "dataset",
    "variant",
    "routing_map",
    "routing_dim",
    "budget_step",
    "tables",
    "depth",
    "bucket_capacity",
    "candidate_budget",
    "projection_version",
    "quantization_scale",
]


def budget_fields(base_count: int, depth: int, tables: int) -> tuple[int, float, float]:
    padded_count = rpf.next_power_of_two(base_count)
    buckets_per_table = 1 << depth
    bucket_capacity = (
        padded_count // buckets_per_table
        if padded_count % buckets_per_table == 0
        else padded_count / float(buckets_per_table)
    )
    candidate_budget = tables * bucket_capacity
    return padded_count, bucket_capacity, candidate_budget


def prediction_path(
    root: Path,
    experiment: str,
    dataset: str,
    variant: str,
    seed: int,
    tables: int,
    depth: int,
    query_count: int,
    prediction_k: int,
) -> Path:
    name = (
        f"{dataset}_{experiment}_{variant}_seed{seed}_"
        f"L{tables}_h{depth}_q{query_count}_top{prediction_k}.npy"
    )
    return root / experiment / dataset / variant / name


def append_raw_row(
    rows: list[dict[str, object]],
    *,
    args: argparse.Namespace,
    ks: list[int],
    experiment: str,
    dataset: str,
    variant: str,
    routing_map: str,
    routing_dim: int,
    seed: int,
    base_count: int,
    query_count: int,
    original_dim: int,
    budget_step: int,
    tables: int,
    depth: int,
    projection_version: str,
    quantization_scale: int | None,
    bucket_count_mismatch: int,
    metrics: dict[str, float],
    predictions: np.ndarray,
    build_s: float,
    query_s: float,
    pca_source: str = "",
    pca_fit_rows: int | str = "",
    pca_explained_variance: float | str = "",
) -> None:
    padded_count, bucket_capacity, candidate_budget = budget_fields(base_count, depth, tables)
    pred_path = prediction_path(
        Path(args.predictions_dir),
        experiment,
        dataset,
        variant,
        seed,
        tables,
        depth,
        query_count,
        args.prediction_k,
    )
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pred_path, predictions)
    row: dict[str, object] = {
        "experiment": experiment,
        "dataset": dataset,
        "variant": variant,
        "routing_map": routing_map,
        "routing_dim": routing_dim,
        "seed": seed,
        "base_count": base_count,
        "padded_count": padded_count,
        "query_count": query_count,
        "original_dim": original_dim,
        "budget_step": budget_step,
        "tables": tables,
        "depth": depth,
        "bucket_capacity": bucket_capacity,
        "candidate_budget": candidate_budget,
        "projection_version": projection_version,
        "quantization_scale": "" if quantization_scale is None else quantization_scale,
        "bucket_count_mismatch": bucket_count_mismatch,
        "pca_source": pca_source,
        "pca_fit_rows": pca_fit_rows,
        "pca_explained_variance": pca_explained_variance,
        "build_s": build_s,
        "query_s": query_s,
        "prediction_k": args.prediction_k,
        "prediction_path": str(pred_path),
    }
    for name in metric_names(ks):
        row[name] = metrics.get(name, 0.0)
    rows.append(row)


def evaluate_plain_index(
    index: rpf.RPFIndex,
    base: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    ks: list[int],
    prediction_k: int,
) -> tuple[dict[str, float], np.ndarray, float]:
    start = time.perf_counter()
    metrics, predictions = rpf.evaluate(index, base, queries, gt, ks, prediction_k)
    return metrics, predictions, time.perf_counter() - start


def evaluate_routing_index(
    index: rpf.RPFIndex,
    routing_queries: np.ndarray,
    distance_base: np.ndarray,
    distance_queries: np.ndarray,
    gt: np.ndarray,
    ks: list[int],
    prediction_k: int,
) -> tuple[dict[str, float], np.ndarray, float]:
    start = time.perf_counter()
    metrics, predictions = pca_eval.evaluate_with_routing(
        index,
        routing_queries,
        distance_base,
        distance_queries,
        gt,
        ks,
        prediction_k,
    )
    return metrics, predictions, time.perf_counter() - start


def run_e1a(args: argparse.Namespace, rows: list[dict[str, object]]) -> None:
    data_dir = Path(args.data_dir)
    datasets = rpf.parse_str_list(args.datasets)
    seeds = rpf.parse_int_list(args.seeds)
    ks = rpf.parse_int_list(args.ks)
    max_query = rpf.none_if_nonpositive(args.max_query)

    for dataset in datasets:
        base, queries, gt = rpf.load_dataset(data_dir, dataset, max_query)
        if gt.shape[1] < max(ks):
            raise ValueError(f"{dataset} groundtruth only has {gt.shape[1]} neighbors")
        for budget_step, tables, depth in configs(args):
            for seed in seeds:
                build_start = time.perf_counter()
                float_index = rpf.build_float_index(base, tables, depth, seed, None)
                float_build_s = time.perf_counter() - build_start
                metrics, predictions, query_s = evaluate_plain_index(
                    float_index,
                    base,
                    queries,
                    gt,
                    ks,
                    args.prediction_k,
                )
                append_raw_row(
                    rows,
                    args=args,
                    ks=ks,
                    experiment="e1a",
                    dataset=dataset,
                    variant="float",
                    routing_map="identity",
                    routing_dim=base.shape[1],
                    seed=seed,
                    base_count=base.shape[0],
                    query_count=queries.shape[0],
                    original_dim=base.shape[1],
                    budget_step=budget_step,
                    tables=tables,
                    depth=depth,
                    projection_version="float",
                    quantization_scale=None,
                    bucket_count_mismatch=0,
                    metrics=metrics,
                    predictions=predictions,
                    build_s=float_build_s,
                    query_s=query_s,
                )

                build_start = time.perf_counter()
                zk_index = rpf.build_zk_aligned_index(base, float_index, args.quantization_scale)
                zk_build_s = time.perf_counter() - build_start
                mismatch = rpf.index_bucket_count_mismatch(float_index, zk_index)
                if mismatch != 0:
                    raise RuntimeError(
                        "zk-aligned bucket counts do not match float profile: "
                        f"dataset={dataset}, seed={seed}, tables={tables}, depth={depth}, "
                        f"mismatch={mismatch}"
                    )
                metrics, predictions, query_s = evaluate_plain_index(
                    zk_index,
                    base,
                    queries,
                    gt,
                    ks,
                    args.prediction_k,
                )
                append_raw_row(
                    rows,
                    args=args,
                    ks=ks,
                    experiment="e1a",
                    dataset=dataset,
                    variant="zk_aligned",
                    routing_map="identity",
                    routing_dim=base.shape[1],
                    seed=seed,
                    base_count=base.shape[0],
                    query_count=queries.shape[0],
                    original_dim=base.shape[1],
                    budget_step=budget_step,
                    tables=tables,
                    depth=depth,
                    projection_version="zk",
                    quantization_scale=args.quantization_scale,
                    bucket_count_mismatch=mismatch,
                    metrics=metrics,
                    predictions=predictions,
                    build_s=zk_build_s,
                    query_s=query_s,
                )


def random_orthonormal_map(original_dim: int, routing_dim: int, seed: int) -> np.ndarray:
    if routing_dim > original_dim:
        raise ValueError("routing_dim must be <= original_dim for random orthonormal map")
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((original_dim, routing_dim), dtype=np.float64)
    q, _ = np.linalg.qr(matrix, mode="reduced")
    return q.T.astype(np.float32, copy=False)


def transform_linear(
    data: np.ndarray,
    matrix: np.ndarray,
    batch_rows: int,
    mean: np.ndarray | None = None,
) -> np.ndarray:
    out = np.empty((data.shape[0], matrix.shape[0]), dtype=np.float32)
    mat_t = matrix.T.astype(np.float32, copy=False)
    if mean is not None:
        mean = mean.astype(np.float32, copy=False)
    for start in range(0, data.shape[0], batch_rows):
        end = min(start + batch_rows, data.shape[0])
        batch = data[start:end].astype(np.float32, copy=False)
        if mean is not None:
            batch = batch - mean
        out[start:end] = batch @ mat_t
    return out


def run_e1b(args: argparse.Namespace, rows: list[dict[str, object]]) -> None:
    data_dir = Path(args.data_dir)
    seeds = rpf.parse_int_list(args.seeds)
    ks = rpf.parse_int_list(args.ks)
    variants = rpf.parse_str_list(args.routing_map_variants)
    allowed = {"vanilla", "random", "pca"}
    invalid = sorted(set(variants) - allowed)
    if invalid:
        raise SystemExit("--routing-map-variants invalid: " + ",".join(invalid))

    max_query = rpf.none_if_nonpositive(args.max_query)
    base, queries, gt = rpf.load_dataset(data_dir, "gist", max_query)
    if gt.shape[1] < max(ks):
        raise ValueError(f"GIST groundtruth only has {gt.shape[1]} neighbors")
    if args.routing_dim > base.shape[1]:
        raise SystemExit("--routing-dim cannot exceed GIST original dimension")

    pca_base = pca_queries = None
    pca_fit_rows: int | str = ""
    pca_explained = ""
    if "pca" in variants:
        pca_path = pca_eval.pca_source_path(data_dir, args.pca_source)
        fit_rows = rpf.none_if_nonpositive(args.pca_fit_rows)
        mean, components, explained, actual_fit_rows = pca_eval.fit_pca(
            pca_path,
            args.routing_dim,
            fit_rows,
            args.batch_rows,
        )
        pca_fit_rows = actual_fit_rows
        pca_explained = float(explained[args.routing_dim - 1])
        pca_base = pca_eval.transform_features(base, mean, components, args.batch_rows)
        pca_queries = pca_eval.transform_features(queries, mean, components, args.batch_rows)

    for seed in seeds:
        random_base = random_queries = None
        if "random" in variants:
            random_map = random_orthonormal_map(base.shape[1], args.routing_dim, seed)
            random_base = transform_linear(base, random_map, args.batch_rows)
            random_queries = transform_linear(queries, random_map, args.batch_rows)

        for budget_step, tables, depth in configs(args):
            if "vanilla" in variants:
                build_start = time.perf_counter()
                index = rpf.build_float_index(base, tables, depth, seed, None)
                build_s = time.perf_counter() - build_start
                metrics, predictions, query_s = evaluate_plain_index(
                    index,
                    base,
                    queries,
                    gt,
                    ks,
                    args.prediction_k,
                )
                append_raw_row(
                    rows,
                    args=args,
                    ks=ks,
                    experiment="e1b",
                    dataset="gist",
                    variant="vanilla_960d",
                    routing_map="identity",
                    routing_dim=base.shape[1],
                    seed=seed,
                    base_count=base.shape[0],
                    query_count=queries.shape[0],
                    original_dim=base.shape[1],
                    budget_step=budget_step,
                    tables=tables,
                    depth=depth,
                    projection_version="float",
                    quantization_scale=None,
                    bucket_count_mismatch=0,
                    metrics=metrics,
                    predictions=predictions,
                    build_s=build_s,
                    query_s=query_s,
                )

            if "random" in variants:
                assert random_base is not None and random_queries is not None
                build_start = time.perf_counter()
                index = rpf.build_float_index(random_base, tables, depth, seed, None)
                build_s = time.perf_counter() - build_start
                metrics, predictions, query_s = evaluate_routing_index(
                    index,
                    random_queries,
                    base,
                    queries,
                    gt,
                    ks,
                    args.prediction_k,
                )
                append_raw_row(
                    rows,
                    args=args,
                    ks=ks,
                    experiment="e1b",
                    dataset="gist",
                    variant=f"random_{args.routing_dim}d",
                    routing_map="random_orthonormal",
                    routing_dim=args.routing_dim,
                    seed=seed,
                    base_count=base.shape[0],
                    query_count=queries.shape[0],
                    original_dim=base.shape[1],
                    budget_step=budget_step,
                    tables=tables,
                    depth=depth,
                    projection_version="float",
                    quantization_scale=None,
                    bucket_count_mismatch=0,
                    metrics=metrics,
                    predictions=predictions,
                    build_s=build_s,
                    query_s=query_s,
                )

            if "pca" in variants:
                assert pca_base is not None and pca_queries is not None
                build_start = time.perf_counter()
                index = rpf.build_float_index(pca_base, tables, depth, seed, None)
                build_s = time.perf_counter() - build_start
                metrics, predictions, query_s = evaluate_routing_index(
                    index,
                    pca_queries,
                    base,
                    queries,
                    gt,
                    ks,
                    args.prediction_k,
                )
                append_raw_row(
                    rows,
                    args=args,
                    ks=ks,
                    experiment="e1b",
                    dataset="gist",
                    variant=f"pca_{args.routing_dim}d",
                    routing_map="pca",
                    routing_dim=args.routing_dim,
                    seed=seed,
                    base_count=base.shape[0],
                    query_count=queries.shape[0],
                    original_dim=base.shape[1],
                    budget_step=budget_step,
                    tables=tables,
                    depth=depth,
                    projection_version="float",
                    quantization_scale=None,
                    bucket_count_mismatch=0,
                    metrics=metrics,
                    predictions=predictions,
                    build_s=build_s,
                    query_s=query_s,
                    pca_source=args.pca_source,
                    pca_fit_rows=pca_fit_rows,
                    pca_explained_variance=pca_explained,
                )


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(rows: list[dict[str, object]], metrics: list[str]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in SUMMARY_KEYS)
        groups[key].append(row)

    summary_rows = []
    for key, group in sorted(groups.items()):
        out = {field: value for field, value in zip(SUMMARY_KEYS, key, strict=True)}
        seeds = sorted({int(row["seed"]) for row in group})
        out["seed_count"] = len(seeds)
        out["seeds"] = ",".join(str(seed) for seed in seeds)
        for metric in [*metrics, "build_s", "query_s"]:
            values = [float(row[metric]) for row in group]
            out[f"{metric}_mean"] = statistics.fmean(values)
            out[f"{metric}_ci95"] = ci95(values)
        summary_rows.append(out)
    return summary_rows


def summarize_e1a_delta(rows: list[dict[str, object]], metrics: list[str]) -> list[dict[str, object]]:
    keyed: dict[tuple[object, ...], dict[str, dict[str, object]]] = defaultdict(dict)
    for row in rows:
        if row["experiment"] != "e1a":
            continue
        key = (
            row["dataset"],
            row["budget_step"],
            row["tables"],
            row["depth"],
            row["bucket_capacity"],
            row["candidate_budget"],
            row["seed"],
        )
        keyed[key][str(row["variant"])] = row

    delta_groups: dict[tuple[object, ...], list[dict[str, float]]] = defaultdict(list)
    for key, variants in keyed.items():
        if "float" not in variants or "zk_aligned" not in variants:
            continue
        dataset, budget_step, tables, depth, bucket_capacity, candidate_budget, seed = key
        delta = {"seed": int(seed)}
        for metric in metrics:
            delta[metric] = float(variants["zk_aligned"][metric]) - float(
                variants["float"][metric]
            )
        group_key = (dataset, budget_step, tables, depth, bucket_capacity, candidate_budget)
        delta_groups[group_key].append(delta)

    out_rows = []
    for key, group in sorted(delta_groups.items()):
        dataset, budget_step, tables, depth, bucket_capacity, candidate_budget = key
        out: dict[str, object] = {
            "experiment": "e1a_delta",
            "dataset": dataset,
            "delta": "zk_aligned_minus_float",
            "budget_step": budget_step,
            "tables": tables,
            "depth": depth,
            "bucket_capacity": bucket_capacity,
            "candidate_budget": candidate_budget,
            "seed_count": len(group),
            "seeds": ",".join(str(item["seed"]) for item in sorted(group, key=lambda x: x["seed"])),
        }
        for metric in metrics:
            values = [float(item[metric]) for item in group]
            out[f"{metric}_mean"] = statistics.fmean(values)
            out[f"{metric}_ci95"] = ci95(values)
        out_rows.append(out)
    return out_rows


def main() -> None:
    args = parse_args()
    validate_args(args)
    experiments = rpf.parse_str_list(args.experiments)
    invalid = sorted(set(experiments) - {"e1a", "e1b"})
    if invalid:
        raise SystemExit("--experiments invalid: " + ",".join(invalid))

    ks = rpf.parse_int_list(args.ks)
    if not ks or min(ks) <= 0:
        raise SystemExit("--ks must contain positive integers")
    if args.prediction_k < max(ks):
        raise SystemExit("--prediction-k must be at least max(--ks)")

    rows: list[dict[str, object]] = []
    if "e1a" in experiments:
        run_e1a(args, rows)
    if "e1b" in experiments:
        run_e1b(args, rows)

    output_dir = Path(args.output_dir)
    metrics = metric_names(ks)
    raw_fields = [*RAW_FIELDS, *metrics]
    write_csv(output_dir / "raw.csv", raw_fields, rows)

    summary_rows = summarize(rows, metrics)
    summary_fields = [
        *SUMMARY_KEYS,
        "seed_count",
        "seeds",
        *[f"{metric}_{suffix}" for metric in [*metrics, "build_s", "query_s"] for suffix in ("mean", "ci95")],
    ]
    write_csv(output_dir / "summary.csv", summary_fields, summary_rows)

    delta_rows = summarize_e1a_delta(rows, metrics)
    delta_fields = [
        "experiment",
        "dataset",
        "delta",
        "budget_step",
        "tables",
        "depth",
        "bucket_capacity",
        "candidate_budget",
        "seed_count",
        "seeds",
        *[f"{metric}_{suffix}" for metric in metrics for suffix in ("mean", "ci95")],
    ]
    write_csv(output_dir / "e1a_delta_summary.csv", delta_fields, delta_rows)

    print(f"Wrote raw rows: {output_dir / 'raw.csv'}")
    print(f"Wrote summary: {output_dir / 'summary.csv'}")
    print(f"Wrote E1-A delta summary: {output_dir / 'e1a_delta_summary.csv'}")
    print(f"Predictions dir: {Path(args.predictions_dir)}")


if __name__ == "__main__":
    main()
