#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from zkrpf_plonky2.server import Proof2HashConfig, Proof3HashConfig, ProofServer
from zkrpf_plonky2.server.stats import ci95
from zkrpf_plonky2._native import zero_knowledge_enabled


METADATA_KEYS = {
    "zero_knowledge",
    "case_name",
    "proof",
    "mode",
    "tables",
    "depth",
    "slots",
    "batch_size",
    "batch_elements",
    "raw_dim",
    "reduced_dim",
    "bind_reduced_vectors",
    "workers",
    "requests",
    "repeat_idx",
    "task_id_start",
    "global_bucket_count",
    "global_slot_count",
}


AGGREGATE_METRIC_KEYS = [
    "client_wall_ms",
    "throughput_req_s",
    "total_proof_bytes",
    "worker_peak_rss_kb_max",
    "setup_rss_kb_sum",
    "setup_peak_rss_kb_sum",
    "startup_wall_ms",
    "request_count",
    "worker_count",
    "worker_request_count_min",
    "worker_request_count_max",
    "worker_request_count_mean",
    "worker_request_count_imbalance",
    "request_synthesis_ms_mean",
    "request_prove_ms_mean",
    "request_prove_ms_ci95",
    "request_compress_ms_mean",
    "request_verify_ms_mean",
    "request_verify_ms_ci95",
    "request_proof_bytes_mean",
    "request_proof_bytes_ci95",
    "request_worker_wall_ms_mean",
    "request_service_compute_ms_mean",
    "request_peak_rss_kb_max",
    "setup_synthesis_ms_mean",
    "setup_build_ms_mean",
    "setup_logical_gates_mean",
    "setup_degree_bits_mean",
    "setup_public_inputs_mean",
]


AGGREGATE_COPY_KEYS = [
    "worker_request_counts_json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one Plonky2 hash proof benchmark through the local proof server."
    )
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--proof", choices=["proof2_hash", "proof3_hash"], required=True)
    parser.add_argument("--mode", choices=["raw", "pca"], required=True)
    parser.add_argument("--raw-dim", type=int, required=True)
    parser.add_argument("--reduced-dim", type=int, default=0)
    parser.add_argument("--tables", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--bind-reduced-vectors", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", default="1")
    parser.add_argument(
        "--requests",
        type=int,
        default=1,
        help="Number of proof requests sent to one setup-once server run.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of independent server startups; keep 1 for setup-once experiments.",
    )
    parser.add_argument("--task-id-start", type=int, default=0)
    parser.add_argument("--start-method", default=None)
    parser.add_argument("--setup-timeout-s", type=float, default=7200.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_workers(value: str) -> list[int]:
    workers = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not workers:
        raise ValueError("--workers must contain at least one worker count")
    return workers


def make_config(args: argparse.Namespace) -> Proof2HashConfig | Proof3HashConfig:
    row = {
        "mode": args.mode,
        "batch_size": args.batch_size,
        "slots": args.slots,
        "raw_dim": args.raw_dim,
        "reduced_dim": args.reduced_dim,
        "depth": args.depth,
        "bind_reduced_vectors": args.bind_reduced_vectors if args.mode == "pca" else False,
    }
    if args.proof == "proof2_hash":
        return Proof2HashConfig(**row)
    return Proof3HashConfig(**row)


def metadata(args: argparse.Namespace, workers: int, repeat_idx: int) -> dict[str, Any]:
    return {
        "zero_knowledge": zero_knowledge_enabled(),
        "case_name": args.case_name,
        "proof": args.proof,
        "mode": args.mode,
        "tables": args.tables,
        "depth": args.depth,
        "slots": args.slots,
        "batch_size": args.batch_size,
        "batch_elements": args.batch_size * args.slots,
        "raw_dim": args.raw_dim,
        "reduced_dim": args.reduced_dim,
        "bind_reduced_vectors": args.bind_reduced_vectors if args.mode == "pca" else False,
        "workers": workers,
        "requests": args.requests,
        "repeat_idx": repeat_idx,
        "task_id_start": args.task_id_start + repeat_idx * args.requests,
        "global_bucket_count": args.tables * (1 << args.depth),
        "global_slot_count": args.tables * (1 << args.depth) * args.slots,
    }


def run_one(args: argparse.Namespace, workers: int, repeat_idx: int) -> dict[str, Any]:
    config = make_config(args)
    task_id_start = args.task_id_start + repeat_idx * args.requests
    with ProofServer.start(
        config,
        workers=workers,
        start_method=args.start_method,
        setup_timeout_s=args.setup_timeout_s,
    ) as server:
        return server.run_fake_requests(args.requests, task_id_start=task_id_start)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")


def aggregate_summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_workers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_workers[int(row["workers"])].append(row)

    aggregates: list[dict[str, Any]] = []
    for workers in sorted(by_workers):
        group = by_workers[workers]
        first = group[0]
        out = {
            key: first[key]
            for key in METADATA_KEYS
            if key in first and key not in {"repeat_idx", "task_id_start"}
        }
        out["repeats"] = len(group)
        for key in AGGREGATE_COPY_KEYS:
            if key in first:
                out[key] = first[key] if len(group) == 1 else ""

        metric_keys = [key for key in AGGREGATE_METRIC_KEYS if key in first]
        for key in metric_keys:
            values = [float(row[key]) for row in group if key in row]
            if not values:
                continue
            out[key] = statistics.mean(values)
            if len(values) > 1:
                out[f"{key}_ci95_across_setups"] = ci95(values)
                out[f"{key}_min"] = min(values)
                out[f"{key}_max"] = max(values)
        aggregates.append(out)
    return aggregates


def main() -> int:
    assert zero_knowledge_enabled(), "Paper rerun requires a ZK-enabled native extension"
    args = parse_args()
    workers_list = parse_workers(args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config_row = {
        "zero_knowledge": zero_knowledge_enabled(),
        "case_name": args.case_name,
        "proof": args.proof,
        "mode": args.mode,
        "raw_dim": args.raw_dim,
        "reduced_dim": args.reduced_dim,
        "tables": args.tables,
        "depth": args.depth,
        "slots": args.slots,
        "batch_size": args.batch_size,
        "bind_reduced_vectors": args.bind_reduced_vectors if args.mode == "pca" else False,
        "workers": workers_list,
        "requests": args.requests,
        "repeats": args.repeats,
        "server_model": "local_multiprocess_setup_once",
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", ""),
    }
    write_json(args.output_dir / "config.json", config_row)

    if args.dry_run:
        print(json.dumps(config_row, sort_keys=True))
        return 0

    setup_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for workers in workers_list:
        for repeat_idx in range(args.repeats):
            print(
                f"{args.case_name}: proof={args.proof} mode={args.mode} "
                f"workers={workers} repeat={repeat_idx + 1}/{args.repeats}"
            )
            meta = metadata(args, workers, repeat_idx)
            result = run_one(args, workers, repeat_idx)
            assert all(row["verified"] for row in result["requests"]), "Proof verification failed"
            setup_rows.extend({**meta, **row} for row in result["setup"])
            request_rows.extend({**meta, **row} for row in result["requests"])
            summary_rows.append({**meta, **result["summary"]})

    aggregate_rows = aggregate_summaries(summary_rows)
    write_csv(args.output_dir / "setup.csv", setup_rows)
    write_csv(args.output_dir / "requests.csv", request_rows)
    write_csv(args.output_dir / "summary.csv", summary_rows)
    write_csv(args.output_dir / "aggregate.csv", aggregate_rows)
    write_json(args.output_dir / "aggregate.json", {"rows": aggregate_rows})
    print(json.dumps({"output_dir": str(args.output_dir), "aggregate": aggregate_rows}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
