#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import statistics
import time
from pathlib import Path
from typing import Any

import zkrpf_plonky2
from zkrpf_plonky2._native import zero_knowledge_enabled
from zkrpf_plonky2.server.stats import ci95


METADATA_KEYS = [
    "zero_knowledge",
    "case_name",
    "proof",
    "records",
    "chunk_size",
    "dim",
    "raw_dim",
    "reduced_dim",
    "tables",
    "depth",
    "slots",
    "repeat_idx",
    "rayon_num_threads",
]

SUMMARY_METRIC_KEYS = [
    "owner_commit_ms",
    "fake_data_ms",
    "client_wall_ms",
    "synthesis_ms",
    "build_ms",
    "prove_ms",
    "compress_ms",
    "verify_ms",
    "proof_bytes",
    "public_inputs",
    "logical_gates",
    "degree_bits",
    "rss_kb",
    "peak_rss_kb",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one direct Plonky2 benchmark for Proof 1 or Proof 4."
    )
    parser.add_argument(
        "--proof",
        choices=["proof1_vector", "proof1_pca", "proof4_merge"],
        required=True,
    )
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--records", type=int, default=0)
    parser.add_argument("--dim", type=int, default=0)
    parser.add_argument("--raw-dim", type=int, default=0)
    parser.add_argument("--reduced-dim", type=int, default=0)
    parser.add_argument("--tables", type=int, default=0)
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--slots", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.proof == "proof1_vector" and (args.records <= 0 or args.dim <= 0):
        raise ValueError("proof1_vector requires --records and --dim")
    if args.proof == "proof1_pca" and (
        args.records <= 0 or args.raw_dim <= 0 or args.reduced_dim <= 0
    ):
        raise ValueError("proof1_pca requires --records, --raw-dim, and --reduced-dim")
    if args.proof == "proof4_merge" and (args.tables <= 0 or args.slots <= 0):
        raise ValueError("proof4_merge requires --tables and --slots")


def run_once(args: argparse.Namespace, repeat_idx: int) -> dict[str, Any]:
    fake_start = time.perf_counter()
    data = make_data(args)
    fake_data_ms = elapsed_ms(fake_start)

    owner_commit_ms = 0.0
    if args.proof in ("proof1_vector", "proof1_pca"):
        # Owner publication precedes the proving timer. Fixed challenges are benchmark-only.
        salt = [secrets.randbelow(0xffffffff00000001) for _ in range(4)]
        commit_start = time.perf_counter()
        commitment = zkrpf_plonky2.chunk_commitment(data["xs"], data["pis"], 20261108, 0, salt)
        owner_commit_ms = elapsed_ms(commit_start)

    call_start = time.perf_counter()
    if args.proof == "proof1_vector":
        metrics = zkrpf_plonky2.proof1_vector(
            data["xs"], data["pis"], data["alpha"], data["betas"], 20261108, 0, salt, commitment
        )
    elif args.proof == "proof1_pca":
        metrics = zkrpf_plonky2.proof1_pca_bound(
            data["xs"], data["pis"], data["w"], data["mean"], data["alpha"], data["betas"],
            20261108, 0, salt, commitment, data["model_commitment"]
        )
    else:
        metrics = zkrpf_plonky2.proof4_merge(
            data["table_result_hashes"],
            data["item_hashes"],
            data["output_payloads"],
            data["output_distances"],
            data["context"],
            data["dummy_payload"],
            data["pad_distance"],
        )
    client_wall_ms = elapsed_ms(call_start)

    return {
        **dict(metrics),
        **metadata(args, repeat_idx),
        "fake_data_ms": fake_data_ms,
        "owner_commit_ms": owner_commit_ms,
        "client_wall_ms": client_wall_ms,
    }


def make_data(args: argparse.Namespace) -> dict[str, Any]:
    if args.proof == "proof1_vector":
        return make_proof1_vector_data(args.records, args.dim)
    if args.proof == "proof1_pca":
        return make_proof1_pca_data(args.records, args.raw_dim, args.reduced_dim)
    return make_proof4_data(args.tables, args.slots)


def make_proof1_vector_data(records: int, dim: int) -> dict[str, Any]:
    return {
        "xs": [_small_vector(i, dim) for i in range(records)],
        "pis": [i + 1 for i in range(records)],
        "alpha": 5,
        "betas": _betas(dim),
    }


def make_proof1_pca_data(records: int, raw_dim: int, reduced_dim: int) -> dict[str, Any]:
    from zkrpf_plonky2.server.pca_fixture import model
    w, mean, commitment = model(raw_dim, reduced_dim)
    return {
        "xs": [_small_vector(i, raw_dim) for i in range(records)],
        "pis": [i + 1 for i in range(records)],
        "w": w, "mean": mean, "model_commitment": commitment,
        "alpha": 5,
        "betas": _betas(raw_dim + reduced_dim),
    }


def make_proof4_data(tables: int, slots: int) -> dict[str, Any]:
    item_hashes: list[list[int]] = []
    unique: dict[int, int] = {}
    pad_distance = 1_000_000

    for table in range(tables):
        row: list[int] = []
        for slot in range(slots):
            idx = table * slots + slot
            # Deterministic overlap across trees plus canonical padding.
            payload = 0 if slot % 16 == 15 else (idx % max(1, tables * slots // 2)) + 1
            distance = pad_distance if payload == 0 else payload
            row.append(zkrpf_plonky2.hash_scalar([payload, distance]))
            if payload:
                unique[payload] = distance
        item_hashes.append(row)

    ordered = sorted(unique.items(), key=lambda item: (item[1], item[0]))
    missing = tables * slots - len(ordered)
    output_payloads = [p for p, _ in ordered] + [0] * missing
    output_distances = [d for _, d in ordered] + [pad_distance] * missing
    table_result_hashes = [zkrpf_plonky2.hash_scalar(row) for row in item_hashes]
    return {
        "table_result_hashes": table_result_hashes,
        "item_hashes": item_hashes,
        "output_payloads": output_payloads,
        "output_distances": output_distances,
        "context": 12345,
        "dummy_payload": 0,
        "pad_distance": pad_distance,
    }


def metadata(args: argparse.Namespace, repeat_idx: int) -> dict[str, Any]:
    records = args.records if args.proof.startswith("proof1") else args.tables * args.slots
    dim = args.dim
    if args.proof == "proof1_pca":
        dim = args.raw_dim + args.reduced_dim

    return {
        "case_name": args.case_name,
        "zero_knowledge": zero_knowledge_enabled(),
        "proof": args.proof,
        "records": records,
        "chunk_size": args.records if args.proof.startswith("proof1") else "",
        "dim": dim,
        "raw_dim": args.raw_dim,
        "reduced_dim": args.reduced_dim,
        "tables": args.tables,
        "depth": args.depth,
        "slots": args.slots,
        "repeat_idx": repeat_idx,
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", ""),
    }


def _small_vector(idx: int, dim: int) -> list[int]:
    return [((idx + 3 * j) % 5) - 2 for j in range(dim)]


def _betas(dim: int) -> list[int]:
    return [13 + ((7 * j) % 97) for j in range(dim)]


def _pca_matrix(reduced_dim: int, raw_dim: int) -> list[list[int]]:
    return [
        [((31 * row + 17 * col) % 5) - 2 for col in range(raw_dim)]
        for row in range(reduced_dim)
    ]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    first = rows[0]
    summary = {
        key: first[key]
        for key in METADATA_KEYS
        if key in first and key != "repeat_idx"
    }
    summary["repeats"] = len(rows)

    for key in SUMMARY_METRIC_KEYS:
        values = [
            float(row[key])
            for row in rows
            if key in row and row[key] is not None and row[key] != ""
        ]
        if not values:
            continue
        summary[f"{key}_mean"] = statistics.mean(values)
        summary[f"{key}_ci95"] = ci95(values)
        summary[f"{key}_min"] = min(values)
        summary[f"{key}_median"] = statistics.median(values)
        summary[f"{key}_max"] = max(values)

    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def main() -> int:
    assert zero_knowledge_enabled(), "Paper rerun requires a ZK-enabled native extension"
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        **metadata(args, repeat_idx=0),
        "repeats": args.repeats,
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", ""),
    }
    write_json(args.output_dir / "config.json", config)

    if args.dry_run:
        print(json.dumps(config, sort_keys=True))
        return 0

    rows: list[dict[str, Any]] = []
    for repeat_idx in range(args.repeats):
        print(
            f"{args.case_name}: proof={args.proof} "
            f"repeat={repeat_idx + 1}/{args.repeats}"
        )
        row = run_once(args, repeat_idx)
        assert row["verified"], "Proof verification failed"
        rows.append(row)
        write_csv(args.output_dir / "raw.csv", rows)

    summary = summarize(rows)
    write_csv(args.output_dir / "raw.csv", rows)
    write_csv(args.output_dir / "summary.csv", [summary])
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
