"""Command-line runner for the local proof server."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .config import Proof2HashConfig, Proof3HashConfig, ProofConfig
from .pool import ProofServer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local Plonky2 proof server benchmark.")
    parser.add_argument("--proof", choices=["proof2_hash", "proof3_hash"], required=True)
    parser.add_argument("--mode", choices=["raw", "pca"], required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--raw-dim", type=int, required=True)
    parser.add_argument("--reduced-dim", type=int, default=0)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--bind-reduced-vectors", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--task-id-start", type=int, default=0)
    parser.add_argument("--start-method", default=None)
    parser.add_argument("--setup-timeout-s", type=float, default=600.0)
    parser.add_argument("--case-name", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> ProofConfig:
    if args.proof == "proof2_hash":
        return Proof2HashConfig(
            mode=args.mode,
            batch_size=args.batch_size,
            slots=args.slots,
            raw_dim=args.raw_dim,
            reduced_dim=args.reduced_dim,
            depth=args.depth,
            bind_reduced_vectors=args.bind_reduced_vectors,
        )
    return Proof3HashConfig(
        mode=args.mode,
        batch_size=args.batch_size,
        slots=args.slots,
        raw_dim=args.raw_dim,
        reduced_dim=args.reduced_dim,
        depth=args.depth,
        bind_reduced_vectors=args.bind_reduced_vectors,
    )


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


def main() -> int:
    args = parse_args()
    config = make_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with ProofServer.start(
        config,
        workers=args.workers,
        start_method=args.start_method,
        setup_timeout_s=args.setup_timeout_s,
    ) as server:
        result = server.run_fake_requests(args.requests, task_id_start=args.task_id_start)

    metadata = {
        "case_name": args.case_name,
        "proof": args.proof,
        "mode": args.mode,
        "workers": args.workers,
        "requests": args.requests,
        "task_id_start": args.task_id_start,
        **config.to_dict(),
    }
    setup_rows = [{**metadata, **row} for row in result["setup"]]
    request_rows = [{**metadata, **row} for row in result["requests"]]
    summary = {**metadata, **result["summary"]}

    write_csv(args.output_dir / "setup.csv", setup_rows)
    write_csv(args.output_dir / "requests.csv", request_rows)
    write_csv(args.output_dir / "summary.csv", [summary])
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "config.json", metadata)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
