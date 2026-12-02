"""Small statistics helpers for proof-server experiments."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from typing import Any


T_CRIT_95 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


REQUEST_METRICS = [
    "synthesis_ms",
    "prove_ms",
    "compress_ms",
    "verify_ms",
    "proof_bytes",
    "rss_kb",
    "peak_rss_kb",
    "fake_data_ms",
    "worker_wall_ms",
    "service_compute_ms",
]

SETUP_METRICS = [
    "synthesis_ms",
    "build_ms",
    "rss_kb",
    "peak_rss_kb",
    "logical_gates",
    "degree_bits",
    "public_inputs",
]


def ci95(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    tcrit = T_CRIT_95.get(len(values), 1.96)
    return tcrit * statistics.stdev(values) / math.sqrt(len(values))


def summarize_values(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "mean": 0.0,
            "ci95": 0.0,
            "min": 0.0,
            "median": 0.0,
            "max": 0.0,
        }
    return {
        "mean": statistics.mean(values),
        "ci95": ci95(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def summarize_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row and row[key] is not None]
        stats = summarize_values(values)
        for name, value in stats.items():
            summary[f"{key}_{name}"] = value
    return summary


def summarize_server_run(
    setup_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
    client_wall_ms: float,
) -> dict[str, Any]:
    request_count = len(request_rows)
    throughput = request_count / (client_wall_ms / 1000.0) if client_wall_ms > 0 else 0.0
    summary: dict[str, Any] = {
        "request_count": request_count,
        "client_wall_ms": client_wall_ms,
        "throughput_req_s": throughput,
        "total_proof_bytes": sum(int(row.get("proof_bytes", 0)) for row in request_rows),
        "worker_count": len(setup_rows),
    }
    summary.update({f"request_{k}": v for k, v in summarize_rows(request_rows, REQUEST_METRICS).items()})
    summary.update({f"setup_{k}": v for k, v in summarize_rows(setup_rows, SETUP_METRICS).items()})
    worker_counts = _worker_request_counts(setup_rows, request_rows)
    worker_count_values = list(worker_counts.values())
    summary["worker_request_counts_json"] = json.dumps(worker_counts, sort_keys=True)
    summary["worker_request_count_min"] = min(worker_count_values) if worker_count_values else 0
    summary["worker_request_count_max"] = max(worker_count_values) if worker_count_values else 0
    summary["worker_request_count_mean"] = (
        statistics.mean(worker_count_values) if worker_count_values else 0.0
    )
    summary["worker_request_count_imbalance"] = (
        summary["worker_request_count_max"] - summary["worker_request_count_min"]
    )

    if request_rows:
        summary["worker_peak_rss_kb_max"] = max(
            int(row.get("peak_rss_kb", 0)) for row in request_rows
        )
    elif setup_rows:
        summary["worker_peak_rss_kb_max"] = max(
            int(row.get("peak_rss_kb", 0)) for row in setup_rows
        )
    else:
        summary["worker_peak_rss_kb_max"] = 0
    summary["setup_rss_kb_sum"] = sum(int(row.get("rss_kb", 0)) for row in setup_rows)
    summary["setup_peak_rss_kb_sum"] = sum(int(row.get("peak_rss_kb", 0)) for row in setup_rows)
    return summary


def _worker_request_counts(
    setup_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
) -> dict[str, int]:
    worker_ids = [int(row["worker_id"]) for row in setup_rows if "worker_id" in row]
    counts = Counter(int(row["worker_id"]) for row in request_rows if "worker_id" in row)
    return {str(worker_id): counts.get(worker_id, 0) for worker_id in sorted(worker_ids)}
