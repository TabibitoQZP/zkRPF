"""Local proof-server worker pool.

The pool is intentionally local and process-based. Each worker initializes one
Rust proof context and then handles many proof requests. This gives us a clean
experimental boundary before adding an optional HTTP wrapper later.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_mod
import time
import traceback
from dataclasses import dataclass
from typing import Any, Iterable

from .config import ProofConfig, config_from_dict
from .registry import make_context, make_fake_request, prove
from .stats import summarize_server_run


@dataclass
class ProofServer:
    config: ProofConfig
    workers: int
    task_queue: Any
    result_queue: Any
    processes: list[Any]
    setup_rows: list[dict[str, Any]]
    startup_wall_ms: float
    closed: bool = False

    @classmethod
    def start(
        cls,
        config: ProofConfig,
        workers: int,
        start_method: str | None = None,
        setup_timeout_s: float = 600.0,
    ) -> "ProofServer":
        ctx = mp.get_context(start_method) if start_method else mp.get_context()
        task_queue = ctx.Queue()
        result_queue = ctx.Queue()
        processes = []
        started_at = time.perf_counter()

        for worker_id in range(workers):
            process = ctx.Process(
                target=_worker_main,
                args=(worker_id, config.to_dict(), task_queue, result_queue),
                daemon=True,
            )
            process.start()
            processes.append(process)

        try:
            setup_rows = _collect_setup_rows(result_queue, processes, workers, setup_timeout_s)
        except BaseException:
            _stop_processes(processes)
            raise
        startup_wall_ms = (time.perf_counter() - started_at) * 1000.0
        return cls(
            config=config,
            workers=workers,
            task_queue=task_queue,
            result_queue=result_queue,
            processes=processes,
            setup_rows=setup_rows,
            startup_wall_ms=startup_wall_ms,
        )

    def setup_metrics(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "workers": self.workers,
            "startup_wall_ms": self.startup_wall_ms,
            "setup": list(self.setup_rows),
        }

    def run_fake_requests(self, num_requests: int, task_id_start: int = 0) -> dict[str, Any]:
        tasks = [
            {
                "kind": "fake",
                "request_id": request_id,
                "task_id": task_id_start + request_id,
            }
            for request_id in range(num_requests)
        ]
        return self._run_tasks(tasks)

    def run_requests(self, payloads: Iterable[dict[str, Any]]) -> dict[str, Any]:
        tasks = [
            {
                "kind": "real",
                "request_id": request_id,
                "task_id": request_id,
                "payload": payload,
            }
            for request_id, payload in enumerate(payloads)
        ]
        return self._run_tasks(tasks)

    def shutdown(self) -> None:
        if self.closed:
            return
        self.closed = True
        for _ in self.processes:
            self.task_queue.put(None)
        _stop_processes(self.processes)

    def __enter__(self) -> "ProofServer":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown()

    def _run_tasks(self, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("proof server is already closed")
        started_at = time.perf_counter()
        for task in tasks:
            self.task_queue.put(task)

        rows: list[dict[str, Any]] = []
        while len(rows) < len(tasks):
            try:
                message = self.result_queue.get(timeout=1.0)
            except queue_mod.Empty:
                dead = [process.pid for process in self.processes if not process.is_alive()]
                if dead:
                    raise RuntimeError(
                        "worker process exited while waiting for proof results: "
                        f"dead_pids={dead}, received={len(rows)}, expected={len(tasks)}"
                    )
                continue
            if message.get("type") == "result":
                rows.append(message["row"])
            elif message.get("type") == "error":
                raise RuntimeError(_format_worker_error(message))
        client_wall_ms = (time.perf_counter() - started_at) * 1000.0
        rows.sort(key=lambda row: row["request_id"])

        summary = summarize_server_run(self.setup_rows, rows, client_wall_ms)
        summary["startup_wall_ms"] = self.startup_wall_ms
        return {
            "config": self.config.to_dict(),
            "workers": self.workers,
            "client_wall_ms": client_wall_ms,
            "setup": list(self.setup_rows),
            "requests": rows,
            "summary": summary,
        }


def _collect_setup_rows(
    result_queue: Any,
    processes: list[Any],
    workers: int,
    timeout_s: float,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    rows: list[dict[str, Any]] = []
    while len(rows) < workers:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            alive = [process.pid for process in processes if process.is_alive()]
            dead = [process.pid for process in processes if not process.is_alive()]
            raise TimeoutError(
                "timed out waiting for "
                f"{workers} worker setup messages after {timeout_s:.1f}s; "
                f"received={len(rows)}, alive_pids={alive}, dead_pids={dead}. "
                "Large Plonky2 circuits can spend a long time in setup/keygen; "
                "increase --setup-timeout-s if the worker is still alive."
            )
        try:
            message = result_queue.get(timeout=min(1.0, remaining))
        except queue_mod.Empty:
            dead = [process.pid for process in processes if not process.is_alive()]
            if dead:
                raise RuntimeError(f"worker process exited during setup: {dead}")
            continue

        if message.get("type") == "setup":
            rows.append(message["row"])
        elif message.get("type") == "error":
            raise RuntimeError(_format_worker_error(message))
    rows.sort(key=lambda row: row["worker_id"])
    return rows


def _stop_processes(processes: list[Any]) -> None:
    for process in processes:
        process.join(timeout=5.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)


def _worker_main(
    worker_id: int,
    config_row: dict[str, Any],
    task_queue: Any,
    result_queue: Any,
) -> None:
    config = config_from_dict(config_row)
    try:
        setup_start = time.perf_counter()
        context = make_context(config)
        setup_wall_ms = (time.perf_counter() - setup_start) * 1000.0
        setup_row = context.setup_metrics()
        setup_row["worker_id"] = worker_id
        setup_row["worker_setup_wall_ms"] = setup_wall_ms
        result_queue.put({"type": "setup", "row": setup_row})
    except BaseException as exc:  # pragma: no cover - sent to parent process
        result_queue.put(_error_message(worker_id, None, exc))
        return

    while True:
        task = task_queue.get()
        if task is None:
            return
        request_id = int(task["request_id"])
        task_id = int(task.get("task_id", request_id))
        try:
            row = _run_worker_task(worker_id, config, context, task, request_id, task_id)
            result_queue.put({"type": "result", "row": row})
        except BaseException as exc:  # pragma: no cover - sent to parent process
            result_queue.put(_error_message(worker_id, request_id, exc))


def _run_worker_task(
    worker_id: int,
    config: ProofConfig,
    context: Any,
    task: dict[str, Any],
    request_id: int,
    task_id: int,
) -> dict[str, Any]:
    worker_start = time.perf_counter()
    fake_data_ms = 0.0
    if task["kind"] == "fake":
        fake_start = time.perf_counter()
        payload = make_fake_request(config, task_id)
        fake_data_ms = (time.perf_counter() - fake_start) * 1000.0
    elif task["kind"] == "real":
        payload = task["payload"]
    else:
        raise ValueError(f"unsupported task kind: {task['kind']!r}")

    metrics = prove(context, config, payload)
    worker_wall_ms = (time.perf_counter() - worker_start) * 1000.0
    metrics["worker_id"] = worker_id
    metrics["request_id"] = request_id
    metrics["task_id"] = task_id
    metrics["request_kind"] = task["kind"]
    metrics["fake_data_ms"] = fake_data_ms
    metrics["worker_wall_ms"] = worker_wall_ms
    metrics["service_compute_ms"] = (
        float(metrics.get("synthesis_ms", 0.0))
        + float(metrics.get("prove_ms", 0.0))
        + float(metrics.get("compress_ms", 0.0))
        + float(metrics.get("verify_ms", 0.0))
    )
    return metrics


def _error_message(worker_id: int, request_id: int | None, exc: BaseException) -> dict[str, Any]:
    return {
        "type": "error",
        "worker_id": worker_id,
        "request_id": request_id,
        "error": repr(exc),
        "traceback": traceback.format_exc(),
    }


def _format_worker_error(message: dict[str, Any]) -> str:
    return (
        f"worker {message.get('worker_id')} failed for request "
        f"{message.get('request_id')}: {message.get('error')}\n"
        f"{message.get('traceback', '')}"
    )
