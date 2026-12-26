"""Exercise the ASGI application in process using the synthetic archive fixture."""

import argparse
import math
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.observability.writer import write


def exercise(workers, total):
    with tempfile.TemporaryDirectory() as temp:
        app = create_app(
            db_path=Path(temp) / "jobs.sqlite", keys=["local-fixture"], workers=workers
        )
        with TestClient(app) as client:

            def task(i):
                start = time.perf_counter()
                headers = {"Authorization": "Bearer local-fixture", "Idempotency-Key": str(i)}
                sent = client.post(
                    "/v1/checks",
                    headers=headers,
                    json={"claim": "The archive opened in 2018.", "as_of": "2025-01-01"},
                )
                sent.raise_for_status()
                url = "/v1/checks/" + sent.json()["job_id"]
                while time.perf_counter() - start < 30:
                    result = client.get(url, headers=headers).json()["result"]
                    if result:
                        elapsed = (time.perf_counter() - start) * 1000
                        events = client.get(url + "/events", headers=headers).json()
                        return (
                            result["status"] == "resolved",
                            elapsed,
                            sum(e.get("queue_ms", 0) for e in events),
                        )
                    time.sleep(0.01)
                return False, 30000, None

            tracemalloc.start()
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(task, range(total)))
            elapsed = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
    latencies = sorted(r[1] for r in rows)
    return {
        "workers": workers,
        "n": total,
        "success": sum(r[0] for r in rows),
        "p50_ms": round(latencies[math.ceil(total * 0.5) - 1], 2),
        "p95_ms": round(latencies[math.ceil(total * 0.95) - 1], 2),
        "jobs_per_second": round(total / elapsed, 2),
        "model_queue_mean_ms": round(sum(r[2] or 0 for r in rows) / total, 2),
        "python_peak_bytes": peak,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--output", default="runs/load.json")
    args = p.parse_args()
    if args.count < 1:
        p.error("positive count required")
    rows = [exercise(n, args.count) for n in (1, 4, 8)]
    write(
        args.output,
        {"protocol": "ASGI TestClient, sqlite, scripted replay, tracemalloc", "runs": rows},
    )
    for row in rows:
        print(row)
    if any(r["n"] != r["success"] for r in rows):
        raise SystemExit(1)
