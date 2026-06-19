"""Latency benchmark for the local serving path."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.io import read_jsonl, write_json
from evaluation.metrics import percentile
from serving.core import review_contract


def run_benchmark(*, input_path: str | Path = "data/processed/curated_records.jsonl", requests: int = 50) -> dict[str, Any]:
    records = read_jsonl(input_path)
    if not records:
        raise ValueError("benchmark input is empty; run data curation first")
    latencies: list[float] = []
    start = time.perf_counter()
    for index in range(requests):
        record = records[index % len(records)]
        before = time.perf_counter()
        review_contract({"contract_text": str(record.get("text", "")), "task": "clause_risk_review"})
        latencies.append((time.perf_counter() - before) * 1000)
    elapsed = time.perf_counter() - start
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "input_path": str(input_path),
        "requests": requests,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_requests_per_second": round(requests / elapsed, 2) if elapsed else 0,
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 4),
            "p95": round(percentile(latencies, 95), 4),
            "p99": round(percentile(latencies, 99), 4),
            "max": round(max(latencies), 4) if latencies else 0,
        },
        "note": "Local benchmark exercises the dependency-light gateway logic, not GPU vLLM throughput.",
    }
    write_json("reports/latency_benchmark.json", report)
    Path("reports/latency_benchmark.md").write_text(_benchmark_markdown(report), encoding="utf-8")
    return report


def _benchmark_markdown(report: dict[str, Any]) -> str:
    return f"""# Latency Benchmark

Generated: {report['generated_at']}

Requests: {report['requests']}

Throughput: {report['throughput_requests_per_second']} requests/sec

| Metric | ms |
|---|---:|
| p50 | {report['latency_ms']['p50']} |
| p95 | {report['latency_ms']['p95']} |
| p99 | {report['latency_ms']['p99']} |
| max | {report['latency_ms']['max']} |

Note: {report['note']}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the local serving path.")
    parser.add_argument("--input", default="data/processed/curated_records.jsonl")
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args(argv)

    report = run_benchmark(input_path=args.input, requests=args.requests)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())