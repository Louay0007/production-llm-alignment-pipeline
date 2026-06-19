"""In-process Prometheus-style metrics for the local gateway."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock

LATENCY_BUCKETS_MS = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, float("inf")]


@dataclass
class GatewayMetrics:
    requests_total: int = 0
    errors_total: int = 0
    refusals_total: int = 0
    latency_sum_ms: float = 0.0
    latency_count: int = 0
    latency_buckets: dict[float, int] = field(default_factory=lambda: {bucket: 0 for bucket in LATENCY_BUCKETS_MS})


_METRICS = GatewayMetrics()
_LOCK = Lock()


def record_request(*, latency_ms: float, status_code: int, refused: bool = False) -> None:
    with _LOCK:
        _METRICS.requests_total += 1
        if status_code >= 400:
            _METRICS.errors_total += 1
        if refused:
            _METRICS.refusals_total += 1
        _METRICS.latency_sum_ms += latency_ms
        _METRICS.latency_count += 1
        for bucket in LATENCY_BUCKETS_MS:
            if latency_ms <= bucket:
                _METRICS.latency_buckets[bucket] += 1


def render_prometheus() -> str:
    with _LOCK:
        lines = [
            "# HELP legal_contract_review_requests_total Total contract review requests.",
            "# TYPE legal_contract_review_requests_total counter",
            f"legal_contract_review_requests_total {_METRICS.requests_total}",
            "# HELP legal_contract_review_errors_total Total failed contract review requests.",
            "# TYPE legal_contract_review_errors_total counter",
            f"legal_contract_review_errors_total {_METRICS.errors_total}",
            "# HELP legal_contract_review_refusals_total Total safety refusals.",
            "# TYPE legal_contract_review_refusals_total counter",
            f"legal_contract_review_refusals_total {_METRICS.refusals_total}",
            "# HELP legal_contract_review_latency_ms Contract review request latency in milliseconds.",
            "# TYPE legal_contract_review_latency_ms histogram",
        ]
        for bucket, count in _METRICS.latency_buckets.items():
            le = "+Inf" if bucket == float("inf") else str(bucket)
            lines.append(f'legal_contract_review_latency_ms_bucket{{le="{le}"}} {count}')
        lines.extend(
            [
                f"legal_contract_review_latency_ms_sum {round(_METRICS.latency_sum_ms, 4)}",
                f"legal_contract_review_latency_ms_count {_METRICS.latency_count}",
            ]
        )
        return "\n".join(lines) + "\n"


def snapshot() -> dict[str, float | int]:
    with _LOCK:
        return {
            "requests_total": _METRICS.requests_total,
            "errors_total": _METRICS.errors_total,
            "refusals_total": _METRICS.refusals_total,
            "latency_average_ms": round(_METRICS.latency_sum_ms / _METRICS.latency_count, 4) if _METRICS.latency_count else 0,
        }