"""Optional FastAPI app for the production gateway path."""

from __future__ import annotations

from typing import Any

from monitoring.metrics import render_prometheus
from serving.core import ContractReviewError, health, metadata, review_contract

try:
    from fastapi import FastAPI, HTTPException, Response
except ImportError:  # pragma: no cover - exercised only without optional deps
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Response = None  # type: ignore[assignment]


def create_app() -> Any:
    if FastAPI is None:
        raise RuntimeError("FastAPI is not installed. Use `python -m serving.dev_server` for local serving.")

    api = FastAPI(title="Legal Contract Review Gateway", version="0.6.0")

    @api.get("/health")
    def health_route() -> dict[str, Any]:
        return health()

    @api.get("/v1/metadata")
    def metadata_route() -> dict[str, Any]:
        return metadata()

    @api.get("/metrics")
    def metrics_route() -> Any:
        return Response(content=render_prometheus(), media_type="text/plain; version=0.0.4")

    @api.post("/v1/contract-review")
    def contract_review_route(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return review_contract(payload)
        except ContractReviewError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


app = create_app() if FastAPI is not None else None


if __name__ == "__main__":
    from serving.dev_server import main

    raise SystemExit(main())