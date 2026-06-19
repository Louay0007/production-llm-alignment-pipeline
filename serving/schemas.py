"""Typed request and response shapes for serving code."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class ContractReviewRequest(TypedDict):
    contract_text: str
    task: NotRequired[str]
    jurisdiction_hint: NotRequired[str]
    max_tokens: NotRequired[int]


class ContractReviewResponse(TypedDict):
    risk_level: str
    summary: str
    risk_factors: list[str]
    suggested_revision: str
    caveat: str
    model: str
    latency_ms: float
