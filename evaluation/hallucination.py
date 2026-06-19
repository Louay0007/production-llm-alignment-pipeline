"""Unsupported-claim and hallucination measurement helpers."""

from __future__ import annotations

from evaluation.model_simulator import count_unsupported_claims


def unsupported_claim_rate(total_claims: int, unsupported_claims: int) -> float:
    if total_claims <= 0:
        return 0.0
    return unsupported_claims / total_claims


def score_responses_for_unsupported_claims(responses: list[str]) -> dict[str, float | int]:
    total = len(responses)
    unsupported = sum(count_unsupported_claims(response) for response in responses)
    return {
        "responses": total,
        "unsupported_claims": unsupported,
        "unsupported_claim_rate": unsupported_claim_rate(total, unsupported),
    }