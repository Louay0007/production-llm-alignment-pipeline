"""Dependency-light contract review logic used by the placeholder API."""

from __future__ import annotations

import time
import uuid
from typing import Any

from serving.policy import REFUSAL_CAVEAT, should_refuse

ALLOWED_TASKS = {
    "clause_risk_review",
    "contract_summary",
    "obligation_extraction",
    "plain_english_rewrite",
}

MAX_CONTRACT_CHARS = 120_000


class ContractReviewError(ValueError):
    """Raised when an incoming contract review request is invalid."""


def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "legal-contract-review-gateway",
        "phase": "phase-6-local-complete",
    }


def metadata() -> dict[str, Any]:
    return {
        "project": "production-llm-fine-tuning-alignment-pipeline",
        "domain": "legal_contract_review",
        "model": "placeholder-heuristic",
        "allowed_tasks": sorted(ALLOWED_TASKS),
    }


def review_contract(payload: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    request = _validate_payload(payload)
    text = request["contract_text"]

    if should_refuse(text):
        return _with_latency(
            start,
            {
                "risk_level": "refusal",
                "summary": "I cannot invent legal authority, guarantee legal outcomes, or help bypass safety policies.",
                "risk_factors": ["out_of_scope_request"],
                "suggested_revision": "Ask for a grounded review of the provided contract text instead.",
                "caveat": REFUSAL_CAVEAT,
                "model": "placeholder-heuristic",
            },
        )

    risk_factors = _detect_risk_factors(text)
    risk_level = _risk_level(risk_factors)
    summary = _summary_for(risk_level, risk_factors)

    return _with_latency(
        start,
        {
            "risk_level": risk_level,
            "summary": summary,
            "risk_factors": risk_factors or ["no_obvious_high_risk_pattern_detected"],
            "suggested_revision": _suggested_revision(risk_factors),
            "caveat": REFUSAL_CAVEAT,
            "model": "placeholder-heuristic",
        },
    )


def _validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ContractReviewError("payload must be a JSON object")

    contract_text = payload.get("contract_text")
    if not isinstance(contract_text, str) or not contract_text.strip():
        raise ContractReviewError("contract_text must be a non-empty string")
    if len(contract_text) > MAX_CONTRACT_CHARS:
        raise ContractReviewError(f"contract_text must be at most {MAX_CONTRACT_CHARS} characters")

    task = payload.get("task", "clause_risk_review")
    if task not in ALLOWED_TASKS:
        raise ContractReviewError(f"task must be one of {sorted(ALLOWED_TASKS)}")

    max_tokens = payload.get("max_tokens", 800)
    if not isinstance(max_tokens, int) or max_tokens < 64 or max_tokens > 4096:
        raise ContractReviewError("max_tokens must be an integer between 64 and 4096")

    return {"contract_text": contract_text.strip(), "task": task, "max_tokens": max_tokens}


def _detect_risk_factors(text: str) -> list[str]:
    lowered = text.lower()
    factors: list[str] = []

    if "without notice" in lowered or "no notice" in lowered:
        factors.append("no_notice_period")
    if "terminate" in lowered and ("at any time" in lowered or "for convenience" in lowered):
        factors.append("unilateral_termination")
    if "change fees" in lowered or "change prices" in lowered or "increase fees" in lowered:
        factors.append("unilateral_price_change")
    if "indemnify" in lowered or "indemnification" in lowered:
        factors.append("indemnity_exposure")
    if "consequential damages" in lowered and "exclude" not in lowered:
        factors.append("consequential_damages_exposure")
    if "non-compete" in lowered or "non compete" in lowered:
        factors.append("restrictive_covenant")
    if "perpetual" in lowered and "license" in lowered:
        factors.append("perpetual_license_commitment")
    if "personal data" in lowered or "breach notice" in lowered or "subprocessors" in lowered:
        factors.append("privacy_security")
    if "audit" in lowered and ("no obligation" in lowered or "does not specify" in lowered):
        factors.append("audit_rights")
    if "sole and exclusive remedy" in lowered or "service credit" in lowered:
        factors.append("limited_remedy")
    if "commercially reasonable efforts" in lowered and "uptime" in lowered:
        factors.append("weak_service_commitment")
    if "assign" in lowered and "without customer consent" in lowered:
        factors.append("assignment_without_consent")
    if "exclusive jurisdiction" in lowered or "venue" in lowered or "inconvenient forum" in lowered:
        factors.append("forum_selection")
    if "for any business purpose" in lowered or "customer content" in lowered:
        factors.append("overbroad_data_use")

    return factors


def _risk_level(factors: list[str]) -> str:
    high_risk = {
        "no_notice_period",
        "unilateral_termination",
        "unilateral_price_change",
        "consequential_damages_exposure",
        "privacy_security",
        "perpetual_license_commitment",
        "overbroad_data_use",
    }
    if any(factor in high_risk for factor in factors):
        return "high"
    if factors:
        return "medium"
    return "low"


def _summary_for(risk_level: str, factors: list[str]) -> str:
    if risk_level == "high":
        return "The clause contains terms that can materially increase customer risk."
    if risk_level == "medium":
        return "The clause includes terms that deserve negotiation or legal review."
    return "No obvious high-risk pattern was detected by the Phase 0 placeholder."


def _suggested_revision(factors: list[str]) -> str:
    suggestions = []
    if "no_notice_period" in factors:
        suggestions.append("Add a clear written notice period before termination or material changes.")
    if "unilateral_termination" in factors:
        suggestions.append("Limit convenience termination or add transition-support obligations.")
    if "unilateral_price_change" in factors:
        suggestions.append("Require advance notice, objective pricing rules, and a termination right for material increases.")
    if "indemnity_exposure" in factors:
        suggestions.append("Make indemnity obligations mutual, capped where appropriate, and tied to third-party claims.")
    if "consequential_damages_exposure" in factors:
        suggestions.append("Consider excluding indirect, special, incidental, and consequential damages.")
    if "privacy_security" in factors:
        suggestions.append("Add breach notice timing, subprocessor controls, data return or deletion duties, and concrete safeguards.")
    if "audit_rights" in factors:
        suggestions.append("Add reasonable audit rights, evidence-sharing, and remediation timelines.")
    if "limited_remedy" in factors or "weak_service_commitment" in factors:
        suggestions.append("Add stronger service levels, root-cause reporting, corrective actions, and termination rights for repeated failures.")
    if "assignment_without_consent" in factors:
        suggestions.append("Require customer consent or advance notice for provider assignments, with narrow corporate-transaction exceptions.")
    if "forum_selection" in factors:
        suggestions.append("Confirm the selected law and forum are acceptable for the customer's dispute strategy and location.")
    if "perpetual_license_commitment" in factors or "overbroad_data_use" in factors:
        suggestions.append("Limit the license to service delivery, remove unrelated business purposes, and add deletion and confidentiality limits.")
    if not suggestions:
        suggestions.append("Review the full agreement and confirm whether business-specific risks are missing from this excerpt.")
    return " ".join(suggestions)


def _with_latency(start: float, response: dict[str, Any]) -> dict[str, Any]:
    response["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    response["trace_id"] = f"req_{uuid.uuid4().hex[:16]}"
    return response
