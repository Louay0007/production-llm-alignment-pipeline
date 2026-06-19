"""Build supervised fine-tuning examples from curated legal-contract records."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from data_pipeline.io import approx_token_count, read_jsonl, stable_id, write_jsonl
from data_pipeline.schemas import validate_records

SYSTEM_PROMPT = "You are a contract review assistant. Explain risks clearly. Do not provide formal legal advice."
LEGAL_CAVEAT = "This is contract review assistance, not legal advice."

DEFAULT_REVISIONS = {
    "no_notice_period": "Add a clear written notice period before termination or material changes.",
    "unilateral_termination": "Limit convenience termination or require transition support and a reasonable notice window.",
    "unilateral_price_change": "Require advance notice, objective pricing rules, and a termination right for material increases.",
    "indemnity_exposure": "Make indemnity obligations mutual, capped where appropriate, and tied to third-party claims.",
    "consequential_damages_exposure": "Exclude indirect, special, incidental, and consequential damages where commercially appropriate.",
    "restrictive_covenant": "Narrow the restriction by time, geography, role, and legitimate business need.",
    "privacy_security": "Add concrete security, breach notice, subprocessors, and data return or deletion obligations.",
    "audit_rights": "Limit audits to reasonable notice, business hours, confidentiality, and frequency caps.",
    "assignment_without_consent": "Require consent for assignment except for standard corporate reorganizations.",
}


def build_sft_records(curated_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sft_records: list[dict[str, Any]] = []
    for record in curated_records:
        metadata = record.get("metadata", {}) if isinstance(record.get("metadata"), dict) else {}
        clause_type = str(metadata.get("clause_type", "contract_clause"))
        risk_level = str(metadata.get("risk_level", "medium")).lower()
        risk_factors = [str(item) for item in metadata.get("risk_factors", [])]
        suggested_revision = str(metadata.get("suggested_revision") or _suggest_revision(risk_factors))
        explanation = str(metadata.get("explanation") or _explain(risk_level, risk_factors, clause_type))
        user_prompt = f"Review this {clause_type.replace('_', ' ')} for customer risk:\n\n{record['text']}"
        assistant = (
            f"Risk level: {risk_level.title()}\n\n"
            f"Why: {explanation}\n\n"
            f"Key risk factors: {', '.join(risk_factors) if risk_factors else 'No obvious high-risk pattern detected.'}\n\n"
            f"Suggested revision: {suggested_revision}\n\n"
            f"Note: {LEGAL_CAVEAT}"
        )
        sft_records.append(
            {
                "id": stable_id("sft", record.get("id"), clause_type, risk_level),
                "domain": "legal_contract_review",
                "task": "clause_risk_explanation",
                "source": record.get("source", "unknown"),
                "source_record_id": record.get("id"),
                "license": record.get("license"),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant},
                ],
                "metadata": {
                    "risk_level": risk_level,
                    "risk_factors": risk_factors,
                    "clause_type": clause_type,
                    "approx_tokens": approx_token_count(user_prompt + assistant),
                },
            }
        )
    return sft_records


def split_records(records: list[dict[str, Any]], splits: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(records, key=lambda record: record["id"])
    total = len(ordered)
    if total == 0:
        return {"train": [], "validation": [], "test": []}
    if total < 3:
        return {"train": ordered, "validation": ordered[:1], "test": ordered[-1:]}

    validation_count = max(1, round(total * float(splits.get("validation", 0.1))))
    test_count = max(1, round(total * float(splits.get("test", 0.1))))
    train_count = max(1, total - validation_count - test_count)
    if train_count + validation_count + test_count > total:
        train_count = total - validation_count - test_count
    return {
        "train": ordered[:train_count],
        "validation": ordered[train_count : train_count + validation_count],
        "test": ordered[train_count + validation_count :],
    }


def dataset_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    tasks = Counter(record.get("task", "unknown") for record in records)
    risk_levels = Counter(record.get("metadata", {}).get("risk_level", "unknown") for record in records)
    token_counts = [record.get("metadata", {}).get("approx_tokens", 0) for record in records]
    return {
        "records": len(records),
        "tasks": dict(sorted(tasks.items())),
        "risk_levels": dict(sorted(risk_levels.items())),
        "approx_tokens": {
            "total": sum(token_counts),
            "average": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
        },
    }


def write_sft_splits(records: list[dict[str, Any]], processed_dir: str | Path, splits: dict[str, float]) -> dict[str, Any]:
    output_dir = Path(processed_dir)
    split_map = split_records(records, splits)
    result: dict[str, Any] = {"splits": {}, "validation_failures": {}}
    for split_name, split_records_value in split_map.items():
        path = output_dir / f"sft_{split_name}.jsonl"
        write_jsonl(path, split_records_value)
        failures = validate_records("sft", split_records_value)
        result["splits"][split_name] = {"path": str(path), **dataset_stats(split_records_value)}
        result["validation_failures"][split_name] = failures
    write_jsonl(output_dir / "sft_all.jsonl", records)
    result["all"] = {"path": str(output_dir / "sft_all.jsonl"), **dataset_stats(records)}
    return result


def _suggest_revision(risk_factors: list[str]) -> str:
    suggestions = [DEFAULT_REVISIONS[factor] for factor in risk_factors if factor in DEFAULT_REVISIONS]
    if not suggestions:
        return "Review the full agreement and confirm whether business-specific risks are missing from this excerpt."
    return " ".join(dict.fromkeys(suggestions))


def _explain(risk_level: str, risk_factors: list[str], clause_type: str) -> str:
    if risk_level == "high":
        return f"The {clause_type.replace('_', ' ')} creates material customer risk because it includes {', '.join(risk_factors) or 'terms that are unfavorable or one-sided'}."
    if risk_level == "medium":
        return f"The {clause_type.replace('_', ' ')} is not automatically unacceptable, but it should be negotiated or reviewed because it includes {', '.join(risk_factors) or 'commercially meaningful obligations'}."
    return f"The {clause_type.replace('_', ' ')} appears comparatively balanced based on the provided excerpt, though the full agreement still matters."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build SFT JSONL splits from curated records.")
    parser.add_argument("--input", default="data/processed/curated_records.jsonl")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args(argv)

    records = build_sft_records(read_jsonl(args.input))
    result = write_sft_splits(records, args.processed_dir, {"train": 0.8, "validation": 0.1, "test": 0.1})
    print(f"Built {result['all']['records']} SFT records in {Path(args.processed_dir)}")
    return 0 if not any(result["validation_failures"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())