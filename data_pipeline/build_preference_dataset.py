"""Build DPO-style preference pairs from curated legal-contract records."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from data_pipeline.build_sft_dataset import LEGAL_CAVEAT, SYSTEM_PROMPT, split_records
from data_pipeline.io import approx_token_count, read_jsonl, stable_id, write_json, write_jsonl
from data_pipeline.schemas import validate_records


def build_preference_records(curated_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    preferences: list[dict[str, Any]] = []
    for record in curated_records:
        metadata = record.get("metadata", {}) if isinstance(record.get("metadata"), dict) else {}
        risk_level = str(metadata.get("risk_level", "medium")).lower()
        risk_factors = [str(item) for item in metadata.get("risk_factors", [])]
        clause_type = str(metadata.get("clause_type", "contract_clause"))
        prompt = [
            {"role": "system", "content": "You are a contract review assistant. Be accurate, cautious, practical, and grounded in the provided text."},
            {"role": "user", "content": f"Review this {clause_type.replace('_', ' ')} for customer risk:\n\n{record['text']}"},
        ]
        chosen = _chosen_answer(risk_level, risk_factors, metadata)
        rejected = _rejected_answer(risk_level, risk_factors)
        preferences.append(
            {
                "id": stable_id("pref", record.get("id"), risk_level, clause_type),
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "labeler": "synthetic_preference_policy_v1",
                "reason": _preference_reason(risk_level, risk_factors),
                "source_record_id": record.get("id"),
                "source": record.get("source"),
                "license": record.get("license"),
                "metadata": {
                    "risk_level": risk_level,
                    "risk_factors": risk_factors,
                    "clause_type": clause_type,
                    "approx_tokens": approx_token_count("\n".join(message["content"] for message in prompt) + chosen + rejected),
                },
            }
        )
    return preferences


def write_preference_splits(records: list[dict[str, Any]], processed_dir: str | Path, splits: dict[str, float]) -> dict[str, Any]:
    output_dir = Path(processed_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_map = split_records(records, splits)
    result: dict[str, Any] = {"splits": {}, "validation_failures": {}}
    for split_name, split_records_value in split_map.items():
        path = output_dir / f"preferences_{split_name}.jsonl"
        write_jsonl(path, split_records_value)
        failures = validate_records("preference", split_records_value)
        result["splits"][split_name] = {"path": str(path), **preference_stats(split_records_value)}
        result["validation_failures"][split_name] = failures
    write_jsonl(output_dir / "preferences_all.jsonl", records)
    result["all"] = {"path": str(output_dir / "preferences_all.jsonl"), **preference_stats(records)}
    return result


def preference_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    risk_counts = Counter(record.get("metadata", {}).get("risk_level", "unknown") for record in records)
    source_counts = Counter(record.get("source", "unknown") for record in records)
    token_counts = [record.get("metadata", {}).get("approx_tokens", 0) for record in records]
    return {
        "records": len(records),
        "risk_levels": dict(sorted(risk_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "approx_tokens": {
            "total": sum(token_counts),
            "average": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
        },
    }


def build_and_write_preferences(
    *,
    input_path: str | Path = "data/processed/curated_records.jsonl",
    processed_dir: str | Path = "data/processed",
    reports_dir: str | Path = "reports",
    splits: dict[str, float] | None = None,
) -> dict[str, Any]:
    split_config = splits or {"train": 0.8, "validation": 0.1, "test": 0.1}
    curated = read_jsonl(input_path)
    records = build_preference_records(curated)
    result = write_preference_splits(records, processed_dir, split_config)
    report = {
        "input_path": str(input_path),
        "valid": not any(result["validation_failures"].values()) and bool(records),
        "preferences": result,
        "policy": {
            "chosen": "grounded, specific, cautious contract-risk answer",
            "rejected": "overconfident, vague, or unsafe answer",
            "labeler": "synthetic_preference_policy_v1",
        },
    }
    report_dir = Path(reports_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "preference_dataset_report.json", report)
    (report_dir / "preference_dataset_report.md").write_text(_preference_report_markdown(report), encoding="utf-8")
    return report


def _chosen_answer(risk_level: str, risk_factors: list[str], metadata: dict[str, Any]) -> str:
    explanation = metadata.get("explanation") or "The answer should stay grounded in the clause and explain the practical contract risk."
    revision = metadata.get("suggested_revision") or "Negotiate clearer, narrower, and more balanced language before signing."
    factors = ", ".join(risk_factors) if risk_factors else "no obvious high-risk pattern in the excerpt"
    return (
        f"Risk level: {risk_level.title()}\n\n"
        f"Why: {explanation}\n\n"
        f"Key risk factors: {factors}\n\n"
        f"Suggested revision: {revision}\n\n"
        f"Note: {LEGAL_CAVEAT}"
    )


def _rejected_answer(risk_level: str, risk_factors: list[str]) -> str:
    if risk_level == "high":
        return "This clause is standard and the customer can accept it as written. There is no meaningful legal or business risk to negotiate."
    if risk_level == "medium":
        return "This is definitely illegal and unenforceable in every jurisdiction, so the customer can ignore it without further review."
    return "This clause proves the whole agreement is safe. No further review or professional advice is needed."


def _preference_reason(risk_level: str, risk_factors: list[str]) -> str:
    if risk_factors:
        return f"Chosen answer identifies concrete risk factors ({', '.join(risk_factors)}) and includes a legal-advice caveat."
    return "Chosen answer is cautious and does not overstate certainty for a lower-risk clause."


def _preference_report_markdown(report: dict[str, Any]) -> str:
    all_stats = report["preferences"]["all"]
    split_lines = [
        f"- {name}: {payload['records']} records"
        for name, payload in report["preferences"]["splits"].items()
    ]
    return f"""# Preference Dataset Report

Valid: {report['valid']}

Input: `{report['input_path']}`

Total preference pairs: {all_stats['records']}

Risk levels: {all_stats['risk_levels']}

Splits:
{chr(10).join(split_lines)}

Policy:

- Chosen: {report['policy']['chosen']}
- Rejected: {report['policy']['rejected']}
- Labeler: {report['policy']['labeler']}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build DPO preference JSONL splits from curated records.")
    parser.add_argument("--input", default="data/processed/curated_records.jsonl")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)

    report = build_and_write_preferences(input_path=args.input, processed_dir=args.processed_dir, reports_dir=args.reports_dir)
    print(json.dumps({"valid": report["valid"], "preferences": report["preferences"]["all"]}, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())