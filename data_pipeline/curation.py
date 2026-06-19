"""End-to-end local data curation pipeline for Phase 1."""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.build_sft_dataset import build_sft_records, write_sft_splits
from data_pipeline.config import load_config
from data_pipeline.deduplicate import deduplicate_records
from data_pipeline.ingest import ingest_records
from data_pipeline.io import approx_token_count, sha256_text, write_json, write_jsonl
from data_pipeline.quality_filter import passes_quality, score_record
from data_pipeline.redact_pii import redact_record

WHITESPACE_RE = re.compile(r"\s+")
BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*confidential\s*$", re.IGNORECASE | re.MULTILINE),
]


def run_curation(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    paths = config.get("paths", {})
    quality = config.get("quality", {})
    splits = config.get("splits", {"train": 0.8, "validation": 0.1, "test": 0.1})

    raw_dir = Path(paths.get("raw_dir", "data/raw"))
    processed_dir = Path(paths.get("processed_dir", "data/processed"))
    reports_dir = Path(paths.get("reports_dir", "reports"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ingested, ingest_rejections = ingest_records(raw_dir)
    cleaned, cleaning_rejections = clean_records(
        ingested,
        min_chars=int(quality.get("min_text_chars", 120)),
        max_chars=int(quality.get("max_text_chars", 120000)),
        allowed_sources=set(config.get("allowed_sources", [])),
        require_source=bool(quality.get("require_source", True)),
        require_license=bool(quality.get("require_license", True)),
    )
    redacted = [redact_record(record) for record in cleaned] if quality.get("redact_pii", True) else cleaned
    scored = []
    quality_rejections: list[dict[str, Any]] = []
    for record in redacted:
        updated = dict(record)
        updated.update(score_record(updated, min_chars=int(quality.get("min_text_chars", 120)), max_chars=int(quality.get("max_text_chars", 120000))))
        if passes_quality(updated):
            scored.append(updated)
        else:
            quality_rejections.append({"id": updated.get("id"), "reason": "low_quality_score", "quality_score": updated.get("quality_score")})

    deduplicated, duplicate_rejections = deduplicate_records(scored) if quality.get("deduplicate", True) else (scored, [])
    curated = finalize_curated_records(deduplicated)
    sft_records = build_sft_records(curated)
    sft_result = write_sft_splits(sft_records, processed_dir, splits)

    write_jsonl(processed_dir / "ingested_records.jsonl", ingested)
    write_jsonl(processed_dir / "cleaned_records.jsonl", cleaned)
    write_jsonl(processed_dir / "curated_records.jsonl", curated)

    report = build_report(
        config=config,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        ingested=ingested,
        cleaned=cleaned,
        curated=curated,
        sft_result=sft_result,
        rejections={
            "ingest": ingest_rejections,
            "cleaning": cleaning_rejections,
            "quality": quality_rejections,
            "duplicates": duplicate_rejections,
        },
    )
    write_json(reports_dir / "data_curation_report.json", report)
    write_json(reports_dir / "dataset_stats.json", report["dataset_stats"])
    write_dataset_card(Path("docs/dataset_card.md"), report)
    write_markdown_report(reports_dir / "data_curation_report.md", report)
    return report


def clean_records(
    records: list[dict[str, Any]],
    *,
    min_chars: int,
    max_chars: int,
    allowed_sources: set[str],
    require_source: bool,
    require_license: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for record in records:
        reason = _rejection_reason(record, min_chars=min_chars, max_chars=max_chars, allowed_sources=allowed_sources, require_source=require_source, require_license=require_license)
        if reason:
            rejected.append({"id": record.get("id"), "reason": reason})
            continue
        updated = dict(record)
        original_text = str(updated.get("text", ""))
        cleaned_text = normalize_contract_text(original_text)
        updated["text"] = cleaned_text
        updated["raw_text_sha256"] = sha256_text(original_text)
        updated["cleaning"] = {
            "original_chars": len(original_text),
            "cleaned_chars": len(cleaned_text),
            "approx_tokens": approx_token_count(cleaned_text),
        }
        accepted.append(updated)

    return accepted, rejected


def normalize_contract_text(text: str) -> str:
    normalized = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    for pattern in BOILERPLATE_PATTERNS:
        normalized = pattern.sub("", normalized)
    normalized = WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def finalize_curated_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    finalized: list[dict[str, Any]] = []
    for record in records:
        metadata = record.get("metadata", {}) if isinstance(record.get("metadata"), dict) else {}
        finalized.append(
            {
                "id": record.get("id"),
                "source": record.get("source"),
                "license": record.get("license"),
                "text": record.get("text"),
                "metadata": metadata,
                "source_file": record.get("source_file"),
                "raw_text_sha256": record.get("raw_text_sha256"),
                "content_hash": record.get("content_hash"),
                "quality_score": record.get("quality_score"),
                "signals": record.get("signals"),
                "redactions": record.get("redactions", {}),
                "curated_at": datetime.now(UTC).isoformat(),
            }
        )
    return finalized


def build_report(
    *,
    config: dict[str, Any],
    raw_dir: Path,
    processed_dir: Path,
    reports_dir: Path,
    ingested: list[dict[str, Any]],
    cleaned: list[dict[str, Any]],
    curated: list[dict[str, Any]],
    sft_result: dict[str, Any],
    rejections: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    source_counts = Counter(record.get("source", "unknown") for record in curated)
    license_counts = Counter(record.get("license", "unknown") for record in curated)
    risk_counts = Counter(record.get("metadata", {}).get("risk_level", "unknown") for record in curated)
    redaction_counts: Counter[str] = Counter()
    for record in curated:
        redaction_counts.update(record.get("redactions", {}))

    quality_scores = [float(record.get("quality_score", 0.0)) for record in curated]
    dataset_stats = {
        "curated_records": len(curated),
        "sources": dict(sorted(source_counts.items())),
        "licenses": dict(sorted(license_counts.items())),
        "risk_levels": dict(sorted(risk_counts.items())),
        "redactions": dict(sorted(redaction_counts.items())),
        "quality_score": {
            "min": min(quality_scores) if quality_scores else 0,
            "max": max(quality_scores) if quality_scores else 0,
            "average": round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0,
        },
        "sft": sft_result,
    }

    validation_failures = sft_result.get("validation_failures", {})
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "project": config.get("project", "legal_contract_review"),
        "version": config.get("version", "0.1.0"),
        "paths": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(processed_dir),
            "reports_dir": str(reports_dir),
        },
        "counts": {
            "ingested": len(ingested),
            "cleaned": len(cleaned),
            "curated": len(curated),
            "rejected": {name: len(items) for name, items in rejections.items()},
        },
        "dataset_stats": dataset_stats,
        "rejections": rejections,
        "valid": not any(validation_failures.values()) and len(curated) > 0,
    }


def write_dataset_card(path: Path, report: dict[str, Any]) -> None:
    stats = report["dataset_stats"]
    sft = stats["sft"]
    split_lines = []
    for split, payload in sft.get("splits", {}).items():
        split_lines.append(f"| {split} | {payload['records']} | {payload['path']} |")
    split_table = "\n".join(split_lines)
    content = f"""# Dataset Card

## Dataset Status

Phase 1 local curation is implemented. The current dataset is a seed legal-contract dataset used to exercise the full pipeline before adding larger public corpora.

## Generated At

{report['generated_at']}

## Sources

{_markdown_counter(stats['sources'])}

## Licenses

{_markdown_counter(stats['licenses'])}

## Risk-Level Coverage

{_markdown_counter(stats['risk_levels'])}

## Redaction Summary

{_markdown_counter(stats['redactions']) if stats['redactions'] else '- No PII or secret patterns were found in accepted records.'}

## SFT Splits

| Split | Records | Path |
|---|---:|---|
{split_table}

## Quality Summary

- Curated records: {stats['curated_records']}
- Average quality score: {stats['quality_score']['average']}
- Minimum quality score: {stats['quality_score']['min']}
- Maximum quality score: {stats['quality_score']['max']}

## Validation

The generated SFT splits are validated by `data_pipeline.validate_dataset` during curation.

## Exclusions

- Private client contracts.
- Confidential documents.
- Sources without clear permission.
- Records containing unredacted PII or secrets.

## Next Data Work

Replace or augment the seed data with documented public contract corpora, then keep the same curation, validation, and reporting flow.
"""
    path.write_text(content, encoding="utf-8")


def write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    stats = report["dataset_stats"]
    content = f"""# Data Curation Report

Generated: {report['generated_at']}

## Counts

- Ingested: {report['counts']['ingested']}
- Cleaned: {report['counts']['cleaned']}
- Curated: {report['counts']['curated']}
- Valid: {report['valid']}

## Rejections

{_markdown_nested_counter(report['counts']['rejected'])}

## SFT Splits

{_markdown_nested_counter({name: payload['records'] for name, payload in stats['sft']['splits'].items()})}

## Quality

- Average: {stats['quality_score']['average']}
- Min: {stats['quality_score']['min']}
- Max: {stats['quality_score']['max']}
"""
    path.write_text(content, encoding="utf-8")


def _markdown_counter(counter: dict[str, int]) -> str:
    if not counter:
        return "- None"
    return "\n".join(f"- {key}: {value}" for key, value in counter.items())


def _markdown_nested_counter(counter: dict[str, Any]) -> str:
    if not counter:
        return "- None"
    return "\n".join(f"- {key}: {value}" for key, value in counter.items())


def _rejection_reason(
    record: dict[str, Any],
    *,
    min_chars: int,
    max_chars: int,
    allowed_sources: set[str],
    require_source: bool,
    require_license: bool,
) -> str | None:
    text = normalize_contract_text(str(record.get("text", "")))
    if require_source and not record.get("source"):
        return "missing_source"
    if require_license and not record.get("license"):
        return "missing_license"
    if allowed_sources and record.get("source") not in allowed_sources:
        return "source_not_allowed"
    if len(text) < min_chars:
        return "text_too_short"
    if len(text) > max_chars:
        return "text_too_long"
    return None