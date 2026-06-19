"""Quality scoring and filtering for legal-contract raw records."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from data_pipeline.io import read_jsonl, write_jsonl

DOMAIN_KEYWORDS = {
    "agreement",
    "clause",
    "contract",
    "customer",
    "vendor",
    "supplier",
    "terminate",
    "termination",
    "fees",
    "indemnify",
    "indemnification",
    "liability",
    "confidential",
    "notice",
    "license",
    "obligation",
    "service",
    "data",
    "audit",
}


def score_record(record: dict[str, Any], *, min_chars: int = 120, max_chars: int = 120000) -> dict[str, Any]:
    text = str(record.get("text", ""))
    lowered = text.lower()
    words = [word.strip(".,;:()[]{}\"'").lower() for word in lowered.split()]
    keyword_hits = len({word for word in words if word in DOMAIN_KEYWORDS})
    domain_relevance = min(1.0, keyword_hits / 5)
    length_score = 1.0 if min_chars <= len(text) <= max_chars else 0.0
    source_score = 1.0 if record.get("source") else 0.0
    license_score = 1.0 if record.get("license") else 0.0
    pii_penalty = min(0.3, 0.1 * sum(record.get("redactions", {}).values())) if isinstance(record.get("redactions"), dict) else 0.0

    quality_score = round(
        max(0.0, (0.45 * domain_relevance) + (0.25 * length_score) + (0.15 * source_score) + (0.15 * license_score) - pii_penalty),
        4,
    )
    return {
        "quality_score": quality_score,
        "signals": {
            "domain_relevance": round(domain_relevance, 4),
            "length_score": length_score,
            "source_score": source_score,
            "license_score": license_score,
            "pii_penalty": pii_penalty,
            "text_chars": len(text),
            "keyword_hits": keyword_hits,
        },
    }


def passes_quality(record: dict[str, Any], *, threshold: float = 0.55) -> bool:
    return float(record.get("quality_score", 0.0)) >= threshold


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score and filter legal-contract JSONL records.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args(argv)

    scored = []
    for record in read_jsonl(args.input):
        updated = dict(record)
        updated.update(score_record(updated))
        if passes_quality(updated, threshold=args.threshold):
            scored.append(updated)
    count = write_jsonl(args.output, scored)
    print(f"Wrote {count} quality-filtered records to {Path(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())