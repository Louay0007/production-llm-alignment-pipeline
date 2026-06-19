"""PII and secrets redaction utilities."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from data_pipeline.io import read_jsonl, write_jsonl

REDACTION_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("phone", re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"), "[PHONE]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    ("api_key", re.compile(r"\b(?:sk|pk|hf|ghp)_[A-Za-z0-9_\-]{16,}\b"), "[SECRET]"),
    ("account_number", re.compile(r"\b(?:account|acct)\s*(?:number|no\.)?\s*[:#-]?\s*\d{6,}\b", re.IGNORECASE), "[ACCOUNT]"),
]


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    redacted = text
    counts: dict[str, int] = {}
    for name, pattern, replacement in REDACTION_PATTERNS:
        redacted, count = pattern.subn(replacement, redacted)
        if count:
            counts[name] = count
    return redacted, counts


def redact_record(record: dict[str, Any]) -> dict[str, Any]:
    text = str(record.get("text", ""))
    redacted_text, counts = redact_text(text)
    updated = dict(record)
    updated["text"] = redacted_text
    updated["redactions"] = counts
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redact PII and secrets from JSONL records with a text field.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    records = [redact_record(record) for record in read_jsonl(args.input)]
    count = write_jsonl(args.output, records)
    print(f"Wrote {count} redacted records to {Path(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())