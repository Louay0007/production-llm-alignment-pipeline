"""Exact and near-duplicate filtering for curated legal-contract records."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from data_pipeline.io import read_jsonl, sha256_text, write_json, write_jsonl

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def token_fingerprint(text: str) -> frozenset[str]:
    tokens = TOKEN_RE.findall(text.casefold())
    if len(tokens) < 3:
        return frozenset(tokens)
    shingles = {" ".join(tokens[index : index + 3]) for index in range(len(tokens) - 2)}
    return frozenset(shingles)


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def deduplicate_records(records: list[dict[str, Any]], *, near_duplicate_threshold: float = 0.92) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    exact_hashes: set[str] = set()
    fingerprints: list[tuple[str, frozenset[str]]] = []

    for record in records:
        text = str(record.get("text", ""))
        normalized = normalize_text(text)
        content_hash = sha256_text(normalized)
        if content_hash in exact_hashes:
            rejected.append({"id": record.get("id"), "reason": "exact_duplicate"})
            continue

        fingerprint = token_fingerprint(normalized)
        duplicate_of = None
        for existing_id, existing_fingerprint in fingerprints:
            if jaccard(fingerprint, existing_fingerprint) >= near_duplicate_threshold:
                duplicate_of = existing_id
                break
        if duplicate_of:
            rejected.append({"id": record.get("id"), "reason": "near_duplicate", "duplicate_of": duplicate_of})
            continue

        updated = dict(record)
        updated["content_hash"] = content_hash
        accepted.append(updated)
        exact_hashes.add(content_hash)
        fingerprints.append((str(updated.get("id")), fingerprint))

    return accepted, rejected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remove exact and near-duplicate JSONL records.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rejected", default="reports/deduplicated_rejected.json")
    parser.add_argument("--threshold", type=float, default=0.92)
    args = parser.parse_args(argv)

    accepted, rejected = deduplicate_records(read_jsonl(args.input), near_duplicate_threshold=args.threshold)
    count = write_jsonl(args.output, accepted)
    write_json(args.rejected, rejected)
    print(f"Wrote {count} deduplicated records to {Path(args.output)}")
    print(f"Rejected {len(rejected)} duplicates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())