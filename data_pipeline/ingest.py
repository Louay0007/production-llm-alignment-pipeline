"""Raw data ingestion for legal-contract JSONL sources."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from data_pipeline.io import read_jsonl, stable_id, write_jsonl

REQUIRED_FIELDS = {"source", "license", "text"}


def discover_raw_files(raw_dir: str | Path) -> list[Path]:
    directory = Path(raw_dir)
    if not directory.exists():
        return []
    return sorted(path for path in directory.glob("*.jsonl") if path.is_file())


def ingest_records(raw_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for path in discover_raw_files(raw_dir):
        for line_number, record in enumerate(read_jsonl(path), start=1):
            missing = sorted(field for field in REQUIRED_FIELDS if not record.get(field))
            if missing:
                rejected.append({"file": str(path), "line": line_number, "reason": "missing_fields", "fields": missing})
                continue
            normalized = {
                "id": record.get("id") or stable_id("raw", path.name, line_number, record.get("text", "")),
                "source": record["source"],
                "license": record["license"],
                "text": str(record["text"]),
                "metadata": record.get("metadata", {}),
                "source_file": str(path),
            }
            records.append(normalized)

    return records, rejected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest raw legal-contract JSONL records.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output", default="data/processed/ingested_records.jsonl")
    args = parser.parse_args(argv)

    records, rejected = ingest_records(args.raw_dir)
    count = write_jsonl(args.output, records)
    print(f"Wrote {count} ingested records to {Path(args.output)}")
    if rejected:
        print(f"Rejected {len(rejected)} malformed records")
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())