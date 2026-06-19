"""Validate JSONL datasets against the Phase 0 schema contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data_pipeline.schemas import DATASET_KINDS, validate_records


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                records.append(
                    {
                        "id": None,
                        "_invalid_json": True,
                        "_line": line_number,
                        "_error": f"invalid JSON: {exc.msg}",
                    }
                )
                continue
            if isinstance(value, dict):
                records.append(value)
            else:
                records.append({"id": None, "_line": line_number, "_error": "line is not an object"})
    return records


def validate_jsonl(path: str | Path, kind: str) -> dict[str, Any]:
    dataset_path = Path(path)
    if kind not in DATASET_KINDS:
        raise ValueError(f"kind must be one of {sorted(DATASET_KINDS)}")
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    records = read_jsonl(dataset_path)
    structural_failures = [
        {"line": record.get("_line"), "id": None, "errors": [record.get("_error", "invalid record")]}
        for record in records
        if record.get("_invalid_json") or record.get("_error")
    ]
    valid_json_records = [record for record in records if not record.get("_invalid_json") and not record.get("_error")]
    schema_failures = validate_records(kind, valid_json_records)

    return {
        "path": str(dataset_path),
        "kind": kind,
        "records": len(records),
        "valid": not structural_failures and not schema_failures,
        "failures": structural_failures + schema_failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an SFT, preference, or eval JSONL dataset.")
    parser.add_argument("--path", required=True, help="Path to the JSONL file.")
    parser.add_argument("--kind", required=True, choices=sorted(DATASET_KINDS))
    parser.add_argument("--report", help="Optional path to write a JSON validation report.")
    args = parser.parse_args(argv)

    report = validate_jsonl(args.path, args.kind)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

