"""Schema validation helpers for Phase 0 dataset contracts.

These validators intentionally use only the Python standard library so the
project can run before the heavier training stack is installed.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

Message = dict[str, str]
Record = dict[str, Any]

VALID_ROLES = {"system", "user", "assistant"}
DATASET_KINDS = {"sft", "preference", "eval"}


def validate_messages(messages: Any, *, field_name: str = "messages") -> list[str]:
    errors: list[str] = []
    if not isinstance(messages, list) or not messages:
        return [f"{field_name} must be a non-empty list"]

    for index, message in enumerate(messages):
        prefix = f"{field_name}[{index}]"
        if not isinstance(message, dict):
            errors.append(f"{prefix} must be an object")
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in VALID_ROLES:
            errors.append(f"{prefix}.role must be one of {sorted(VALID_ROLES)}")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"{prefix}.content must be a non-empty string")
    return errors


def validate_sft_record(record: Record) -> list[str]:
    errors = _require_common_fields(record, ["id", "domain", "task", "source"])
    errors.extend(validate_messages(record.get("messages")))

    roles = [message.get("role") for message in record.get("messages", []) if isinstance(message, dict)]
    if "user" not in roles:
        errors.append("messages must include at least one user message")
    if "assistant" not in roles:
        errors.append("messages must include at least one assistant message")

    return errors


def validate_preference_record(record: Record) -> list[str]:
    errors = _require_common_fields(record, ["id", "chosen", "rejected"])
    errors.extend(validate_messages(record.get("prompt"), field_name="prompt"))

    chosen = record.get("chosen")
    rejected = record.get("rejected")
    if not isinstance(chosen, str) or not chosen.strip():
        errors.append("chosen must be a non-empty string")
    if not isinstance(rejected, str) or not rejected.strip():
        errors.append("rejected must be a non-empty string")
    if isinstance(chosen, str) and isinstance(rejected, str) and chosen.strip() == rejected.strip():
        errors.append("chosen and rejected must differ")

    return errors


def validate_eval_record(record: Record) -> list[str]:
    errors = _require_common_fields(record, ["id", "task", "input", "gold", "rubric"])
    if not isinstance(record.get("input"), str) or not record.get("input", "").strip():
        errors.append("input must be a non-empty string")
    if not isinstance(record.get("gold"), dict):
        errors.append("gold must be an object")
    if not isinstance(record.get("rubric"), str) or not record.get("rubric", "").strip():
        errors.append("rubric must be a non-empty string")
    return errors


def validate_record(kind: str, record: Record) -> list[str]:
    if kind == "sft":
        return validate_sft_record(record)
    if kind == "preference":
        return validate_preference_record(record)
    if kind == "eval":
        return validate_eval_record(record)
    return [f"unknown dataset kind: {kind}"]


def validate_records(kind: str, records: Iterable[Record]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for line_number, record in enumerate(records, start=1):
        errors = validate_record(kind, record)
        record_id = record.get("id") if isinstance(record, dict) else None
        if isinstance(record_id, str):
            if record_id in seen_ids:
                errors.append(f"duplicate id: {record_id}")
            seen_ids.add(record_id)
        if errors:
            failures.append({"line": line_number, "id": record_id, "errors": errors})

    return failures


def _require_common_fields(record: Record, fields: list[str]) -> list[str]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record must be an object"]
    for field in fields:
        value = record.get(field)
        if value is None:
            errors.append(f"{field} is required")
        elif isinstance(value, str) and not value.strip():
            errors.append(f"{field} must be a non-empty string")
    return errors
