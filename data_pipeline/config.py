"""Small YAML/JSON config loader used before optional dependencies are installed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    text = config_path.read_text(encoding="utf-8-sig")
    if config_path.suffix.lower() == ".json":
        value = json.loads(text)
    else:
        value = _load_yaml(text)
    if not isinstance(value, dict):
        raise ValueError(f"config must be a mapping: {config_path}")
    return value


def _load_yaml(text: str) -> Any:
    try:
        import yaml  # type: ignore
    except ImportError:
        return _parse_simple_yaml(text)
    return yaml.safe_load(text) or {}


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    lines = _logical_lines(text)
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    for index, (indent, content) in enumerate(lines):
        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            if not isinstance(parent, list):
                raise ValueError(f"list item without list parent: {content}")
            item_text = content[2:].strip()
            if ": " in item_text:
                key, raw_value = item_text.split(":", 1)
                item = {key.strip(): _parse_scalar(raw_value.strip())}
                parent.append(item)
                stack.append((indent, item))
            else:
                parent.append(_parse_scalar(item_text))
            continue

        if ":" not in content:
            raise ValueError(f"unsupported config line: {content}")

        key, raw_value = content.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"mapping entry without mapping parent: {content}")

        if raw_value:
            parent[key] = _parse_scalar(raw_value)
            continue

        next_container: Any = {}
        next_line = _next_line(lines, index)
        if next_line is not None and next_line[0] > indent and next_line[1].startswith("- "):
            next_container = []
        parent[key] = next_container
        stack.append((indent, next_container))

    return root


def _logical_lines(text: str) -> list[tuple[int, str]]:
    logical: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        content = raw.split(" #", 1)[0].strip()
        logical.append((indent, content))
    return logical


def _next_line(lines: list[tuple[int, str]], index: int) -> tuple[int, str] | None:
    if index + 1 >= len(lines):
        return None
    return lines[index + 1]


def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        if any(ch in value for ch in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value