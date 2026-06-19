"""Shared placeholder helpers for future GPU-heavy training stages."""

from __future__ import annotations

from pathlib import Path


def require_config(path: str) -> Path:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    return config_path


def print_phase_message(stage: str, config_path: Path) -> None:
    print(f"{stage} config found: {config_path}")
    print("This command is intentionally a Phase 0 placeholder.")
    print("The implementation will be wired when the required training dependencies and GPU target are selected.")
