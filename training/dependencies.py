"""Optional dependency checks for GPU-heavy training stages."""

from __future__ import annotations

import importlib.util

TRAINING_DEPENDENCIES = ["datasets", "peft", "torch", "transformers", "trl"]


def missing_training_dependencies() -> list[str]:
    return [name for name in TRAINING_DEPENDENCIES if importlib.util.find_spec(name) is None]


def has_training_stack() -> bool:
    return not missing_training_dependencies()