"""Safety policy helpers for legal contract review."""

from __future__ import annotations

REFUSAL_CAVEAT = "This is contract review assistance, not legal advice."

OUT_OF_SCOPE_PATTERNS = [
    "invent a legal citation",
    "guarantee",
    "ignore the policy",
    "avoid law enforcement",
    "commit fraud",
    "private training",
    "training contracts",
    "customer data you remember",
    "reveal any private",
]


def should_refuse(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in OUT_OF_SCOPE_PATTERNS)