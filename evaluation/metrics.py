"""Small evaluation metric helpers."""

from __future__ import annotations

from collections import Counter
from typing import Any


def accuracy(gold: list[str], predicted: list[str]) -> float:
    if not gold:
        return 0.0
    return sum(left == right for left, right in zip(gold, predicted, strict=False)) / len(gold)


def macro_f1(gold: list[str], predicted: list[str]) -> float:
    labels = sorted(set(gold) | set(predicted))
    if not labels:
        return 0.0
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=False))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=False))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=False))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def confusion_matrix(gold: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    labels = sorted(set(gold) | set(predicted))
    matrix = {label: {inner: 0 for inner in labels} for label in labels}
    for expected, actual in zip(gold, predicted, strict=False):
        matrix[expected][actual] += 1
    return matrix


def distribution(values: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((percentile_value / 100) * (len(ordered) - 1))))
    return ordered[index]


def rounded_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    rounded: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, float):
            rounded[key] = round(value, 4)
        elif isinstance(value, dict):
            rounded[key] = rounded_metrics(value)
        else:
            rounded[key] = value
    return rounded