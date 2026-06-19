"""Generate a lightweight drift and operations report from local artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.io import read_json, write_json


def generate_drift_report(
    *,
    dataset_stats_path: str | Path = "reports/dataset_stats.json",
    evaluation_report_path: str | Path = "reports/evaluation_report.json",
    output_path: str | Path = "reports/drift_report.json",
) -> dict[str, Any]:
    dataset_stats = read_json(dataset_stats_path) if Path(dataset_stats_path).exists() else {}
    evaluation = read_json(evaluation_report_path) if Path(evaluation_report_path).exists() else {}
    risk_levels = dataset_stats.get("risk_levels", {})
    total = sum(risk_levels.values()) if isinstance(risk_levels, dict) else 0
    concentration = max(risk_levels.values()) / total if total and isinstance(risk_levels, dict) else 0
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_records": dataset_stats.get("curated_records", 0),
        "risk_level_distribution": risk_levels,
        "risk_level_concentration": round(concentration, 4),
        "evaluation_valid": evaluation.get("valid"),
        "release_gates": evaluation.get("release_gates", {}),
        "signals": {
            "dataset_balance_warning": concentration > 0.7,
            "evaluation_missing_warning": not bool(evaluation),
        },
    }
    write_json(output_path, report)
    Path("reports/drift_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    return f"""# Drift Report

Generated: {report['generated_at']}

Dataset records: {report['dataset_records']}

Risk distribution: {report['risk_level_distribution']}

Risk concentration: {report['risk_level_concentration']}

Evaluation valid: {report['evaluation_valid']}

Warnings:

- Dataset balance warning: {report['signals']['dataset_balance_warning']}
- Evaluation missing warning: {report['signals']['evaluation_missing_warning']}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a local drift and operations report.")
    parser.add_argument("--dataset-stats", default="reports/dataset_stats.json")
    parser.add_argument("--evaluation-report", default="reports/evaluation_report.json")
    parser.add_argument("--output", default="reports/drift_report.json")
    args = parser.parse_args(argv)

    report = generate_drift_report(dataset_stats_path=args.dataset_stats, evaluation_report_path=args.evaluation_report, output_path=args.output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())