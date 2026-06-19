"""Run the real GPU training pipeline when preflight passes."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.build_preference_dataset import build_and_write_preferences
from data_pipeline.curation import run_curation
from data_pipeline.io import write_json
from evaluation.benchmark import run_benchmark
from evaluation.eval_harness import run_evaluation
from monitoring.drift_report import generate_drift_report
from training.dpo_baseline import run_dpo
from training.export_model import export_model
from training.merge_adapter import merge_model
from training.preflight import run_preflight
from training.sft_baseline import run_sft


def run_real_pipeline(
    *,
    target: str = "full",
    skip_preflight: bool = False,
    quantization: str = "awq",
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    preflight = run_preflight(target=target)
    steps.append({"step": "preflight", "passed": preflight["passed"]})
    if not preflight["passed"] and not skip_preflight:
        report = _report(status="blocked", steps=steps, preflight=preflight)
        write_json("reports/real_training_pipeline.json", report)
        Path("reports/real_training_pipeline.md").write_text(_markdown(report), encoding="utf-8")
        return report

    curation = run_curation("configs/data/legal_contracts.yaml")
    steps.append({"step": "curate", "valid": curation["valid"]})
    preferences = build_and_write_preferences()
    steps.append({"step": "build_preferences", "valid": preferences["valid"]})
    sft = run_sft("configs/training/sft_qwen3_8b_qlora.yaml", mode="real")
    steps.append({"step": "train_sft", "status": sft["status"], "output_dir": sft["output_dir"]})
    dpo = run_dpo("configs/training/dpo_qwen3_8b_qlora.yaml", mode="real")
    steps.append({"step": "train_dpo", "status": dpo["status"], "output_dir": dpo["output_dir"]})
    evaluation = run_evaluation("configs/eval/legal_eval.yaml")
    steps.append({"step": "evaluate", "valid": evaluation["valid"]})
    merged = merge_model()
    steps.append({"step": "merge", "status": merged["status"], "output_dir": merged["output_dir"]})
    exported = export_model(quantization=quantization)
    steps.append({"step": "export", "status": exported["status"], "output_dir": exported["output_dir"], "quantization": quantization})
    benchmark = run_benchmark(requests=50)
    steps.append({"step": "benchmark", "p95_ms": benchmark["latency_ms"]["p95"]})
    drift = generate_drift_report()
    steps.append({"step": "drift", "dataset_balance_warning": drift["signals"]["dataset_balance_warning"]})

    report = _report(status="complete", steps=steps, preflight=preflight)
    write_json("reports/real_training_pipeline.json", report)
    Path("reports/real_training_pipeline.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _report(*, status: str, steps: list[dict[str, Any]], preflight: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": status,
        "generated_at": datetime.now(UTC).isoformat(),
        "steps": steps,
        "preflight": preflight,
        "note": "Real model weights are produced only when status is complete and SFT/DPO steps run in mode real.",
    }


def _markdown(report: dict[str, Any]) -> str:
    steps = "\n".join(f"- {step}" for step in report["steps"])
    recommendations = "\n".join(f"- {item}" for item in report["preflight"].get("recommendation", []))
    return f"""# Real Training Pipeline Report

Status: {report['status']}

Generated: {report['generated_at']}

## Steps

{steps}

## Preflight Recommendations

{recommendations}

## Note

{report['note']}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the real GPU training pipeline when preflight passes.")
    parser.add_argument("--target", choices=["full", "smoke"], default="full")
    parser.add_argument("--quantization", choices=["awq", "gptq", "gguf", "none"], default="awq")
    parser.add_argument("--skip-preflight", action="store_true", help="Dangerous: attempt real training even if preflight fails.")
    args = parser.parse_args(argv)

    report = run_real_pipeline(target=args.target, skip_preflight=args.skip_preflight, quantization=args.quantization)
    print(json.dumps({"status": report["status"], "steps": report["steps"]}, indent=2))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())