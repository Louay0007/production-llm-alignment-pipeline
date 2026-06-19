"""Preflight checks for real GPU SFT/DPO training."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from data_pipeline.config import load_config
from data_pipeline.io import read_jsonl, write_json
from training.dependencies import TRAINING_DEPENDENCIES, missing_training_dependencies

TARGETS = {
    "full": {
        "description": "Qwen3/Llama-class 7B-14B QLoRA SFT + DPO",
        "min_vram_gb": 16,
        "recommended_vram_gb": 24,
        "min_python": (3, 11),
        "max_python_exclusive": (3, 13),
    },
    "smoke": {
        "description": "Tiny-model dependency smoke test",
        "min_vram_gb": 4,
        "recommended_vram_gb": 8,
        "min_python": (3, 11),
        "max_python_exclusive": (3, 13),
    },
}


def run_preflight(
    *,
    target: str = "full",
    sft_config: str | Path = "configs/training/sft_qwen3_8b_qlora.yaml",
    dpo_config: str | Path = "configs/training/dpo_qwen3_8b_qlora.yaml",
    output_path: str | Path = "reports/real_training_preflight.json",
) -> dict[str, Any]:
    if target not in TARGETS:
        raise ValueError(f"target must be one of {sorted(TARGETS)}")

    target_config = TARGETS[target]
    python_info = _python_info(target_config)
    dependency_info = _dependency_info()
    gpu_info = _gpu_info()
    data_info = _data_info(sft_config=sft_config, dpo_config=dpo_config)

    checks = {
        "python_supported": python_info["supported"],
        "training_dependencies_installed": not dependency_info["missing"],
        "cuda_gpu_detected": bool(gpu_info["gpus"]),
        "vram_sufficient": gpu_info["max_memory_gb"] >= target_config["min_vram_gb"],
        "datasets_ready": data_info["ready"],
    }
    report = {
        "target": target,
        "target_description": target_config["description"],
        "passed": all(checks.values()),
        "checks": checks,
        "python": python_info,
        "dependencies": dependency_info,
        "gpu": gpu_info,
        "data": data_info,
        "recommendation": _recommendation(target, checks, python_info, dependency_info, gpu_info),
    }
    write_json(output_path, report)
    Path("reports/real_training_preflight.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _python_info(target_config: dict[str, Any]) -> dict[str, Any]:
    version = sys.version_info
    minimum = target_config["min_python"]
    maximum = target_config["max_python_exclusive"]
    supported = version >= minimum and version < maximum
    return {
        "executable": sys.executable,
        "version": platform.python_version(),
        "supported": supported,
        "required": f">={minimum[0]}.{minimum[1]}, <{maximum[0]}.{maximum[1]}",
        "reason": None if supported else "Use Python 3.11 or 3.12 for the current PyTorch/Hugging Face GPU stack.",
    }


def _dependency_info() -> dict[str, Any]:
    missing = missing_training_dependencies()
    installed = [name for name in TRAINING_DEPENDENCIES if name not in missing]
    optional = ["accelerate", "bitsandbytes", "wandb", "mlflow"]
    optional_missing = [name for name in optional if _module_missing(name)]
    return {
        "required": TRAINING_DEPENDENCIES,
        "installed": installed,
        "missing": missing,
        "optional_missing": optional_missing,
    }


def _module_missing(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is None


def _gpu_info() -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"nvidia_smi": False, "gpus": [], "max_memory_gb": 0.0, "raw": "nvidia-smi not found"}
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"nvidia_smi": True, "gpus": [], "max_memory_gb": 0.0, "raw": str(exc)}

    gpus = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        name = parts[0] if parts else "unknown"
        memory_mib = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
        gpus.append(
            {
                "name": name,
                "memory_total_mib": memory_mib,
                "memory_total_gb": round(memory_mib / 1024, 2),
                "driver_version": parts[2] if len(parts) > 2 else None,
            }
        )
    return {
        "nvidia_smi": True,
        "gpus": gpus,
        "max_memory_gb": max((gpu["memory_total_gb"] for gpu in gpus), default=0.0),
        "raw": result.stdout.strip(),
    }


def _data_info(*, sft_config: str | Path, dpo_config: str | Path) -> dict[str, Any]:
    sft = load_config(sft_config)
    dpo = load_config(dpo_config)
    paths = {
        "sft_train": Path(sft.get("data", {}).get("train_file", "data/processed/sft_train.jsonl")),
        "sft_validation": Path(sft.get("data", {}).get("validation_file", "data/processed/sft_validation.jsonl")),
        "preferences_train": Path(dpo.get("data", {}).get("train_file", "data/processed/preferences_train.jsonl")),
        "preferences_validation": Path(dpo.get("data", {}).get("validation_file", "data/processed/preferences_validation.jsonl")),
    }
    datasets: dict[str, Any] = {}
    for name, path in paths.items():
        records = read_jsonl(path) if path.exists() else []
        datasets[name] = {"path": str(path), "exists": path.exists(), "records": len(records)}
    return {
        "ready": all(item["exists"] and item["records"] > 0 for item in datasets.values()),
        "datasets": datasets,
    }


def _recommendation(target: str, checks: dict[str, bool], python_info: dict[str, Any], dependency_info: dict[str, Any], gpu_info: dict[str, Any]) -> list[str]:
    recommendations: list[str] = []
    if not checks["python_supported"]:
        recommendations.append(f"Create a Python {python_info['required']} environment. Current Python is {python_info['version']}.")
    if dependency_info["missing"]:
        recommendations.append("Install GPU training dependencies from requirements/training-cu121.txt or pyproject training extras.")
    if not checks["cuda_gpu_detected"]:
        recommendations.append("Run on a CUDA machine with an NVIDIA GPU.")
    elif not checks["vram_sufficient"]:
        needed = TARGETS[target]["min_vram_gb"]
        current = gpu_info["max_memory_gb"]
        recommendations.append(f"Use a GPU with at least {needed}GB VRAM for target '{target}'. Current max VRAM is {current}GB.")
    if not checks["datasets_ready"]:
        recommendations.append("Run data curation and preference generation before real training.")
    if not recommendations:
        recommendations.append("Preflight passed. You can run python -m training.real_pipeline --mode real.")
    return recommendations


def _markdown(report: dict[str, Any]) -> str:
    recs = "\n".join(f"- {item}" for item in report["recommendation"])
    checks = "\n".join(f"- {key}: {value}" for key, value in report["checks"].items())
    gpu_lines = "\n".join(f"- {gpu['name']}: {gpu['memory_total_gb']}GB" for gpu in report["gpu"]["gpus"]) or "- None"
    return f"""# Real Training Preflight

Target: {report['target']} ({report['target_description']})

Passed: {report['passed']}

## Checks

{checks}

## Python

- Executable: `{report['python']['executable']}`
- Version: {report['python']['version']}
- Required: {report['python']['required']}

## GPU

{gpu_lines}

## Missing Required Dependencies

{', '.join(report['dependencies']['missing']) if report['dependencies']['missing'] else 'None'}

## Recommendations

{recs}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check whether this machine can run real GPU SFT/DPO training.")
    parser.add_argument("--target", choices=sorted(TARGETS), default="full")
    parser.add_argument("--sft-config", default="configs/training/sft_qwen3_8b_qlora.yaml")
    parser.add_argument("--dpo-config", default="configs/training/dpo_qwen3_8b_qlora.yaml")
    parser.add_argument("--output", default="reports/real_training_preflight.json")
    args = parser.parse_args(argv)

    report = run_preflight(target=args.target, sft_config=args.sft_config, dpo_config=args.dpo_config, output_path=args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())