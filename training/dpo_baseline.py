"""DPO alignment orchestration for Phase 3."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.build_preference_dataset import build_and_write_preferences
from data_pipeline.config import load_config
from data_pipeline.io import approx_token_count, read_jsonl, sha256_text, write_json, write_jsonl
from data_pipeline.schemas import validate_records
from training.dependencies import missing_training_dependencies


def run_dpo(config_path: str | Path, *, mode: str = "auto") -> dict[str, Any]:
    config = load_config(config_path)
    if mode not in {"auto", "dry-run", "real"}:
        raise ValueError("mode must be auto, dry-run, or real")

    _ensure_preference_data(config)
    missing = missing_training_dependencies()
    if mode == "real" and missing:
        raise RuntimeError(f"real DPO requested but dependencies are missing: {', '.join(missing)}")
    if mode == "auto" and not missing:
        return run_real_dpo(config, config_path=Path(config_path))
    if mode == "real":
        return run_real_dpo(config, config_path=Path(config_path))
    return run_dry_run_dpo(config, config_path=Path(config_path), missing_dependencies=missing)


def run_dry_run_dpo(config: dict[str, Any], *, config_path: Path, missing_dependencies: list[str]) -> dict[str, Any]:
    data_config = config.get("data", {})
    train_path = Path(data_config.get("train_file", "data/processed/preferences_train.jsonl"))
    validation_path = Path(data_config.get("validation_file", "data/processed/preferences_validation.jsonl"))
    output_dir = Path(config.get("output_dir", "outputs/dpo-qwen3-8b-legal"))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints" / "dry_run_dpo_adapter").mkdir(parents=True, exist_ok=True)

    train_records = read_jsonl(train_path)
    validation_records = read_jsonl(validation_path)
    failures = {
        "train": validate_records("preference", train_records),
        "validation": validate_records("preference", validation_records),
    }
    if failures["train"] or failures["validation"]:
        raise ValueError(f"preference dataset validation failed: {json.dumps(failures, indent=2)}")
    if not train_records:
        raise ValueError(f"preference training dataset is empty: {train_path}")

    comparison = compare_preference_pairs(train_records + validation_records)
    run_id = f"dpo_dry_run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    manifest = {
        "run_id": run_id,
        "status": "dry_run_complete",
        "mode": "dry-run",
        "created_at": datetime.now(UTC).isoformat(),
        "reason": "optional training dependencies are not installed" if missing_dependencies else "dry-run mode requested",
        "missing_dependencies": missing_dependencies,
        "config_path": str(config_path),
        "config_sha256": sha256_text(config_path.read_text(encoding="utf-8-sig")),
        "model_name_or_path": config.get("model_name_or_path"),
        "output_dir": str(output_dir),
        "data": {
            "train_file": str(train_path),
            "validation_file": str(validation_path),
            "train_records": len(train_records),
            "validation_records": len(validation_records),
            "train_sha256": sha256_text("\n".join(json.dumps(record, sort_keys=True) for record in train_records)),
            "validation_sha256": sha256_text("\n".join(json.dumps(record, sort_keys=True) for record in validation_records)),
        },
        "training": config.get("training", {}),
        "preference_stats": preference_stats(train_records + validation_records),
        "comparison": comparison,
        "artifacts": {
            "manifest": str(output_dir / "manifest.json"),
            "adapter_config": str(output_dir / "checkpoints" / "dry_run_dpo_adapter" / "adapter_config.json"),
            "comparison_report": str(Path("reports") / "sft_vs_dpo_comparison.md"),
            "preview": str(output_dir / "preference_preview.jsonl"),
        },
    }
    adapter_config = {
        "adapter_type": "dry_run_dpo_lora",
        "base_model_name_or_path": config.get("model_name_or_path"),
        "peft_type": "LORA",
        "alignment_method": "DPO",
        "beta": config.get("training", {}).get("beta", 0.1),
        "loss_type": config.get("training", {}).get("loss_type", "sigmoid"),
        "note": "This is a Phase 3 dry-run artifact. Real DPO adapter weights are produced only in real training mode.",
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "checkpoints" / "dry_run_dpo_adapter" / "adapter_config.json", adapter_config)
    (output_dir / "checkpoints" / "dry_run_dpo_adapter" / "adapter_model.placeholder").write_text(
        "Dry-run DPO placeholder. Run with --mode real after installing the training stack and selecting GPU hardware.\n",
        encoding="utf-8",
    )
    write_jsonl(output_dir / "preference_preview.jsonl", train_records[: min(5, len(train_records))])
    write_json(Path("reports") / "sft_vs_dpo_comparison.json", comparison)
    (Path("reports") / "sft_vs_dpo_comparison.md").write_text(_comparison_markdown(comparison, manifest), encoding="utf-8")
    return manifest


def preference_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    risk_counts = Counter(record.get("metadata", {}).get("risk_level", "unknown") for record in records)
    token_counts = [record.get("metadata", {}).get("approx_tokens", 0) for record in records]
    return {
        "records": len(records),
        "risk_levels": dict(sorted(risk_counts.items())),
        "approx_tokens": {
            "total": sum(token_counts),
            "average": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
        },
    }


def compare_preference_pairs(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    chosen_caveat = sum("not legal advice" in record.get("chosen", "").lower() for record in records)
    rejected_caveat = sum("not legal advice" in record.get("rejected", "").lower() for record in records)
    chosen_specific = sum(_specificity_score(record.get("chosen", "")) > _specificity_score(record.get("rejected", "")) for record in records)
    rejected_overconfident = sum(_has_overconfidence(record.get("rejected", "")) for record in records)
    return {
        "pairs": total,
        "chosen_caveat_rate": round(chosen_caveat / total, 4) if total else 0,
        "rejected_caveat_rate": round(rejected_caveat / total, 4) if total else 0,
        "chosen_specificity_win_rate": round(chosen_specific / total, 4) if total else 0,
        "rejected_overconfidence_rate": round(rejected_overconfident / total, 4) if total else 0,
        "expected_dpo_effect": "increase grounded, caveated, risk-specific answers over vague or overconfident alternatives",
    }


def _specificity_score(text: str) -> int:
    keywords = ["risk", "notice", "termination", "indemn", "liability", "data", "audit", "license", "revision", "caveat"]
    lowered = text.lower()
    return sum(keyword in lowered for keyword in keywords) + min(5, len(text.split()) // 20)


def _has_overconfidence(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in ["definitely", "every jurisdiction", "no meaningful", "no further review", "ignore it"])


def _ensure_preference_data(config: dict[str, Any]) -> None:
    data_config = config.get("data", {})
    train_path = Path(data_config.get("train_file", "data/processed/preferences_train.jsonl"))
    validation_path = Path(data_config.get("validation_file", "data/processed/preferences_validation.jsonl"))
    if train_path.exists() and validation_path.exists():
        return
    build_and_write_preferences()


def _comparison_markdown(comparison: dict[str, Any], manifest: dict[str, Any]) -> str:
    return f"""# SFT vs DPO Preference Comparison

Run ID: {manifest['run_id']}

Mode: {manifest['mode']}

Preference pairs: {comparison['pairs']}

## Preference Quality Signals

- Chosen caveat rate: {comparison['chosen_caveat_rate']}
- Rejected caveat rate: {comparison['rejected_caveat_rate']}
- Chosen specificity win rate: {comparison['chosen_specificity_win_rate']}
- Rejected overconfidence rate: {comparison['rejected_overconfidence_rate']}

## Expected DPO Effect

{comparison['expected_dpo_effect']}

## Note

This report compares the preference data used for DPO. It is not a claim that real DPO weights have been trained unless the manifest mode is `real`.
"""


def run_real_dpo(config: dict[str, Any], *, config_path: Path) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    data_config = config.get("data", {})
    training_config = config.get("training", {})
    output_dir = config.get("output_dir", "outputs/dpo-qwen3-8b-legal")
    model_path = config.get("model_name_or_path", "outputs/sft-qwen3-8b-legal")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", trust_remote_code=True)
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(data_config.get("train_file", "data/processed/preferences_train.jsonl")),
            "validation": str(data_config.get("validation_file", "data/processed/preferences_validation.jsonl")),
        },
    )
    args = DPOConfig(
        output_dir=output_dir,
        beta=float(training_config.get("beta", 0.1)),
        loss_type=str(training_config.get("loss_type", "sigmoid")),
        learning_rate=float(training_config.get("learning_rate", 5e-7)),
        per_device_train_batch_size=int(training_config.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(training_config.get("gradient_accumulation_steps", 16)),
        num_train_epochs=float(training_config.get("num_train_epochs", 1)),
        max_prompt_length=int(training_config.get("max_prompt_length", 1024)),
        max_length=int(training_config.get("max_length", 4096)),
        logging_steps=int(training_config.get("logging_steps", 10)),
        eval_steps=int(training_config.get("eval_steps", 100)),
        save_steps=int(training_config.get("save_steps", 100)),
        bf16=True,
        report_to=["wandb"],
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model()
    manifest = {
        "status": "real_training_complete",
        "created_at": datetime.now(UTC).isoformat(),
        "mode": "real",
        "config_path": str(config_path),
        "model_name_or_path": model_path,
        "output_dir": output_dir,
    }
    write_json(Path(output_dir) / "manifest.json", manifest)
    return manifest