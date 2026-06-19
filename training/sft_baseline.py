"""SFT baseline orchestration for Phase 2."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.config import load_config
from data_pipeline.io import approx_token_count, read_jsonl, sha256_text, write_json, write_jsonl
from data_pipeline.schemas import validate_records
from training.dependencies import missing_training_dependencies


def run_sft(config_path: str | Path, *, mode: str = "auto") -> dict[str, Any]:
    config = load_config(config_path)
    if mode not in {"auto", "dry-run", "real"}:
        raise ValueError("mode must be auto, dry-run, or real")

    missing = missing_training_dependencies()
    if mode == "real" and missing:
        raise RuntimeError(f"real training requested but dependencies are missing: {', '.join(missing)}")
    if mode == "auto" and not missing:
        return run_real_training(config, config_path=Path(config_path))
    if mode == "real":
        return run_real_training(config, config_path=Path(config_path))
    return run_dry_run_training(config, config_path=Path(config_path), missing_dependencies=missing)


def run_dry_run_training(config: dict[str, Any], *, config_path: Path, missing_dependencies: list[str]) -> dict[str, Any]:
    data_config = config.get("data", {})
    train_path = Path(data_config.get("train_file", "data/processed/sft_train.jsonl"))
    validation_path = Path(data_config.get("validation_file", "data/processed/sft_validation.jsonl"))
    output_dir = Path(config.get("output_dir", "outputs/sft-dry-run"))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints" / "dry_run_adapter").mkdir(parents=True, exist_ok=True)

    train_records = read_jsonl(train_path)
    validation_records = read_jsonl(validation_path)
    failures = {
        "train": validate_records("sft", train_records),
        "validation": validate_records("sft", validation_records),
    }
    if failures["train"] or failures["validation"]:
        raise ValueError(f"SFT dataset validation failed: {json.dumps(failures, indent=2)}")
    if not train_records:
        raise ValueError(f"training dataset is empty: {train_path}")

    train_stats = summarize_sft_records(train_records)
    validation_stats = summarize_sft_records(validation_records)
    run_id = f"dry_run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    manifest = {
        "run_id": run_id,
        "status": "dry_run_complete",
        "created_at": datetime.now(UTC).isoformat(),
        "mode": "dry-run",
        "reason": "optional training dependencies are not installed" if missing_dependencies else "dry-run mode requested",
        "missing_dependencies": missing_dependencies,
        "config_path": str(config_path),
        "config_sha256": sha256_text(config_path.read_text(encoding="utf-8-sig")),
        "base_model": config.get("base_model"),
        "output_dir": str(output_dir),
        "data": {
            "train_file": str(train_path),
            "validation_file": str(validation_path),
            "train_records": len(train_records),
            "validation_records": len(validation_records),
            "train_sha256": sha256_text("\n".join(json.dumps(record, sort_keys=True) for record in train_records)),
            "validation_sha256": sha256_text("\n".join(json.dumps(record, sort_keys=True) for record in validation_records)),
        },
        "train_stats": train_stats,
        "validation_stats": validation_stats,
        "lora": config.get("lora", {}),
        "training": config.get("training", {}),
        "artifacts": {
            "manifest": str(output_dir / "manifest.json"),
            "adapter_config": str(output_dir / "checkpoints" / "dry_run_adapter" / "adapter_config.json"),
            "training_summary": str(output_dir / "training_summary.md"),
            "preview": str(output_dir / "sft_preview.jsonl"),
        },
    }

    adapter_config = {
        "adapter_type": "dry_run_lora",
        "base_model_name_or_path": config.get("base_model"),
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": config.get("lora", {}).get("r"),
        "lora_alpha": config.get("lora", {}).get("alpha"),
        "lora_dropout": config.get("lora", {}).get("dropout"),
        "target_modules": config.get("lora", {}).get("target_modules"),
        "note": "This is a Phase 2 dry-run artifact. Real adapter weights are produced only in real training mode.",
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "checkpoints" / "dry_run_adapter" / "adapter_config.json", adapter_config)
    (output_dir / "checkpoints" / "dry_run_adapter" / "adapter_model.placeholder").write_text(
        "Dry-run placeholder. Run with --mode real after installing the training stack and selecting GPU hardware.\n",
        encoding="utf-8",
    )
    write_jsonl(output_dir / "sft_preview.jsonl", train_records[: min(5, len(train_records))])
    write_training_summary(output_dir / "training_summary.md", manifest)
    return manifest


def summarize_sft_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    task_counts = Counter(record.get("task", "unknown") for record in records)
    source_counts = Counter(record.get("source", "unknown") for record in records)
    risk_counts = Counter(record.get("metadata", {}).get("risk_level", "unknown") for record in records)
    message_counts = [len(record.get("messages", [])) for record in records]
    token_counts = [
        approx_token_count("\n".join(message.get("content", "") for message in record.get("messages", [])))
        for record in records
    ]
    return {
        "records": len(records),
        "tasks": dict(sorted(task_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "risk_levels": dict(sorted(risk_counts.items())),
        "messages_per_record": {
            "min": min(message_counts) if message_counts else 0,
            "max": max(message_counts) if message_counts else 0,
            "average": round(sum(message_counts) / len(message_counts), 2) if message_counts else 0,
        },
        "approx_tokens": {
            "total": sum(token_counts),
            "min": min(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
            "average": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
        },
    }


def write_training_summary(path: Path, manifest: dict[str, Any]) -> None:
    content = f"""# SFT Baseline Dry Run

Run ID: {manifest['run_id']}

Status: {manifest['status']}

Base model: {manifest['base_model']}

## Why This Is A Dry Run

{manifest['reason']}

Missing dependencies: {', '.join(manifest['missing_dependencies']) if manifest['missing_dependencies'] else 'None'}

## Data

- Train records: {manifest['data']['train_records']}
- Validation records: {manifest['data']['validation_records']}
- Train file: {manifest['data']['train_file']}
- Validation file: {manifest['data']['validation_file']}

## Train Stats

- Approx tokens: {manifest['train_stats']['approx_tokens']['total']}
- Average tokens per record: {manifest['train_stats']['approx_tokens']['average']}
- Risk levels: {manifest['train_stats']['risk_levels']}

## Next Step For Real Training

Install the training dependencies from `pyproject.toml`, place the project on GPU hardware, then run:

```bash
python -m training.train_sft --config {manifest['config_path']} --mode real
```
"""
    path.write_text(content, encoding="utf-8")


def run_real_training(config: dict[str, Any], *, config_path: Path) -> dict[str, Any]:
    # Imports stay inside this function so Phase 2 remains runnable without GPU dependencies.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    data_config = config.get("data", {})
    model_config = config.get("model", {})
    lora_config = config.get("lora", {})
    training_config = config.get("training", {})
    output_dir = config.get("output_dir", "outputs/sft-qwen3-8b-legal")
    base_model = config["base_model"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_config.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(model_config.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    peft_config = LoraConfig(
        r=int(lora_config.get("r", 32)),
        lora_alpha=int(lora_config.get("alpha", 64)),
        lora_dropout=float(lora_config.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_config.get("target_modules", [])),
    )
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(data_config.get("train_file", "data/processed/sft_train.jsonl")),
            "validation": str(data_config.get("validation_file", "data/processed/sft_validation.jsonl")),
        },
    )
    args = SFTConfig(
        output_dir=output_dir,
        max_length=int(model_config.get("sequence_len", 4096)),
        per_device_train_batch_size=int(training_config.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(training_config.get("gradient_accumulation_steps", 8)),
        learning_rate=float(training_config.get("learning_rate", 2e-4)),
        num_train_epochs=float(training_config.get("num_train_epochs", 2)),
        logging_steps=int(training_config.get("logging_steps", 10)),
        eval_strategy="steps",
        eval_steps=int(training_config.get("eval_steps", 200)),
        save_steps=int(training_config.get("save_steps", 200)),
        bf16=True,
        packing=bool(training_config.get("packing", True)),
        report_to=["wandb"],
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model()
    manifest = {
        "status": "real_training_complete",
        "created_at": datetime.now(UTC).isoformat(),
        "mode": "real",
        "config_path": str(config_path),
        "base_model": base_model,
        "output_dir": output_dir,
    }
    write_json(Path(output_dir) / "manifest.json", manifest)
    return manifest