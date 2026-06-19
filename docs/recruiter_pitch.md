# Recruiter Pitch

## Production LLM Fine-Tuning & Alignment Pipeline

A full LLMOps portfolio project that demonstrates how to take a domain model workflow from raw legal-contract data to curated training datasets, supervised fine-tuning, preference alignment, evaluation gates, export packaging, serving, benchmarking, monitoring, and deployment documentation.

## Why It Stands Out

This is not a notebook-only fine-tuning demo. It is a production-shaped pipeline with clear boundaries, reproducible commands, validation reports, release gates, and monitoring hooks.

## Implemented Capabilities

- Data curation: ingestion, cleaning, PII redaction, quality scoring, deduplication, and split generation.
- Dataset validation: SFT, preference, and evaluation JSONL schema checks.
- SFT baseline: QLoRA-ready TRL/PEFT training path with local dry-run artifacts.
- Preference alignment: DPO-ready preference dataset builder and real-training hook.
- Evaluation: domain macro F1, hallucination checks, red-team checks, and release gates.
- Deployment: merge/export manifests, AWQ/GPTQ/GGUF package paths, vLLM command helper.
- Serving: dependency-light local API with health, metrics, and contract review endpoints.
- Monitoring: Prometheus metrics and Grafana dashboard focused on health, latency, errors, refusals, and operator actions.
- Real-training readiness: preflight command that checks Python, dependencies, CUDA GPU, VRAM, and dataset readiness.

## Demo Commands

```bash
python -m data_pipeline.clean --config configs/data/legal_contracts.yaml
python -m data_pipeline.build_preference_dataset --input data/processed/curated_records.jsonl
python -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml --mode dry-run
python -m training.train_dpo --config configs/training/dpo_qwen3_8b_qlora.yaml --mode dry-run
python -m evaluation.run_eval --config configs/eval/legal_eval.yaml
python -m training.merge_adapter
python -m training.export_model --quantization awq
python -m evaluation.benchmark --requests 50
python -m monitoring.drift_report
```

## Real GPU Training Boundary

The code supports real SFT/DPO training through `--mode real`, but the current workstation does not meet the hardware/software requirements for Qwen3-8B QLoRA. The repo includes a preflight checker and runbook so this can be moved to a suitable GPU machine cleanly.

```bash
python -m training.preflight --target full
python -m training.real_pipeline --target full --quantization awq
```

## Best Interview Talking Points

- How QLoRA reduces memory cost for supervised fine-tuning.
- Why DPO is a practical first alignment method before full RLHF.
- Why evaluation gates matter more than cherry-picked model outputs.
- How to separate reproducible local pipeline logic from GPU-only training logic.
- How production LLM systems need monitoring, release gates, and rollback-ready artifacts.