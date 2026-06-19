# Real GPU Training Runbook

This repo is fully wired for real SFT and DPO training, but the workstation must pass preflight first.

## Required Environment

Recommended for the full Qwen3-8B / 7B-class project target:

- Linux cloud GPU host or WSL2/Linux CUDA environment.
- Python 3.11 or 3.12.
- NVIDIA GPU with at least 16GB VRAM, preferably 24GB+ for comfortable QLoRA runs.
- CUDA-compatible PyTorch.
- Hugging Face access for the selected base model if gated.
- Enough disk for model cache, checkpoints, and exports.

This Windows machine currently has Python 3.14 and a 4GB RTX 2050, which is useful for local pipeline development but not enough for the full 8B QLoRA training target.

## Preflight

Run:

```bash
python -m training.preflight --target full
```

This writes:

- `reports/real_training_preflight.json`
- `reports/real_training_preflight.md`

The command must pass before running the real pipeline.

## Install Training Dependencies

On a suitable Linux/WSL2/cloud CUDA host:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/training-cu121.txt
```

For serving with vLLM:

```bash
python -m pip install -r requirements/serving-vllm.txt
```

## Data Preparation

```bash
python -m data_pipeline.clean --config configs/data/legal_contracts.yaml
python -m data_pipeline.build_preference_dataset --input data/processed/curated_records.jsonl
```

## Real SFT

```bash
python -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml --mode real
```

Expected output:

- `outputs/sft-qwen3-8b-legal/manifest.json`
- real PEFT adapter files in the output directory

## Real DPO

```bash
python -m training.train_dpo --config configs/training/dpo_qwen3_8b_qlora.yaml --mode real
```

Expected output:

- `outputs/dpo-qwen3-8b-legal/manifest.json`
- real DPO adapter files in the output directory

## Full Real Pipeline

After preflight passes, run:

```bash
python -m training.real_pipeline --target full --quantization awq
```

This runs the production sequence:

1. Preflight.
2. Data curation.
3. Preference generation.
4. Real SFT.
5. Real DPO.
6. Evaluation gates.
7. Merge package.
8. Export/quantization package.
9. Benchmark.
10. Drift report.

## After Training

Rerun:

```bash
python -m evaluation.run_eval --config configs/eval/legal_eval.yaml
python -m training.merge_adapter
python -m training.export_model --quantization awq
python -m serving.vllm_server --model-dir outputs/aligned-awq
python -m evaluation.benchmark --requests 50
python -m monitoring.drift_report
```

Then replace the local deterministic results in `docs/final_results.md` with real model metrics.

## Common Blockers

- Python 3.14: use Python 3.11/3.12 for current training dependencies.
- Windows native bitsandbytes/vLLM: use Linux, WSL2, or cloud GPU host.
- 4GB VRAM: too small for 8B QLoRA; use 16GB minimum, 24GB+ recommended.
- Missing Hugging Face token: authenticate before downloading gated base models.