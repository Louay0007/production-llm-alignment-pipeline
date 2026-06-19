# Model Card

## Model Details

- Name: qwen3-8b-legal-sft
- Base model: Qwen/Qwen3-8B or selected license-compatible alternative
- Fine-tuning method: QLoRA SFT, then DPO preference alignment in later phases
- Domain: Legal contract review assistance
- Status: Phase 2 dry-run artifacts implemented; real adapter weights require GPU training dependencies and hardware

## Intended Use

Assist users with contract clause review, summarization, risk identification, and negotiation suggestions.

## Out of Scope

- Formal legal advice.
- Guaranteed legal conclusions.
- Invented statutes, cases, or jurisdiction-specific authority.
- Private document processing without user authorization.

## Current Training Artifacts

The Phase 2 command validates curated SFT data and writes a reproducible dry-run package to `outputs/sft-qwen3-8b-legal/` when the optional training stack is unavailable.

Real training command:

```bash
python -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml --mode real
```

## Evaluation

Full model-quality evaluation will be implemented in Phase 4. Current checks validate dataset schemas, train/validation split integrity, and local serving behavior.

## Limitations

This model is not a lawyer and should not replace qualified legal counsel. The current repository does not yet contain trained model weights.