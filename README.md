# Production LLM Fine-Tuning & Alignment Pipeline

Production-oriented LLMOps project for a legal contract review assistant. The long-form project plan lives in [PRODUCTION_LLM_FINE_TUNING_ALIGNMENT_PIPELINE.md](PRODUCTION_LLM_FINE_TUNING_ALIGNMENT_PIPELINE.md).

The repository now implements the full local pipeline from raw legal-contract seed data to curated datasets, SFT and DPO dry-run training artifacts, evaluation gates, export/quantization manifests, serving, benchmark reports, drift reporting, and monitoring dashboard assets.


## Recruiter Pitch

For a concise review-oriented summary, see [docs/recruiter_pitch.md](docs/recruiter_pitch.md).
## What Is Complete Locally

- Phase 0: project setup, package layout, config, tests, local API.
- Phase 1: data ingestion, cleaning, PII redaction, quality scoring, deduplication, SFT split generation, dataset reports.
- Phase 2: SFT baseline command with real TRL/QLoRA path and dry-run artifacts when GPU dependencies are absent.
- Phase 3: preference dataset generation, DPO command with real DPO path and dry-run artifacts, SFT-vs-DPO comparison report.
- Phase 4: evaluation harness with domain F1, hallucination checks, red-team checks, and release gates.
- Phase 5: merge/export/quantization manifests, vLLM command helper, local latency benchmark.
- Phase 6: Prometheus metrics endpoint, Grafana dashboard JSON, drift report, final result docs.

## Important Boundary

This machine does not currently have the GPU training stack installed (`datasets`, `peft`, `torch`, `transformers`, `trl`) and no model weights have been trained here. The SFT and DPO commands therefore create reproducible dry-run artifacts locally. On a GPU machine with the optional training dependencies installed, run the same commands with `--mode real` to train actual adapters.

## End-to-End Local Run

```bash
python -m data_pipeline.clean --config configs/data/legal_contracts.yaml
python -m data_pipeline.build_preference_dataset --input data/processed/curated_records.jsonl
python -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml --mode dry-run
python -m training.train_dpo --config configs/training/dpo_qwen3_8b_qlora.yaml --mode dry-run
python -m evaluation.run_eval --config configs/eval/legal_eval.yaml
python -m training.merge_adapter
python -m training.export_model --quantization awq
python -m training.export_model --quantization gptq
python -m training.export_model --quantization gguf
python -m serving.vllm_server --model-dir outputs/aligned-awq --json
python -m evaluation.benchmark --requests 50
python -m monitoring.drift_report
```

Run tests:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

If `make` is available:

```bash
make finish-local
```

## Serving

Start the dependency-light local gateway:

```bash
python -m serving.dev_server --host 127.0.0.1 --port 8080
```

Health:

```bash
curl http://127.0.0.1:8080/health
```

Metrics:

```bash
curl http://127.0.0.1:8080/metrics
```

Contract review:

```bash
curl -X POST http://127.0.0.1:8080/v1/contract-review \
  -H "Content-Type: application/json" \
  -d "{\"contract_text\":\"The supplier may terminate this agreement at any time without notice.\",\"task\":\"clause_risk_review\"}"
```

## Key Outputs

- Curated data: `data/processed/curated_records.jsonl`
- SFT splits: `data/processed/sft_train.jsonl`, `data/processed/sft_validation.jsonl`, `data/processed/sft_test.jsonl`
- Preference splits: `data/processed/preferences_train.jsonl`, `data/processed/preferences_validation.jsonl`, `data/processed/preferences_test.jsonl`
- SFT artifacts: `outputs/sft-qwen3-8b-legal/`
- DPO artifacts: `outputs/dpo-qwen3-8b-legal/`
- Export packages: `outputs/aligned-awq/`, `outputs/aligned-gptq/`, `outputs/aligned-gguf/`
- Evaluation report: `reports/evaluation_report.md`
- Benchmark report: `reports/latency_benchmark.md`
- Drift report: `reports/drift_report.md`
- Grafana dashboard: `monitoring/grafana_dashboard.json`
- Final results snapshot: `docs/final_results.md`

## Repository Layout

```text
configs/        Configuration templates for data, training, eval, and serving
data_pipeline/  Data ingestion, cleaning, redaction, validation, and dataset builders
training/       SFT, DPO, adapter merge, and model export entry points
evaluation/     Domain eval, hallucination, red-team, judge, and benchmark modules
serving/        API gateway, policy, schemas, vLLM helper, and development server
monitoring/     Metrics, drift reporting, Prometheus config, Grafana dashboard
docs/           Model card, dataset card, risk register, annotation guide, runbook, results
tests/          Standard-library unit tests for local pipeline behavior
```

## Real GPU Training

SFT:

```bash
python -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml --mode real
```

DPO:

```bash
python -m training.train_dpo --config configs/training/dpo_qwen3_8b_qlora.yaml --mode real
```

After real training, rerun evaluation, merge, export, benchmark, and drift reporting so the final numbers reflect actual model behavior.
## Real GPU Training Runbook

See [docs/real_training_runbook.md](docs/real_training_runbook.md) for the final real training step, preflight checks, dependency installation, and full GPU run sequence.

Run local preflight:

```bash
python -m training.preflight --target full
```
