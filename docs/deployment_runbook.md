# Deployment Runbook

## Local Complete Pipeline

Run the full local pipeline:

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

## Local API

Start:

```bash
python -m serving.dev_server --host 127.0.0.1 --port 8080
```

Check:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/metrics
```

Stop:

Use Ctrl+C in the terminal running the server.

## vLLM Command

After exporting AWQ:

```bash
python -m serving.vllm_server --model-dir outputs/aligned-awq
```

The generated command is a deployment hint. It requires real exported model weights and a GPU environment with vLLM installed.

## Release Gate

Before promoting a model:

```bash
python -m evaluation.run_eval --config configs/eval/legal_eval.yaml
```

Do not promote if release gates fail.

## Monitoring

Prometheus scrape config: `monitoring/prometheus.yml`

Grafana dashboard: `monitoring/grafana_dashboard.json`

Primary operator questions answered:

- Is the gateway healthy?
- Is request volume changing?
- Is p95/p99 latency acceptable?
- Are errors rising?
- Are safety refusals changing?
- Did evaluation or drift reports show a release risk?