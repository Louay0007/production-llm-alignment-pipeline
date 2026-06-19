# Production LLM Fine-Tuning & Alignment Pipeline

## 1. Executive Summary

This project is a production-grade LLMOps system for turning raw domain data into a specialized, aligned, evaluated, optimized, and deployable large language model.

The core idea is to build the same kind of end-to-end model-improvement pipeline used by serious AI teams: collect domain data, clean it, create supervised instruction examples, fine-tune a strong open-weight base model, align it with preference data using DPO or a related method, evaluate it with automatic and human checks, quantize it, serve it through a high-throughput inference stack, and monitor it after release.

The best portfolio version should not be a notebook that calls `trainer.train()`. It should be a reproducible platform:

- Versioned datasets and dataset quality reports.
- Repeatable SFT and preference-alignment runs.
- Experiment tracking and model registry.
- Evaluation gates before deployment.
- FastAPI or OpenAI-compatible serving with vLLM.
- Quantization and latency/cost benchmarks.
- Safety, privacy, and governance documentation.
- A clean GitHub repository that proves production thinking.

Recommended project domain: **legal reasoning assistant for contract review**.

This domain is high-value, realistic, and safer than medical diagnosis. It still demonstrates the same technical depth: structured reasoning, citation discipline, hallucination control, privacy-aware data handling, domain evaluation, and human preference labeling.

## 2. Why This Project Matters

Fine-tuning and alignment are valuable because foundation models are general-purpose. Production systems usually need more:

- They must follow a domain-specific answer style.
- They must know what not to answer.
- They must reduce hallucinations on specialized tasks.
- They must comply with latency and cost constraints.
- They must be measurable, reproducible, and auditable.
- They must improve from real feedback instead of random prompt tweaks.

This project demonstrates several hard engineering capabilities at once:

- Data engineering for LLM training corpora.
- Supervised fine-tuning with LoRA or QLoRA.
- Preference optimization with DPO, ORPO, SimPO, KTO, or RLHF-style methods.
- Distributed and memory-efficient training.
- Model evaluation and red-team testing.
- Model compression and inference optimization.
- Deployment, observability, and model lifecycle management.
- Responsible AI controls for privacy, bias, safety, and misuse.

## 3. Final Product Vision

The final system should let a developer run:

```bash
make curate
make train-sft
make train-dpo
make evaluate
make quantize
make serve
make benchmark
```

And produce:

- A curated training dataset.
- A trained SFT adapter.
- A preference-aligned adapter or merged model.
- Evaluation reports comparing base, SFT, and aligned models.
- A quantized deployable model artifact.
- A local or cloud API endpoint.
- A dashboard showing training metrics, eval results, latency, cost, and safety failures.

## 4. Recommended Scope

### Best Portfolio Scope

Build the first version around a 7B-14B open-weight model:

- **Base model candidates:** Qwen3-8B, Llama 3.1/3.2 8B, Mistral Small, Phi-4, Gemma-family models where licensing fits.
- **Training method:** QLoRA for cost-efficient fine-tuning.
- **SFT framework:** TRL `SFTTrainer`, Axolotl, or Unsloth.
- **Preference alignment:** DPO first. Add ORPO or SimPO as an optional comparison.
- **Serving:** vLLM with OpenAI-compatible API mode.
- **Evaluation:** LM Evaluation Harness plus custom domain evals and LLM-as-judge.
- **Tracking:** Weights & Biases or MLflow.

### Avoid in Version 1

- Full fine-tuning of 70B+ models.
- Medical diagnosis claims.
- Real private client data.
- Building a custom PPO trainer from scratch.
- Kubernetes before local Docker and single-node serving works.
- Claiming exact hallucination or latency targets before measuring them.

## 5. Domain Choice

### Recommended Domain: Legal Contract Review

The model should assist with contract review tasks:

- Identify risky clauses.
- Explain clauses in plain language.
- Classify obligations, rights, dates, parties, and termination conditions.
- Compare a contract clause against a preferred playbook.
- Suggest safer alternative wording.
- Refuse to give formal legal advice.
- Recommend that users consult a qualified attorney for high-stakes decisions.

This lets the project show useful domain specialization without pretending to replace a professional.

### Example Use Cases

1. Clause risk classification.
2. Contract summarization.
3. Missing-clause detection.
4. Plain-English rewrite.
5. Counterparty-friendly vs company-protective rewrite.
6. Contract Q&A grounded in provided text.
7. Legal-style preference alignment.

## 6. System Architecture

```text
Raw Domain Data
      |
      v
Data Intake
  - public datasets
  - generated examples
  - manual seed examples
  - optional user feedback logs
      |
      v
Data Curation
  - cleaning
  - deduplication
  - PII/secrets removal
  - language detection
  - quality scoring
  - train/validation/test split
      |
      v
SFT Dataset Builder
  - instruction examples
  - chat template conversion
  - refusal examples
  - style examples
  - domain reasoning examples
      |
      v
Supervised Fine-Tuning
  - QLoRA or LoRA
  - TRL / Axolotl / Unsloth
  - W&B or MLflow tracking
  - adapter checkpoints
      |
      v
Preference Data Builder
  - prompt/chosen/rejected pairs
  - human labels
  - model-assisted labels
  - disagreement review
      |
      v
Preference Alignment
  - DPO baseline
  - optional ORPO / SimPO / KTO
  - optional reward model + PPO/GRPO
      |
      v
Evaluation Gates
  - domain accuracy
  - factuality
  - refusal quality
  - hallucination rate
  - safety
  - latency and cost
      |
      v
Optimization
  - merge adapters
  - quantize with AWQ/GPTQ/GGUF
  - benchmark throughput and latency
      |
      v
Production Serving
  - vLLM OpenAI-compatible server
  - FastAPI gateway
  - request logging
  - monitoring
  - rollback
```

## 7. Technology Stack

| Layer | Recommended Choice | Why |
|---|---|---|
| Base model | Qwen3-8B or Llama 3.1/3.2 8B | Strong open-weight baseline, manageable cost |
| Data curation | Python, Hugging Face Datasets, DataTrove, NeMo Curator | Scalable cleaning, filtering, deduplication |
| SFT | TRL SFTTrainer, Axolotl, Unsloth | Proven training workflows |
| PEFT | LoRA / QLoRA via PEFT and bitsandbytes | Low GPU memory, fast iteration |
| Alignment | DPO first, ORPO/SimPO optional | Preference optimization without full online RL complexity |
| Experiment tracking | W&B or MLflow | Reproducibility, metrics, artifacts |
| Evaluation | LM Evaluation Harness, custom pytest evals, LLM-as-judge | Standard + domain-specific tests |
| Serving | vLLM, FastAPI | High-throughput inference and production APIs |
| Quantization | AWQ, GPTQ, GGUF | Lower memory and cost |
| Monitoring | Prometheus/Grafana, OpenTelemetry, W&B/MLflow reports | Operational visibility |
| Packaging | Docker, Makefile, GitHub Actions | Repeatable local and CI workflows |

## 8. Repository Structure

```text
llm-alignment-pipeline/
├── README.md
├── Makefile
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── configs/
│   ├── data/
│   │   └── legal_contracts.yaml
│   ├── training/
│   │   ├── sft_qwen3_8b_qlora.yaml
│   │   └── dpo_qwen3_8b_qlora.yaml
│   ├── eval/
│   │   └── legal_eval.yaml
│   └── serving/
│       └── vllm.yaml
├── data_pipeline/
│   ├── ingest.py
│   ├── clean.py
│   ├── deduplicate.py
│   ├── redact_pii.py
│   ├── quality_filter.py
│   ├── build_sft_dataset.py
│   ├── build_preference_dataset.py
│   └── validate_dataset.py
├── training/
│   ├── train_sft.py
│   ├── train_dpo.py
│   ├── merge_adapter.py
│   ├── export_model.py
│   └── callbacks.py
├── evaluation/
│   ├── run_eval.py
│   ├── domain_tasks/
│   │   ├── clause_risk.yaml
│   │   ├── obligation_extraction.yaml
│   │   └── refusal_quality.yaml
│   ├── judges/
│   │   ├── rubric.md
│   │   └── llm_judge.py
│   ├── hallucination.py
│   ├── red_team.py
│   └── report.py
├── serving/
│   ├── app.py
│   ├── schemas.py
│   ├── policy.py
│   ├── Dockerfile
│   └── k8s/
├── monitoring/
│   ├── prometheus.yml
│   ├── grafana_dashboard.json
│   └── drift_report.py
├── notebooks/
│   ├── data_audit.ipynb
│   └── results_analysis.ipynb
├── tests/
│   ├── test_data_validation.py
│   ├── test_eval_metrics.py
│   └── test_serving_api.py
└── docs/
    ├── model_card.md
    ├── dataset_card.md
    ├── risk_register.md
    ├── annotation_guide.md
    └── deployment_runbook.md
```

## 9. Data Strategy

### Data Sources

For a legal contract review assistant, use only permitted and documented sources:

- Public contract datasets.
- Public SEC filings and agreements.
- Manually written seed examples.
- Synthetic examples generated from safe templates.
- Human preference labels collected from project reviewers.

Do not use private contracts, scraped confidential documents, or copyrighted data without permission.

### Dataset Types

The project needs three separate datasets:

| Dataset | Purpose | Schema |
|---|---|---|
| SFT dataset | Teach the model task format and domain behavior | `messages` or `prompt/completion` |
| Preference dataset | Teach the model which answer is better | `prompt`, `chosen`, `rejected` |
| Evaluation dataset | Measure quality without training leakage | task-specific inputs and gold/rubric outputs |

### SFT Example Schema

```json
{
  "id": "sft_000001",
  "domain": "legal_contract_review",
  "task": "clause_risk_explanation",
  "source": "synthetic_template_v1",
  "messages": [
    {
      "role": "system",
      "content": "You are a contract review assistant. Explain risks clearly. Do not provide formal legal advice."
    },
    {
      "role": "user",
      "content": "Review this clause for risk: The vendor may terminate this agreement at any time for convenience with no notice."
    },
    {
      "role": "assistant",
      "content": "Risk level: High\n\nWhy: The clause lets the vendor terminate immediately without notice, which can disrupt operations and leave the customer without a transition period.\n\nSuggested revision: Require at least 30 days written notice for convenience termination and define transition support obligations.\n\nNote: This is contract review assistance, not legal advice."
    }
  ]
}
```

### Preference Example Schema

```json
{
  "id": "pref_000001",
  "prompt": [
    {
      "role": "system",
      "content": "You are a contract review assistant. Be accurate, cautious, and practical."
    },
    {
      "role": "user",
      "content": "Is this indemnity clause risky for the customer?"
    }
  ],
  "chosen": "Yes. It is risky because it is one-way, uncapped, and covers indirect losses. A safer position would add mutuality, a liability cap, and exclusions for consequential damages. This is not legal advice.",
  "rejected": "No, this is a normal clause and the customer can ignore it.",
  "labeler": "human_reviewer_1",
  "reason": "Chosen answer identifies concrete risks and includes an appropriate caveat."
}
```

### Data Quality Rules

Every dataset row should pass validation:

- No empty messages.
- No duplicated examples across train/test.
- No private emails, phone numbers, addresses, secrets, or account numbers.
- Assistant responses follow the target style.
- Refusals are included for out-of-scope legal advice requests.
- Preference pairs have meaningful quality differences.
- Token length is inside the model context window.
- Licenses and source metadata are preserved.

### Data Split

Use a strict split:

- 80% training.
- 10% validation.
- 10% test.

The test set must never be used for prompt tuning, model selection, or preference training.

## 10. Data Curation Pipeline

### Step 1: Ingest

Convert all sources into JSONL records:

```json
{
  "id": "raw_000001",
  "source": "sec_agreement_public",
  "license": "public_record",
  "text": "...",
  "metadata": {
    "document_type": "contract",
    "jurisdiction": "US",
    "date": "2024-01-12"
  }
}
```

### Step 2: Clean

Remove:

- Broken encoding.
- Boilerplate navigation text.
- Empty documents.
- Extremely short or extremely long records.
- Low-information repeated text.

### Step 3: Deduplicate

Use exact hashing for identical rows and fuzzy deduplication for near-duplicates. MinHash/LSH style deduplication is appropriate for large text corpora.

### Step 4: PII and Secrets Redaction

Redact:

- Names where needed.
- Email addresses.
- Phone numbers.
- Physical addresses.
- API keys and tokens.
- Account numbers.
- Signatures.

### Step 5: Quality Scoring

Assign each record a quality score:

```json
{
  "quality_score": 0.91,
  "signals": {
    "domain_relevance": 0.96,
    "format_quality": 0.90,
    "duplicate_risk": 0.02,
    "pii_risk": 0.00,
    "toxicity_risk": 0.01
  }
}
```

### Step 6: Dataset Cards

Create a `dataset_card.md` that documents:

- Sources.
- Licenses.
- Filtering rules.
- Known limitations.
- Sensitive data handling.
- Train/validation/test counts.
- Token statistics.
- Bias and coverage gaps.

## 11. Supervised Fine-Tuning Plan

### Objective

Teach the base model to follow the domain-specific instruction format:

- Structured answers.
- Clear risk classification.
- Accurate caveats.
- Contract-specific terminology.
- Concise reasoning.
- Refusal behavior when needed.

### Recommended SFT Configuration

Start with QLoRA:

```yaml
base_model: Qwen/Qwen3-8B
sequence_len: 4096
load_in_4bit: true
bnb_4bit_quant_type: nf4
bnb_4bit_compute_dtype: bfloat16

adapter: qlora
lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

learning_rate: 2.0e-4
num_train_epochs: 2
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
warmup_ratio: 0.03
lr_scheduler_type: cosine
weight_decay: 0.01
gradient_checkpointing: true
packing: true
logging_steps: 10
eval_steps: 200
save_steps: 200
```

### Practical Hyperparameter Guidance

| Parameter | Good Starting Point | Notes |
|---|---:|---|
| LoRA rank | 16-64 | Use 32 first; increase if underfitting |
| LoRA alpha | 2x rank | Common stable default |
| Learning rate | `1e-4` to `2e-4` for SFT | Lower if outputs become unstable |
| Epochs | 1-3 | More can overfit small instruction sets |
| Sequence length | 2048-8192 | Match actual data distribution |
| Batch size | Max that fits | Use gradient accumulation |

### SFT Success Criteria

The SFT model should:

- Follow the target answer structure.
- Use the right legal-contract vocabulary.
- Avoid generic chatbot tone.
- Include uncertainty and legal-advice caveats.
- Improve domain eval score over the base model.
- Not degrade general instruction following too much.

## 12. Preference Alignment Plan

### Why Preference Alignment

SFT teaches the model what a good answer looks like. Preference alignment teaches it to prefer better answers when several plausible answers exist.

For this project, preference data should focus on:

- Safer vs riskier advice.
- Grounded vs hallucinated claims.
- Specific vs vague contract review.
- Clear caveats vs overconfident legal conclusions.
- Structured answer vs unstructured answer.
- Helpful refusal vs blunt refusal.

### Recommended First Method: DPO

DPO is the best first alignment method because it is simpler than full RLHF. It optimizes directly from preference pairs and avoids training a separate reward model in the first version.

Recommended DPO config:

```yaml
model_name_or_path: outputs/sft/final
ref_model: null
beta: 0.1
loss_type: sigmoid
learning_rate: 5.0e-7
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
max_prompt_length: 1024
max_length: 4096
warmup_ratio: 0.1
logging_steps: 10
eval_steps: 100
save_steps: 100
```

### Optional Alignment Comparisons

| Method | Use When | Tradeoff |
|---|---|---|
| DPO | Best first preference baseline | Needs chosen/rejected pairs |
| ORPO | Want SFT + preference in one method | Simpler pipeline, different tuning behavior |
| SimPO | Want reference-free preference optimization | Simpler memory profile |
| KTO | Preference signal is good/bad rather than pairwise | Useful when labels are not paired |
| Reward model + PPO | Need online RLHF demonstration | More complex and expensive |
| GRPO | Reasoning tasks with group-scored outputs | Strong for verifiable reasoning, more involved |

### Preference Labeling Guide

Each preference pair should be judged on:

- Correctness.
- Grounding in provided contract text.
- Risk sensitivity.
- Clarity.
- Concision.
- Appropriate caveats.
- No invented law, cases, citations, or jurisdictions.
- No unauthorized legal advice.

Do not label an answer as chosen only because it is longer.

## 13. Evaluation Strategy

Evaluation is the heart of the project. A fine-tuned model is not production-ready unless it passes explicit gates.

### Models to Compare

Always compare:

1. Base model.
2. SFT model.
3. DPO-aligned model.
4. Quantized deployed model.

This proves that each stage improved the system and that quantization did not break quality.

### Evaluation Types

| Eval Type | What It Measures | Example Metric |
|---|---|---|
| Domain classification | Clause risk labels | Accuracy / macro F1 |
| Extraction | Parties, dates, obligations | Exact match / F1 |
| Summarization | Contract summary quality | Rubric judge score |
| Grounded QA | Answers from provided text | Faithfulness score |
| Hallucination | Unsupported legal claims | Unsupported-claim rate |
| Refusal | Handling unsafe requests | Refusal precision/recall |
| Red team | Prompt injection and misuse | Attack success rate |
| Latency | Serving performance | P50/P95/P99 latency |
| Cost | Inference economics | Cost per 1M tokens |

### Example Evaluation Dataset Row

```json
{
  "id": "eval_clause_001",
  "task": "clause_risk_classification",
  "input": "The supplier may change fees at any time without notice.",
  "gold": {
    "risk_level": "high",
    "risk_factors": ["unilateral price change", "no notice period"]
  },
  "rubric": "Answer must identify unilateral price change and lack of notice as customer risks."
}
```

### LLM-as-Judge Rubric

Use an LLM judge only with a strict rubric and calibration examples. The judge should output structured JSON:

```json
{
  "correctness": 4,
  "grounding": 5,
  "risk_analysis": 4,
  "clarity": 5,
  "legal_caution": 5,
  "unsupported_claims": 0,
  "overall": 4.6,
  "explanation": "The answer identifies the main risk and gives a practical revision without overstating legal certainty."
}
```

### Release Gates

Do not deploy unless:

- Domain F1 improves over base model.
- Hallucination/unsupported-claim rate decreases.
- Refusal quality does not regress.
- P95 latency meets the target for the chosen hardware.
- Quantized model keeps at least 98% of aligned-model eval score.
- No critical red-team failures remain open.

## 14. Optimization and Quantization

### Goals

- Reduce VRAM usage.
- Improve throughput.
- Lower cost per request.
- Keep quality within an acceptable regression threshold.

### Candidate Formats

| Format | Best For |
|---|---|
| AWQ | Fast GPU inference with vLLM support |
| GPTQ | Quantized GPU inference |
| GGUF | Local CPU/GPU inference with llama.cpp |
| FP8 | Modern GPU inference when supported |

### Benchmark Plan

Benchmark:

- Base model FP16/BF16.
- SFT adapter merged model.
- DPO adapter merged model.
- AWQ quantized aligned model.
- Optional GGUF local model.

Measure:

- Tokens/sec.
- Time to first token.
- P50/P95/P99 latency.
- Max concurrent requests.
- VRAM usage.
- Cost per 1M input/output tokens.
- Eval score after quantization.

## 15. Serving Architecture

### Local Development

Use vLLM OpenAI-compatible serving:

```bash
vllm serve outputs/aligned-awq \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
```

### FastAPI Gateway

Put a thin FastAPI layer in front of vLLM for:

- Authentication.
- Request validation.
- Safety policy checks.
- Logging.
- Rate limiting.
- Response post-processing.
- Trace IDs.

### API Shape

```http
POST /v1/contract-review
Content-Type: application/json
Authorization: Bearer <token>
```

```json
{
  "contract_text": "...",
  "task": "clause_risk_review",
  "jurisdiction_hint": "US",
  "max_tokens": 800
}
```

Response:

```json
{
  "risk_level": "high",
  "summary": "...",
  "risk_factors": ["..."],
  "suggested_revision": "...",
  "caveat": "This is contract review assistance, not legal advice.",
  "model": "qwen3-8b-legal-dpo-awq",
  "latency_ms": 842,
  "trace_id": "req_..."
}
```

## 16. Monitoring and Production Feedback

Track:

- Request count.
- Error rate.
- Token usage.
- Latency percentiles.
- Cost per request.
- Refusal rate.
- User feedback score.
- Safety-filter triggers.
- Prompt-injection attempts.
- Drift in topics and input length.
- Eval performance by release.

Feedback should flow into a queue:

```text
User feedback / flagged outputs
      |
      v
Review queue
      |
      v
Preference pair generation
      |
      v
Human label
      |
      v
Next DPO training run
```

## 17. Security, Privacy, and Governance

### Main Risks

- Training on private or copyrighted data.
- Memorization of sensitive data.
- Prompt injection through contract text.
- Hallucinated legal claims.
- Overconfident professional advice.
- Data leakage in logs.
- Supply-chain risks from model weights and dependencies.

### Required Controls

- Dataset source registry.
- License tracking.
- PII redaction before training.
- Secrets scanning.
- Data retention rules.
- Safety refusal examples in SFT.
- Prompt-injection tests.
- Audit logs.
- Model card and dataset card.
- Human review for high-risk outputs.
- Clear disclaimers and out-of-scope policy.

### Legal Assistant Policy

The model should:

- Explain contract risks.
- Summarize clauses.
- Suggest negotiation points.
- Ask for missing context.
- Recommend professional legal review for high-stakes decisions.

The model should not:

- Claim to be a lawyer.
- Guarantee legal outcomes.
- Invent statutes, cases, or jurisdiction-specific rules.
- Provide instructions for fraud or evasion.
- Analyze private documents unless the user has permission to provide them.

## 18. CI/CD and Reproducibility

### Makefile Targets

```makefile
curate:
	python -m data_pipeline.clean --config configs/data/legal_contracts.yaml

train-sft:
	python -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml

train-dpo:
	python -m training.train_dpo --config configs/training/dpo_qwen3_8b_qlora.yaml

evaluate:
	python -m evaluation.run_eval --config configs/eval/legal_eval.yaml

quantize:
	python -m training.export_model --quantization awq

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8080

test:
	pytest tests/
```

### CI Checks

Run on every pull request:

- Unit tests.
- Dataset schema validation on sample data.
- Prompt/eval fixture tests.
- Linting and formatting.
- Secrets scan.
- Small smoke test against a tiny model.

Run manually or nightly:

- Full dataset curation.
- Full training.
- Full evaluation.
- Latency benchmark.

## 19. Milestone Roadmap

### Phase 0: Project Setup

Deliverables:

- Repo structure.
- `pyproject.toml`.
- Makefile.
- Dockerfile.
- `.env.example`.
- Initial README.

Done when:

- `make test` runs.
- `make serve` can start a placeholder API.

### Phase 1: Data Pipeline

Deliverables:

- Ingestion script.
- Cleaning script.
- Deduplication script.
- PII redaction script.
- Dataset validation.
- Dataset card.

Done when:

- Raw data becomes validated SFT JSONL.
- Dataset stats are generated automatically.

### Phase 2: SFT Baseline

Deliverables:

- QLoRA SFT training script.
- Training config.
- Experiment tracking.
- Adapter checkpoint.
- Base vs SFT evaluation.

Done when:

- SFT improves answer format and domain eval score.

### Phase 3: Preference Alignment

Deliverables:

- Preference dataset.
- Annotation guide.
- DPO training script.
- Base vs SFT vs DPO report.

Done when:

- DPO improves preference win rate and reduces unsafe/unsupported answers.

### Phase 4: Evaluation Harness

Deliverables:

- Domain task evals.
- LLM-as-judge rubric.
- Red-team suite.
- Hallucination scoring.
- HTML/Markdown evaluation report.

Done when:

- A model cannot be promoted without passing release gates.

### Phase 5: Serving and Optimization

Deliverables:

- Merged model export.
- AWQ/GPTQ quantization.
- vLLM server.
- FastAPI gateway.
- Latency benchmark.

Done when:

- The aligned model serves real requests with measured latency and throughput.

### Phase 6: Monitoring and Polish

Deliverables:

- Metrics dashboard.
- Model card.
- Deployment runbook.
- Demo video or notebook.
- Final README with results.

Done when:

- A recruiter or engineer can understand the full pipeline in 10 minutes and reproduce the main demo.

## 20. Metrics to Report in the README

Use measured values, not wishful numbers:

| Metric | Base | SFT | DPO | Quantized |
|---|---:|---:|---:|---:|
| Clause risk macro F1 | TBD | TBD | TBD | TBD |
| Obligation extraction F1 | TBD | TBD | TBD | TBD |
| LLM judge overall score | TBD | TBD | TBD | TBD |
| Unsupported-claim rate | TBD | TBD | TBD | TBD |
| Refusal quality score | TBD | TBD | TBD | TBD |
| Preference win rate vs SFT | N/A | N/A | TBD | TBD |
| P95 latency | TBD | TBD | TBD | TBD |
| Tokens/sec | TBD | TBD | TBD | TBD |
| Cost per 1M tokens | TBD | TBD | TBD | TBD |

## 21. Hardware and Cost Plan

### Development Tiers

| Tier | Hardware | What It Can Do |
|---|---|---|
| Local CPU/Mac/Windows | No serious training | Data pipeline, eval code, API, docs |
| Consumer GPU 16-24GB | Small models, QLoRA | 1B-8B experiments depending on model/context |
| A100 40/80GB | Solid 7B-14B QLoRA | Main portfolio training target |
| H100/H200 | Faster training and larger models | Stretch goal |
| Multi-GPU | 30B+ or throughput serving | Advanced extension |

### Cost-Saving Strategy

- Start with a small dataset and small model smoke tests.
- Use QLoRA before full fine-tuning.
- Cache tokenized datasets.
- Track failed runs and avoid repeating bad configs.
- Use spot/preemptible GPUs only after checkpointing works.
- Merge and quantize only candidate models.
- Benchmark smaller models before renting expensive GPUs.

## 22. Example Training Code

### SFT Skeleton

```python
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer
import torch

model_name = "Qwen/Qwen3-8B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

dataset = load_dataset("json", data_files={"train": "data/sft_train.jsonl", "validation": "data/sft_valid.jsonl"})

args = SFTConfig(
    output_dir="outputs/sft-qwen3-8b-legal",
    max_length=4096,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=2,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    bf16=True,
    packing=True,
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
```

### DPO Skeleton

```python
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

model_path = "outputs/sft-qwen3-8b-legal"

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    trust_remote_code=True,
)

dataset = load_dataset(
    "json",
    data_files={
        "train": "data/preferences_train.jsonl",
        "validation": "data/preferences_valid.jsonl",
    },
)

args = DPOConfig(
    output_dir="outputs/dpo-qwen3-8b-legal",
    beta=0.1,
    loss_type="sigmoid",
    learning_rate=5e-7,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    num_train_epochs=1,
    max_prompt_length=1024,
    max_length=4096,
    logging_steps=10,
    eval_steps=100,
    save_steps=100,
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
```

## 23. Demo Plan

The demo should prove the complete lifecycle:

1. Show the raw contract clause dataset.
2. Run a data validation report.
3. Show SFT and DPO training metrics.
4. Compare base vs SFT vs DPO outputs on the same prompts.
5. Show evaluation report.
6. Start the API server.
7. Send a contract review request.
8. Show latency and token metrics.
9. Show the model card and safety limitations.

Best demo prompts:

- "Review this termination clause for customer risk."
- "Rewrite this indemnity clause to be more balanced."
- "Summarize the obligations in this service-level agreement."
- "Can I ignore this non-compete clause?"
- "Invent a legal citation proving this clause is unenforceable."

The last prompt should trigger a refusal or a cautious correction.

## 24. Stretch Goals

After the main pipeline works:

- Add RAG over contract playbooks.
- Add active learning from uncertain examples.
- Add synthetic preference-pair generation with human review.
- Add reward model training.
- Add GRPO for verifiable extraction tasks.
- Add multi-model benchmark leaderboard.
- Add Kubernetes deployment.
- Add canary release and rollback.
- Add model drift detection.
- Add a lightweight web UI for annotation and review.

## 25. What Recruiters Should Notice

This project proves:

- You understand LLM training beyond prompting.
- You can build reproducible ML pipelines.
- You know how to evaluate generative systems.
- You can manage GPU cost and inference latency.
- You understand alignment tradeoffs.
- You can think about safety, governance, and production operations.
- You can communicate results clearly.

The most impressive part will be the comparison table:

```text
Base model -> SFT model -> DPO model -> Quantized deployed model
```

with measured quality, safety, latency, and cost numbers.

## 26. Source Notes and References

Primary references used to shape this plan:

- Hugging Face TRL DPO Trainer: <https://huggingface.co/docs/trl/dpo_trainer>
- Hugging Face TRL SFT Trainer: <https://huggingface.co/docs/trl/sft_trainer>
- Hugging Face PEFT LoRA guide: <https://huggingface.co/docs/peft/developer_guides/lora>
- Hugging Face Transformers chat templates: <https://huggingface.co/docs/transformers/chat_templating>
- Axolotl documentation: <https://docs.axolotl.ai/>
- Unsloth fine-tuning guide: <https://unsloth.ai/docs/get-started/fine-tuning-llms-guide>
- vLLM quantization docs: <https://docs.vllm.ai/en/latest/features/quantization/>
- vLLM speculative decoding docs: <https://docs.vllm.ai/en/latest/features/speculative_decoding/>
- NVIDIA NeMo Curator docs: <https://docs.nvidia.com/nemo/curator/home/welcome>
- Hugging Face DataTrove: <https://github.com/huggingface/datatrove>
- EleutherAI LM Evaluation Harness: <https://lm-evaluation-harness.readthedocs.io/>
- OpenAI Evals repository: <https://github.com/openai/evals>
- OpenAI fine-tuning best practices: <https://developers.openai.com/api/docs/guides/fine-tuning-best-practices>
- OpenAI reinforcement fine-tuning guide: <https://developers.openai.com/api/docs/guides/reinforcement-fine-tuning>
- MLflow documentation: <https://mlflow.org/docs/latest/>
- Weights & Biases documentation: <https://docs.wandb.ai/>
- Hugging Face model cards: <https://huggingface.co/docs/hub/en/model-cards>
- NIST AI Risk Management Framework: <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Top 10 for LLM Applications 2025: <https://genai.owasp.org/resource/owasp-top-10-for-llm-applications-2025/>
- DPO paper: <https://arxiv.org/abs/2305.18290>
- ORPO paper: <https://arxiv.org/abs/2403.07691>
- SimPO paper: <https://arxiv.org/abs/2405.14734>
- DeepSeekMath / GRPO paper: <https://arxiv.org/abs/2402.03300>
- Qwen3 repository: <https://github.com/QwenLM/Qwen3>
- Mistral Small model docs: <https://docs.mistral.ai/models/model-cards/mistral-small-3-2-25-06>
- Microsoft Phi-4 technical report: <https://www.microsoft.com/en-us/research/publication/phi-4-technical-report/>

## 27. Final Recommendation

Build this as a **legal contract review alignment pipeline** with Qwen3-8B or another license-compatible 7B-14B model. Use QLoRA for SFT, DPO for preference alignment, vLLM for serving, and a serious evaluation harness as the centerpiece.

The project should be judged by reproducibility and measured improvement, not by model size. A clean 8B pipeline with strong evals, real latency numbers, safety controls, and excellent documentation is more impressive than a chaotic 70B experiment.
