PYTHON ?= python
HOST ?= 127.0.0.1
PORT ?= 8080

.PHONY: help test serve serve-fastapi curate build-preferences train-sft train-dpo preflight-real run-real evaluate merge quantize export-awq export-gptq export-gguf vllm-command benchmark drift finish-local clean

help:
	
@$(PYTHON) -m serving.dev_server --help

test:
	
$(PYTHON) -m unittest discover -s tests -p "test_*.py"

serve:
	
$(PYTHON) -m serving.dev_server --host $(HOST) --port $(PORT)

serve-fastapi:
	
uvicorn serving.app:app --host $(HOST) --port $(PORT)

curate:
	
$(PYTHON) -m data_pipeline.clean --config configs/data/legal_contracts.yaml

build-preferences:
	
$(PYTHON) -m data_pipeline.build_preference_dataset --input data/processed/curated_records.jsonl

train-sft:
	
$(PYTHON) -m training.train_sft --config configs/training/sft_qwen3_8b_qlora.yaml

train-dpo:
	
$(PYTHON) -m training.train_dpo --config configs/training/dpo_qwen3_8b_qlora.yaml

preflight-real:
	
$(PYTHON) -m training.preflight --target full

run-real:
	
$(PYTHON) -m training.real_pipeline --target full --quantization awq

evaluate:
	
$(PYTHON) -m evaluation.run_eval --config configs/eval/legal_eval.yaml

merge:
	
$(PYTHON) -m training.merge_adapter

quantize: export-awq

export-awq:
	
$(PYTHON) -m training.export_model --quantization awq

export-gptq:
	
$(PYTHON) -m training.export_model --quantization gptq

export-gguf:
	
$(PYTHON) -m training.export_model --quantization gguf

vllm-command:
	
$(PYTHON) -m serving.vllm_server --model-dir outputs/aligned-awq

benchmark:
	
$(PYTHON) -m evaluation.benchmark --requests 50

drift:
	
$(PYTHON) -m monitoring.drift_report

finish-local: curate build-preferences train-sft train-dpo evaluate merge export-awq benchmark drift

clean:
	
$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
