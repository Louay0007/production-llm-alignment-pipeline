"""Model export and quantization packaging."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.io import read_json, sha256_text, write_json

OUTPUT_BY_QUANTIZATION = {
    "awq": "outputs/aligned-awq",
    "gptq": "outputs/aligned-gptq",
    "gguf": "outputs/aligned-gguf",
    "none": "outputs/aligned-fp16",
}


def export_model(
    *,
    merged_dir: str | Path = "outputs/merged-legal-model",
    quantization: str = "awq",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    if quantization not in OUTPUT_BY_QUANTIZATION:
        raise ValueError(f"unknown quantization: {quantization}")
    merged_manifest_path = Path(merged_dir) / "manifest.json"
    if not merged_manifest_path.exists():
        raise FileNotFoundError("Merged manifest missing. Run training.merge_adapter first.")
    merged_manifest = read_json(merged_manifest_path)
    output_path = Path(output_dir or OUTPUT_BY_QUANTIZATION[quantization])
    output_path.mkdir(parents=True, exist_ok=True)

    manifest = {
        "status": "exported_dry_run_package",
        "created_at": datetime.now(UTC).isoformat(),
        "quantization": quantization,
        "source_merged_dir": str(merged_dir),
        "source_manifest_sha256": sha256_text(json.dumps(merged_manifest, sort_keys=True)),
        "output_dir": str(output_path),
        "serving": {
            "recommended_runtime": "vLLM" if quantization in {"awq", "gptq", "none"} else "llama.cpp",
            "openai_compatible": quantization in {"awq", "gptq", "none"},
            "vllm_command": _vllm_command(output_path, quantization) if quantization in {"awq", "gptq", "none"} else None,
        },
        "quality_gate": {
            "requires_eval_after_export": True,
            "min_score_retention": 0.98,
        },
        "note": "This package is a dry-run export manifest until real trained weights are available.",
    }
    write_json(output_path / "manifest.json", manifest)
    (output_path / "MODEL_PLACEHOLDER.txt").write_text(
        f"Dry-run {quantization} export. Replace this directory with real exported model weights after training.\n",
        encoding="utf-8",
    )
    (output_path / "README.md").write_text(_readme(manifest), encoding="utf-8")
    return manifest


def _vllm_command(model_dir: Path, quantization: str) -> str:
    quant_arg = "" if quantization == "none" else f" --quantization {quantization}"
    return f"vllm serve {model_dir.as_posix()} --host 0.0.0.0 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.90{quant_arg}"


def _readme(manifest: dict[str, Any]) -> str:
    return f"""# Exported Legal Contract Review Model

Status: {manifest['status']}

Quantization: {manifest['quantization']}

Recommended runtime: {manifest['serving']['recommended_runtime']}

vLLM command:

```bash
{manifest['serving']['vllm_command'] or 'Not applicable for this format.'}
```
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or quantize a trained model package.")
    parser.add_argument("--merged-dir", default="outputs/merged-legal-model")
    parser.add_argument("--quantization", default="awq", choices=sorted(OUTPUT_BY_QUANTIZATION))
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)

    manifest = export_model(merged_dir=args.merged_dir, quantization=args.quantization, output_dir=args.output_dir)
    print(json.dumps({"status": manifest["status"], "quantization": manifest["quantization"], "output_dir": manifest["output_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())