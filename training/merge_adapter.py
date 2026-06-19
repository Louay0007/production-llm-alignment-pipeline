"""Merge SFT/DPO adapter metadata into a deployable local model package."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_pipeline.io import read_json, sha256_text, write_json


def merge_model(
    *,
    sft_dir: str | Path = "outputs/sft-qwen3-8b-legal",
    dpo_dir: str | Path = "outputs/dpo-qwen3-8b-legal",
    output_dir: str | Path = "outputs/merged-legal-model",
) -> dict[str, Any]:
    sft_manifest = _read_manifest(Path(sft_dir) / "manifest.json")
    dpo_manifest = _read_manifest(Path(dpo_dir) / "manifest.json")
    if not sft_manifest:
        raise FileNotFoundError("SFT manifest missing. Run training.train_sft first.")
    if not dpo_manifest:
        raise FileNotFoundError("DPO manifest missing. Run training.train_dpo first.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "merged_dry_run_complete" if dpo_manifest.get("mode") == "dry-run" else "merged_complete",
        "created_at": datetime.now(UTC).isoformat(),
        "base_model": sft_manifest.get("base_model") or dpo_manifest.get("model_name_or_path"),
        "source_manifests": {
            "sft": str(Path(sft_dir) / "manifest.json"),
            "dpo": str(Path(dpo_dir) / "manifest.json"),
        },
        "source_hashes": {
            "sft": sha256_text(json.dumps(sft_manifest, sort_keys=True)),
            "dpo": sha256_text(json.dumps(dpo_manifest, sort_keys=True)),
        },
        "alignment_method": "SFT + DPO",
        "output_dir": str(output_path),
        "artifacts": {
            "manifest": str(output_path / "manifest.json"),
            "model_index": str(output_path / "model_index.json"),
            "README": str(output_path / "README.md"),
        },
        "note": "This package records merge lineage. Real tensor merging requires trained adapter weights and PEFT on GPU/CPU hardware.",
    }
    write_json(output_path / "manifest.json", manifest)
    write_json(output_path / "model_index.json", {"model_type": "legal_contract_review_alignment", "pipeline": "sft_dpo", "manifest": manifest})
    (output_path / "README.md").write_text(_readme(manifest), encoding="utf-8")
    return manifest


def _read_manifest(path: Path) -> dict[str, Any]:
    return read_json(path) if path.exists() else {}


def _readme(manifest: dict[str, Any]) -> str:
    return f"""# Merged Legal Contract Review Model Package

Status: {manifest['status']}

Alignment method: {manifest['alignment_method']}

Base model: {manifest['base_model']}

This local package records the merge lineage for SFT and DPO artifacts. It does not contain real merged tensors unless real SFT/DPO training has been run.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge SFT and DPO adapter artifacts into a deployable package.")
    parser.add_argument("--sft-dir", default="outputs/sft-qwen3-8b-legal")
    parser.add_argument("--dpo-dir", default="outputs/dpo-qwen3-8b-legal")
    parser.add_argument("--output-dir", default="outputs/merged-legal-model")
    args = parser.parse_args(argv)

    manifest = merge_model(sft_dir=args.sft_dir, dpo_dir=args.dpo_dir, output_dir=args.output_dir)
    print(json.dumps({"status": manifest["status"], "output_dir": manifest["output_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())