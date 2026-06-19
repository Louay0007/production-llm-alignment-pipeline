"""vLLM serving command helper for exported model packages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_pipeline.io import read_json


def build_vllm_command(model_dir: str | Path) -> str:
    manifest_path = Path(model_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"export manifest not found: {manifest_path}")
    manifest = read_json(manifest_path)
    command = manifest.get("serving", {}).get("vllm_command")
    if not command:
        raise ValueError(f"export is not vLLM-compatible: {model_dir}")
    return str(command)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the vLLM command for an exported model package.")
    parser.add_argument("--model-dir", default="outputs/aligned-awq")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    command = build_vllm_command(args.model_dir)
    if args.json:
        print(json.dumps({"model_dir": args.model_dir, "command": command}, indent=2))
    else:
        print(command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())