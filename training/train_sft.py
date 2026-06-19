"""Supervised fine-tuning entry point."""

from __future__ import annotations

import argparse
import json

from training.sft_baseline import run_sft


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 2 SFT baseline or real GPU SFT.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["auto", "dry-run", "real"], default="auto")
    args = parser.parse_args(argv)

    try:
        manifest = run_sft(args.config, mode=args.mode)
    except RuntimeError as exc:
        print(json.dumps({"status": "blocked", "mode": args.mode, "reason": str(exc)}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "mode": args.mode, "reason": str(exc)}, indent=2))
        return 1

    print(json.dumps({"status": manifest["status"], "mode": manifest["mode"], "output_dir": manifest["output_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())