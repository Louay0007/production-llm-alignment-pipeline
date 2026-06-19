"""Evaluation harness entry point."""

from __future__ import annotations

import argparse
import json

from evaluation.eval_harness import run_evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the legal-contract evaluation harness.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    report = run_evaluation(args.config)
    print(json.dumps({"valid": report["valid"], "release_gates": report["release_gates"]}, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())