"""Report and benchmark entry point."""

from __future__ import annotations

import argparse
import json

from evaluation.benchmark import run_benchmark
from evaluation.eval_harness import run_evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate evaluation or benchmark reports.")
    parser.add_argument("--kind", default="evaluation", choices=["evaluation", "benchmark"])
    parser.add_argument("--config", default="configs/eval/legal_eval.yaml")
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args(argv)

    if args.kind == "benchmark":
        report = run_benchmark(requests=args.requests)
    else:
        report = run_evaluation(args.config)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())