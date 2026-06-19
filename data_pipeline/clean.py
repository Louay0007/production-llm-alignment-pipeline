"""Run the Phase 1 data curation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_pipeline.curation import run_curation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean, redact, deduplicate, validate, and split legal-contract data.")
    parser.add_argument("--config", required=True, help="Path to the data curation config.")
    args = parser.parse_args(argv)

    report = run_curation(args.config)
    print(json.dumps({"valid": report["valid"], "counts": report["counts"], "reports_dir": report["paths"]["reports_dir"]}, indent=2))
    print(f"Dataset card updated: {Path('docs/dataset_card.md')}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())