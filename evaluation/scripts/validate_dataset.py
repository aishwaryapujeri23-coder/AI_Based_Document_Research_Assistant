#!/usr/bin/env python3
"""Check the evaluation dataset against the sample PDFs. Exit code 1 if anything is wrong."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from evaluation.dataset_check import check_dataset  # noqa: E402
from evaluation.metrics import load_dataset  # noqa: E402
from evaluation.runner import DEFAULT_DATASET  # noqa: E402

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET
    problems = check_dataset(path)
    print(f"{len(load_dataset(path))} questions checked against the sample PDFs")
    for problem in problems:
        print("  PROBLEM:", problem)
    print("dataset OK" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)
