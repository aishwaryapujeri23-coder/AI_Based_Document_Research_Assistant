#!/usr/bin/env python3
"""Generate the fictional sample annual reports into data/sample/.

    python scripts/generate_sample_report.py [output_dir]
Requires reportlab (listed in backend/requirements.txt).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.sample_corpus import write_corpus  # noqa: E402

if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sample"
    for path in write_corpus(target):
        print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({path.stat().st_size:,} bytes)")
