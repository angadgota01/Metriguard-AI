"""Pre-compute the field benchmark so the benchmark page loads instantly.

Usage::

    python scripts/run_benchmark.py                    # default engine
    python scripts/run_benchmark.py --engine rapidocr  # optional engine
    python scripts/run_benchmark.py --engine custom --engine rapidocr --force
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metriguard.dataset.benchmark import run_benchmark, summarise  # noqa: E402
from metriguard.dataset.off_dataset import load_dataset  # noqa: E402
from metriguard.perception.ocr_engine import available_engines, build_engine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", action="append", help="custom | rapidocr")
    parser.add_argument("--force", action="store_true", help="ignore cached results")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    items = load_dataset()
    if not items:
        print("No dataset found. Run import_json_front.py / import_json_back.py first.")
        return 1

    engines = args.engine or ["custom"]
    for key in engines:
        if key not in available_engines():
            print(f"Engine '{key}' is not installed - skipping.")
            continue
        engine = build_engine(key)
        print(f"\n=== {key}: {len(items)} images ===")

        def progress(i, n, item):
            print(f"  [{i:>3}/{n}] {item.item_id} {item.title[:50]}", flush=True)

        df = run_benchmark(items, engine, key, force=args.force, limit=args.limit,
                           progress=progress)
        print(f"--- {key} summary ---")
        for k, v in summarise(df).items():
            print(f"  {k:>15}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
