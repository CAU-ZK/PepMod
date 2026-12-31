#!/usr/bin/env python3
"""Compare generated screening outputs with the reference tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from release_utils import ROOT


def table(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def compare(actual: Path, expected: Path) -> dict:
    actual_header, actual_rows = table(actual)
    expected_header, expected_rows = table(expected)
    if actual_header != expected_header:
        raise ValueError(f"Column/order mismatch: {actual.name}")
    if actual_rows != expected_rows:
        raise ValueError(
            f"Row/value/order mismatch: {actual.name} "
            f"(actual={len(actual_rows)}, expected={len(expected_rows)})"
        )
    return {"file": actual.name, "rows": len(actual_rows), "all_columns_and_row_order_match": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        if args.output_dir.resolve() == (ROOT / "screening/results").resolve():
            raise ValueError("Use a newly generated output directory, not the frozen reference itself")
        result = [
            compare(args.output_dir / name, ROOT / "screening/results" / name)
            for name in ("screening_stage_counts.csv", "candidate_panel_12.csv")
        ]
        print(json.dumps({"status": "passed", "comparisons": result}, indent=2))
    except (ValueError, OSError) as error:
        print(f"Screening comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
