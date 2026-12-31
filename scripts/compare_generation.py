#!/usr/bin/env python3
"""Compare a newly generated library with the reference library."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

from release_utils import ROOT

IDENTITY_COLUMNS = (
    "family_id", "modified_core_sequence", "n_terminal_mod", "c_terminal_mod", "smiles"
)
DEFAULT_REFERENCE = ROOT / "predictions/generated_library_candidates_50000_seed2024.csv.gz"


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        if len(header) != len(set(header)) or not set(IDENTITY_COLUMNS) <= set(header):
            raise ValueError("Missing identity fields or duplicate columns")
        rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError("Empty or malformed candidate table")
    return header, rows


def summarize(rows: list[dict[str, str]]) -> dict:
    bands = Counter()
    for row in rows:
        length = int(row["residue_length"])
        band = next((f"{lo}-{hi}" for lo, hi in ((4, 10), (11, 20), (21, 35), (36, 50))
                     if lo <= length <= hi), "outside_configured_bands")
        bands[band] += 1
    return {
        "rows": len(rows),
        "family_counts": dict(sorted(Counter(r["family_id"] for r in rows).items())),
        "length_band_counts": dict(sorted(bands.items())),
        "n_terminal_counts": dict(sorted(Counter(r["n_terminal_mod"] for r in rows).items())),
        "c_terminal_counts": dict(sorted(Counter(r["c_terminal_mod"] for r in rows).items())),
    }


def compare(actual: Path, reference: Path, *, canonicalize: bool = False) -> dict:
    if actual.resolve() == reference.resolve():
        raise ValueError("Actual output must differ from the frozen reference")
    ah, ar = read_table(actual)
    eh, er = read_table(reference)
    def identities(rows):
        return [tuple(row[c] for c in IDENTITY_COLUMNS) for row in rows]
    ai, ei = identities(ar), identities(er)
    ac, ec = Counter(ai), Counter(ei)
    report = {
        "status": "passed" if ai == ei else "failed",
        "identity_columns": list(IDENTITY_COLUMNS),
        "actual": summarize(ar), "reference": summarize(er),
        "identity_multiset_equal": ac == ec,
        "identity_row_order_equal": ai == ei,
        "missing_identity_records": sum((ec - ac).values()),
        "unexpected_identity_records": sum((ac - ec).values()),
        "all_column_names_and_order_equal": ah == eh,
        "all_fields_and_row_order_equal": ah == eh and ar == er,
        "canonical_isomeric_structure_comparison": "not_requested",
    }
    if canonicalize:
        from rdkit import Chem
        def structure_keys(rows):
            keys = []
            for row in rows:
                mol = Chem.MolFromSmiles(row["smiles"])
                if mol is None:
                    raise ValueError("Invalid SMILES in structure comparison")
                keys.append((row["family_id"], Chem.MolToSmiles(mol, isomericSmiles=True)))
            return keys
        aks, eks = structure_keys(ar), structure_keys(er)
        report["canonical_isomeric_structure_comparison"] = {
            "multiset_equal": Counter(aks) == Counter(eks), "row_order_equal": aks == eks,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--canonicalize-smiles", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.actual, args.reference, canonicalize=args.canonicalize_smiles)
        output = json.dumps(report, indent=2) + "\n"
        if args.report:
            args.report.write_text(output, encoding="utf-8")
        print(output, end="")
        return 0 if report["status"] == "passed" else 1
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"Generation comparison failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
