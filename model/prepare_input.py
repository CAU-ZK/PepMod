#!/usr/bin/env python3
"""Prepare a generated peptide library for Chem-ESM ensemble inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--sequence-source-col", default="final_sequence")
    parser.add_argument("--smiles-col", default="smiles")
    args = parser.parse_args()

    frame = pd.read_csv(args.input_csv)
    if args.sequence_source_col not in frame.columns:
        raise ValueError(f"missing sequence source column: {args.sequence_source_col}")
    if args.smiles_col not in frame.columns:
        raise ValueError(f"missing SMILES column: {args.smiles_col}")
    for column in (args.sequence_source_col, args.smiles_col):
        values = frame[column].astype("string")
        if frame.empty or values.isna().any() or values.str.strip().eq("").any():
            raise ValueError(f"Empty input or missing/blank value in {column}")

    prepared = frame.copy()
    prepared["source_row_index"] = range(len(prepared))
    prepared["sequence"] = prepared[args.sequence_source_col].astype(str)
    prepared["smiles"] = prepared[args.smiles_col].astype(str)
    prepared["label"] = 0

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output_csv, index=False)
    report = {
        "input_csv": str(args.input_csv),
        "output_csv": str(args.output_csv),
        "rows": int(len(prepared)),
        "sequence_column_for_model": "sequence",
        "sequence_source_column": args.sequence_source_col,
        "smiles_column": "smiles",
        "label_column": "label",
        "label_role": "Zero-filled input field required by the inference loader",
    }
    (args.output_csv.parent / "prediction_input_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
