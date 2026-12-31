#!/usr/bin/env python3
"""Select the short-domain consensus-logit threshold from validation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef


SEEDS = (123, 2024, 3407, 42, 7)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--minimum-sensitivity", type=float, default=0.80)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    labels = frame["label"].to_numpy(dtype=int)
    logit_columns = [f"chemesm_logit_seed_{seed}" for seed in SEEDS]
    scores = frame[logit_columns].min(axis=1).to_numpy(dtype=float)

    candidates = []
    for threshold in np.unique(scores):
        predictions = (scores >= threshold).astype(int)
        tp = int(((predictions == 1) & (labels == 1)).sum())
        tn = int(((predictions == 0) & (labels == 0)).sum())
        fp = int(((predictions == 1) & (labels == 0)).sum())
        fn = int(((predictions == 0) & (labels == 1)).sum())
        sensitivity = tp / (tp + fn)
        if sensitivity < args.minimum_sensitivity:
            continue
        candidates.append(
            {
                "threshold": float(threshold),
                "mcc": float(matthews_corrcoef(labels, predictions)),
                "sensitivity": sensitivity,
                "specificity": tn / (tn + fp),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )

    best = max(candidates, key=lambda row: (row["mcc"], row["sensitivity"]))
    best["validation_samples"] = int(len(frame))
    best["validation_positives"] = int(labels.sum())
    best["validation_negatives"] = int((labels == 0).sum())
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
