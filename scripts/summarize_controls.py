#!/usr/bin/env python3
"""Summarize five-seed benchmark tables from held-out test predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("coconut", "chemeleon_official", "ecfp4", "esm_only", "random_frozen")
SEEDS = (123, 2024, 3407, 42, 7)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "controls/benchmark_predictions.csv.gz")
    parser.add_argument("--provenance", type=Path, default=ROOT / "controls/provenance.json")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "splits/ncaa_test.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Use an empty or new output directory")
    metadata = json.loads(args.provenance.read_text())

    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
    sys.path.insert(0, str(ROOT / "model"))
    from peptide_features import split_modified_sequence

    test = pd.read_csv(args.test_csv)
    data = pd.read_csv(args.predictions)
    if len(test) != 5148 or len(data) != 25 * len(test):
        raise ValueError("Expected 25 runs on 5,148 held-out records")
    lengths = test.sequence.astype(str).map(
        lambda s: sum(not (t.endswith("-") or t.startswith("-")) for t in split_modified_sequence(s)))
    short = lengths.between(4, 8).to_numpy()
    if short.sum() != 682:
        raise ValueError("Expected 682 records in the 4-8-residue subset")
    expected = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
    if set(map(tuple, data[["variant", "seed"]].drop_duplicates().values)) != expected:
        raise ValueError("Model/seed inventory differs")
    recorded = {(r["variant"], r["seed"]): r for r in metadata["runs"]}
    if set(recorded) != expected:
        raise ValueError("Provenance model/seed inventory differs")
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run = data.loc[(data.variant == variant) & (data.seed == seed)].sort_values("test_row_0based")
            if not np.array_equal(run.test_row_0based, np.arange(len(test))):
                raise ValueError(f"Missing/duplicate test row: {variant}/{seed}")
            if not np.array_equal(run.label, test.label):
                raise ValueError(f"Held-out labels differ: {variant}/{seed}")
            prob = run.probability.to_numpy()
            threshold = float(recorded[(variant, seed)]["validation_selected_threshold"])
            if (not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1))
                    or not np.isfinite(threshold) or not 0 <= threshold <= 1
                    or not np.allclose(run.validation_threshold, threshold, rtol=0, atol=1e-15)):
                raise ValueError(f"Invalid probability or validation threshold: {variant}/{seed}")
            for subset, mask in (("full", np.ones(len(test), dtype=bool)), ("short_4_8", short)):
                y, p = test.label.to_numpy()[mask], prob[mask]
                rows.append({"variant": variant, "seed": seed, "subset": subset, "n": len(y),
                             "threshold": threshold, "MCC": matthews_corrcoef(y, p >= threshold),
                             "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
                             "Brier": np.mean((y - p) ** 2)})
    frame = pd.DataFrame(rows)
    metrics = ["MCC", "AUROC", "AUPRC", "Brier"]
    summary = frame.groupby(["variant", "subset"])[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    pairs = []
    for subset in ("full", "short_4_8"):
        table = frame.loc[frame.subset == subset].pivot(index="seed", columns="variant", values="MCC")
        for comparator in VARIANTS[1:]:
            delta = (table.coconut - table[comparator]).to_numpy()
            sem = stats.sem(delta)
            ci = (stats.t.interval(0.95, df=4, loc=delta.mean(), scale=sem)
                  if sem else (delta.mean(),) * 2)
            pvalue = (float(stats.ttest_rel(table.coconut, table[comparator]).pvalue)
                      if sem else (1.0 if delta.mean() == 0 else 0.0))
            pairs.append({"subset": subset, "difference": f"coconut-minus-{comparator}",
                          "mean_paired_MCC_difference": delta.mean(), "SD_paired_difference": delta.std(ddof=1),
                          "CI95_low": ci[0], "CI95_high": ci[1], "paired_t_P_raw": pvalue,
                          "n_seeds": 5, "coconut_wins": int((delta > 0).sum())})
    comparisons = pd.DataFrame(pairs)
    comparisons["primary_full_MCC_Holm_P"] = np.nan
    primary = comparisons.index[(comparisons.subset == "full") & comparisons.difference.isin(
        ["coconut-minus-chemeleon_official", "coconut-minus-ecfp4"])].tolist()
    adjusted = 0.0
    for rank, index in enumerate(sorted(primary, key=lambda i: comparisons.loc[i, "paired_t_P_raw"])):
        adjusted = max(adjusted, min(1.0, (len(primary) - rank) * comparisons.loc[index, "paired_t_P_raw"]))
        comparisons.loc[index, "primary_full_MCC_Holm_P"] = adjusted
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "seed_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv")
    comparisons.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    print(summary.to_string())
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
