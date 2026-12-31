#!/usr/bin/env python3
"""Run five-seed Chem-ESM ensemble prediction on a generated peptide library."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_CODE = Path(__file__).resolve().parent
if str(PROJECT_CODE) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE))

from architecture import ChemEsmWholePeptideChemicalResidualModel  # noqa: E402
from feature_contract import DMPNN_FEATURE_DIM, ESM_FEATURE_DIM  # noqa: E402
from peptide_features import is_terminal_token, split_modified_sequence  # noqa: E402
from train import SequenceFeatureDataset  # noqa: E402


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_model(config: dict, device: torch.device):
    model = ChemEsmWholePeptideChemicalResidualModel(
        esm_dim=ESM_FEATURE_DIM,
        dmpnn_dim=DMPNN_FEATURE_DIM,
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
        final_residual_init=float(config["final_residual_init"]),
        final_residual_max_scale=float(config["final_residual_max_scale"]),
        use_chem_branch=not bool(config.get("esm_only", False)),
    )
    return model.to(device).eval()


def predict_one_seed(
    seed_dir: Path,
    dataset: SequenceFeatureDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    seed_config = seed_dir / "config.json"
    config = load_json(seed_config if seed_config.exists() else PROJECT_CODE / "config.json")
    model = build_model(config, device)
    checkpoint = torch.load(seed_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    logits = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Predicting {seed_dir.name}"):
            output = model(
                batch["esm_features"].to(device, non_blocking=True),
                batch["dmpnn_features"].to(device, non_blocking=True),
            )
            logits.append(output["logits"].detach().float().cpu())
    logits_array = np.concatenate([batch.numpy().reshape(-1) for batch in logits])
    probabilities = torch.sigmoid(torch.from_numpy(logits_array)).numpy()
    return probabilities, logits_array


def residue_lengths(frame: pd.DataFrame, sequence_col: str) -> np.ndarray:
    if "residue_length" in frame:
        return pd.to_numeric(frame["residue_length"], errors="raise").to_numpy(dtype=int)
    return frame[sequence_col].astype(str).map(
        lambda sequence: sum(
            not is_terminal_token(token)
            for token in split_modified_sequence(sequence)
        )
    ).to_numpy(dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--seed-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--smiles-col", default="smiles")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--split", default="generated_seed2024_50k")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--threshold-protocol",
        type=Path,
        default=PROJECT_CODE.parent / "screening" / "threshold_protocol.json",
    )
    args = parser.parse_args()

    base = pd.read_csv(args.input_csv)
    protocol = load_json(args.threshold_protocol)
    seeds = [p.name.removeprefix("seed_") for p in args.seed_dirs]
    expected = {str(seed) for seed in protocol["ensemble_seeds"]}
    if len(seeds) != 5 or set(seeds) != expected:
        raise ValueError("Provide each of the five protocol seeds exactly once")
    resolved = set()
    for seed, directory in zip(seeds, args.seed_dirs):
        if str(load_json(directory / "config.json").get("seed")) != seed:
            raise ValueError(f"Seed/config mismatch: {directory}")
        weight = (directory / "best_model.pt").resolve()
        if not weight.is_file():
            raise ValueError(f"Missing checkpoint weights: {directory}")
        resolved.add(weight)
    if len(resolved) != len(seeds):
        raise ValueError("Provide five distinct checkpoint directories")
    sequence = base[args.sequence_col].astype("string")
    if base.empty or sequence.isna().any() or sequence.str.strip().eq("").any():
        raise ValueError("Empty input or missing/blank sequence")

    dataset = SequenceFeatureDataset(
        str(args.input_csv),
        str(args.feature_dir / f"esm_features_{args.split}.npy"),
        str(args.feature_dir / f"dmpnn_features_{args.split}.npy"),
        args.sequence_col,
        args.smiles_col,
        args.label_col,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    short_protocol = protocol["short_domain"]
    general_protocol = protocol["general_domain"]
    formal_thresholds = {
        str(seed): float(value)
        for seed, value in general_protocol["seed_probability_thresholds"].items()
    }
    lengths = residue_lengths(base, args.sequence_col)
    short_domain = (
        (lengths >= int(short_protocol["minimum_residue_length"]))
        & (lengths <= int(short_protocol["maximum_residue_length"]))
    )
    general_domain = lengths >= int(general_protocol["minimum_residue_length"])
    base["chemesm_gate_domain"] = np.select(
        [short_domain, general_domain],
        ["4-10aa_short_logit", "11aa_plus_seed_probability"],
        default="outside_screening_length_domain",
    )
    probabilities = []
    logits = []
    vote_columns = []
    for seed_dir in args.seed_dirs:
        seed_name = seed_dir.name.replace("seed_", "")
        if seed_name not in formal_thresholds:
            raise ValueError(f"Seed {seed_name} is not defined in the threshold protocol")
        probs, seed_logits = predict_one_seed(
            seed_dir,
            dataset,
            args.batch_size,
            args.num_workers,
            device,
        )
        if not np.isfinite(seed_logits).all():
            raise ValueError(f"Non-finite logits for seed {seed_name}")
        probabilities.append(probs)
        logits.append(seed_logits)
        base[f"chemesm_logit_seed_{seed_name}"] = seed_logits
        base[f"chemesm_prob_seed_{seed_name}"] = probs
        vote_column = f"chemesm_label_seed_{seed_name}"
        base[vote_column] = (
            (short_domain & (seed_logits >= float(short_protocol["logit_threshold"])))
            | (general_domain & (probs >= formal_thresholds[seed_name]))
        ).astype(int)
        vote_columns.append(vote_column)

    matrix = np.vstack(probabilities)
    logit_matrix = np.vstack(logits)
    base["chemesm_probability_mean"] = matrix.mean(axis=0)
    base["chemesm_probability_std"] = matrix.std(axis=0, ddof=0)
    base["chemesm_logit_mean"] = logit_matrix.mean(axis=0)
    base["chemesm_logit_std"] = logit_matrix.std(axis=0, ddof=0)
    base["chemesm_short_consensus_logit"] = logit_matrix.min(axis=0)
    base["chemesm_positive_votes"] = base[vote_columns].sum(axis=1)
    base["chemesm_5of5_label"] = (
        base["chemesm_positive_votes"] >= int(protocol["minimum_positive_votes"])
    ).astype(int)
    output_csv = args.output_dir / "predictions_50000.csv"
    base.to_csv(output_csv, index=False)

    summary = pd.DataFrame(
        [
            {
                "seed": seed_dir.name.replace("seed_", ""),
                "general_domain_validation_threshold": formal_thresholds[seed_dir.name.replace("seed_", "")],
                "positive_count": int(base[f"chemesm_label_seed_{seed_dir.name.replace('seed_', '')}"].sum()),
                "positive_rate": float(base[f"chemesm_label_seed_{seed_dir.name.replace('seed_', '')}"].mean()),
            }
            for seed_dir in args.seed_dirs
        ]
    )
    summary.to_csv(args.output_dir / "chemesm_seed_model_summary.csv", index=False)
    metadata = {
        "input_csv": str(args.input_csv),
        "feature_dir": str(args.feature_dir),
        "output_csv": str(output_csv),
        "rows": int(len(base)),
        "seed_dirs": [str(path) for path in args.seed_dirs],
        "threshold_protocol": str(args.threshold_protocol),
        "short_domain_rule": "4-10 residues: all five FP32 logits >= 7.565745",
        "general_domain_validation_thresholds": formal_thresholds,
        "general_domain_rule": ">=11 residues: every seed probability meets its validation-selected threshold",
        "vote_rule": "5/5 positive under the applicable length-domain rule",
        "probability_mean_role": "summary metric; screening uses per-seed logits",
    }
    (args.output_dir / "prediction_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
