#!/usr/bin/env python3
"""Extract ESM-2 embeddings without pooling BOS, EOS, or padding tokens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_CODE = Path(__file__).resolve().parent
if str(PROJECT_CODE) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE))

from peptide_features import (  # noqa: E402
    STANDARD_AA,
    is_terminal_token,
    split_modified_sequence,
)


def to_esm_safe(sequence: str) -> str:
    """Map residue tokens to ESM letters; terminal groups do not create residues."""
    residues = [token for token in split_modified_sequence(sequence) if not is_terminal_token(token)]
    mapped = []
    for token in residues:
        raw = str(token).strip()
        if len(raw) == 1 and raw.upper() in STANDARD_AA:
            mapped.append(raw.upper())
        else:
            mapped.append("X")
    return "".join(mapped)


def extract(sequences: list[str], device: torch.device, batch_size: int) -> np.ndarray:
    import esm

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(device).eval()
    converter = alphabet.get_batch_converter()
    vectors = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            records = [(f"row_{start + i}", sequence) for i, sequence in enumerate(batch)]
            _, _, tokens = converter(records)
            tokens = tokens.to(device)
            representation = model(tokens, repr_layers=[33], return_contacts=False)["representations"][33]
            lengths = (tokens != alphabet.padding_idx).sum(dim=1)
            for row, length in enumerate(lengths.tolist()):
                vectors.append(representation[row, 1:length - 1].mean(dim=0).cpu().numpy())
    return np.vstack(vectors).astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    frame = pd.read_csv(args.input_csv)
    values = frame["sequence"].astype("string")
    if frame.empty or values.isna().any() or values.str.strip().eq("").any():
        raise ValueError("Empty input or missing/blank sequence")
    source_sequences = frame["sequence"].astype(str).tolist()
    sequences = [to_esm_safe(sequence) for sequence in source_sequences]
    if not all(sequence and set(sequence) <= set("ACDEFGHIKLMNPQRSTVWYX") for sequence in sequences):
        raise ValueError("sequence standardization produced a non-ESM-safe sequence")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    features = extract(sequences, device, args.batch_size)
    if features.shape != (len(frame), 1280) or not np.isfinite(features).all():
        raise RuntimeError(f"invalid ESM features: {features.shape}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / f"esm_features_{args.split}.npy", features)
    report = {
        "split": args.split,
        "rows": len(frame),
        "esm_model": "esm2_t33_650M_UR50D",
        "pooling": "actual residue tokens only; BOS, EOS and padding excluded",
        "source_sequence_column": "sequence",
        "modified_residue_mapping": "each <...> token mapped to X before ESM encoding",
        "shape": list(features.shape),
    }
    (args.output_dir / f"esm_feature_extraction_{args.split}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
