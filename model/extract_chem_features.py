#!/usr/bin/env python3
"""Extract embeddings from the COCONUT-pretrained Chemprop bond-message encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem


def load_encoder(checkpoint_path: Path, device: torch.device):
    from chemprop.nn import BondMessagePassing, MeanAggregation

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    encoder_state = {}
    for key, value in state_dict.items():
        normalized = key.replace("core.", "")
        if normalized.startswith("message_passing."):
            encoder_state[normalized.removeprefix("message_passing.")] = value
    encoder = BondMessagePassing(d_h=2048, depth=6, bias=True)
    missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"incomplete COCONUT encoder restore: missing={missing}, unexpected={unexpected}")
    return encoder.to(device).eval(), MeanAggregation().to(device).eval(), len(encoder_state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--coconut-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    from chemprop.data import MoleculeDatapoint, MoleculeDataset
    from chemprop.data.collate import collate_batch
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer

    frame = pd.read_csv(args.input_csv)
    smiles = frame["smiles"].astype(str).tolist()
    if any(Chem.MolFromSmiles(value) is None for value in smiles):
        raise ValueError("invalid SMILES reached COCONUT extraction")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    encoder, aggregator, loaded_tensors = load_encoder(args.coconut_checkpoint, device)
    dataset = MoleculeDataset(
        [MoleculeDatapoint.from_smi(value) for value in smiles],
        featurizer=SimpleMoleculeMolGraphFeaturizer(),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        drop_last=False, collate_fn=collate_batch,
    )
    vectors = []
    with torch.no_grad():
        for batch in loader:
            graph = batch.bmg
            graph.to(device)
            vectors.append(aggregator(encoder(graph), graph.batch).cpu().numpy())
    features = np.vstack(vectors).astype(np.float32, copy=False)
    if features.shape != (len(frame), 2048) or not np.isfinite(features).all():
        raise RuntimeError(f"invalid COCONUT features: {features.shape}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / f"dmpnn_features_{args.split}.npy", features)
    np.save(args.output_dir / f"labels_{args.split}.npy", frame["label"].to_numpy(dtype=np.int64))
    report = {
        "split": args.split,
        "rows": len(frame),
        "encoder": "Chemprop BondMessagePassing",
        "aggregation": "MeanAggregation",
        "d_h": 2048,
        "depth": 6,
        "loaded_encoder_tensors": loaded_tensors,
        "checkpoint": str(args.coconut_checkpoint),
        "shape": list(features.shape),
    }
    (args.output_dir / f"coconut_feature_extraction_{args.split}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
