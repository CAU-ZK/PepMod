#!/usr/bin/env python3
"""Create fixed molecular embeddings from a randomly initialized Chemprop D-MPNN."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    from chemprop.data import MoleculeDatapoint, MoleculeDataset
    from chemprop.data.collate import collate_batch
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.nn import BondMessagePassing, MeanAggregation

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    frame = pd.read_csv(args.input_csv)
    smiles = frame["smiles"].astype(str).tolist()
    if any(Chem.MolFromSmiles(value) is None for value in smiles):
        raise ValueError(f"invalid SMILES in {args.input_csv}")

    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = BondMessagePassing(d_h=2048, depth=6, bias=True).to(device).eval()
    aggregator = MeanAggregation().to(device).eval()
    encoder_path = args.output_dir / "random_encoder_init.pt"
    if encoder_path.exists():
        state = torch.load(encoder_path, map_location=device, weights_only=True)
        encoder.load_state_dict(state, strict=True)
    else:
        torch.save(
            {name: value.detach().cpu() for name, value in encoder.state_dict().items()},
            encoder_path,
        )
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
        raise RuntimeError(f"invalid random D-MPNN features: {features.shape}")

    np.save(args.output_dir / f"dmpnn_features_{args.split}.npy", features)
    np.save(
        args.output_dir / f"labels_{args.split}.npy",
        frame["label"].to_numpy(dtype=np.int64),
    )
    report = {
        "split": args.split,
        "rows": len(frame),
        "encoder": "Chemprop BondMessagePassing",
        "aggregation": "MeanAggregation",
        "d_h": 2048,
        "depth": 6,
        "initialization": "random",
        "seed": args.seed,
        "chemprop_version": importlib.metadata.version("chemprop"),
        "encoder_initialization_file": str(encoder_path),
        "shape": list(features.shape),
    }
    (args.output_dir / f"random_feature_extraction_{args.split}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
