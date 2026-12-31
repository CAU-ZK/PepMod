#!/usr/bin/env python3
"""Extract CheMeleon and chiral ECFP4 features in input CSV order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to the upstream chemeleon_mp.pt checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, default=Path("splits/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("splits/validation.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("splits/ncaa_test.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use an empty or new output directory")

    import numpy as np
    import pandas as pd
    import torch
    from chemprop.data import MoleculeDatapoint, MoleculeDataset
    from chemprop.data.collate import collate_batch
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.nn import BondMessagePassing, MeanAggregation
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    encoder = BondMessagePassing(**checkpoint["hyper_parameters"])
    encoder.load_state_dict(checkpoint["state_dict"], strict=True)
    if encoder.output_dim != 2048:
        raise ValueError("Expected 2048 CheMeleon features per input")
    encoder.requires_grad_(False)
    encoder.to(args.device).eval()
    aggregator = MeanAggregation().to(args.device).eval()
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    for split, source in (("train", args.train_csv), ("val", args.val_csv), ("test", args.test_csv)):
        frame = pd.read_csv(source)
        if not {"sequence", "smiles", "label"}.issubset(frame.columns) or not len(frame):
            raise ValueError(f"Missing sequence/smiles/label rows: {source}")
        molecules = [Chem.MolFromSmiles(s) for s in frame.smiles.astype(str)]
        bad = [i for i, mol in enumerate(molecules) if mol is None]
        if bad:
            raise ValueError(f"Invalid SMILES at rows {bad[:10]} in {source}")
        dataset = MoleculeDataset([MoleculeDatapoint(mol) for mol in molecules],
                                  featurizer=SimpleMoleculeMolGraphFeaturizer())
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                                            shuffle=False, num_workers=0, drop_last=False,
                                            collate_fn=collate_batch)
        vectors = []
        with torch.inference_mode():
            for batch in loader:
                graph = batch.bmg
                graph.to(args.device)
                vectors.append(aggregator(encoder(graph), graph.batch).cpu().numpy())
        arrays = {
            "chemeleon_official": np.vstack(vectors).astype(np.float32),
            "ecfp4": np.asarray([morgan.GetFingerprintAsNumPy(mol) for mol in molecules], dtype=np.float32),
        }
        for representation, array in arrays.items():
            if array.shape != (len(frame), 2048) or not np.isfinite(array).all():
                raise ValueError(f"Invalid {representation}/{split} array: {array.shape}")
            out = args.output_dir / representation
            out.mkdir(parents=True, exist_ok=True)
            target = out / f"dmpnn_features_{split}.npy"
            np.save(target, array)
            np.save(out / f"labels_{split}.npy", frame.label.to_numpy(dtype=np.int64))
            settings = ({"hyper_parameters": {k: str(v) for k, v in checkpoint["hyper_parameters"].items()},
                         "strict_restore": True, "aggregation": "mean"}
                        if representation == "chemeleon_official" else
                        {"radius": 2, "n_bits": 2048, "includeChirality": True, "binary": True})
            metadata = {"representation": representation, "split": split, "shape": list(array.shape),
                        "input_csv": str(source), "features_file": str(target),
                        "rdkit": rdBase.rdkitVersion, "torch": torch.__version__,
                        "row_order_preserved": True, "settings": settings}
            (out / f"{split}.manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"{split}: {len(frame)} rows; both controls exported", flush=True)


if __name__ == "__main__":
    main()
