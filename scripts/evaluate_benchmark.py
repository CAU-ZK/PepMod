#!/usr/bin/env python3
"""Evaluate one frozen checkpoint at its validation-selected threshold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', required=True, type=Path)
    parser.add_argument('--input-csv', required=True, type=Path)
    parser.add_argument('--esm-feature-dir', required=True, type=Path)
    parser.add_argument('--dmpnn-feature-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--esm-only', action='store_true', help='Disable the chemical forward branch')
    parser.add_argument('--validation-metrics', type=Path, help='Explicit original val_metrics.json, if stored separately')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    output = args.output_dir.resolve()
    frozen = (ROOT / 'model/checkpoints').resolve()
    if output == frozen or output.is_relative_to(frozen):
        parser.error('Output directory must not be inside the checkpoints directory')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('Use a new or empty output directory')

    import numpy as np
    import pandas as pd
    import torch
    from architecture import ChemEsmWholePeptideChemicalResidualModel
    from peptide_features import is_terminal_token, split_modified_sequence
    from train import MetricTracker

    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is not available')
    if args.use_amp and args.device != 'cuda':
        parser.error('AMP evaluation requires CUDA')
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    config = json.loads((args.checkpoint_dir / 'config.json').read_text())
    weight_path = args.checkpoint_dir / 'best_model.pt'
    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
    state = checkpoint['model_state_dict']
    chemical_enabled = not args.esm_only and bool(checkpoint.get('use_chem_branch', True))
    contains_chemical = any(key.startswith('ncaa_local_fusion.') for key in state)
    if chemical_enabled and not contains_chemical:
        parser.error('Checkpoint has no chemical branch; specify --esm-only')
    model = ChemEsmWholePeptideChemicalResidualModel(
        hidden_dim=config['hidden_dim'], dropout=config['dropout'],
        final_residual_init=config['final_residual_init'],
        final_residual_max_scale=config['final_residual_max_scale'],
        use_chem_branch=contains_chemical,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.use_chem_branch = chemical_enabled
    model.eval()

    validation_path = args.validation_metrics or args.checkpoint_dir / 'val_metrics.json'
    if validation_path.is_file():
        threshold = float(json.loads(validation_path.read_text())['threshold'])
        threshold_source = 'val_metrics.json'
        if 'best_threshold' in checkpoint and threshold != float(checkpoint['best_threshold']):
            raise ValueError('Validation and checkpoint thresholds disagree')
    elif 'best_threshold' in checkpoint:
        threshold = float(checkpoint['best_threshold'])
        threshold_source = 'checkpoint.best_threshold'
    else:
        protocol = json.loads((ROOT / 'model/benchmark_thresholds.json').read_text())
        seed = str(checkpoint['seed'])
        frozen_record = protocol['released_checkpoints'][seed]
        threshold = float(frozen_record['threshold'])
        threshold_source = 'model/benchmark_thresholds.json'
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid validation-selected probability threshold')

    frame = pd.read_csv(args.input_csv)
    if not len(frame) or not {'sequence', 'label'}.issubset(frame):
        raise ValueError('Input must contain nonempty sequence and label columns')
    if frame['label'].isna().any() or not set(frame['label'].unique()).issubset({0, 1}):
        raise ValueError('Labels must be binary 0/1')
    labels = frame['label'].to_numpy(dtype=int)
    esm_path = args.esm_feature_dir / f'esm_features_{args.split}.npy'
    chem_path = args.dmpnn_feature_dir / f'dmpnn_features_{args.split}.npy'
    esm = np.load(esm_path, mmap_mode='r')
    chem = np.load(chem_path, mmap_mode='r')
    if esm.shape != (len(frame), 1280) or chem.shape != (len(frame), 2048):
        raise ValueError('CSV/feature dimensions do not match the released schema')
    logits, probabilities = [], []
    with torch.no_grad():
        for start in range(0, len(frame), args.batch_size):
            x = torch.tensor(np.array(esm[start:start + args.batch_size]), device=device, dtype=torch.float32)
            y = torch.tensor(np.array(chem[start:start + args.batch_size]), device=device, dtype=torch.float32)
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError('Nonfinite feature input')
            with torch.cuda.amp.autocast(enabled=args.use_amp):
                result = model(x, y)
            logits.append(result['logits'].float().cpu().numpy().reshape(-1))
            probabilities.append(result['predictions'].float().cpu().numpy().reshape(-1))
    logits = np.concatenate(logits)
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
        raise ValueError('Nonfinite model output')
    lengths = np.array([sum(not is_terminal_token(token) for token in split_modified_sequence(str(value)))
                        for value in frame['sequence']])
    short = (lengths >= 4) & (lengths <= 8)
    report = {
        'rows': len(frame), 'chemical_branch_enabled': chemical_enabled,
        'threshold': threshold, 'threshold_source': threshold_source,
        'precision': 'AMP' if args.use_amp else 'FP32',
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'metrics': MetricTracker.compute(probabilities, labels, threshold),
        'short_4_8_n': int(short.sum()),
        'short_4_8_metrics': MetricTracker.compute(probabilities[short], labels[short], threshold)
        if short.any() else None,
        'inputs': {'checkpoint': str(weight_path), 'csv': str(args.input_csv),
                   'esm_features': str(esm_path), 'chemical_features': str(chem_path)},
        'row_order_note': 'CSV and feature row identity must be preserved during extraction',
    }
    output.mkdir(parents=True, exist_ok=True)
    frame['logit'] = logits
    frame['probability'] = probabilities
    frame['prediction'] = (probabilities >= threshold).astype(int)
    frame.to_csv(output / 'predictions.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
