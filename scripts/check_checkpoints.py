#!/usr/bin/env python3
"""Check released checkpoint keys and tensor shapes on CPU."""
from __future__ import annotations

import json
import sys
from release_utils import ROOT, SEEDS

sys.path.insert(0, str(ROOT / 'model'))


def main() -> None:
    import torch
    from architecture import ChemEsmWholePeptideChemicalResidualModel

    reports = []
    for seed in SEEDS:
        directory = ROOT / f'model/checkpoints/seed_{seed}'
        config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
        model = ChemEsmWholePeptideChemicalResidualModel(
            esm_dim=1280, dmpnn_dim=2048, hidden_dim=config['hidden_dim'],
            dropout=config['dropout'], final_residual_init=config['final_residual_init'],
            final_residual_max_scale=config['final_residual_max_scale'], use_chem_branch=True,
        )
        checkpoint = torch.load(directory / 'best_model.pt', map_location='cpu', weights_only=False)
        keys = model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        if len(checkpoint['model_state_dict']) != 32:
            raise ValueError(f'Unexpected tensor inventory for seed {seed}')
        if checkpoint['final_residual_max_scale'] != config['final_residual_max_scale']:
            raise ValueError(f'Residual-scale metadata mismatch for seed {seed}')
        if checkpoint.get('seed') != seed:
            raise ValueError(f'Seed metadata mismatch for seed {seed}')
        reports.append({'seed': seed, 'tensors': 32, 'missing': list(keys.missing_keys),
                        'unexpected': list(keys.unexpected_keys)})
    encoder = torch.load(ROOT / 'model/checkpoints/coconut_encoder.ckpt',
                         map_location='cpu', weights_only=False)
    state = encoder.get('state_dict', encoder)
    expected_shapes = {
        'core.message_passing.W_i.weight': (2048, 86),
        'core.message_passing.W_i.bias': (2048,),
        'core.message_passing.W_h.weight': (2048, 2048),
        'core.message_passing.W_h.bias': (2048,),
        'core.message_passing.W_o.weight': (2048, 2120),
        'core.message_passing.W_o.bias': (2048,),
    }
    if set(state) != set(expected_shapes):
        raise ValueError('Reduced encoder tensor inventory mismatch')
    for name, expected in expected_shapes.items():
        if tuple(state[name].shape) != expected:
            raise ValueError(f'Reduced encoder shape mismatch: {name}')
    print(json.dumps({
        'status': 'passed', 'torch_version': torch.__version__,
        'checkpoint_loading_only': True, 'training_or_feature_extraction_executed': False,
        'seed_checkpoints': reports, 'encoder_tensors': len(expected_shapes),
    }, indent=2))


if __name__ == '__main__':
    main()
