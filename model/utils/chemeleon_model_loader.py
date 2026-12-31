#!/usr/bin/env python3
"""Standalone ChemProp-compatible loader for CheMeleon pretrained models.

Provides a self-contained MaskedDescriptorsMPNN definition without requiring
fastprop, compatible with ChemProp 2.2.1 finetuning APIs.
"""

from typing import Iterable

import torch
import torch.nn as nn
from chemprop.models import MPNN
from chemprop.nn import Aggregation, ChempropMetric, MessagePassing, Predictor


def standard_scale(tensor: torch.Tensor, means: torch.Tensor, vars: torch.Tensor) -> torch.Tensor:
    """Standardize descriptor targets using precomputed means and variances."""
    return (tensor - means) / torch.sqrt(vars + 1e-8)


class WinsorizeStdevN(nn.Module):
    """Clamp standardized descriptor targets to [-n, n]."""

    def __init__(self, n: float) -> None:
        super().__init__()
        self.n = n

    def forward(self, batch: torch.Tensor):
        return torch.clamp(batch, min=-self.n, max=self.n)

    def extra_repr(self) -> str:
        return f"n={self.n}"


class MaskedDescriptorsMPNN(MPNN):
    """ChemProp-compatible MPNN for masked Mordred descriptor pretraining."""

    def __init__(
        self,
        message_passing: MessagePassing,
        agg: Aggregation,
        predictor: Predictor,
        metrics: Iterable[ChempropMetric],
        masking_ratio: float,
        feature_means: torch.Tensor,
        feature_vars: torch.Tensor,
        winsorization_factor: int = 6,
    ):
        super().__init__(message_passing, agg, predictor, False, metrics)
        self.masking_ratio = masking_ratio
        self.register_buffer("feature_means", feature_means)
        self.register_buffer("feature_vars", feature_vars)
        self.winsorization = WinsorizeStdevN(winsorization_factor)

    def validation_step(self, batch, batch_idx=0):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        return super().validation_step(
            (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask), batch_idx
        )

    def test_step(self, batch, batch_idx=0):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        return super().test_step(
            (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask), batch_idx
        )

    def training_step(self, batch, batch_idx):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        mask = (torch.rand_like(targets) < self.masking_ratio).bool()
        Z = self.fingerprint(bmg, V_d, X_d)
        preds = self.predictor.train_step(Z)
        return self.criterion(preds, targets, mask, weights, lt_mask, gt_mask)


def load_chemeleon_model(model_path: str, map_location="cpu", weights_only=False):
    """Load a ChemProp-format MaskedDescriptorsMPNN checkpoint."""
    model = torch.load(model_path, map_location=map_location, weights_only=weights_only)

    if not isinstance(model, MaskedDescriptorsMPNN):
        raise TypeError(f"Unexpected model type: {type(model)}; expected MaskedDescriptorsMPNN")

    return model


def get_model_info(model: MaskedDescriptorsMPNN) -> dict:
    """Return a summary dictionary of key model configuration fields."""
    return {
        "model_type": type(model).__name__,
        "hidden_size": model.message_passing.output_dim,
        "n_descriptors": model.feature_means.shape[0],
        "masking_ratio": model.masking_ratio,
        "winsorization_factor": model.winsorization.n,
        "message_passing_type": type(model.message_passing).__name__,
        "aggregation_type": type(model.agg).__name__,
        "predictor_type": type(model.predictor).__name__,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) < 2:
        print("Usage: python model/utils/chemeleon_model_loader.py <model_path>")
        sys.exit(1)

    model_path = Path(sys.argv[1])
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}")
        sys.exit(1)

    model = load_chemeleon_model(str(model_path))
    for key, value in get_model_info(model).items():
        print(f"  {key}: {value}")
