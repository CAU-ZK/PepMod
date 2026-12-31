#!/usr/bin/env python3
"""Final Chem-ESM architecture: ESM anchor plus bounded chemical residual."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class WholePeptideChemicalResidualFusion(nn.Module):
    """Project the whole-peptide graph vector into a bounded ESM residual."""

    def __init__(
        self,
        dmpnn_dim: int = 2048,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        final_residual_init: float = 0.10,
        final_residual_max_scale: float = 0.5,
    ) -> None:
        super().__init__()
        cap = float(final_residual_max_scale)
        if cap <= 0:
            raise ValueError("final_residual_max_scale must be positive")
        self.final_residual_max_scale = cap

        init_scale = min(max(float(final_residual_init), 1e-4), cap * 0.95)
        ratio = min(max(init_scale / cap, 1e-4), 1.0 - 1e-4)
        init_bias = math.log(ratio / (1.0 - ratio))

        self.dmpnn_proj = nn.Sequential(
            nn.Linear(dmpnn_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.chem_delta_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.scale_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.scale_net[-1].weight)
        nn.init.constant_(self.scale_net[-1].bias, init_bias)

    def forward(
        self,
        protein_repr: torch.Tensor,
        dmpnn_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graph_repr = self.dmpnn_proj(dmpnn_features)
        zero_context = torch.zeros_like(graph_repr)
        chem_delta = self.chem_delta_net(torch.cat([zero_context, graph_repr], dim=-1))
        ratio = torch.sigmoid(self.scale_net(torch.cat([protein_repr, chem_delta], dim=-1)))
        scale = ratio * self.final_residual_max_scale
        return protein_repr + scale * chem_delta, chem_delta, scale


class ResidualClassifier(nn.Module):
    def __init__(self, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.out = nn.Linear(hidden_dim // 2, 1)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        x = fused + self.block1(fused)
        x = self.block2(x) + self.res2(x)
        return self.out(x)


class ChemEsmWholePeptideChemicalResidualModel(nn.Module):
    """Chem-ESM with chemistry enabled for canonical and modified peptides."""

    def __init__(
        self,
        esm_dim: int = 1280,
        dmpnn_dim: int = 2048,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        final_residual_init: float = 0.10,
        final_residual_max_scale: float = 0.5,
        use_chem_branch: bool = True,
    ) -> None:
        super().__init__()
        self.use_chem_branch = bool(use_chem_branch)
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ncaa_local_fusion = (
            WholePeptideChemicalResidualFusion(
                dmpnn_dim=dmpnn_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                final_residual_init=final_residual_init,
                final_residual_max_scale=final_residual_max_scale,
            )
            if self.use_chem_branch
            else None
        )
        self.classifier = ResidualClassifier(hidden_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        esm_features: torch.Tensor,
        dmpnn_features: torch.Tensor,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        esm_repr = self.esm_proj(esm_features)
        protein_repr = esm_repr
        if self.use_chem_branch:
            fused, chem_repr, residual_scale = self.ncaa_local_fusion(
                protein_repr, dmpnn_features
            )
        else:
            fused = protein_repr
            chem_repr = torch.zeros_like(protein_repr)
            residual_scale = torch.zeros_like(protein_repr[:, :1])

        logits = self.classifier(fused)
        output: dict[str, torch.Tensor | None] = {
            "logits": logits,
            "predictions": torch.sigmoid(logits),
            "fused_features": fused,
        }
        if return_aux:
            output.update(
                {
                    "esm_proj": esm_repr,
                    "protein_repr": protein_repr,
                    "chem_repr": chem_repr,
                    "final_residual_scale": residual_scale,
                }
            )
        return output
