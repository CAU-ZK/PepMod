"""Shared Chem-ESM feature contract for training and prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ESM_FEATURE_DIM = 1280
DMPNN_FEATURE_DIM = 2048


def validate_feature_arrays(
    esm_features: np.ndarray,
    dmpnn_features: np.ndarray,
    n_rows: int,
    *,
    context: str,
) -> None:
    """Check row count, dimensionality and finiteness so bad features cannot silently enter the model."""
    expected = {
        "ESM": (esm_features, ESM_FEATURE_DIM),
        "DMPNN": (dmpnn_features, DMPNN_FEATURE_DIM),
    }
    for name, (features, dimension) in expected.items():
        if not isinstance(features, np.ndarray) or features.ndim != 2:
            raise ValueError(f"{context}: {name} features must be a 2-D numpy array")
        if features.shape != (n_rows, dimension):
            raise ValueError(
                f"{context}: {name} feature shape {features.shape} != "
                f"({n_rows}, {dimension})"
            )
        if not np.isfinite(features).all():
            raise ValueError(f"{context}: {name} features contain NaN or Inf")


def validate_sequence_lengths(
    frame: pd.DataFrame,
    sequence_col: str,
    split_sequence: Any,
    is_terminal_token: Any,
    *,
    context: str,
) -> None:
    """When residue_length is present, verify it matches the token residue count."""
    if sequence_col not in frame.columns:
        raise ValueError(f"{context}: missing sequence column {sequence_col}")
    if "residue_length" not in frame.columns:
        return

    expected = pd.to_numeric(frame["residue_length"], errors="coerce")
    if expected.isna().any():
        raise ValueError(f"{context}: residue_length contains missing/non-numeric values")

    observed = frame[sequence_col].astype(str).map(
        lambda value: sum(not is_terminal_token(token) for token in split_sequence(value))
    )
    mismatch = observed.ne(expected.astype(int))
    if mismatch.any():
        examples = frame.index[mismatch].tolist()[:5]
        raise ValueError(
            f"{context}: token residue length mismatch in {int(mismatch.sum())} rows; "
            f"examples={examples}"
        )
