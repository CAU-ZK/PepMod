#!/usr/bin/env python3
"""Shared preprocessing for the publication screening workflow."""

from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from residue_roles import annotate_frame


RDLogger.DisableLog("rdApp.*")

THRESHOLD_PROTOCOL = json.loads(
    (Path(__file__).resolve().parent / "threshold_protocol.json").read_text(encoding="utf-8")
)
ACTIVE_SEED_THRESHOLDS = {
    int(seed): float(value)
    for seed, value in THRESHOLD_PROTOCOL["general_domain"][
        "seed_probability_thresholds"
    ].items()
}
SHORT_DOMAIN_MIN_LENGTH = int(
    THRESHOLD_PROTOCOL["short_domain"]["minimum_residue_length"]
)
SHORT_DOMAIN_MAX_LENGTH = int(
    THRESHOLD_PROTOCOL["short_domain"]["maximum_residue_length"]
)
SHORT_DOMAIN_LOGIT_THRESHOLD = float(
    THRESHOLD_PROTOCOL["short_domain"]["logit_threshold"]
)
MIN_POSITIVE_VOTES = int(THRESHOLD_PROTOCOL["minimum_positive_votes"])
SEED_PROBABILITY_COLUMNS = [
    f"chemesm_prob_seed_{seed}" for seed in ACTIVE_SEED_THRESHOLDS
]
SEED_LOGIT_COLUMNS = [
    f"chemesm_logit_seed_{seed}" for seed in ACTIVE_SEED_THRESHOLDS
]
ENSEMBLE_SUMMARY_COLUMNS = [
    "ensemble_probability_mean",
    "ensemble_probability_std",
    "ensemble_prediction_label",
    "chemesm_probability_mean",
    "chemesm_probability_std",
    "chemesm_threshold_mean",
    "chemesm_prediction_label",
    "chemesm_prediction_rank",
    "chemesm_probability_mean",
    "chemesm_probability_std",
    "chemesm_positive_votes",
    "chemesm_5of5_label",
]


def clean(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def success_mask(values: pd.Series) -> pd.Series:
    return values.map(
        lambda value: value if isinstance(value, bool)
        else str(value).strip().lower() == "true"
    )


def canonical_isomeric_smiles(value: object) -> str:
    molecule = Chem.MolFromSmiles(clean(value))
    if molecule is None:
        return ""
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def standardize_prediction_columns(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [
        column
        for column in (*SEED_PROBABILITY_COLUMNS, *SEED_LOGIT_COLUMNS)
        if column not in frame
    ]
    if missing:
        raise ValueError(f"Missing seed prediction columns: {', '.join(missing)}")
    return frame.drop(columns=ENSEMBLE_SUMMARY_COLUMNS, errors="ignore").copy()


def add_seed_vote_consensus(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    short_domain = out["residue_length"].between(
        SHORT_DOMAIN_MIN_LENGTH, SHORT_DOMAIN_MAX_LENGTH
    )
    general_domain = out["residue_length"].ge(SHORT_DOMAIN_MAX_LENGTH + 1)
    vote_columns = []
    for seed, threshold in ACTIVE_SEED_THRESHOLDS.items():
        probability_column = f"chemesm_prob_seed_{seed}"
        logit_column = f"chemesm_logit_seed_{seed}"
        vote_column = f"chemesm_vote_seed_{seed}"
        out[vote_column] = (
            (short_domain & out[logit_column].ge(SHORT_DOMAIN_LOGIT_THRESHOLD))
            | (general_domain & out[probability_column].ge(threshold))
        ).astype(int)
        vote_columns.append(vote_column)
    out["chemesm_gate_domain"] = pd.Series(
        np.select(
            [short_domain, general_domain],
            ["4-10aa_short_logit", "11aa_plus_seed_probability"],
            default="outside_screening_length_domain",
        ),
        index=out.index,
    )
    out["chemesm_positive_vote_count"] = out[vote_columns].sum(axis=1)
    out["chemesm_vote_consensus_label"] = (
        out["chemesm_positive_vote_count"].ge(MIN_POSITIVE_VOTES).astype(int)
    )
    return out


def add_sequence_properties(frame: pd.DataFrame) -> pd.DataFrame:
    out = annotate_frame(standardize_prediction_columns(frame))
    out["canonical_isomeric_smiles"] = out["smiles"].map(canonical_isomeric_smiles)
    return out


def stage1_model_hard_filter(frame: pd.DataFrame) -> pd.DataFrame:
    voted = add_seed_vote_consensus(frame)
    selected = voted[
        success_mask(voted["success"])
        & voted["canonical_isomeric_smiles"].ne("")
        & voted["chemesm_vote_consensus_label"].eq(1)
        & voted["residue_length"].le(6)
    ].copy()
    return selected


def deduplicate_structures(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["canonical_isomeric_smiles", "family_id", "final_sequence"], kind="stable"
    ).drop_duplicates("canonical_isomeric_smiles", keep="first").reset_index(drop=True)


def stage1_unanimous_structure_unique_filter(frame: pd.DataFrame) -> pd.DataFrame:
    return deduplicate_structures(stage1_model_hard_filter(frame))


def stage2_mechanism_physicochemical_window(stage1: pd.DataFrame) -> pd.DataFrame:
    excessive = stage1["net_charge"].eq(2) & (
        stage1["aromatic_ring_count"].ge(3)
        | stage1["large_hydrophobic_anchor_count"].ge(3)
        | stage1["lipid_chain_length"].ge(12)
    )
    return stage1[
        stage1["net_charge"].between(2, 4)
        & stage1["cationic_count"].ge(2)
        & stage1["aromatic_ring_count"].le(3)
        & stage1["large_hydrophobic_anchor_count"].le(3)
        & stage1["max_consecutive_hydrophobic"].le(2)
        & ~excessive
    ].copy()


def stage2_filter_audit(stage1: pd.DataFrame) -> pd.DataFrame:
    current = pd.Series(True, index=stage1.index)
    rules = [
        ("cationic_binding", stage1["net_charge"].between(2, 4) & stage1["cationic_count"].ge(2)),
        ("aromatic_ring_cap", stage1["aromatic_ring_count"].le(3)),
        ("large_anchor_cap", stage1["large_hydrophobic_anchor_count"].le(3)),
        ("consecutive_hydrophobic_cap", stage1["max_consecutive_hydrophobic"].le(2)),
        ("low_charge_hydrophobic_balance", ~(stage1["net_charge"].eq(2) & (
            stage1["aromatic_ring_count"].ge(3)
            | stage1["large_hydrophobic_anchor_count"].ge(3)
            | stage1["lipid_chain_length"].ge(12)
        ))),
    ]
    rows = []
    for name, mask in rules:
        before = int(current.sum())
        current &= mask
        rows.append({"rule": name, "before": before, "after": int(current.sum()),
                     "removed": before - int(current.sum())})
    return pd.DataFrame(rows)
