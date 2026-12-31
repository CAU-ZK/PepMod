#!/usr/bin/env python3
"""Select a family-balanced first-round experimental coverage panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from residue_roles import ROLE_TABLE_VERSION, RESIDUES, annotate_frame, sequence_tokens
from screening_core import (
    ACTIVE_SEED_THRESHOLDS,
    MIN_POSITIVE_VOTES,
    SEED_LOGIT_COLUMNS,
    SEED_PROBABILITY_COLUMNS,
    SHORT_DOMAIN_LOGIT_THRESHOLD,
    SHORT_DOMAIN_MAX_LENGTH,
    canonical_isomeric_smiles,
    deduplicate_structures,
    stage1_model_hard_filter,
    stage2_filter_audit,
    stage2_mechanism_physicochemical_window,
    standardize_prediction_columns,
)


RDLogger.DisableLog("rdApp.*")

FAMILY_ORDER = ("famp", "bap", "crp", "aasp")
SEQUENCE_WEIGHT = 0.50
CHEMICAL_WEIGHT = 0.50
DEFAULT_WITHIN_STRATUM_RADIUS = 0.35
VOTE_COLUMNS = [f"chemesm_vote_seed_{seed}" for seed in ACTIVE_SEED_THRESHOLDS]
ATOM_PAIR_GENERATOR = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
INPUT_COLUMNS = [
    "success",
    "family_id",
    "family_label",
    "final_sequence",
    "smiles",
    "n_terminal_mod",
    "c_terminal_mod",
    "ncaa_count",
    *SEED_PROBABILITY_COLUMNS,
    *SEED_LOGIT_COLUMNS,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument(
        "--within-stratum-radius",
        type=float,
        default=DEFAULT_WITHIN_STRATUM_RADIUS,
    )
    return parser.parse_args()


def analysis_tokens(row: pd.Series) -> tuple[str, ...]:
    return (
        "FREE_N" if pd.isna(row["n_terminal_mod"]) else str(row["n_terminal_mod"]).upper(),
        *sequence_tokens(row["final_sequence"]),
        "FREE_C" if pd.isna(row["c_terminal_mod"]) else str(row["c_terminal_mod"]).upper(),
    )


def atom_pair_fingerprint(smiles: str):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid canonical SMILES: {smiles}")
    return ATOM_PAIR_GENERATOR.GetFingerprint(molecule)


def mixed_distance_matrix(candidates: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    ranked = candidates.sort_values(
        ["canonical_isomeric_smiles", "final_sequence"], kind="stable"
    ).reset_index(drop=True)
    tokens = [analysis_tokens(row) for _, row in ranked.iterrows()]
    fingerprints = ranked["canonical_isomeric_smiles"].map(atom_pair_fingerprint).tolist()
    matrix = np.zeros((len(ranked), len(ranked)), dtype=np.float32)

    for index in range(1, len(ranked)):
        chemical_similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprints[index], fingerprints[:index]
        )
        for other_index, chemical_similarity in enumerate(chemical_similarities):
            sequence_distance = Levenshtein.distance(
                tokens[index], tokens[other_index]
            ) / max(len(tokens[index]), len(tokens[other_index]))
            chemical_distance = 1.0 - float(chemical_similarity)
            distance = (
                SEQUENCE_WEIGHT * sequence_distance
                + CHEMICAL_WEIGHT * chemical_distance
            )
            matrix[index, other_index] = distance
            matrix[other_index, index] = distance
    return ranked, matrix


def building_block_type_count(sequence: object) -> int:
    """Count distinct residue identities; terminal modifications are excluded."""
    return len(set(sequence_tokens(sequence)))


def halogenated_aromatic_anchor_count(sequence: object) -> int:
    text = str(sequence).upper()
    return sum(
        text.count(token)
        for token in ("<4-CL-PHE>", "<4-F-PHE>", "<4-CF3-PHE>")
    )


def protease_stability_features(sequence: object) -> dict[str, int]:
    tokens = sequence_tokens(sequence)
    natural_established = 0
    natural_established_trypsin = 0
    natural_established_chymotrypsin = 0
    modified_or_d = 0
    total_internal = 0
    for index, token in enumerate(tokens[:-1]):
        if tokens[index + 1] == "P":
            continue
        residue = RESIDUES[token.upper()]
        compatibilities = (
            residue["trypsin_p1_compatibility"],
            residue["chymotrypsin_p1_compatibility"],
        )
        if not any(value in ("established", "possible") for value in compatibilities):
            continue
        total_internal += 1
        is_modified_or_d = token.startswith("<") or bool(residue["d_residue"])
        if is_modified_or_d:
            modified_or_d += 1
        if "established" in compatibilities and not is_modified_or_d:
            natural_established += 1
            if residue["trypsin_p1_compatibility"] == "established":
                natural_established_trypsin += 1
            if residue["chymotrypsin_p1_compatibility"] == "established":
                natural_established_chymotrypsin += 1
    return {
        "natural_established_p1_count": natural_established,
        "natural_established_trypsin_p1_count": natural_established_trypsin,
        "natural_established_chymotrypsin_p1_count": natural_established_chymotrypsin,
        "modified_or_d_p1_count": modified_or_d,
        "total_internal_p1_count": total_internal,
        "excess_internal_p1_count": max(total_internal - 1, 0),
    }


def internal_endoprotease_site_protection_gate(
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain peptides without an internal natural established P1 site.

    The rule applies only to residues with a downstream peptide bond. D residues
    and noncanonical residues are retained because they are not natural L-residue
    P1 sites under the shared residue-role table.
    """
    audited = candidates.copy()
    features = audited["final_sequence"].map(protease_stability_features).apply(pd.Series)
    audited = pd.concat([audited, features], axis=1)
    audited["passes_internal_endoprotease_site_protection"] = audited[
        "natural_established_p1_count"
    ].eq(0)
    return (
        audited.loc[audited["passes_internal_endoprotease_site_protection"]].copy(),
        audited,
    )


def representative_feature_frame(ranked: pd.DataFrame, member_indices: list[int]) -> pd.DataFrame:
    features = pd.DataFrame(
        {
            "index": member_indices,
            "final_sequence": ranked.loc[member_indices, "final_sequence"].tolist(),
        }
    )
    stability = features["final_sequence"].map(protease_stability_features).apply(pd.Series)
    features = pd.concat([features, stability], axis=1)
    features["halogenated_aromatic_anchor_count"] = features["final_sequence"].map(
        halogenated_aromatic_anchor_count
    )
    features["building_block_type_count"] = features["final_sequence"].map(
        building_block_type_count
    )
    return features


def sort_representative_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    return candidates.sort_values(
        [
            "building_block_type_count",
            "mean_distance",
            "canonical_isomeric_smiles",
            "final_sequence",
        ],
        ascending=[True, True, True, True],
        kind="stable",
    )


def largest_subcluster_simple_representative(
    candidates: pd.DataFrame,
    family_id: str,
    stratum_id: str,
    radius: float,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    ranked, distances = mixed_distance_matrix(candidates)
    condensed = [
        float(distances[index, other_index])
        for index in range(1, len(ranked))
        for other_index in range(index)
    ]
    clusters = Butina.ClusterData(
        condensed,
        len(ranked),
        radius,
        isDistData=True,
        reordering=True,
    )

    cluster_records = []
    candidate_records = []
    for members in clusters:
        member_indices = sorted(int(index) for index in members)
        member_distances = distances[np.ix_(member_indices, member_indices)]
        mean_distances = member_distances.mean(axis=1)
        medoid_candidates = pd.DataFrame(
            {
                "index": member_indices,
                "mean_distance": mean_distances,
                "canonical_isomeric_smiles": ranked.loc[
                    member_indices, "canonical_isomeric_smiles"
                ].tolist(),
                "final_sequence": ranked.loc[member_indices, "final_sequence"].tolist(),
            }
        ).sort_values(
            ["mean_distance", "canonical_isomeric_smiles", "final_sequence"],
            kind="stable",
        )
        medoid_index = int(medoid_candidates.iloc[0]["index"])
        representative_features = representative_feature_frame(ranked, member_indices)
        representative_candidates = medoid_candidates.merge(
            representative_features.drop(columns="final_sequence"),
            on="index",
            how="left",
        )
        representative_candidates = sort_representative_candidates(
            representative_candidates
        ).reset_index(drop=True)
        representative_index = int(representative_candidates.iloc[0]["index"])
        cluster_records.append(
            {
                "member_indices": member_indices,
                "subcluster_size": len(member_indices),
                "medoid_index": medoid_index,
                "medoid_mean_distance": float(medoid_candidates.iloc[0]["mean_distance"]),
                "medoid_canonical_isomeric_smiles": ranked.loc[
                    medoid_index, "canonical_isomeric_smiles"
                ],
                "medoid_final_sequence": ranked.loc[medoid_index, "final_sequence"],
                "representative_index": representative_index,
                "representative_building_block_type_count": int(
                    representative_candidates.iloc[0]["building_block_type_count"]
                ),
                "representative_natural_established_p1_count": int(
                    representative_candidates.iloc[0]["natural_established_p1_count"]
                ),
                "representative_natural_established_trypsin_p1_count": int(
                    representative_candidates.iloc[0][
                        "natural_established_trypsin_p1_count"
                    ]
                ),
                "representative_natural_established_chymotrypsin_p1_count": int(
                    representative_candidates.iloc[0][
                        "natural_established_chymotrypsin_p1_count"
                    ]
                ),
                "representative_modified_or_d_p1_count": int(
                    representative_candidates.iloc[0]["modified_or_d_p1_count"]
                ),
                "representative_total_internal_p1_count": int(
                    representative_candidates.iloc[0]["total_internal_p1_count"]
                ),
                "representative_excess_internal_p1_count": int(
                    representative_candidates.iloc[0]["excess_internal_p1_count"]
                ),
                "representative_halogenated_aromatic_anchor_count": int(
                    representative_candidates.iloc[0]["halogenated_aromatic_anchor_count"]
                ),
                "representative_mean_distance": float(
                    representative_candidates.iloc[0]["mean_distance"]
                ),
                "representative_canonical_isomeric_smiles": ranked.loc[
                    representative_index, "canonical_isomeric_smiles"
                ],
                "representative_final_sequence": ranked.loc[
                    representative_index, "final_sequence"
                ],
            }
        )
        for member_index, mean_distance in zip(member_indices, mean_distances):
            candidate_records.append(
                {
                    "candidate_index": member_index,
                    "mean_distance_within_subcluster": float(mean_distance),
                    "medoid_index": medoid_index,
                }
            )

    cluster_summary = pd.DataFrame(cluster_records).sort_values(
        [
            "subcluster_size",
            "medoid_mean_distance",
            "medoid_canonical_isomeric_smiles",
            "medoid_final_sequence",
        ],
        ascending=[False, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    cluster_summary["subcluster_rank"] = range(1, len(cluster_summary) + 1)
    cluster_summary["subcluster_id"] = cluster_summary["subcluster_rank"].map(
        lambda rank: f"{family_id}_{stratum_id}_S{rank:03d}"
    )
    cluster_summary["selected_subcluster"] = cluster_summary["subcluster_rank"].eq(1)

    cluster_lookup = {}
    for row in cluster_summary.itertuples(index=False):
        for member_index in row.member_indices:
            cluster_lookup[int(member_index)] = row
    candidate_lookup = {int(row["candidate_index"]): row for row in candidate_records}
    representative_rank_lookup = {}
    for cluster in cluster_records:
        member_indices = cluster["member_indices"]
        member_ranking = pd.DataFrame(
            {
                "index": member_indices,
                "mean_distance": [
                    candidate_lookup[index]["mean_distance_within_subcluster"]
                    for index in member_indices
                ],
                "canonical_isomeric_smiles": ranked.loc[
                    member_indices, "canonical_isomeric_smiles"
                ].tolist(),
                "final_sequence": ranked.loc[member_indices, "final_sequence"].tolist(),
            }
        )
        member_features = representative_feature_frame(ranked, member_indices)
        member_ranking = member_ranking.merge(
            member_features.drop(columns="final_sequence"),
            on="index",
            how="left",
        )
        member_ranking = sort_representative_candidates(member_ranking)
        for rank, member_index in enumerate(member_ranking["index"], 1):
            representative_rank_lookup[int(member_index)] = rank
    audit_rows = []
    for candidate_index, candidate in ranked.iterrows():
        cluster = cluster_lookup[candidate_index]
        candidate_metrics = candidate_lookup[candidate_index]
        record = candidate.to_dict()
        record.update(
            {
                "subcluster_id": cluster.subcluster_id,
                "subcluster_rank": int(cluster.subcluster_rank),
                "subcluster_size": int(cluster.subcluster_size),
                "mean_distance_within_subcluster": candidate_metrics[
                    "mean_distance_within_subcluster"
                ],
                "building_block_type_count": building_block_type_count(
                    candidate["final_sequence"]
                ),
                **protease_stability_features(candidate["final_sequence"]),
                "halogenated_aromatic_anchor_count": halogenated_aromatic_anchor_count(
                    candidate["final_sequence"]
                ),
                "representative_rank_within_subcluster": representative_rank_lookup[
                    candidate_index
                ],
                "selected_subcluster": bool(cluster.selected_subcluster),
                "is_subcluster_medoid": candidate_index == int(cluster.medoid_index),
            }
        )
        audit_rows.append(record)

    selected_cluster = cluster_summary.iloc[0]
    winner = ranked.loc[int(selected_cluster["representative_index"])]
    audit = pd.DataFrame(audit_rows)
    audit["selected_panel_candidate"] = (
        audit["selected_subcluster"]
        & audit["representative_rank_within_subcluster"].eq(1)
    )
    return winner, audit, cluster_summary.drop(columns="member_indices")


def selection_strata(family: pd.DataFrame, family_id: str) -> tuple[pd.DataFrame, str]:
    """Return the three family-internal topology strata used for coverage.

    FAMP uses pre-specified C8, C10, and C12 lipid-chain coverage. The other
    families use their three most supported pharmacophore topologies.
    Redundancy reduction and representative selection are shared downstream.
    """
    if family_id == "famp":
        records = []
        for rank, lipid_length in enumerate((8, 10, 12), 1):
            support = int(family["lipid_chain_length"].eq(lipid_length).sum())
            if support == 0:
                raise ValueError(f"FAMP has no retained C{lipid_length} candidate")
            records.append(
                {
                    "stratum_rank": rank,
                    "stratum_label": f"C{lipid_length}",
                    "stratum_support": support,
                    "selection_axis": "lipid_chain_length_coverage",
                    "lipid_chain_length": lipid_length,
                }
            )
        return pd.DataFrame(records), "lipid_chain_length_coverage"

    strata = (
        family.groupby("pharmacophore_topology", as_index=False)
        .size()
        .rename(columns={"size": "stratum_support", "pharmacophore_topology": "stratum_label"})
        .sort_values(
            ["stratum_support", "stratum_label"],
            ascending=[False, True],
            kind="stable",
        )
        .head(3)
        .reset_index(drop=True)
    )
    strata["stratum_rank"] = range(1, len(strata) + 1)
    strata["selection_axis"] = "pharmacophore_topology_coverage"
    return strata[["stratum_rank", "stratum_label", "stratum_support", "selection_axis"]], "pharmacophore_topology_coverage"


def select_panel(
    stage2: pd.DataFrame,
    within_stratum_radius: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel_rows = []
    support_rows = []
    coverage_rows = []
    subcluster_audits = []
    subcluster_summaries = []

    for family_id in FAMILY_ORDER:
        family = stage2[stage2["family_id"].eq(family_id)].copy()
        strata, selection_axis = selection_strata(family, family_id)
        selected_support = int(strata["stratum_support"].sum())
        coverage = selected_support / len(family)
        strata["family_id"] = family_id
        strata["selected_for_panel"] = True
        strata["family_candidate_count"] = len(family)
        strata["strata_support_total"] = selected_support
        strata["strata_coverage_fraction"] = coverage
        support_rows.append(strata)
        coverage_rows.append(
            {
                "family_id": family_id,
                "family_candidate_count": len(family),
                "selection_axis": selection_axis,
                "selected_stratum_count": len(strata),
                "strata_support_total": selected_support,
                "strata_coverage_fraction": coverage,
                "strata_coverage_percent": 100.0 * coverage,
            }
        )

        for stratum in strata.itertuples(index=False):
            if family_id == "famp":
                stratum_candidates = family[
                    family["lipid_chain_length"].eq(stratum.lipid_chain_length)
                ].copy()
                stratum_id = stratum.stratum_label
            else:
                stratum_candidates = family[
                    family["pharmacophore_topology"].eq(stratum.stratum_label)
                ].copy()
                stratum_id = f"T{stratum.stratum_rank:02d}"
            winner, audit, cluster_summary = largest_subcluster_simple_representative(
                stratum_candidates,
                family_id,
                stratum_id,
                within_stratum_radius,
            )
            audit["family_id"] = family_id
            audit["selection_axis"] = selection_axis
            audit["stratum_rank"] = int(stratum.stratum_rank)
            audit["stratum_label"] = stratum.stratum_label
            audit["stratum_support"] = int(stratum.stratum_support)
            audit["within_stratum_radius"] = within_stratum_radius
            subcluster_audits.append(audit)
            cluster_summary["family_id"] = family_id
            cluster_summary["selection_axis"] = selection_axis
            cluster_summary["stratum_rank"] = int(stratum.stratum_rank)
            cluster_summary["stratum_label"] = stratum.stratum_label
            cluster_summary["stratum_support"] = int(stratum.stratum_support)
            cluster_summary["within_stratum_radius"] = within_stratum_radius
            subcluster_summaries.append(cluster_summary)

            record = winner.to_dict()
            selected_cluster = cluster_summary.iloc[0]
            record["candidate_id"] = f"{family_id.upper()}-{stratum.stratum_rank:02d}"
            record["panel_slot"] = int(stratum.stratum_rank)
            record["selection_axis"] = selection_axis
            record["stratum_rank"] = int(stratum.stratum_rank)
            record["stratum_label"] = stratum.stratum_label
            record["stratum_support"] = int(stratum.stratum_support)
            record["subcluster_id"] = selected_cluster["subcluster_id"]
            record["subcluster_size"] = int(selected_cluster["subcluster_size"])
            record["within_stratum_radius"] = within_stratum_radius
            record["mean_distance_within_subcluster"] = float(
                selected_cluster["representative_mean_distance"]
            )
            record["building_block_type_count"] = int(
                selected_cluster["representative_building_block_type_count"]
            )
            record["natural_established_p1_count"] = int(
                selected_cluster["representative_natural_established_p1_count"]
            )
            record["natural_established_trypsin_p1_count"] = int(
                selected_cluster["representative_natural_established_trypsin_p1_count"]
            )
            record["natural_established_chymotrypsin_p1_count"] = int(
                selected_cluster[
                    "representative_natural_established_chymotrypsin_p1_count"
                ]
            )
            record["modified_or_d_p1_count"] = int(
                selected_cluster["representative_modified_or_d_p1_count"]
            )
            record["total_internal_p1_count"] = int(
                selected_cluster["representative_total_internal_p1_count"]
            )
            record["excess_internal_p1_count"] = int(
                selected_cluster["representative_excess_internal_p1_count"]
            )
            record["halogenated_aromatic_anchor_count"] = int(
                selected_cluster["representative_halogenated_aromatic_anchor_count"]
            )
            record["selection_rule"] = (
                f"{selection_axis}_stratification_then_largest_subcluster_"
                "building_block_simplicity_then_mixed_distance_representative"
            )
            panel_rows.append(record)

    return (
        pd.DataFrame(panel_rows),
        pd.concat(support_rows, ignore_index=True),
        pd.DataFrame(coverage_rows),
        pd.concat(subcluster_audits, ignore_index=True),
        pd.concat(subcluster_summaries, ignore_index=True),
    )


def read_prediction_input(path: Path) -> pd.DataFrame:
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = [column for column in INPUT_COLUMNS if column not in available]
    if missing:
        raise ValueError(f"Missing screening input columns: {', '.join(missing)}")
    return pd.read_csv(path, usecols=INPUT_COLUMNS, low_memory=False)


def cross_family_duplicate_audit(stage1_model: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for canonical_smiles, group in stage1_model.groupby(
        "canonical_isomeric_smiles", sort=True
    ):
        families = sorted(group["family_id"].astype(str).unique())
        if len(families) > 1:
            rows.append(
                {
                    "canonical_isomeric_smiles": canonical_smiles,
                    "source_family_count": len(families),
                    "source_families": ";".join(families),
                    "source_record_count": len(group),
                    "resolution": "excluded_from_family_stratification",
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "canonical_isomeric_smiles",
            "source_family_count",
            "source_families",
            "source_record_count",
            "resolution",
        ],
    )


def prepare_stage1(annotated: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stage1_model = stage1_model_hard_filter(annotated)
    cross_family_duplicates = cross_family_duplicate_audit(stage1_model)
    ambiguous_structures = set(cross_family_duplicates["canonical_isomeric_smiles"])
    stage1 = deduplicate_structures(
        stage1_model[
            ~stage1_model["canonical_isomeric_smiles"].isin(ambiguous_structures)
        ]
    )
    return stage1, cross_family_duplicates


def run_screening(
    predictions: Path,
    outdir: Path,
    within_stratum_radius: float = DEFAULT_WITHIN_STRATUM_RADIUS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)

    raw = read_prediction_input(predictions)
    annotated = annotate_frame(standardize_prediction_columns(raw))
    annotated["canonical_isomeric_smiles"] = annotated["smiles"].map(
        canonical_isomeric_smiles
    )
    stage1, cross_family_duplicates = prepare_stage1(annotated)
    stage2_physicochemical = stage2_mechanism_physicochemical_window(stage1)
    stage2, protease_site_audit = internal_endoprotease_site_protection_gate(
        stage2_physicochemical
    )
    (
        panel,
        topology_support,
        topology_coverage,
        subcluster_audit,
        subcluster_summary,
    ) = select_panel(stage2, within_stratum_radius)

    stage2_filter_audit(stage1).to_csv(
        outdir / "stage2_filter_audit.csv", index=False
    )
    cross_family_duplicates.to_csv(
        outdir / "cross_family_structure_duplicate_audit.csv", index=False
    )
    protease_site_audit.to_csv(
        outdir / "internal_endoprotease_site_protection_audit.csv", index=False
    )
    topology_support.to_csv(outdir / "stratification_support_audit.csv", index=False)
    topology_coverage.to_csv(outdir / "family_stratification_coverage.csv", index=False)
    subcluster_summary.to_csv(outdir / "within_stratum_subcluster_summary.csv", index=False)
    eligible_columns = [
        "family_id",
        "final_sequence",
        "smiles",
        "canonical_isomeric_smiles",
        "n_terminal_mod",
        "c_terminal_mod",
        *SEED_PROBABILITY_COLUMNS,
        *SEED_LOGIT_COLUMNS,
        *VOTE_COLUMNS,
        "chemesm_positive_vote_count",
        "chemesm_vote_consensus_label",
        "chemesm_gate_domain",
        "residue_length",
        "ncaa_count",
        "d_residue_count",
        "net_charge",
        "cationic_count",
        "charge_density",
        "aromatic_ring_count",
        "large_hydrophobic_anchor_count",
        "max_consecutive_hydrophobic",
        "lipid_chain_length",
        "pharmacophore_topology",
        "natural_established_p1_count",
        "natural_established_trypsin_p1_count",
        "natural_established_chymotrypsin_p1_count",
        "modified_or_d_p1_count",
        "total_internal_p1_count",
        "excess_internal_p1_count",
    ]
    stage2[eligible_columns].to_csv(outdir / "eligible_candidates.csv", index=False)
    subcluster_audit[
        eligible_columns
        + [
            "selection_axis",
            "stratum_rank",
            "stratum_label",
            "stratum_support",
            "subcluster_id",
            "subcluster_rank",
            "subcluster_size",
            "mean_distance_within_subcluster",
            "building_block_type_count",
            "halogenated_aromatic_anchor_count",
            "representative_rank_within_subcluster",
            "selected_subcluster",
            "is_subcluster_medoid",
            "selected_panel_candidate",
            "within_stratum_radius",
        ]
    ].to_csv(outdir / "within_stratum_subcluster_membership.csv", index=False)
    panel_columns = [
        "candidate_id",
        "family_id",
        "family_label",
        "final_sequence",
        "smiles",
        "canonical_isomeric_smiles",
        "n_terminal_mod",
        "c_terminal_mod",
        *SEED_PROBABILITY_COLUMNS,
        *SEED_LOGIT_COLUMNS,
        *VOTE_COLUMNS,
        "chemesm_positive_vote_count",
        "chemesm_vote_consensus_label",
        "chemesm_gate_domain",
        "residue_length",
        "ncaa_count",
        "d_residue_count",
        "net_charge",
        "cationic_count",
        "charge_density",
        "aromatic_residue_count",
        "aromatic_ring_count",
        "large_hydrophobic_anchor_count",
        "conformational_constraint_count",
        "max_consecutive_hydrophobic",
        "lipid_chain_length",
        "pharmacophore_topology",
        "selection_axis",
        "stratum_rank",
        "stratum_label",
        "stratum_support",
        "subcluster_id",
        "subcluster_size",
        "within_stratum_radius",
        "mean_distance_within_subcluster",
        "building_block_type_count",
        "natural_established_p1_count",
        "natural_established_trypsin_p1_count",
        "natural_established_chymotrypsin_p1_count",
        "modified_or_d_p1_count",
        "total_internal_p1_count",
        "excess_internal_p1_count",
        "halogenated_aromatic_anchor_count",
        "selection_rule",
        "residue_role_table_version",
    ]
    panel[
        panel_columns
    ].to_csv(outdir / "candidate_panel_12.csv", index=False)

    counts = pd.DataFrame(
        [
            {"stage": "input_predictions", "count": len(raw)},
            {
                "stage": "unanimous_model_length_structure_unique",
                "count": len(stage1),
            },
            {
                "stage": "stage2_mechanism_physicochemical_window",
                "count": len(stage2_physicochemical),
            },
            {
                "stage": "internal_endoprotease_site_protection",
                "count": len(stage2),
            },
            {"stage": "experimental_panel", "count": len(panel)},
        ]
    )
    counts.to_csv(outdir / "screening_stage_counts.csv", index=False)

    protocol = {
        "workflow": "family_axis_stratified_within_group_deduplication",
        "screening_gate_version": "length_domain_unanimous_5of5_endoprotease_p1_protected_family_axis_butina",
        "predictions_file": predictions.name,
        "input_prediction_count": len(raw),
        "residue_role_table_version": ROLE_TABLE_VERSION,
        "residue_length_definition": "amino_acid_residues_only",
        "aromatic_burden_definition": "sum_of_aromatic_rings",
        "model_prediction_source": "precomputed frozen five-seed prediction table",
        "model_gate": "length_domain_unanimous_vote",
        "minimum_positive_votes": MIN_POSITIVE_VOTES,
        "short_domain_definition": f"4-{SHORT_DOMAIN_MAX_LENGTH} amino-acid residues",
        "short_domain_vote_rule": (
            "each of five seed logits must be at least "
            f"{SHORT_DOMAIN_LOGIT_THRESHOLD}"
        ),
        "long_domain_definition": f">={SHORT_DOMAIN_MAX_LENGTH + 1} amino-acid residues",
        "long_domain_vote_rule": "each seed probability must meet its validation threshold",
        "experimental_panel_length_limit": 6,
        "internal_endoprotease_site_protection": (
            "exclude candidates containing an internal natural L-Lys, L-Arg, L-Phe, "
            "L-Trp, or L-Tyr residue with established trypsin or chymotrypsin P1 "
            "compatibility; D and noncanonical residues are retained"
        ),
        "internal_endoprotease_site_protection_input_count": len(stage2_physicochemical),
        "internal_endoprotease_site_protection_retained_count": len(stage2),
        "seed_probability_thresholds": ACTIVE_SEED_THRESHOLDS,
        "seed_votes_exported": True,
        "family_stratification": {
            "famp": "pre-specified C8, C10, and C12 lipid-chain coverage",
            "bap": "three most supported family-internal pharmacophore topologies",
            "crp": "three most supported family-internal pharmacophore topologies",
            "aasp": "three most supported family-internal pharmacophore topologies",
        },
        "stratification_role": (
            "family-specific experimental coverage factor: lipid-chain length for "
            "FAMP and pharmacophore topology for BAP, CRP, and AASP; this is not a "
            "structural cluster"
        ),
        "cross_family_exact_structure_resolution": (
            "structures generated under more than one family label were excluded "
            "from family-stratified selection and reported separately"
        ),
        "cross_family_exact_structure_count": len(cross_family_duplicates),
        "within_stratum_deduplication": {
            "algorithm": "Butina fixed-radius clustering",
            "radius": within_stratum_radius,
            "distance": "0.5 normalized token Levenshtein plus 0.5 atom-pair Tanimoto distance",
            "atom_pair_fingerprint_bits": 2048,
            "representative": (
                "observed candidate from the largest subcluster with the fewest "
                "distinct residue building-block types"
            ),
            "subcluster_tie_breaker": "mean mixed distance, canonical structure, and sequence",
            "representative_tie_breaker": "mean mixed distance, canonical structure, then sequence",
            "building_block_count_definition": (
                "distinct residue identities with stereochemistry and substitution "
                "retained; terminal modifications excluded"
            ),
        },
    }
    (outdir / "screening_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return counts, panel


def main() -> int:
    args = parse_args()
    counts, panel = run_screening(
        args.predictions,
        args.outdir,
        args.within_stratum_radius,
    )
    print(counts.to_string(index=False))
    print(panel[["candidate_id", "final_sequence", "pharmacophore_topology"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
