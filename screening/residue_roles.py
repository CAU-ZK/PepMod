"""Versioned residue-role annotations used by the formal screening workflow."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml


ROLE_TABLE_PATH = Path(__file__).with_name("residue_roles.yaml")
ROLE_TABLE = yaml.safe_load(ROLE_TABLE_PATH.read_text(encoding="utf-8"))
ROLE_TABLE_VERSION = str(ROLE_TABLE["version"])


def _expanded(section: str) -> dict[str, dict[str, object]]:
    defaults = ROLE_TABLE["defaults"]
    return {
        key.upper(): defaults | values
        for key, values in ROLE_TABLE[section].items()
    }


RESIDUES = _expanded("residues")
TERMINALS = _expanded("terminals")


def role_table_frame() -> pd.DataFrame:
    rows = []
    for token_type, entries in (("residue", RESIDUES), ("terminal", TERMINALS)):
        for token, properties in sorted(entries.items()):
            rows.append({"token": token, "token_type": token_type, **properties})
    return pd.DataFrame(rows)


def sequence_tokens(sequence: object) -> list[str]:
    text = str(sequence).upper()
    text = re.sub(r"^(?:AC|C\d+)-", "", text)
    text = re.sub(r"-(?:NH2|OH)$", "", text)
    return re.findall(r"<[^>]+>|[A-Z]", text)


def annotate_sequence(
    sequence: object,
    n_terminal_mod: object,
    c_terminal_mod: object,
) -> dict[str, object]:
    tokens = sequence_tokens(sequence)
    residues = [RESIDUES[token] for token in tokens]
    n_terminal_key = "FREE_N" if pd.isna(n_terminal_mod) else str(n_terminal_mod).upper()
    c_terminal_key = "FREE_C" if pd.isna(c_terminal_mod) else str(c_terminal_mod).upper()
    n_terminal = TERMINALS[n_terminal_key]
    c_terminal = TERMINALS[c_terminal_key]

    topology = [entry["role"] for entry in residues]
    if n_terminal["role"] == "LIP":
        topology.insert(0, "LIP")

    maximum_hydrophobic_run = current_hydrophobic_run = 0
    for entry in residues:
        current_hydrophobic_run = current_hydrophobic_run + 1 if entry["hydrophobic"] else 0
        maximum_hydrophobic_run = max(maximum_hydrophobic_run, current_hydrophobic_run)

    net_charge = sum(int(entry["formal_charge_at_pH7_4"]) for entry in residues)
    net_charge += int(n_terminal["formal_charge_at_pH7_4"])
    net_charge += int(c_terminal["formal_charge_at_pH7_4"])

    internal_residues = [
        (index, tokens[index], entry)
        for index, entry in enumerate(residues[:-1])
        if tokens[index + 1] != "P"
    ]

    def compatibility_sites(enzyme: str, level: str) -> list[str]:
        field = f"{enzyme}_p1_compatibility"
        return [
            f"{index + 1}:{token}"
            for index, token, entry in internal_residues
            if entry[field] == level
        ]

    trypsin_established_sites = compatibility_sites("trypsin", "established")
    trypsin_possible_sites = compatibility_sites("trypsin", "possible")
    chymotrypsin_established_sites = compatibility_sites("chymotrypsin", "established")
    chymotrypsin_possible_sites = compatibility_sites("chymotrypsin", "possible")
    established_site_count = len(trypsin_established_sites) + len(chymotrypsin_established_sites)
    possible_site_count = len(trypsin_possible_sites) + len(chymotrypsin_possible_sites)

    n_terminal_backbone_shielded = (
        n_terminal_key != "FREE_N"
        or bool(residues[0]["n_terminal_aminopeptidase_shielding"])
    )
    c_terminal_backbone_shielded = (
        c_terminal_key != "FREE_C"
        or bool(residues[-1]["c_terminal_carboxypeptidase_shielding"])
    )

    return {
        "residue_length": len(residues),
        "cationic_count": sum(
            entry["role"] == "CAT" and int(entry["formal_charge_at_pH7_4"]) > 0
            for entry in residues
        ),
        "net_charge": net_charge,
        "aromatic_residue_count": sum(int(entry["n_aromatic_rings"]) > 0 for entry in residues),
        "aromatic_ring_count": sum(int(entry["n_aromatic_rings"]) for entry in residues),
        "large_hydrophobic_anchor_count": sum(
            bool(entry["large_hydrophobic_anchor"]) for entry in residues
        ),
        "conformational_constraint_count": sum(
            bool(entry["conformationally_constrained"]) for entry in residues
        ),
        "max_consecutive_hydrophobic": maximum_hydrophobic_run,
        "d_residue_count": sum(bool(entry["d_residue"]) for entry in residues),
        "alpha_carbon_substituted_count": sum(
            bool(entry["alpha_carbon_substituted"]) for entry in residues
        ),
        "lipid_chain_length": int(n_terminal["lipid_chain_carbons"]),
        "n_terminal_role": n_terminal["role"],
        "c_terminal_role": c_terminal["role"],
        "pharmacophore_topology": "-".join(topology),
        "n_terminal_residue": tokens[0],
        "c_terminal_residue": tokens[-1],
        "n_terminal_backbone_shielded": n_terminal_backbone_shielded,
        "c_terminal_backbone_shielded": c_terminal_backbone_shielded,
        "internal_trypsin_established_sites": ";".join(trypsin_established_sites),
        "internal_trypsin_possible_sites": ";".join(trypsin_possible_sites),
        "internal_chymotrypsin_established_sites": ";".join(chymotrypsin_established_sites),
        "internal_chymotrypsin_possible_sites": ";".join(chymotrypsin_possible_sites),
        "internal_trypsin_established_site_count": len(trypsin_established_sites),
        "internal_trypsin_possible_site_count": len(trypsin_possible_sites),
        "internal_chymotrypsin_established_site_count": len(chymotrypsin_established_sites),
        "internal_chymotrypsin_possible_site_count": len(chymotrypsin_possible_sites),
        "internal_protease_established_site_count": established_site_count,
        "internal_protease_possible_site_count": possible_site_count,
        "potential_internal_protease_site_count": established_site_count + possible_site_count,
    }


def annotate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    annotations = out.apply(
        lambda row: annotate_sequence(
            row["final_sequence"], row["n_terminal_mod"], row["c_terminal_mod"]
        ),
        axis=1,
        result_type="expand",
    )
    out[annotations.columns] = annotations
    out["charge_density"] = out["net_charge"] / out["residue_length"]
    out["backbone_stabilized_residue_count"] = (
        out["d_residue_count"] + out["alpha_carbon_substituted_count"]
    )
    out["protease_liability_class"] = "no_annotated_internal_p1"
    out.loc[
        out["internal_protease_possible_site_count"].gt(0),
        "protease_liability_class",
    ] = "possible_internal_p1"
    out.loc[
        out["internal_protease_established_site_count"].gt(0),
        "protease_liability_class",
    ] = "established_internal_p1"
    out["residue_role_table_version"] = ROLE_TABLE_VERSION
    return out
