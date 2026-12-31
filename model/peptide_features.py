#!/usr/bin/env python3
"""Structured parser and fixed token-derived descriptors for modified peptides."""

from __future__ import annotations

import re

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
POSITIVE_TOKENS = {
    "R",
    "K",
    "H",
    "ARG",
    "LYS",
    "HIS",
    "D-ARG",
    "D-LYS",
    "D-HIS",
    "ORN",
    "DAB",
    "DAP",
    "HARG",
}
NEGATIVE_TOKENS = {"D", "E", "ASP", "GLU", "D-ASP", "D-GLU"}
AROMATIC_KEYS = ("PHE", "TRP", "TYR", "NAL", "BIP", "DOPA", "W", "F", "Y")
HYDROPHOBIC_KEYS = (
    "PHE", "TRP", "TYR", "NAL", "BIP", "CHA", "NLE", "LEU", "ILE", "VAL",
    "F", "W", "Y", "L", "I", "V",
)
POLAR_KEYS = (
    "SER", "THR", "ASN", "GLN", "CYS", "MET", "DOPA", "HIS", "TYR",
    "S", "T", "N", "Q", "C", "M", "H", "Y",
)
SPACER_KEYS = ("BETA-ALA", "BETA_ALA", "GABA", "AHX", "SAR")
CONSTRAINED_KEYS = ("AIB", "ACHC", "OIC", "PRO")

TOKEN_PROPERTY_NAMES = (
    "terminal_n",
    "terminal_c",
    "acyl_len_scaled",
    "c_amidated",
    "is_d",
    "cationic",
    "anionic",
    "aromatic",
    "hydrophobic",
    "spacer",
    "constrained",
    "bulky_or_substituted",
    "polar",
    "ncaa",
    "standard",
)
TOKEN_PROPERTY_DIM = len(TOKEN_PROPERTY_NAMES)

PEPTIDE_DESCRIPTOR_NAMES = (
    "residue_length_scaled",
    "n_terminal_acyl_length_scaled",
    "c_terminal_amidated",
    "net_charge_scaled",
    "cationic_count_scaled",
    "cationic_fraction",
    "anionic_fraction",
    "d_residue_count_scaled",
    "d_residue_fraction",
    "ncaa_count_scaled",
    "ncaa_fraction",
    "hydrophobic_fraction",
    "aromatic_fraction",
    "bulky_or_substituted_fraction",
    "constrained_fraction",
    "spacer_or_linker_fraction",
    "polar_fraction",
)
PEPTIDE_DESCRIPTOR_DIM = len(PEPTIDE_DESCRIPTOR_NAMES)

TERMINAL_PREFIX_RE = re.compile(r"^(C\d+(?::\d+)?(?:-OH)?|Ac|Acetyl)-", re.IGNORECASE)
D_PREFIX_RE = re.compile(
    r"^D-(ARG|LYS|HIS|ASP|GLU|PHE|TRP|TYR|PRO|ALA|VAL|LEU|ILE|SER|THR|ASN|GLN|CYS|MET|GLY|[ACDEFGHIKLMNPQRSTVWY])",
    re.IGNORECASE,
)


def split_modified_sequence(sequence: str) -> list[str]:
    """Tokenize a modified peptide while preserving terminal groups."""
    text = str(sequence or "").strip()
    tokens: list[str] = []
    prefix = TERMINAL_PREFIX_RE.match(text)
    if prefix:
        token = f"{prefix.group(1)}-"
        tokens.append(token)
        text = text[len(token):]

    idx = 0
    while idx < len(text):
        tail = text[idx:]
        if tail.startswith("D-NH2") or tail.startswith("D-COOH"):
            tokens.append("D")
            idx += 1
            continue
        if tail.startswith("-NH2"):
            tokens.append("-NH2")
            idx += 4
            continue
        if tail.startswith("-COOH"):
            tokens.append("-COOH")
            idx += 5
            continue
        if text[idx] == "-":
            idx += 1
            continue
        if text[idx] == "<":
            end = text.find(">", idx)
            if end >= 0:
                tokens.append(text[idx : end + 1])
                idx = end + 1
                continue
        d_match = D_PREFIX_RE.match(tail)
        if d_match:
            tokens.append(tail[: d_match.end()])
            idx += d_match.end()
            continue
        if text[idx].isalpha():
            tokens.append(text[idx])
        idx += 1
    return tokens


def _inner(token: str) -> str:
    raw = str(token or "").strip()
    if raw.startswith("<") and raw.endswith(">"):
        raw = raw[1:-1]
    return raw.upper().replace("_", "-")


def _base_identity(token: str) -> str:
    value = _inner(token)
    if value.startswith("D-") and len(value) > 2:
        value = value[2:]
    return value


def is_terminal_token(token: str) -> bool:
    raw = str(token or "")
    return raw.endswith("-") or raw.startswith("-")


def is_lipid_terminal_token(token: str) -> bool:
    raw = str(token or "").strip().upper()
    return bool(re.match(r"^C\d+(?::\d+)?(?:-OH)?-$", raw))


def is_c_amidation_token(token: str) -> bool:
    return str(token or "").strip().upper() == "-NH2"


def token_type_id(token: str) -> int:
    if str(token).endswith("-"):
        return 3
    if str(token).startswith("-"):
        return 3
    if str(token).startswith("<") and str(token).endswith(">"):
        return 2
    if len(str(token)) == 1 and str(token).isalpha() and str(token).islower():
        return 1
    if len(str(token)) == 1 and str(token) in STANDARD_AA:
        return 0
    return 3


def is_modified_token(token: str) -> bool:
    return token_type_id(token) in {1, 2, 3}


def is_ncaa_residue_token(token: str) -> bool:
    """Residue-level noncanonical indicator; terminal caps are excluded."""
    raw = str(token or "").strip()
    if not raw or is_terminal_token(raw):
        return False
    inner = _inner(raw)
    base = _base_identity(raw)
    if raw.startswith("<") and raw.endswith(">"):
        return True
    if len(raw) == 1 and raw.isalpha() and raw.islower():
        return True
    if inner.startswith("D-"):
        return True
    if len(raw) == 1 and raw in STANDARD_AA:
        return False
    if base in STANDARD_AA:
        return False
    if inner in STANDARD_AA:
        return False
    return True


def is_any_modification_token(token: str) -> bool:
    return is_terminal_token(token) or is_ncaa_residue_token(token)


def token_property_vector(token: str) -> list[float]:
    """Fixed chemical ontology vector for one token.

    Dimensions:
    terminal_n, terminal_c, acyl_len_scaled, c_amidated, is_d, cationic,
    anionic, aromatic, hydrophobic, spacer, constrained,
    bulky_or_substituted, polar, ncaa, standard.
    """
    raw = str(token or "").strip()
    inner = _inner(raw)
    base = _base_identity(raw)
    is_n_term = float(raw.endswith("-"))
    is_c_term = float(raw.startswith("-"))
    lipid_len = 0.0
    if raw.upper().startswith("C") and raw.endswith("-"):
        match = re.match(r"^C(\d+)", raw.upper())
        if match:
            lipid_len = min(float(match.group(1)) / 16.0, 1.0)

    is_d = float(inner.startswith("D-") or raw[:1].islower())
    cationic = float(inner in POSITIVE_TOKENS or base in POSITIVE_TOKENS)
    anionic = float(inner in NEGATIVE_TOKENS or base in NEGATIVE_TOKENS)
    aromatic = float(any(key in inner or key == base for key in AROMATIC_KEYS))
    hydrophobic = float(any(key in inner or key == base for key in HYDROPHOBIC_KEYS))
    spacer = float(any(key in inner for key in SPACER_KEYS))
    constrained = float(any(key in inner for key in CONSTRAINED_KEYS))
    ncaa = float(is_ncaa_residue_token(raw))
    substituted_aromatic = bool(aromatic and ncaa and base not in STANDARD_AA)
    bulky = float(substituted_aromatic or any(key in inner for key in ("BIP", "NAL", "CHA", "ACHC", "OIC")))
    polar = float(
        any(key in inner or key == base for key in POLAR_KEYS)
        or anionic
        or cationic
        or spacer
    )
    standard = float(len(raw) == 1 and raw in STANDARD_AA)
    c_amidated = float(raw.upper() == "-NH2")
    return [
        is_n_term,
        is_c_term,
        lipid_len,
        c_amidated,
        is_d,
        cationic,
        anionic,
        aromatic,
        hydrophobic,
        spacer,
        constrained,
        bulky,
        polar,
        ncaa,
        standard,
    ]


def sequence_descriptor_vector(sequence: str) -> list[float]:
    """Global token-derived descriptors derived from structured tokens."""
    tokens = split_modified_sequence(sequence)
    residue_tokens = [tok for tok in tokens if not is_terminal_token(tok)]
    n = max(1, len(residue_tokens))
    props = [token_property_vector(tok) for tok in tokens]
    if not props:
        props = [[0.0] * TOKEN_PROPERTY_DIM]

    n_term_lipid = max((row[2] for row in props), default=0.0)
    c_amidated = max((row[3] for row in props), default=0.0)
    d_count = sum(token_property_vector(tok)[4] for tok in residue_tokens)
    cationic = sum(token_property_vector(tok)[5] for tok in residue_tokens)
    anionic = sum(token_property_vector(tok)[6] for tok in residue_tokens)
    aromatic = sum(token_property_vector(tok)[7] for tok in residue_tokens)
    hydrophobic = sum(token_property_vector(tok)[8] for tok in residue_tokens)
    spacer = sum(token_property_vector(tok)[9] for tok in residue_tokens)
    constrained = sum(token_property_vector(tok)[10] for tok in residue_tokens)
    bulky = sum(token_property_vector(tok)[11] for tok in residue_tokens)
    polar = sum(token_property_vector(tok)[12] for tok in residue_tokens)
    ncaa = sum(token_property_vector(tok)[13] for tok in residue_tokens)
    net_charge = cationic - anionic

    return [
        min(len(residue_tokens) / 100.0, 1.0),
        n_term_lipid,
        c_amidated,
        max(min(net_charge / 10.0, 1.0), -1.0),
        min(cationic / 10.0, 1.0),
        cationic / n,
        anionic / n,
        min(d_count / 10.0, 1.0),
        d_count / n,
        min(ncaa / 10.0, 1.0),
        ncaa / n,
        hydrophobic / n,
        aromatic / n,
        bulky / n,
        constrained / n,
        spacer / n,
        polar / n,
    ]
