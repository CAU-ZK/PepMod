"""
NCAA template library manager

Loads and manages the structured NCAA configuration library and provides smart query functions.
Supports tag-based filtering, category queries, and automatic D-type amino acid handling.
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem

logger = logging.getLogger(__name__)


@dataclass
class NcaaEntry:
    """NCAA entry data structure"""

    code: str
    name: str
    smiles: str
    mapped_smiles: Optional[str]
    base_aa: str
    mw: float
    is_d_type: bool
    tags: List[str]
    category: str
    properties: Dict[str, Any]
    usage_scope: str = "backbone"
    source: str = "unknown"
    source_tier: str = "core_common"
    identity: Dict[str, Any] = field(default_factory=dict)
    role: Dict[str, Any] = field(default_factory=dict)
    classification: Dict[str, Any] = field(default_factory=dict)
    curated_properties: Dict[str, Any] = field(default_factory=dict)
    computed_properties: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)
    assembly: Dict[str, Any] = field(default_factory=dict)

    def has_tag(self, tag: str) -> bool:
        """Checks whether the entry has the given tag"""
        return tag.lower() in [t.lower() for t in self.tags]

    @property
    def has_explicit_properties(self) -> bool:
        """Whether the entry carries explicit physicochemical properties from the library."""
        return bool(self.properties) or bool(self.curated_properties)

    @property
    def is_terminal_modifier_like(self) -> bool:
        """Whether the entry is better suited as a terminal modifier motif rather than a backbone residue."""
        return self.usage_scope == "terminal_modifier"

    @property
    def is_n_terminal_only(self) -> bool:
        """Whether the entry is N-terminal-biased and should not participate in internal backbone substitutions."""
        return self.usage_scope == "n_terminal_only"

    @property
    def is_backbone_candidate(self) -> bool:
        """Whether the entry can serve as a regular backbone residue candidate."""
        return self.usage_scope == "backbone"

    @property
    def is_property_fallback(self) -> bool:
        """Whether physicochemical properties are derived from base residue and tag definitions."""
        return (
            str(self.properties.get("provenance", "")).strip().lower()
            == "base_aa_plus_tags_fallback"
        )

    @property
    def allowed_positions(self) -> Tuple[str, ...]:
        values = self.role.get("allowed_positions") or []
        if not isinstance(values, list):
            return ()
        return tuple(
            str(value).strip().lower()
            for value in values
            if str(value).strip()
        )

    @property
    def allowed_target_residues(self) -> Tuple[str, ...]:
        values = self.role.get("allowed_target_residues") or []
        if not isinstance(values, list):
            return ()
        return tuple(
            str(value).strip().upper()
            for value in values
            if str(value).strip()
        )

    @property
    def pharmacophore_roles(self) -> Tuple[str, ...]:
        values = self.role.get("pharmacophore_roles") or []
        if not isinstance(values, list):
            return ()
        return tuple(
            str(value).strip().lower()
            for value in values
            if str(value).strip()
        )

    @property
    def allowed_strategies(self) -> Tuple[str, ...]:
        values = self.role.get("allowed_strategies") or []
        if not isinstance(values, list):
            return ()
        return tuple(
            str(value).strip()
            for value in values
            if str(value).strip()
        )

    @property
    def supports_internal_substitution(self) -> bool:
        assembly_flag = self.assembly.get("internal_substitution_allowed")
        if isinstance(assembly_flag, bool):
            return assembly_flag
        return "internal" in self.allowed_positions or self.is_backbone_candidate


@dataclass(frozen=True)
class ModifierEntry:
    """Terminal modifier motif entry."""

    mod_type: str
    code: str
    name: str
    smiles: str
    mw: float
    tags: Tuple[str, ...]
    classes: Tuple[str, ...]

    @property
    def tags_lower(self) -> Set[str]:
        return {
            str(tag).strip().lower()
            for tag in self.tags
            if str(tag).strip()
        }

    @property
    def is_lipid_like(self) -> bool:
        return bool({"fatty_acid", "lipidation"} & self.tags_lower)

    @property
    def is_stability_cap(self) -> bool:
        return bool({"amidation", "stability", "c_cap"} & self.tags_lower)

    def has_tag(self, tag: str) -> bool:
        return str(tag).strip().lower() in self.tags_lower

    def has_class(self, class_name: str) -> bool:
        return str(class_name).strip().lower() in {
            str(item).strip().lower() for item in self.classes
        }


class NcaaLibraryManager:
    """
    NCAA template library manager

    Features:
    1. Dynamically loads JSON configuration
    2. Queries NCAAs by tag/category
    3. Automatically handles D-type amino acid mirroring
    4. Caches frequently used query results
    """
    SOURCE_TIER_ALIASES: Dict[str, str] = {
        "classic": "core_common",
        "literature": "core_common",
        "manual": "core_common",
        "pubchem": "curated_pubchem",
        "enamine": "enamine_block",
    }

    def __init__(self, library_path: Optional[str] = None):
        """
        Initializes the library manager

        Args:
            library_path: path to the NCAA library JSON file; uses the built-in path by default
        """
        self.library_path = self._resolve_library_path(library_path)
        self.entries: Dict[str, NcaaEntry] = {}
        self.categories: Dict[str, List[str]] = {}
        self.modifiers: Dict[str, Dict] = {}
        self.modifier_entries: Dict[str, Dict[str, ModifierEntry]] = {
            "n_terminal": {},
            "c_terminal": {},
        }
        self._tag_cache: Dict[str, List[str]] = {}
        self._token_aliases: Dict[str, str] = self._build_default_token_aliases()

        self._load_library()

    def _resolve_library_path(self, path: Optional[str]) -> Path:
        """Resolves the library file path"""
        if path:
            return Path(path)

        env_path = os.environ.get("PEPGENIUS_NCAA_LIBRARY_PATH")
        if env_path:
            p = Path(env_path)
            if p.exists():
                return p

        default_path = Path(__file__).resolve().parents[1] / "ncaa_library.json"
        if not default_path.is_file():
            raise FileNotFoundError(f"NCAA library file not found: {default_path}")
        return default_path

    def _load_library(self):
        """Loads the configuration library from JSON"""
        try:
            logger.info(f"Using NCAA library file: {self.library_path}")
            with open(self.library_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            from .alpha_mapping import map_alpha_monomer

            for category, item in self._iter_definition_items(data):
                normalized_item = self._normalize_definition_entry_payload(category, item)
                normalized_category = normalized_item["category"]
                self.categories.setdefault(normalized_category, [])
                code = normalized_item["code"]
                mapped_smiles = normalized_item.get("mapped_smiles") or map_alpha_monomer(
                    normalized_item["smiles"]
                )
                mapped_smiles = self._normalize_mapped_smiles(mapped_smiles)
                source = str(normalized_item.get("source", "unknown") or "unknown")
                source_tier = self._infer_source_tier(
                    source, normalized_item.get("tags", [])
                )
                properties = self._normalize_entry_properties(
                    normalized_item.get("properties"),
                    curated_properties=normalized_item.get("curated_properties"),
                    evidence=normalized_item.get("evidence"),
                    fallback_mw=normalized_item.get("mw"),
                )
                usage_scope = self._infer_usage_scope(
                    category=normalized_category,
                    base_aa=normalized_item.get("base_aa"),
                    tags=normalized_item.get("tags", []),
                    explicit_scope=normalized_item.get("usage_scope"),
                )
                entry = NcaaEntry(
                    code=code,
                    name=normalized_item["name"],
                    smiles=normalized_item["smiles"],
                    mapped_smiles=mapped_smiles,
                    base_aa=normalized_item["base_aa"],
                    mw=normalized_item["mw"],
                    is_d_type=normalized_item.get("is_d_type", False),
                    tags=normalized_item.get("tags", []),
                    category=normalized_category,
                    properties=properties,
                    usage_scope=usage_scope,
                    source=source,
                    source_tier=source_tier,
                    identity=(
                        normalized_item["identity"]
                        if isinstance(normalized_item.get("identity"), dict)
                        else {}
                    ),
                    role=(
                        normalized_item["role"]
                        if isinstance(normalized_item.get("role"), dict)
                        else {}
                    ),
                    classification=(
                        normalized_item["classification"]
                        if isinstance(normalized_item.get("classification"), dict)
                        else {}
                    ),
                    curated_properties=(
                        normalized_item["curated_properties"]
                        if isinstance(normalized_item.get("curated_properties"), dict)
                        else {}
                    ),
                    computed_properties=(
                        normalized_item["computed_properties"]
                        if isinstance(normalized_item.get("computed_properties"), dict)
                        else {}
                    ),
                    evidence=(
                        normalized_item["evidence"]
                        if isinstance(normalized_item.get("evidence"), dict)
                        else {}
                    ),
                    assembly=(
                        normalized_item["assembly"]
                        if isinstance(normalized_item.get("assembly"), dict)
                        else {}
                    ),
                )
                self.entries[code] = entry
                self.categories[normalized_category].append(code)
                self._validate_entry_stereochemistry(entry)

            self.modifiers = data.get("modifiers", {})
            self.modifier_entries = {"n_terminal": {}, "c_terminal": {}}
            for mod_type, items in self.modifiers.items():
                normalized_type = str(mod_type).strip().lower()
                if normalized_type not in {"n_terminal", "c_terminal"}:
                    continue
                for code, item in (items or {}).items():
                    if not isinstance(item, dict):
                        continue
                    identity = item.get("identity")
                    identity = identity if isinstance(identity, dict) else {}
                    classification = item.get("classification")
                    classification = (
                        classification if isinstance(classification, dict) else {}
                    )
                    computed_properties = item.get("computed_properties")
                    computed_properties = (
                        computed_properties
                        if isinstance(computed_properties, dict)
                        else {}
                    )
                    try:
                        mw = float(
                            item.get(
                                "mw",
                                computed_properties.get("mw_rdkit", 0.0),
                            )
                            or 0.0
                        )
                    except (TypeError, ValueError):
                        mw = 0.0
                    tags = tuple(
                        str(tag).strip()
                        for tag in (classification.get("tags") or item.get("tags") or [])
                        if str(tag).strip()
                    )
                    classes = tuple(
                        sorted(self._classify_modifier_entry(normalized_type, code, tags))
                    )
                    self.modifier_entries[normalized_type][str(code).strip()] = ModifierEntry(
                        mod_type=normalized_type,
                        code=str(code).strip(),
                        name=str(
                            identity.get("name_en")
                            or identity.get("name")
                            or item.get("name", code)
                            or code
                        ).strip(),
                        smiles=str(
                            identity.get("smiles")
                            or item.get("smiles", "")
                            or ""
                        ).strip(),
                        mw=mw,
                        tags=tags,
                        classes=classes,
                    )

            logger.info(
                f"Loaded NCAA library: {len(self.entries)} amino acids, "
                f"{len(self.categories)} categories, "
                f"{len(self.get_backbone_entries())} backbone residue candidates, "
                f"{len(self.get_terminal_modifier_like_entries())} terminal modifier motifs"
            )

        except Exception as e:
            logger.error(f"Failed to load NCAA library: {e}")
            raise

    @staticmethod
    def _iter_definition_items(data: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """Uniformly iterates over the legacy `definitions` and the structured `entries`."""
        items: List[Tuple[str, Dict[str, Any]]] = []

        definitions = data.get("definitions", {})
        if isinstance(definitions, dict):
            for category, category_items in definitions.items():
                if not isinstance(category_items, list):
                    continue
                for item in category_items:
                    if isinstance(item, dict):
                        items.append((str(category), item))
        if items:
            return items

        entries = data.get("entries", [])
        if isinstance(entries, list):
            for item in entries:
                if not isinstance(item, dict):
                    continue
                classification = item.get("classification")
                category = "other"
                if isinstance(classification, dict):
                    category = str(classification.get("category") or "other")
                items.append((category, item))

        return items

    @staticmethod
    def _normalize_definition_entry_payload(
        category: str,
        item: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Normalizes legacy/v2 entries into the minimal structure required by the current runtime."""
        identity = item.get("identity")
        identity = identity if isinstance(identity, dict) else {}

        role = item.get("role")
        role = role if isinstance(role, dict) else {}

        classification = item.get("classification")
        classification = classification if isinstance(classification, dict) else {}

        computed_properties = item.get("computed_properties")
        computed_properties = (
            computed_properties if isinstance(computed_properties, dict) else {}
        )

        def _coerce_text(*values: Any, default: str = "") -> str:
            for value in values:
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return default

        def _coerce_float(*values: Any, default: float = 0.0) -> float:
            for value in values:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
            return float(default)

        code = _coerce_text(item.get("code"), identity.get("code"))
        name = _coerce_text(
            item.get("name"),
            identity.get("name_en"),
            identity.get("name"),
            default=code,
        )
        smiles = _coerce_text(item.get("smiles"), identity.get("smiles"))
        mapped_smiles = _coerce_text(
            item.get("mapped_smiles"),
            identity.get("mapped_smiles"),
        )
        base_aa = _coerce_text(
            item.get("base_aa"),
            identity.get("base_aa"),
            default="X",
        ).upper()
        usage_scope = _coerce_text(
            item.get("usage_scope"),
            role.get("usage_scope"),
            default="",
        ).lower()
        tags = item.get("tags")
        if not isinstance(tags, list):
            tags = classification.get("tags")
        normalized_tags = [
            str(tag).strip()
            for tag in (tags or [])
            if str(tag).strip()
        ]
        is_d_type = bool(
            item.get("is_d_type", classification.get("is_d_type", False))
        )
        source = _coerce_text(
            item.get("source"),
            item.get("source_tier"),
            role.get("source"),
            default="unknown",
        )
        normalized_category = _coerce_text(
            classification.get("category"),
            category,
            default="other",
        )

        return {
            "code": code,
            "name": name,
            "smiles": smiles,
            "mapped_smiles": mapped_smiles or None,
            "base_aa": base_aa,
            "mw": _coerce_float(
                item.get("mw"),
                computed_properties.get("mw_rdkit"),
                computed_properties.get("mw_pubchem"),
                default=0.0,
            ),
            "is_d_type": is_d_type,
            "tags": normalized_tags,
            "category": normalized_category,
            "properties": item.get("properties"),
            "identity": identity,
            "role": role,
            "classification": classification,
            "curated_properties": item.get("curated_properties"),
            "computed_properties": computed_properties,
            "evidence": item.get("evidence"),
            "assembly": item.get("assembly"),
            "usage_scope": usage_scope,
            "source": source,
        }

    @staticmethod
    def _normalize_entry_properties(
        raw: Any,
        *,
        curated_properties: Any = None,
        evidence: Any = None,
        fallback_mw: Any = None,
    ) -> Dict[str, Any]:
        """Normalizes explicit physicochemical properties from the library, preferring the structured `curated_properties`."""
        if not isinstance(raw, dict):
            raw = {}

        props: Dict[str, Any] = {}
        for key in ("charge", "hydrophobicity", "volume", "mw"):
            value = raw.get(key)
            if value is None:
                continue
            try:
                props[key] = float(value)
            except (TypeError, ValueError):
                continue

        if "aromatic" in raw:
            props["aromatic"] = bool(raw.get("aromatic"))

        for key in ("reference", "provenance"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                props[key] = value.strip()

        curated = curated_properties if isinstance(curated_properties, dict) else {}
        curated_numeric_aliases = {
            "charge": ("charge", "charge_ph7", "charge_ph7_residue"),
            "hydrophobicity": ("hydrophobicity", "hydrophobicity_ww"),
            "volume": ("volume", "relative_volume"),
        }
        for target_key, aliases in curated_numeric_aliases.items():
            if target_key in props:
                continue
            for alias in aliases:
                value = curated.get(alias)
                try:
                    props[target_key] = float(value)
                    break
                except (TypeError, ValueError):
                    continue

        if "aromatic" not in props:
            for alias in ("aromatic", "aromatic_role"):
                if alias in curated:
                    props["aromatic"] = bool(curated.get(alias))
                    break

        normalized_evidence = evidence if isinstance(evidence, dict) else {}
        if "reference" not in props:
            reference_candidates: List[Any] = [
                normalized_evidence.get("curated_property_source"),
                normalized_evidence.get("property_reference"),
                normalized_evidence.get("reference"),
                normalized_evidence.get("references"),
            ]
            for candidate in reference_candidates:
                if isinstance(candidate, str) and candidate.strip():
                    props["reference"] = candidate.strip()
                    break
                if isinstance(candidate, list):
                    for nested in candidate:
                        if isinstance(nested, str) and nested.strip():
                            props["reference"] = nested.strip()
                            break
                        if isinstance(nested, dict):
                            text = (
                                nested.get("id")
                                or nested.get("label")
                                or nested.get("type")
                            )
                            if isinstance(text, str) and text.strip():
                                props["reference"] = text.strip()
                                break
                    if "reference" in props:
                        break
                if isinstance(candidate, dict):
                    text = (
                        candidate.get("id")
                        or candidate.get("label")
                        or candidate.get("type")
                    )
                    if isinstance(text, str) and text.strip():
                        props["reference"] = text.strip()
                        break
        if "provenance" not in props:
            value = (
                normalized_evidence.get("property_provenance")
                or normalized_evidence.get("curated_property_provenance")
                or normalized_evidence.get("provenance")
            )
            if isinstance(value, str) and value.strip():
                props["provenance"] = value.strip()

        if "mw" not in props:
            try:
                props["mw"] = float(fallback_mw)
            except (TypeError, ValueError):
                pass

        return props

    @staticmethod
    def _normalize_tag_set(tags: Optional[Sequence[str]]) -> Set[str]:
        return {
            str(tag).strip().lower()
            for tag in (tags or [])
            if str(tag).strip()
        }

    @staticmethod
    def _extract_numeric_suffix(text: Any, prefix: str = "C") -> Optional[int]:
        raw = str(text or "").strip().upper()
        match = re.fullmatch(rf"{re.escape(prefix.upper())}(\d+)", raw)
        if not match:
            return None
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _numeric_property(properties: Dict[str, Any], key: str) -> Optional[float]:
        value = properties.get(key)
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _score_window_centered(
        value: Optional[float],
        *,
        center: float,
        ideal_radius: float,
        shoulder_radius: float,
        ideal_bonus: float,
        shoulder_bonus: float,
        outside_penalty: float = 0.0,
    ) -> float:
        if value is None:
            return 0.0

        distance = abs(float(value) - float(center))
        if distance <= ideal_radius:
            return float(ideal_bonus)
        if distance <= shoulder_radius:
            span = max(shoulder_radius - ideal_radius, 1e-6)
            ratio = (distance - ideal_radius) / span
            return max(0.0, float(ideal_bonus) - ratio * (ideal_bonus - shoulder_bonus))
        return -abs(float(outside_penalty))

    @classmethod
    def _estimate_modifier_chain_length(cls, entry: ModifierEntry) -> Optional[int]:
        code_length = cls._extract_numeric_suffix(entry.code, prefix="C")
        if code_length is not None:
            return code_length
        for tag in entry.tags:
            tag_length = cls._extract_numeric_suffix(tag, prefix="C")
            if tag_length is not None:
                return tag_length
        return None

    @staticmethod
    def _count_aromatic_rings(smiles: str) -> int:
        if not smiles:
            return 0
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0
        aromatic_ring_count = 0
        for ring in mol.GetRingInfo().AtomRings():
            if ring and all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
                aromatic_ring_count += 1
        return aromatic_ring_count

    @classmethod
    def _estimate_aromatic_ring_count(cls, entry: NcaaEntry) -> int:
        mapped_smiles = str(entry.mapped_smiles or "").strip()
        if mapped_smiles:
            ring_count = cls._count_aromatic_rings(mapped_smiles)
            if ring_count > 0:
                return ring_count
        return cls._count_aromatic_rings(str(entry.smiles or "").strip())

    @staticmethod
    def _validate_entry_stereochemistry(entry: "NcaaEntry") -> None:
        """Check that the plain and atom-mapped monomer encode the same stereoisomer."""
        if not entry.smiles or not entry.mapped_smiles:
            return
        plain = Chem.MolFromSmiles(entry.smiles)
        mapped = Chem.MolFromSmiles(entry.mapped_smiles)
        if plain is None or mapped is None:
            raise ValueError(f"Unparseable monomer SMILES for {entry.code}")
        for atom in mapped.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.AssignStereochemistry(plain, cleanIt=True, force=True)
        Chem.AssignStereochemistry(mapped, cleanIt=True, force=True)
        plain_key = Chem.MolToSmiles(plain, isomericSmiles=True)
        mapped_key = Chem.MolToSmiles(mapped, isomericSmiles=True)
        if plain_key != mapped_key:
            raise ValueError(
                f"Monomer identity mismatch for {entry.code}: "
                f"smiles={plain_key!r} mapped_smiles={mapped_key!r}"
            )

    @staticmethod
    def _normalize_mapped_smiles(mapped_smiles: Optional[str]) -> Optional[str]:
        """Applies conservative normalization to mapped_smiles.

        Purpose:
        - Removes separate small fragments introduced by vendor salt forms/counterions, such as `Br`, `[Na+]`
        - Keeps the main structural fragment that carries the alpha-amino / alpha-carboxyl mapping site
        """
        if not mapped_smiles or "." not in mapped_smiles:
            return mapped_smiles

        mol = Chem.MolFromSmiles(mapped_smiles)
        if mol is None:
            return mapped_smiles

        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not fragments:
            return mapped_smiles

        amino_pattern = Chem.MolFromSmarts("[N;H0,H1,H2,H3+]")
        carboxyl_pattern = Chem.MolFromSmarts("[C](=O)[O;H0,-1,H1]")

        def _score(fragment: Chem.Mol) -> tuple[int, int, int]:
            mapped_atom_count = sum(
                1 for atom in fragment.GetAtoms() if atom.GetAtomMapNum() > 0
            )
            backbone_score = int(fragment.HasSubstructMatch(amino_pattern)) + int(
                fragment.HasSubstructMatch(carboxyl_pattern)
            )
            heavy_atom_count = fragment.GetNumHeavyAtoms()
            return mapped_atom_count, backbone_score, heavy_atom_count

        best_fragment = max(fragments, key=_score)
        if _score(best_fragment)[0] == 0:
            return mapped_smiles
        return Chem.MolToSmiles(best_fragment)

    @classmethod
    def _classify_modifier_entry(
        cls,
        mod_type: str,
        code: str,
        tags: Sequence[str],
    ) -> Set[str]:
        tags_lower = cls._normalize_tag_set(tags)
        classes: Set[str] = {str(mod_type).strip().lower()}
        normalized_code = str(code).strip().upper()

        if mod_type == "n_terminal":
            classes.add("n_cap")
            if "lipidation" in tags_lower or "fatty_acid" in tags_lower:
                classes.add("lipidation")
                if "amp_preferred" in tags_lower or "optimal_amp" in tags_lower:
                    classes.add("formal_amp_preferred")
            if "toxicity_watch" in tags_lower:
                classes.add("toxicity_watch")
            if "n_cap" in tags_lower or normalized_code == "ACETYL":
                classes.add("acetyl_like")
        elif mod_type == "c_terminal":
            classes.add("c_cap")
            if "amidation" in tags_lower:
                classes.add("amide_like")
            if "stability" in tags_lower:
                classes.add("formal_amp_preferred")
            if "esterification" in tags_lower or "pro_drug" in tags_lower:
                classes.add("ester_like")

        return classes

    def _score_modifier_entry(
        self,
        entry: ModifierEntry,
        semantic_context: str,
    ) -> float:
        tags_lower = self._normalize_tag_set(entry.tags)
        context = str(semantic_context or "").strip().lower()
        score = 0.0

        if context == "formal_amp_lipidation":
            if "lipidation" not in tags_lower:
                return 0.0
            score = 1.0
            chain_length = self._estimate_modifier_chain_length(entry)
            score += self._score_window_centered(
                chain_length,
                center=10.0,
                ideal_radius=0.0,
                shoulder_radius=4.0,
                ideal_bonus=2.2,
                shoulder_bonus=0.2,
                outside_penalty=0.6,
            )
            if chain_length is not None and 8 <= chain_length <= 12:
                score += 1.2
            elif chain_length is not None and 6 <= chain_length <= 14:
                score += 0.2
            if "amp_preferred" in tags_lower:
                score += 0.4
            if "optimal_amp" in tags_lower:
                score += 0.4
            if "toxicity_watch" in tags_lower:
                score -= 2.5
            return max(score, 0.0)

        if context == "formal_amp_c_terminal":
            score = 1.0
            if "stability" in tags_lower:
                score += 2.0
            if "amidation" in tags_lower:
                score += 1.5
            if "esterification" in tags_lower or "pro_drug" in tags_lower:
                score -= 0.8
            return max(score, 0.0)

        return 1.0

    def _score_backbone_entry(
        self,
        entry: NcaaEntry,
        semantic_context: str,
    ) -> float:
        if not entry.is_backbone_candidate:
            return 0.0

        tags_lower = self._normalize_tag_set(entry.tags)
        context = str(semantic_context or "").strip().lower()
        base_aa = str(entry.base_aa or "").strip().upper()
        hydrophobicity = self._numeric_property(entry.properties, "hydrophobicity")
        aromatic_ring_count = self._estimate_aromatic_ring_count(entry)

        if context == "n_terminal_aromatic_anchor":
            if "aromatic" not in tags_lower or {"anionic", "signal_mimic"} & tags_lower:
                return 0.0
            score = 1.0
            if aromatic_ring_count >= 2:
                score += 1.8
            elif aromatic_ring_count == 1:
                score += 0.5
            if {"membrane_anchor", "enhanced_membrane_penetration"} & tags_lower:
                score += 1.5
            if {"high_hydrophobic", "highly_hydrophobic"} & tags_lower:
                score += 0.9
            if hydrophobicity is not None and hydrophobicity >= 2.2:
                score += 0.6
            if hydrophobicity is not None and hydrophobicity >= 2.4:
                score += 0.6
            if "bulky" in tags_lower:
                score += 0.3
            if {"halogenated", "fluorinated"} & tags_lower:
                score += 0.5
            if "indole" in tags_lower or base_aa == "W":
                score += 0.4
            if "protease_resistant" in tags_lower:
                score += 0.2
            if entry.is_d_type:
                score -= 0.8
            return max(score, 0.0)

        if context == "aromatic_progression":
            if "aromatic" not in tags_lower or {"anionic", "signal_mimic"} & tags_lower:
                return 0.0
            score = 1.0
            if aromatic_ring_count >= 2:
                score += 1.2
            elif aromatic_ring_count == 1:
                score += 0.4
            if {"halogenated", "fluorinated"} & tags_lower:
                score += 1.2
            if {
                "membrane_anchor",
                "enhanced_binding",
                "enhanced_membrane_penetration",
            } & tags_lower:
                score += 0.7
            if {"high_hydrophobic", "highly_hydrophobic"} & tags_lower:
                score += 0.5
            if hydrophobicity is not None and hydrophobicity >= 2.2:
                score += 0.4
            if "bulky" in tags_lower:
                score += 0.2
            if entry.is_d_type:
                score -= 0.5
            return max(score, 0.0)

        if context == "late_cationic_stabilization":
            if not entry.is_d_type or not (
                {"cationic", "basic", "guanidinium", "high_charge_density", "extreme_charge_density"}
                & tags_lower
            ):
                return 0.0
            score = 1.0
            if base_aa == "K":
                score += 1.5
            elif base_aa == "R":
                score += 0.8
            elif base_aa == "H":
                score += 0.2
            if {"high_charge_density", "extreme_charge_density"} & tags_lower:
                score += 0.4
            if "protease_resistant" in tags_lower:
                score += 0.2
            return max(score, 0.0)

        if context == "d_amino_acid":
            if not entry.is_d_type:
                return 0.0
            score = 1.0
            if {"cationic", "basic"} & tags_lower:
                score += 0.7
            if "aromatic" in tags_lower:
                score += 0.3
            if "protease_resistant" in tags_lower:
                score += 0.2
            return max(score, 0.0)

        if context == "aromatic_extended":
            if "aromatic" not in tags_lower or {"anionic", "signal_mimic"} & tags_lower:
                return 0.0
            score = 1.0
            if {"membrane_anchor", "high_hydrophobic", "highly_hydrophobic"} & tags_lower:
                score += 1.2
            if {"halogenated", "fluorinated"} & tags_lower:
                score += 0.9
            if "bulky" in tags_lower:
                score += 0.4
            return max(score, 0.0)

        if context == "halogenated":
            if not ({"halogenated", "fluorinated"} & tags_lower):
                return 0.0
            score = 1.0
            if "aromatic" in tags_lower:
                score += 0.8
            if {"high_hydrophobic", "highly_hydrophobic"} & tags_lower:
                score += 0.4
            return max(score, 0.0)

        if context == "basic_extended":
            if not (
                {"cationic", "basic", "guanidino", "guanidinium", "imidazole", "homolysine", "arg_analog", "histidine_analog"}
                & tags_lower
            ):
                return 0.0
            score = 1.0
            if {"high_charge_density", "extreme_charge_density"} & tags_lower:
                score += 1.0
            if {"membrane_binding", "guanidinium"} & tags_lower:
                score += 0.5
            return max(score, 0.0)

        if context == "constrained":
            if not (
                {"constrained", "alpha_branched", "helix_inducer", "cyclic", "rigid", "proline_analog", "cyclic_backbone", "constrained_hydrophobe"}
                & tags_lower
            ):
                return 0.0
            score = 1.0
            if {"helix_inducer", "alpha_branched"} & tags_lower:
                score += 0.8
            if {"cyclic", "rigid", "proline_analog"} & tags_lower:
                score += 0.5
            return max(score, 0.0)

        if context == "hydrophobic_conservative":
            if not (
                {"hydrophobic", "aliphatic", "linear", "bulky", "high_hydrophobic", "highly_hydrophobic", "conservative_substitution"}
                & tags_lower
            ):
                return 0.0
            score = 1.0
            if {"linear", "aliphatic", "conservative_substitution"} & tags_lower:
                score += 0.6
            if "bulky" in tags_lower:
                score += 0.2
            return max(score, 0.0)

        return 0.0

    def _infer_source_tier(self, source: str, tags: Optional[List[str]]) -> str:
        """Infers the unified source tier from source/tags."""
        source_lower = str(source or "").strip().lower()
        for key, tier in self.SOURCE_TIER_ALIASES.items():
            if key in source_lower:
                return tier

        tag_values = {str(tag).strip().lower() for tag in (tags or []) if str(tag).strip()}
        for tag in tag_values:
            for key, tier in self.SOURCE_TIER_ALIASES.items():
                if key in tag:
                    return tier

        return "core_common"

    @staticmethod
    def _infer_usage_scope(
        category: str,
        base_aa: Optional[str],
        tags: Optional[List[str]],
        explicit_scope: Optional[str] = None,
    ) -> str:
        """Infers the usage scope of an entry, separating backbone residues from terminal modifier motifs."""
        scope = str(explicit_scope or "").strip().lower()
        if scope in {"backbone", "n_terminal_only", "terminal_modifier"}:
            return scope

        tags_lower = {str(tag).strip().lower() for tag in (tags or []) if str(tag).strip()}
        base = str(base_aa or "").strip().upper()

        if category == "lipid_modifiers" or (
            base == "X" and {"fatty_acid", "lipidation"} & tags_lower
        ):
            return "terminal_modifier"

        if "n_terminal_biased" in tags_lower:
            return "n_terminal_only"

        return "backbone"

    def get_smiles(self, code: str) -> Optional[str]:
        """
        Gets the SMILES string for an NCAA

        Args:
            code: NCAA code (with or without angle brackets)

        Returns:
            The SMILES string, or None if not found
        """
        code = self._normalize_code(code)

        if code in self.entries:
            return self.entries[code].smiles

        if code.startswith("<D-") or code.startswith("<d-"):
            return self._get_d_type_smiles(code)

        return None

    def get_entry(self, code: str) -> Optional[NcaaEntry]:
        """
        Gets the full NCAA entry (enhanced lookup)

        Supports multiple input formats: <CODE>, CODE, <code>, code, etc.
        """
        if code in self.entries:
            return self.entries[code]

        normalized = self._normalize_code(code)
        if normalized in self.entries:
            return self.entries[normalized]

        if code.startswith("<") and code.endswith(">"):
            stripped = code[1:-1]
            if stripped in self.entries:
                return self.entries[stripped]

        code_upper = normalized.upper()
        for key in self.entries:
            if key.upper() == code_upper:
                return self.entries[key]

        canonical = self._canonical_token(code)
        alias_target = self._token_aliases.get(canonical)
        if alias_target:
            alias_norm = self._normalize_code(alias_target)
            if alias_norm in self.entries:
                return self.entries[alias_norm]

        return None

    def get_base_aa(self, code: str) -> str:
        """Gets the base amino acid corresponding to an NCAA"""
        entry = self.get_entry(code)
        return entry.base_aa if entry else "X"

    def get_by_category(self, category: str) -> List[NcaaEntry]:
        """Gets the list of NCAAs for a given category"""
        codes = self.categories.get(category, [])
        return [self.entries[c] for c in codes]

    def get_by_tag(self, tag: str) -> List[NcaaEntry]:
        """
        Gets the list of NCAAs matching a given tag

        Args:
            tag: tag name (e.g. 'aromatic', 'cationic')

        Returns:
            List of matching NCAAs
        """
        if tag in self._tag_cache:
            return [self.entries[c] for c in self._tag_cache[tag]]

        matches = []
        for code, entry in self.entries.items():
            if entry.has_tag(tag):
                matches.append(code)

        self._tag_cache[tag] = matches
        return [self.entries[c] for c in matches]

    def get_by_tags(self, tags: List[str], mode: str = "any") -> List[NcaaEntry]:
        """
        Queries by a combination of multiple tags

        Args:
            tags: list of tags
            mode: 'any' (OR) or 'all' (AND)

        Returns:
            List of matching NCAAs
        """
        results = []
        for entry in self.entries.values():
            if mode == "all":
                if all(entry.has_tag(t) for t in tags):
                    results.append(entry)
            else:
                if any(entry.has_tag(t) for t in tags):
                    results.append(entry)
        return results

    def get_modifier(self, mod_type: str, code: str) -> Optional[Dict]:
        """
        Gets a modifier

        Args:
            mod_type: 'n_terminal' or 'c_terminal'
            code: modifier code (e.g. 'C12', 'NH2')
        """
        normalized_type = str(mod_type).strip().lower()
        normalized_code = self.normalize_modifier_code(normalized_type, code)
        if not normalized_code:
            return None
        return self.modifiers.get(normalized_type, {}).get(normalized_code)

    def normalize_modifier_code(self, mod_type: str, code: Any) -> str:
        """Maps a user-provided or legacy code to the library's internal modifier code."""
        normalized_type = str(mod_type or "").strip().lower()
        text = str(code or "").strip()
        if not text or normalized_type not in {"n_terminal", "c_terminal"}:
            return ""

        if text.startswith("<") and text.endswith(">"):
            text = text[1:-1].strip()

        upper = text.upper()
        if normalized_type == "c_terminal":
            aliases = {
                "AMIDE": "NH2",
                "-NH2": "NH2",
                "NH2": "NH2",
                "-OCH3": "OCH3",
                "OCH3": "OCH3",
                "-NHCH3": "NHCH3",
                "NHCH3": "NHCH3",
            }
            if upper in aliases:
                candidate = aliases[upper]
                if candidate in self.modifier_entries.get(normalized_type, {}):
                    return candidate
            for existing_code in self.modifier_entries.get(normalized_type, {}):
                if existing_code.upper() == upper:
                    return existing_code
            return ""

        aliases = {
            "AC": "Acetyl",
            "ACETYL": "Acetyl",
            "ACETYL-": "Acetyl",
        }
        if upper in aliases and aliases[upper] in self.modifier_entries.get(normalized_type, {}):
            return aliases[upper]

        if upper.startswith("C") and any(ch.isdigit() for ch in upper):
            plain = upper.rstrip("-")
            if plain in self.modifier_entries.get(normalized_type, {}):
                return plain

        for existing_code in self.modifier_entries.get(normalized_type, {}):
            if existing_code.upper() == upper:
                return existing_code
        return ""

    def get_modifier_entry(self, mod_type: str, code: Any) -> Optional[ModifierEntry]:
        normalized_type = str(mod_type or "").strip().lower()
        normalized_code = self.normalize_modifier_code(normalized_type, code)
        if not normalized_code:
            return None
        return self.modifier_entries.get(normalized_type, {}).get(normalized_code)

    def get_modifier_entries(self, mod_type: str) -> List[ModifierEntry]:
        normalized_type = str(mod_type or "").strip().lower()
        return list(self.modifier_entries.get(normalized_type, {}).values())

    def get_ranked_modifier_entries(
        self,
        mod_type: str,
        semantic_context: str,
    ) -> List[Tuple[ModifierEntry, float]]:
        ranked: List[Tuple[ModifierEntry, float]] = []
        for entry in self.get_modifier_entries(mod_type):
            score = self._score_modifier_entry(entry, semantic_context)
            if score > 0.0:
                ranked.append((entry, score))
        ranked.sort(key=lambda item: (-item[1], item[0].code))
        return ranked

    def get_ranked_modifier_codes(
        self,
        mod_type: str,
        semantic_context: str,
    ) -> List[str]:
        return [
            entry.code
            for entry, _ in self.get_ranked_modifier_entries(mod_type, semantic_context)
        ]

    def get_ranked_backbone_entries(
        self,
        semantic_context: str,
    ) -> List[Tuple[NcaaEntry, float]]:
        ranked: List[Tuple[NcaaEntry, float]] = []
        for entry in self.entries.values():
            score = self._score_backbone_entry(entry, semantic_context)
            if score > 0.0:
                ranked.append((entry, score))
        ranked.sort(key=lambda item: (-item[1], item[0].code))
        return ranked

    def get_ranked_backbone_codes(self, semantic_context: str) -> List[str]:
        return [
            entry.code
            for entry, _ in self.get_ranked_backbone_entries(semantic_context)
        ]

    def get_backbone_entry_score(self, code: Any, semantic_context: str) -> float:
        entry = self.get_entry(str(code or ""))
        if entry is None:
            return 0.0
        return float(self._score_backbone_entry(entry, semantic_context))

    def get_modifier_entry_score(
        self,
        mod_type: str,
        code: Any,
        semantic_context: str,
    ) -> float:
        entry = self.get_modifier_entry(mod_type, code)
        if entry is None:
            return 0.0
        return float(self._score_modifier_entry(entry, semantic_context))

    def get_modifier_reactive_smiles(self, mod_type: str, code: Any) -> str:
        """Returns the reactive modifier fragment used for terminal coupling."""
        entry = self.get_modifier_entry(mod_type, code)
        if entry is None:
            return ""

        smiles = str(entry.smiles or "").strip()
        if not smiles:
            return ""

        normalized_type = str(mod_type or "").strip().lower()
        if normalized_type == "n_terminal" and entry.has_class("n_cap"):
            if smiles.endswith("(=O)"):
                return f"{smiles}O"
        return smiles

    def is_modifier_code(self, code: Any, mod_type: Optional[str] = None) -> bool:
        if mod_type:
            return self.get_modifier_entry(mod_type, code) is not None
        return bool(
            self.get_modifier_entry("n_terminal", code)
            or self.get_modifier_entry("c_terminal", code)
        )

    def format_modifier_token(self, mod_type: str, code: Any) -> str:
        """Renders a library-internal modifier code into a sequence display token."""
        normalized_type = str(mod_type or "").strip().lower()
        normalized_code = self.normalize_modifier_code(normalized_type, code)
        if not normalized_code:
            return ""

        if normalized_type == "n_terminal":
            if normalized_code.upper().startswith("C") and any(
                ch.isdigit() for ch in normalized_code
            ):
                return f"{normalized_code.upper()}-"
            if normalized_code == "Acetyl":
                return "Ac-"
            return f"{normalized_code}-"

        return f"-{normalized_code}"

    def parse_sequence_modifier_token(self, token: Any) -> Tuple[str, str]:
        """Parses a sequence prefix/suffix token back into a library-internal modifier code."""
        text = str(token or "").strip()
        if not text:
            return "", ""
        if text.endswith("-"):
            code = self.normalize_modifier_code("n_terminal", text[:-1])
            if code:
                return "n_terminal", code
        if text.startswith("-"):
            code = self.normalize_modifier_code("c_terminal", text[1:])
            if code:
                return "c_terminal", code
        return "", ""

    def get_backbone_entries(self) -> List[NcaaEntry]:
        """Gets residue-type NCAAs eligible for backbone substitution/assembly."""
        return [entry for entry in self.entries.values() if entry.is_backbone_candidate]

    def get_terminal_modifier_like_entries(self) -> List[NcaaEntry]:
        """Gets entries that are better suited as terminal modifier motifs."""
        return [entry for entry in self.entries.values() if entry.is_terminal_modifier_like]

    def get_terminal_modifier_entries(self) -> List[NcaaEntry]:
        """A more intuitive alias for `get_terminal_modifier_like_entries`."""
        return self.get_terminal_modifier_like_entries()

    def get_fallback_entries(
        self,
        *,
        include_terminal_modifiers: bool = True,
        include_n_terminal_only: bool = True,
    ) -> List[NcaaEntry]:
        """Returns entries whose properties are derived from base residue and tag definitions."""
        entries = [entry for entry in self.entries.values() if entry.is_property_fallback]
        if not include_terminal_modifiers:
            entries = [entry for entry in entries if not entry.is_terminal_modifier_like]
        if not include_n_terminal_only:
            entries = [entry for entry in entries if not entry.is_n_terminal_only]
        return entries

    def list_categories(self) -> List[str]:
        """Lists all categories"""
        return list(self.categories.keys())

    def list_all_tags(self) -> List[str]:
        """Lists all tags in use"""
        tags = set()
        for entry in self.entries.values():
            tags.update(entry.tags)
        return sorted(tags)

    def _normalize_code(self, code: str) -> str:
        """Normalizes an NCAA code (ensures it has angle brackets)"""
        if not code.startswith("<"):
            code = f"<{code}>"
        return code

    @staticmethod
    def _canonical_token(code: str) -> str:
        """Normalizes a token into an alias lookup key (keeping alphanumeric characters only)"""
        inner = str(code).strip()
        if inner.startswith("<") and inner.endswith(">"):
            inner = inner[1:-1]
        inner = inner.upper().replace("_", "-")
        return re.sub(r"[^A-Z0-9]", "", inner)

    def _build_default_token_aliases(self) -> Dict[str, str]:
        """
        Common NCAA naming alias mapping for residue token normalization.

        Notes:
        - Only handles naming-layer inconsistencies, e.g. `<L-CHA>` vs `<Cha>`.
        - The mapping target must be a stable library-internal token; if absent from the library, it is simply ignored downstream.
        """
        return {
            self._canonical_token("<L-CHA>"): "<CHA>",
            self._canonical_token("<L-BIP>"): "<L-Bip>",
            self._canonical_token("<BIP>"): "<L-Bip>",
            self._canonical_token("<FU>"): "<4-CF3-PHE>",
        }

    def _get_d_type_smiles(self, d_code: str) -> Optional[str]:
        """
        Generates the SMILES for a D-type amino acid (via chirality inversion)

        Args:
            d_code: D-type code (e.g. '<D-ALA>')

        Returns:
            SMILES with inverted chirality
        """
        if d_code in self.entries:
            return self.entries[d_code].smiles

        base_name = d_code.replace("<D-", "<").replace("<d-", "<")
        l_code = f'<L-{base_name.strip("<>")}>'.upper()

        candidates = [base_name, l_code]

        for candidate in candidates:
            if candidate in self.entries:
                l_smiles = self.entries[candidate].smiles
                return self._flip_chirality(l_smiles)

        logger.warning(f"Could not find the corresponding L-type for D-type amino acid: {d_code}")
        return None

    @staticmethod
    def _flip_chirality(smiles: str) -> str:
        """Return the D (alpha-inverted) form of a standard residue SMILES.

        Only the alpha centre is inverted: beta centres of isoleucine and
        threonine must retain their natural configuration, so a textual
        ``@``/``@@`` swap is not a valid D/L conversion.
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        pattern = Chem.MolFromSmarts("[NX3;H2,H1][C;H1]([!#1])[CX3](=O)[OX2H1,OX1-]")
        matches = mol.GetSubstructMatches(pattern)
        if not matches:
            return smiles
        alpha = mol.GetAtomWithIdx(matches[0][1])
        if alpha.GetChiralTag() not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                        Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            return smiles
        alpha.InvertChirality()
        return Chem.MolToSmiles(mol, isomericSmiles=True)


_global_manager: Optional[NcaaLibraryManager] = None


def get_library_manager(force_reload: bool = False) -> NcaaLibraryManager:
    """
    Gets the global library manager instance (singleton pattern)

    Args:
        force_reload: whether to force a reload

    Returns:
        An NcaaLibraryManager instance
    """
    global _global_manager
    if _global_manager is None or force_reload:
        _global_manager = NcaaLibraryManager()
    return _global_manager
