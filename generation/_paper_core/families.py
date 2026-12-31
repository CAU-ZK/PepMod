

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "family_config.yaml"
_DEFAULT_NATURAL_ROLE_VOCAB: Dict[str, Tuple[str, ...]] = {
    "CAT": ("R", "K", "H"),
    "ARO": ("W", "F", "Y"),
    "HYD": ("L", "I", "V", "A", "M"),
    "POL": ("S", "T", "N", "Q", "G"),
    "CON": ("P",),
    "connector": ("K", "R", "W", "F", "Y", "L", "I", "V"),
    "aliphatic_soft": ("A", "V", "I", "L", "M", "P", "C"),
    "charge_strong": ("R", "K"),
}


@dataclass(frozen=True)
class RolePatternTemplate:

    name: str
    roles: Tuple[str, ...]
    weight: float = 1.0
    symmetry: str = "none"
    role_weight_overrides: Dict[str, Dict[str, float]] = field(
        default_factory=dict,
    )
    n_terminal_mod_weight_overrides: Dict[str, Dict[str, Dict[str, float]]] = field(
        default_factory=dict,
    )
    position_weight_overrides: Dict[int, Dict[str, float]] = field(
        default_factory=dict,
    )
    ncaa_density_range: Optional[Tuple[float, float]] = None

    @property
    def length(self) -> int:
        return len(self.roles)


@dataclass(frozen=True)
class FamilyLengthBandProfile:

    min_length: int
    max_length: int
    ncaa_density_range: Optional[Tuple[float, float]] = None
    repeat_bonus: float = 1.0
    pattern_weight_multiplier: float = 1.0
    extension_unit_roles: Tuple[str, ...] = ()
    connector_roles: Tuple[str, ...] = ()
    connector_interval: int = 0
    preserve_prefix_length: int = 0
    preserve_suffix_length: int = 0

    def contains(self, length: int) -> bool:
        return self.min_length <= int(length) <= self.max_length


@dataclass(frozen=True)
class DirectAssemblyFamilyProfile:

    family_id: str
    display_name: str
    description: str
    length_range: Tuple[int, int]
    ncaa_density_range: Tuple[float, float]
    role_patterns: Tuple[RolePatternTemplate, ...]
    abbreviation: str = ""
    minimum_net_charge: float = 1.0
    ncaa_weight_scale: float = 1.0
    long_length_density_range: Optional[Tuple[float, float]] = None
    length_band_profiles: Tuple[FamilyLengthBandProfile, ...] = field(
        default_factory=tuple,
    )
    n_terminal_mod_bias: Dict[str, float] = field(default_factory=dict)
    lipidation_required: bool = False
    role_weight_overrides: Dict[str, Dict[str, float]] = field(
        default_factory=dict,
    )
    topology_coverage: Dict[str, float] = field(default_factory=dict)


class DirectAssemblyFamilyRegistry:

    def __init__(
        self,
        profiles: Sequence[DirectAssemblyFamilyProfile],
        natural_role_sets: Dict[str, Set[str]] | None = None,
    ) -> None:
        self._profiles = {p.family_id: p for p in profiles}
        self._natural_role_sets = {
            key: set(values)
            for key, values in (natural_role_sets or _default_natural_role_sets()).items()
        }

    @property
    def natural_role_sets(self) -> Dict[str, Set[str]]:
        return {key: set(values) for key, values in self._natural_role_sets.items()}

    @classmethod
    def load_default(
        cls,
        config_path: str | Path | None = None,
    ) -> DirectAssemblyFamilyRegistry:
        """Load family profiles from a YAML configuration."""
        config_path = _DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(
                f"Family configuration file not found: {config_path}",
            )
        with open(config_path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise ValueError(f"Family configuration must be a YAML mapping: {config_path}")
        return cls(
            _parse_families(raw),
            natural_role_sets=_parse_natural_role_sets(raw),
        )

    def get_profile(
        self,
        family_id: str,
    ) -> Optional[DirectAssemblyFamilyProfile]:
        return self._profiles.get(family_id)

    def get_all_profiles(self) -> Sequence[DirectAssemblyFamilyProfile]:
        return list(self._profiles.values())

    def list_family_ids(self) -> List[str]:
        return list(self._profiles.keys())

    def select_family(
        self,
        weights: Dict[str, float] | None,
        rng: "random.Random",  # noqa: F821
    ) -> DirectAssemblyFamilyProfile:
        profiles = list(self._profiles.values())
        if not profiles:
            raise ValueError("No family profiles are registered")

        if weights:
            w = [weights.get(p.family_id, 1.0) for p in profiles]
        else:
            w = [1.0] * len(profiles)

        if not any(weight > 0.0 for weight in w):
            w = [1.0] * len(profiles)

        chosen = rng.choices(profiles, weights=w, k=1)[0]
        return chosen


def _default_natural_role_sets() -> Dict[str, Set[str]]:
    return {
        key: {str(item).strip().upper() for item in values if str(item).strip()}
        for key, values in _DEFAULT_NATURAL_ROLE_VOCAB.items()
    }


def _parse_natural_role_sets(raw: Dict[str, Any]) -> Dict[str, Set[str]]:
    payload = raw.get("natural_role_vocab") or {}
    resolved = _default_natural_role_sets()
    if not isinstance(payload, dict):
        return resolved

    for key, fallback in resolved.items():
        raw_values = payload.get(key)
        if not isinstance(raw_values, list):
            continue
        values = {
            str(item).strip().upper()
            for item in raw_values
            if str(item).strip()
        }
        if values:
            resolved[key] = values
    return resolved


def _parse_families(
    raw: Dict[str, Any],
) -> List[DirectAssemblyFamilyProfile]:
    families_raw = raw.get("families", {})
    if not isinstance(families_raw, dict):
        raise ValueError("The YAML field 'families' must be a mapping")

    profiles: List[DirectAssemblyFamilyProfile] = []
    for fid, fdata in families_raw.items():
        profiles.append(_parse_one_family(fid, fdata))
    return profiles


def _parse_one_family(
    family_id: str,
    data: Dict[str, Any],
) -> DirectAssemblyFamilyProfile:
    if "d_chirality_probability" in data:
        raise ValueError(
            f"Family {family_id}: d_chirality_probability is unsupported. "
            "Specify D-residues with explicit <D-*> tokens."
        )
    length_range = tuple(data.get("length_range", [4, 10]))
    ncaa_range = tuple(data.get("ncaa_density_range", [0.0, 0.5]))
    long_ncaa_range = data.get("long_length_density_range")
    length_band_profiles = _parse_length_band_profiles(
        data.get("length_band_profiles", []),
    )

    patterns: List[RolePatternTemplate] = []
    for pdata in data.get("role_patterns", []):
        if "d_chirality_probability" in pdata:
            raise ValueError(
                f"Family {family_id}, pattern {pdata.get('name', '')!r}: "
                "d_chirality_probability is unsupported. Specify D-residues with explicit <D-*> tokens."
            )
        pattern_role_overrides = pdata.get("role_weight_overrides", {})
        pattern_n_mod_overrides = pdata.get("n_terminal_mod_weight_overrides", {})
        pattern_position_overrides = pdata.get("position_weight_overrides", {})
        pattern_ncaa_range = pdata.get("ncaa_density_range")
        patterns.append(
            RolePatternTemplate(
                name=pdata["name"],
                roles=tuple(pdata["roles"]),
                weight=float(pdata.get("weight", 1.0)),
                symmetry=pdata.get("symmetry", "none"),
                role_weight_overrides=(
                    {k: dict(v) for k, v in pattern_role_overrides.items()}
                    if pattern_role_overrides
                    else {}
                ),
                n_terminal_mod_weight_overrides=(
                    {
                        str(mod): {role: dict(weights) for role, weights in role_map.items()}
                        for mod, role_map in pattern_n_mod_overrides.items()
                    }
                    if pattern_n_mod_overrides
                    else {}
                ),
                position_weight_overrides=(
                    {int(k): dict(v) for k, v in pattern_position_overrides.items()}
                    if pattern_position_overrides
                    else {}
                ),
                ncaa_density_range=(
                    (float(pattern_ncaa_range[0]), float(pattern_ncaa_range[1]))
                    if pattern_ncaa_range is not None
                    else None
                ),
            ),
        )

    n_mod_bias = data.get("n_terminal_mod_bias", {})
    role_overrides = data.get("role_weight_overrides", {})
    topology_coverage = {
        str(name): float(weight)
        for name, weight in (data.get("topology_coverage", {}) or {}).items()
    }
    known_patterns = {pattern.name for pattern in patterns}
    unknown_topologies = sorted(set(topology_coverage) - known_patterns)
    if unknown_topologies:
        raise ValueError(
            f"Family {family_id}: topology_coverage references unknown patterns: "
            f"{', '.join(unknown_topologies)}"
        )
    if any(weight < 0.0 for weight in topology_coverage.values()):
        raise ValueError(f"Family {family_id}: topology_coverage weights must be nonnegative")
    if topology_coverage and not any(weight > 0.0 for weight in topology_coverage.values()):
        raise ValueError(f"Family {family_id}: topology_coverage requires at least one positive weight")

    return DirectAssemblyFamilyProfile(
        family_id=family_id,
        display_name=data.get("display_name", family_id),
        description=data.get("description", ""),
        length_range=(int(length_range[0]), int(length_range[1])),
        ncaa_density_range=(float(ncaa_range[0]), float(ncaa_range[1])),
        role_patterns=tuple(patterns),
        abbreviation=str(data.get("abbreviation") or family_id.upper()),
        minimum_net_charge=float(data.get("minimum_net_charge", 1.0)),
        ncaa_weight_scale=float(data.get("ncaa_weight_scale", 1.0)),
        long_length_density_range=(
            (float(long_ncaa_range[0]), float(long_ncaa_range[1]))
            if long_ncaa_range is not None
            else None
        ),
        length_band_profiles=tuple(length_band_profiles),
        n_terminal_mod_bias=dict(n_mod_bias) if n_mod_bias else {},
        lipidation_required=bool(data.get("lipidation_required", False)),
        role_weight_overrides=(
            {k: dict(v) for k, v in role_overrides.items()}
            if role_overrides
            else {}
        ),
        topology_coverage=topology_coverage,
    )


def _parse_length_band_profiles(
    raw_profiles: Sequence[Dict[str, Any]],
) -> List[FamilyLengthBandProfile]:
    resolved: List[FamilyLengthBandProfile] = []
    if not isinstance(raw_profiles, Sequence):
        return resolved

    for raw in raw_profiles:
        if not isinstance(raw, dict):
            continue
        if "d_chirality_scale" in raw:
            raise ValueError(
                "Length-band option d_chirality_scale is unsupported. "
                "Specify D-residues with explicit <D-*> tokens."
            )
        ncaa_range = raw.get("ncaa_density_range")
        resolved.append(
            FamilyLengthBandProfile(
                min_length=int(raw["min_length"]),
                max_length=int(raw["max_length"]),
                ncaa_density_range=(
                    (float(ncaa_range[0]), float(ncaa_range[1]))
                    if ncaa_range is not None
                    else None
                ),
                repeat_bonus=float(raw.get("repeat_bonus", 1.0)),
                pattern_weight_multiplier=float(
                    raw.get("pattern_weight_multiplier", 1.0),
                ),
                extension_unit_roles=tuple(
                    str(role).strip()
                    for role in raw.get("extension_unit_roles", [])
                    if str(role).strip()
                ),
                connector_roles=tuple(
                    str(role).strip()
                    for role in raw.get("connector_roles", [])
                    if str(role).strip()
                ),
                connector_interval=max(int(raw.get("connector_interval", 0)), 0),
                preserve_prefix_length=max(
                    int(raw.get("preserve_prefix_length", 0)),
                    0,
                ),
                preserve_suffix_length=max(
                    int(raw.get("preserve_suffix_length", 0)),
                    0,
                ),
            )
        )

    resolved.sort(key=lambda item: (item.min_length, item.max_length))
    return resolved
