

from __future__ import annotations

import logging
import random
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .chemistry import ChemicalPeptideGenerator, GenerationResult
from .library import NcaaLibraryManager
from .families import DirectAssemblyFamilyProfile, DirectAssemblyFamilyRegistry, FamilyLengthBandProfile, RolePatternTemplate
from .pool import MixedCandidatePool, ResidueCandidate
from .roles import NcaaRoleResolver
from .types import LengthBandQuota

logger = logging.getLogger(__name__)
_PROGRESS_EMIT_INTERVAL = 200

_DEFAULT_C_TERMINAL_MOD = "NH2"

_LIPID_CHAIN_CODES = frozenset({
    "C2", "C4", "C6", "C8", "C10", "C12", "C14", "C16",
})


@dataclass
class TemplateSubstitutionCandidate:
    natural_template: str
    modified_core_sequence: str
    final_sequence: str
    smiles: str
    success: bool
    message: str
    source_template: str
    core_motif: str
    template_group: str
    template_type: str
    subspace: str
    family_id: str
    family_label: str
    template_role_pattern: str
    template_role_pattern_compact: str
    template_role_anchor_signature: str
    strategy_name: str
    ncaa_ratio: float
    n_terminal_mod: str
    c_terminal_mod: str
    residue_length: int
    ncaa_count: int
    d_residue_count: int
    family_abbreviation: str = ""
    estimated_net_charge: float = 0.0
    derivation_root: str = ""
    derivation_stage: str = "stage4_terminal"
    parent_sequence: str = ""
    stage_path: str = ""
    applied_transform: str = ""
    applied_strategy: str = ""
    is_terminal_candidate: bool = True
    template_generation: int = 0

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.setdefault("sequence", self.modified_core_sequence)
        payload.setdefault("base_sequence", self.natural_template)
        payload.setdefault("strategy", self.strategy_name)
        return payload


def _is_lipid_mod(mod: Optional[str]) -> bool:
    """Return whether the N-terminal modifier is a supported lipid chain."""
    if not mod:
        return False
    return mod in _LIPID_CHAIN_CODES


class DirectAssemblyEngine:


    def __init__(
        self,
        library: NcaaLibraryManager,
        family_registry: DirectAssemblyFamilyRegistry,
        seed: int | None = None,
    ) -> None:
        self._library = library
        self._family_registry = family_registry
        self._role_resolver = NcaaRoleResolver(library)
        self._chemical_generator = ChemicalPeptideGenerator(library=library)
        self._natural_role_sets = family_registry.natural_role_sets
        self._rng = random.Random(seed)
        self.last_run_stats: Dict[str, int] = {
            "attempt_count": 0,
            "success_count": 0,
        }

    def generate_candidates(
        self,
        *,
        families: tuple[str, ...] = (),
        family_weights: Dict[str, float] | None = None,
        variants_per_family: int = 50,
        target_count: int | None = None,
        similarity_dedup_min_distance: int = 0,
        ncaa_density_override: Tuple[float, float] | None = None,
        length_band_quotas: Tuple[LengthBandQuota, ...] | None = None,
        family_length_band_quotas: Dict[str, Tuple[LengthBandQuota, ...]] | None = None,
        natural_residue_min_weight: float = 0.05,
        export_derivation_stages: bool = False,
        progress_callback: Callable[[Dict[str, Any]], None] | None = None,
    ) -> List[TemplateSubstitutionCandidate]:
        if families:
            active_profiles = [
                p
                for fid in families
                if (p := self._family_registry.get_profile(fid)) is not None
            ]
            if not active_profiles:
                raise ValueError(f"No registered families match the requested IDs: {families}")
        else:
            active_profiles = list(self._family_registry.get_all_profiles())

        candidates: List[TemplateSubstitutionCandidate] = []
        success_count = 0
        total_attempts = 0
        seen_success_keys: set[str] = set()

        if similarity_dedup_min_distance > 0:
            logger.warning(
                "Direct assembly ignores similarity_dedup_min_distance=%s.",
                similarity_dedup_min_distance,
            )

        if target_count is not None:
            per_family_counts = self._build_per_family_counts(
                active_profiles=active_profiles,
                family_weights=family_weights,
                target_count=target_count,
            )
        else:
            per_family_counts = {
                p.family_id: variants_per_family for p in active_profiles
            }

        total_families = len(active_profiles)
        for family_index, profile in enumerate(active_profiles, start=1):
            family_target = per_family_counts[profile.family_id]
            resolved_length_band_quotas = self._resolve_length_band_quotas_for_family(
                profile,
                length_band_quotas=length_band_quotas,
                family_length_band_quotas=family_length_band_quotas,
            )
            band_targets = self._build_family_length_band_targets(
                profile,
                family_target=family_target,
                length_band_quotas=resolved_length_band_quotas,
            )
            short_band_target = sum(
                int(band["remaining"])
                for band in band_targets
                if int(band["min_length"]) >= 4 and int(band["max_length"]) <= 10
            )
            topology_targets = self._build_topology_targets(
                profile,
                short_band_target=short_band_target,
            )

            family_success = 0
            family_attempts = 0
            max_attempts = max(family_target * 20, 200)

            if progress_callback is not None:
                progress_callback(
                    {
                        "status": "running",
                        "family_id": profile.family_id,
                        "family_index": family_index,
                        "family_total": total_families,
                        "family_target": family_target,
                        "family_success_count": family_success,
                        "family_attempt_count": family_attempts,
                        "family_max_attempts": max_attempts,
                        "total_success_count": success_count,
                        "total_attempt_count": total_attempts,
                    }
                )

            while family_success < family_target and family_attempts < max_attempts:
                family_attempts += 1
                total_attempts += 1
                target_length = self._sample_target_length_from_band_targets(band_targets)
                target_topology = None
                if target_length is not None and target_length <= 10:
                    target_topology = self._sample_topology_target(topology_targets)
                    if target_topology is not None:
                        pattern = next(
                            p for p in profile.role_patterns if p.name == target_topology
                        )
                        target_length = max(target_length, pattern.length)

                candidate = self._generate_one(
                    profile,
                    ncaa_density_override=ncaa_density_override,
                    target_length=target_length,
                    target_pattern_name=target_topology,
                    natural_residue_min_weight=natural_residue_min_weight,
                )

                if (
                    progress_callback is not None
                    and family_attempts % _PROGRESS_EMIT_INTERVAL == 0
                ):
                    progress_callback(
                        {
                            "status": "running",
                            "family_id": profile.family_id,
                            "family_index": family_index,
                            "family_total": total_families,
                            "family_target": family_target,
                            "family_success_count": family_success,
                            "family_attempt_count": family_attempts,
                            "family_max_attempts": max_attempts,
                            "total_success_count": success_count,
                            "total_attempt_count": total_attempts,
                        }
                    )

                if candidate is not None:
                    if candidate.success:
                        dedup_key = self._make_success_key(candidate)
                        if dedup_key in seen_success_keys:
                            continue
                        seen_success_keys.add(dedup_key)
                        family_success += 1
                        success_count += 1
                        self._consume_length_band_target(band_targets, candidate.residue_length)
                        if candidate.residue_length <= 10:
                            self._consume_topology_target(
                                topology_targets,
                                getattr(candidate, "core_motif", ""),
                            )
                    candidates.append(candidate)

            if progress_callback is not None:
                progress_callback(
                    {
                        "status": "running",
                        "family_id": profile.family_id,
                        "family_index": family_index,
                        "family_total": total_families,
                        "family_target": family_target,
                        "family_success_count": family_success,
                        "family_attempt_count": family_attempts,
                        "family_max_attempts": max_attempts,
                        "total_success_count": success_count,
                        "total_attempt_count": total_attempts,
                    }
                )

            logger.info(
                "%s: %d attempts, %d/%d successful candidates",
                profile.family_id,
                family_attempts,
                family_success,
                family_target,
            )

        self.last_run_stats = {
            "attempt_count": int(total_attempts),
            "success_count": int(success_count),
        }
        logger.info(
            "%d candidates returned, %d successful",
            len(candidates),
            success_count,
        )
        return candidates

    def _build_per_family_counts(
        self,
        *,
        active_profiles: List[DirectAssemblyFamilyProfile],
        family_weights: Dict[str, float] | None,
        target_count: int,
    ) -> Dict[str, int]:
        if target_count <= 0:
            return {profile.family_id: 0 for profile in active_profiles}

        raw_weights = [
            max(
                float(family_weights.get(profile.family_id, 1.0))
                if family_weights is not None
                else 1.0,
                0.0,
            )
            for profile in active_profiles
        ]
        total_weight = sum(raw_weights)
        if total_weight <= 0:
            raw_weights = [1.0] * len(active_profiles)
            total_weight = float(len(active_profiles))

        raw_counts = [
            target_count * weight / total_weight
            for weight in raw_weights
        ]
        base_counts = [int(value) for value in raw_counts]
        remainder = target_count - sum(base_counts)
        ranked_remainders = sorted(
            (
                raw_counts[index] - base_counts[index],
                index,
            )
            for index in range(len(active_profiles))
        )
        for _, index in reversed(ranked_remainders[-remainder:]) if remainder > 0 else []:
            base_counts[index] += 1

        return {
            profile.family_id: base_counts[index]
            for index, profile in enumerate(active_profiles)
        }

    def _generate_one(
        self,
        profile: DirectAssemblyFamilyProfile,
        *,
        ncaa_density_override: Tuple[float, float] | None = None,
        target_length: int | None = None,
        target_pattern_name: str | None = None,
        natural_residue_min_weight: float = 0.05,
    ) -> Optional[TemplateSubstitutionCandidate]:
        """Assemble one candidate and validate it against the family profile."""

        n_mod = self._select_n_terminal(profile)
        has_lipid = _is_lipid_mod(n_mod)

        pattern = self._select_pattern(
            profile,
            has_lipid=has_lipid,
            target_length=target_length,
            target_pattern_name=target_pattern_name,
        )

        pool = self._build_pool_for_pattern(
            profile,
            pattern,
            n_terminal_mod=n_mod,
            natural_residue_min_weight=natural_residue_min_weight,
        )

        if ncaa_density_override is not None:
            density_range = (
                float(ncaa_density_override[0]),
                float(ncaa_density_override[1]),
            )
        else:
            base_density_range = pattern.ncaa_density_range or profile.ncaa_density_range
            density_range = self._resolve_length_aware_density_range(
                profile,
                pattern,
                base_density_range,
            )
        filled = self._fill_positions(profile, pattern, density_range, pool)

        c_mod = _DEFAULT_C_TERMINAL_MOD
        net_charge = self._estimate_net_charge(
            filled,
            n_terminal_mod=n_mod,
            c_terminal_mod=c_mod,
        )
        if net_charge < profile.minimum_net_charge:
            return None

        return self._assemble_and_validate(
            filled, n_mod, c_mod, profile, pattern,
        )


    def _select_n_terminal(
        self,
        profile: DirectAssemblyFamilyProfile,
    ) -> Optional[str]:
        """Select an N-terminal modifier using the family weights."""
        bias = profile.n_terminal_mod_bias
        if not bias:
            return None

        mods = list(bias.keys())
        weights = [max(float(bias[m]), 0.0) for m in mods]
        if not any(weight > 0.0 for weight in weights):
            lipid_mods = [mod for mod in mods if _is_lipid_mod(mod)]
            if profile.lipidation_required and lipid_mods:
                return max(lipid_mods, key=lambda mod: float(bias.get(mod, 0.0)))
            return mods[0]

        chosen = self._rng.choices(mods, weights=weights, k=1)[0]

        if chosen.lower() == "none" or not chosen.strip():
            chosen = None

        if profile.lipidation_required and not _is_lipid_mod(chosen):
            lipid_mods = {k: v for k, v in bias.items() if _is_lipid_mod(k)}
            if lipid_mods:
                chosen = max(lipid_mods, key=lipid_mods.get)

        return chosen


    def _select_pattern(
        self,
        profile: DirectAssemblyFamilyProfile,
        *,
        has_lipid: bool = False,
        target_length: int | None = None,
        target_pattern_name: str | None = None,
    ) -> RolePatternTemplate:
        """Select a role pattern for the requested length and lipidation state."""
        patterns = profile.role_patterns
        if not patterns:
            raise ValueError(f"Family {profile.family_id} has no role patterns")

        if target_pattern_name is not None:
            base_pattern = next(
                (p for p in patterns if p.name == target_pattern_name),
                None,
            )
            if base_pattern is None:
                raise ValueError(f"Unknown role pattern {target_pattern_name!r} for family {profile.family_id}")
            if target_length is not None and base_pattern.length < target_length:
                selected = self._expand_pattern_to_length(
                    profile,
                    base_pattern,
                    target_length=target_length,
                )
            else:
                selected = base_pattern
            return selected
        if target_length is not None:
            target_length = max(profile.length_range[0], min(int(target_length), profile.length_range[1]))
            valid = self._enumerate_target_length_patterns(
                profile,
                target_length=target_length,
            )
        else:
            lo, hi = profile.length_range
            valid = [(p, p.weight) for p in patterns if lo <= p.length <= hi]
            if not valid:
                logger.warning(
                    "%s: No role patterns in length_range=%s. Using all family patterns.",
                    profile.family_id,
                    profile.length_range,
                )
                valid = [(p, p.weight) for p in patterns]

        if not valid:
            logger.warning(
                "%s: No matching role patterns. Using all family patterns.",
                profile.family_id,
            )
            valid = [(p, p.weight) for p in patterns]

        patterns_f, weights = zip(*valid)

        weights = list(weights)
        if has_lipid:
            for i, p in enumerate(patterns_f):
                if "HYD" not in p.roles:
                    weights[i] *= 1.5

        for i, p in enumerate(patterns_f):
            weights[i] *= self._length_budget_multiplier(profile, p.length)

        if not any(weight > 0.0 for weight in weights):
            return patterns_f[0]

        return self._rng.choices(list(patterns_f), weights=weights, k=1)[0]

    def _enumerate_target_length_patterns(
        self,
        profile: DirectAssemblyFamilyProfile,
        *,
        target_length: int,
    ) -> List[tuple[RolePatternTemplate, float]]:
        valid: List[tuple[RolePatternTemplate, float]] = []
        for pattern in profile.role_patterns:
            if pattern.length > target_length:
                continue
            expanded = self._expand_pattern_to_length(
                profile,
                pattern,
                target_length=target_length,
            )
            penalty = self._target_length_expansion_penalty(
                base_length=pattern.length,
                target_length=target_length,
            )
            valid.append((expanded, pattern.weight * penalty))
        return valid

    def _target_length_expansion_penalty(
        self,
        *,
        base_length: int,
        target_length: int,
    ) -> float:
        if target_length <= base_length:
            return 1.0
        return max(0.18, (base_length / max(target_length, 1)) ** 0.35)

    def _expand_pattern_to_length(
        self,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        *,
        target_length: int,
    ) -> RolePatternTemplate:
        if target_length <= pattern.length:
            return pattern

        band_profile = self._resolve_family_length_band_profile(profile, target_length)
        if band_profile is None or not band_profile.extension_unit_roles:
            return self._legacy_expand_pattern_to_length(
                profile,
                pattern,
                target_length=target_length,
            )

        prefix_len = min(int(band_profile.preserve_prefix_length), pattern.length)
        suffix_room = max(pattern.length - prefix_len, 0)
        suffix_len = min(int(band_profile.preserve_suffix_length), suffix_room)

        expanded_roles = list(pattern.roles[:prefix_len])
        source_positions = list(range(prefix_len))

        connector_interval = max(int(band_profile.connector_interval), 0)
        extension_unit = list(band_profile.extension_unit_roles)
        connector_roles = list(band_profile.connector_roles)
        repeat_count = 0

        while len(expanded_roles) + suffix_len < target_length:
            for role in extension_unit:
                if len(expanded_roles) + suffix_len >= target_length:
                    break
                expanded_roles.append(role)
                source_positions.append(-1)
            repeat_count += 1

            if (
                connector_interval <= 0
                or not connector_roles
                or repeat_count % connector_interval != 0
            ):
                continue

            for role in connector_roles:
                if len(expanded_roles) + suffix_len >= target_length:
                    break
                expanded_roles.append(role)
                source_positions.append(-1)

        if suffix_len:
            suffix_start = pattern.length - suffix_len
            suffix_roles = list(pattern.roles[suffix_start:])
            expanded_roles.extend(suffix_roles)
            source_positions.extend(range(suffix_start, pattern.length))

        expanded_roles = expanded_roles[:target_length]
        source_positions = source_positions[:target_length]

        expanded_position_overrides: Dict[int, Dict[str, float]] = {}
        for idx, source_idx in enumerate(source_positions):
            if source_idx < 0:
                continue
            base_override = pattern.position_weight_overrides.get(source_idx)
            if base_override:
                expanded_position_overrides[idx] = dict(base_override)

        return RolePatternTemplate(
            name=f"{pattern.name}__len{target_length}",
            roles=tuple(expanded_roles),
            weight=pattern.weight,
            symmetry=pattern.symmetry,
            role_weight_overrides=deepcopy(pattern.role_weight_overrides),
            n_terminal_mod_weight_overrides=deepcopy(pattern.n_terminal_mod_weight_overrides),
            position_weight_overrides=expanded_position_overrides,
            ncaa_density_range=None,
        )

    def _legacy_expand_pattern_to_length(
        self,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        *,
        target_length: int,
    ) -> RolePatternTemplate:
        expanded_roles = list(pattern.roles)
        source_positions = list(range(pattern.length))
        base_roles = list(pattern.roles)
        cursor = 0
        repeat_index = 0
        spacer_interval = 2 if target_length >= 21 else 3
        spacer_role = "CON" if profile.family_id == "crp" else "POL"

        while len(expanded_roles) < target_length:
            base_idx = cursor % len(base_roles)
            expanded_roles.append(base_roles[base_idx])
            source_positions.append(base_idx)
            cursor += 1
            if len(expanded_roles) >= target_length:
                break

            if cursor % len(base_roles) != 0 or target_length < 12:
                continue

            repeat_index += 1
            if repeat_index % spacer_interval != 0:
                continue
            if len(expanded_roles) >= target_length:
                break
            expanded_roles.append(spacer_role)
            source_positions.append(-1)

        expanded_position_overrides: Dict[int, Dict[str, float]] = {}
        for idx, source_idx in enumerate(source_positions[:target_length]):
            if source_idx < 0:
                continue
            base_override = pattern.position_weight_overrides.get(source_idx)
            if base_override:
                expanded_position_overrides[idx] = dict(base_override)

        return RolePatternTemplate(
            name=f"{pattern.name}__len{target_length}",
            roles=tuple(expanded_roles[:target_length]),
            weight=pattern.weight,
            symmetry=pattern.symmetry,
            role_weight_overrides=deepcopy(pattern.role_weight_overrides),
            n_terminal_mod_weight_overrides=deepcopy(pattern.n_terminal_mod_weight_overrides),
            position_weight_overrides=expanded_position_overrides,
            ncaa_density_range=None,
        )


    def _fill_positions(
        self,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        ncaa_density_range: Tuple[float, float],
        pool: MixedCandidatePool,
    ) -> List[ResidueCandidate]:
        n = pattern.length
        target_density = self._rng.uniform(
            ncaa_density_range[0],
            ncaa_density_range[1],
        )
        target_ncaa_count = round(target_density * n)

        filled: List[ResidueCandidate] = []
        ncaa_so_far = 0

        for i, role in enumerate(pattern.roles):
            remaining = n - i
            ncaa_remaining_needed = target_ncaa_count - ncaa_so_far

            if ncaa_remaining_needed <= 0:
                p_ncaa = 0.0
            elif ncaa_remaining_needed >= remaining:
                p_ncaa = 1.0
            else:
                p_ncaa = ncaa_remaining_needed / remaining

            candidate = self._sample_position_candidate(
                pool=pool,
                profile=profile,
                pattern=pattern,
                position=i,
                role=role,
                ncaa_probability=p_ncaa,
                previous_candidate=filled[-1] if filled else None,
            )
            filled.append(candidate)
            if candidate.is_ncaa:
                ncaa_so_far += 1

        return filled

    def _resolve_family_length_band_profile(
        self,
        profile: DirectAssemblyFamilyProfile,
        length: int,
    ) -> Optional[FamilyLengthBandProfile]:
        for band in profile.length_band_profiles:
            if band.contains(length):
                return band
        return None

    def _build_family_length_band_targets(
        self,
        profile: DirectAssemblyFamilyProfile,
        *,
        family_target: int,
        length_band_quotas: Tuple[LengthBandQuota, ...] | None,
    ) -> List[Dict[str, int]]:
        if not length_band_quotas:
            return []

        eligible = []
        for band in length_band_quotas:
            lo = max(int(band.min_length), profile.length_range[0])
            hi = min(int(band.max_length), profile.length_range[1])
            if lo > hi:
                continue
            eligible.append(
                {
                    "min_length": lo,
                    "max_length": hi,
                    "weight": max(float(band.weight), 0.0),
                    "remaining": 0,
                }
            )

        if not eligible:
            return []

        total_weight = sum(float(band["weight"]) for band in eligible if float(band["weight"]) > 0)
        if total_weight <= 0:
            uniform = family_target // len(eligible)
            for band in eligible:
                band["remaining"] = uniform
            for idx in range(family_target - uniform * len(eligible)):
                eligible[idx]["remaining"] += 1
            return eligible

        raw_counts = [
            family_target * float(band["weight"]) / total_weight
            for band in eligible
        ]
        base_counts = [int(value) for value in raw_counts]
        remainder = family_target - sum(base_counts)
        fractions = sorted(
            (
                raw_counts[idx] - base_counts[idx],
                idx,
            )
            for idx in range(len(eligible))
        )
        for idx, band in enumerate(eligible):
            band["remaining"] = base_counts[idx]
        for _, idx in reversed(fractions[-remainder:]) if remainder > 0 else []:
            eligible[idx]["remaining"] += 1
        return eligible

    def _resolve_length_band_quotas_for_family(
        self,
        profile: DirectAssemblyFamilyProfile,
        *,
        length_band_quotas: Tuple[LengthBandQuota, ...] | None,
        family_length_band_quotas: Dict[str, Tuple[LengthBandQuota, ...]] | None,
    ) -> Tuple[LengthBandQuota, ...] | None:
        if family_length_band_quotas:
            family_quotas = family_length_band_quotas.get(profile.family_id)
            if family_quotas is not None:
                return tuple(family_quotas)
        return length_band_quotas

    def _build_topology_targets(
        self,
        profile: DirectAssemblyFamilyProfile,
        *,
        short_band_target: int,
    ) -> List[Dict[str, int]]:
        if not profile.topology_coverage or short_band_target <= 0:
            return []
        names = list(profile.topology_coverage)
        weights = [max(float(profile.topology_coverage[name]), 0.0) for name in names]
        total = sum(weights)
        raw = [short_band_target * weight / total for weight in weights]
        counts = [int(value) for value in raw]
        remainder = short_band_target - sum(counts)
        fractions = sorted(
            ((raw[i] - counts[i], i) for i in range(len(names))),
            key=lambda item: (-item[0], item[1]),
        )
        for _, index in fractions[:remainder]:
            counts[index] += 1
        return [
            {"name": name, "remaining": counts[index]}
            for index, name in enumerate(names)
        ]

    def _sample_topology_target(
        self,
        topology_targets: List[Dict[str, int]],
    ) -> str | None:
        active = [target for target in topology_targets if int(target["remaining"]) > 0]
        if not active:
            return None
        selected = self._rng.choices(
            active,
            weights=[int(target["remaining"]) for target in active],
            k=1,
        )[0]
        return str(selected["name"])

    def _consume_topology_target(
        self,
        topology_targets: List[Dict[str, int]],
        core_motif: str,
    ) -> None:
        base_name = str(core_motif).split("__len", 1)[0]
        for target in topology_targets:
            if target["name"] == base_name and int(target["remaining"]) > 0:
                target["remaining"] = int(target["remaining"]) - 1
                return

    def _sample_target_length_from_band_targets(
        self,
        band_targets: List[Dict[str, int]],
    ) -> int | None:
        active = [band for band in band_targets if int(band["remaining"]) > 0]
        if not active:
            return None
        band = self._rng.choices(
            active,
            weights=[int(item["remaining"]) for item in active],
            k=1,
        )[0]
        return self._rng.randint(int(band["min_length"]), int(band["max_length"]))

    def _consume_length_band_target(
        self,
        band_targets: List[Dict[str, int]],
        actual_length: int,
    ) -> None:
        for band in band_targets:
            if (
                int(band["remaining"]) > 0
                and int(band["min_length"]) <= int(actual_length) <= int(band["max_length"])
            ):
                band["remaining"] = int(band["remaining"]) - 1
                return

    def _resolve_length_aware_density_range(
        self,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        base_range: Tuple[float, float],
    ) -> Tuple[float, float]:
        if pattern.ncaa_density_range is not None:
            return pattern.ncaa_density_range
        band = self._resolve_family_length_band_profile(profile, pattern.length)
        if band is not None and band.ncaa_density_range is not None:
            return band.ncaa_density_range
        if profile.long_length_density_range is None:
            return base_range
        length = pattern.length
        lo, hi = profile.length_range
        span = max(hi - lo, 1)
        t = max(0.0, min(1.0, (length - lo) / span))
        long_lo, long_hi = profile.long_length_density_range
        base_lo, base_hi = base_range
        return (
            base_lo + (long_lo - base_lo) * t,
            base_hi + (long_hi - base_hi) * t,
        )

    def _length_budget_multiplier(
        self,
        profile: DirectAssemblyFamilyProfile,
        length: int,
    ) -> float:
        band = self._resolve_family_length_band_profile(profile, length)
        if band is not None:
            return max(float(band.pattern_weight_multiplier), 0.05)
        if length <= 5:
            return 1.18
        if length <= 7:
            return 1.05
        if length == 8:
            return 0.92
        if length <= 10:
            return 0.72
        return 0.45

    def _resolve_length_aware_repeat_bonus(
        self,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
    ) -> float:
        band = self._resolve_family_length_band_profile(profile, pattern.length)
        if band is not None:
            return max(float(band.repeat_bonus), 0.5)
        length = pattern.length
        lo, hi = profile.length_range
        span = max(hi - lo, 1)
        t = max(0.0, min(1.0, (length - lo) / span))
        return 1.08 - 0.08 * t

    def _sample_position_candidate(
        self,
        *,
        pool: MixedCandidatePool,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        position: int,
        role: str,
        ncaa_probability: float,
        previous_candidate: ResidueCandidate | None = None,
    ) -> ResidueCandidate:
        candidates = pool.get_candidates(role)
        if not candidates:
            raise ValueError(f"No residue candidates for role {role!r}")

        pos_overrides = pattern.position_weight_overrides.get(position, {})
        if not pos_overrides:
            return pool.sample_with_ncaa_bias(role, ncaa_probability, self._rng)

        ncaa_probability = max(0.0, min(1.0, ncaa_probability))
        if ncaa_probability <= 0.0:
            candidates = [candidate for candidate in candidates if not candidate.is_ncaa] or candidates
        elif ncaa_probability >= 1.0:
            candidates = [candidate for candidate in candidates if candidate.is_ncaa] or candidates

        nat_scale = 1.0 - ncaa_probability
        ncaa_scale = ncaa_probability
        weighted_candidates: List[ResidueCandidate] = []
        weights: List[float] = []
        repeat_bonus_value = self._resolve_length_aware_repeat_bonus(profile, pattern)
        for c in candidates:
            scale = ncaa_scale if c.is_ncaa else nat_scale
            repeat_bonus = 1.0
            if (
                previous_candidate is not None
                and previous_candidate.primary_role == role
                and previous_candidate.token == c.token
            ):
                repeat_bonus = repeat_bonus_value
            override_multiplier = float(pos_overrides.get(c.token, 1.0))
            if override_multiplier <= 0.0:
                continue
            w = c.base_weight * scale * override_multiplier * repeat_bonus
            if w <= 0.0:
                continue
            weighted_candidates.append(c)
            weights.append(w)
        if not weighted_candidates:
            return pool.sample_with_ncaa_bias(role, ncaa_probability, self._rng)
        return self._rng.choices(weighted_candidates, weights=weights, k=1)[0]

    def _infer_candidate_base_aa(
        self,
        candidate: ResidueCandidate,
    ) -> str:
        if not candidate.is_ncaa:
            return str(candidate.token or "").strip().upper()
        entry = self._library.get_entry(candidate.token)
        if entry is None:
            return ""
        return str(entry.base_aa or "").strip().upper()


    _CATIONIC_BASE_AA = frozenset({"R", "K"})
    _ACIDIC_BASE_AA = frozenset({"D", "E"})

    def _estimate_net_charge(
        self,
        filled: List[ResidueCandidate],
        *,
        n_terminal_mod: Optional[str],
        c_terminal_mod: Optional[str],
    ) -> int:


        net_charge = 0
        if not n_terminal_mod:
            net_charge += 1
        if not c_terminal_mod:
            net_charge -= 1
        for candidate in filled:
            base_aa = self._infer_candidate_base_aa(candidate)
            if base_aa == "H":
                continue
            if base_aa in self._CATIONIC_BASE_AA or candidate.primary_role == "CAT":
                net_charge += 1
            elif base_aa in self._ACIDIC_BASE_AA:
                net_charge -= 1
        return net_charge

    def _make_success_key(
        self,
        candidate: TemplateSubstitutionCandidate,
    ) -> str:
        return "|".join([
            candidate.family_id,
            candidate.n_terminal_mod or "",
            candidate.modified_core_sequence,
            candidate.c_terminal_mod or "",
        ])


    def _assemble_and_validate(
        self,
        filled: List[ResidueCandidate],
        n_terminal_mod: Optional[str],
        c_terminal_mod: Optional[str],
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
    ) -> Optional[TemplateSubstitutionCandidate]:
        tokens = [c.token for c in filled]

        result: GenerationResult = self._chemical_generator.generate_from_tokens(
            tokens=tokens,
            n_terminal_mod=n_terminal_mod,
            c_terminal_mod=c_terminal_mod,
        )

        return self._build_candidate_output(
            filled, n_terminal_mod, c_terminal_mod,
            profile, pattern, result,
        )

    def _build_candidate_output(
        self,
        filled: List[ResidueCandidate],
        n_terminal_mod: Optional[str],
        c_terminal_mod: Optional[str],
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        gen_result: GenerationResult,
    ) -> TemplateSubstitutionCandidate:
        role_pattern_str = "-".join(c.primary_role for c in filled)
        token_sequence = "-".join(c.token for c in filled)

        ncaa_count = sum(1 for c in filled if c.is_ncaa)
        d_count = sum(1 for c in filled if c.is_d_type)
        total = len(filled)

        sequence = gen_result.sequence if gen_result.success else token_sequence
        smiles = gen_result.smiles if gen_result.success else ""

        anchor_sig = _compute_anchor_signature(filled)
        has_lipid = _is_lipid_mod(n_terminal_mod)
        estimated_net_charge = self._estimate_net_charge(
            filled,
            n_terminal_mod=n_terminal_mod,
            c_terminal_mod=c_terminal_mod,
        )

        return TemplateSubstitutionCandidate(
            natural_template=f"[direct:{profile.family_id}:{pattern.name}]",
            modified_core_sequence=token_sequence,
            final_sequence=sequence,
            smiles=smiles,
            success=gen_result.success,
            message=gen_result.message,
            source_template=f"direct_assembly:{profile.family_id}",
            core_motif=pattern.name,
            template_group=profile.family_id,
            template_type=f"direct_{profile.family_id}",
            subspace=f"direct_{profile.family_id}",
            family_id=profile.family_id,
            family_label=profile.display_name,
            template_role_pattern=role_pattern_str,
            template_role_pattern_compact=role_pattern_str.replace("-", ""),
            template_role_anchor_signature=anchor_sig,
            strategy_name="direct_assembly",
            ncaa_ratio=ncaa_count / total if total > 0 else 0.0,
            n_terminal_mod=n_terminal_mod or "",
            c_terminal_mod=c_terminal_mod or "",
            residue_length=total,
            ncaa_count=ncaa_count,
            d_residue_count=d_count,
            family_abbreviation=(profile.abbreviation or profile.family_id.upper()),
            estimated_net_charge=estimated_net_charge,
            derivation_root=f"direct:{profile.family_id}",
            derivation_stage="direct_assembly",
            parent_sequence="",
            stage_path="stage0_n_mod>stage1_pattern>stage2_fill>stage3_assemble",
            applied_transform=f"direct_assembly{'+lipid' if has_lipid else ''}",
            applied_strategy="direct_assembly",
            is_terminal_candidate=True,
            template_generation=0,
        )

    def _build_pool_for_pattern(
        self,
        profile: DirectAssemblyFamilyProfile,
        pattern: RolePatternTemplate,
        n_terminal_mod: str | None = None,
        natural_residue_min_weight: float = 0.05,
    ) -> MixedCandidatePool:
        merged_overrides = deepcopy(profile.role_weight_overrides)
        for role, overrides in pattern.role_weight_overrides.items():
            merged_overrides.setdefault(role, {})
            merged_overrides[role].update(overrides)

        if n_terminal_mod and n_terminal_mod in pattern.n_terminal_mod_weight_overrides:
            n_mod_overrides = pattern.n_terminal_mod_weight_overrides[n_terminal_mod]
            for role, overrides in n_mod_overrides.items():
                merged_overrides.setdefault(role, {})
                merged_overrides[role].update(overrides)

        return MixedCandidatePool(
            role_resolver=self._role_resolver,
            natural_role_sets=self._natural_role_sets,
            ncaa_weight_scale=profile.ncaa_weight_scale,
            natural_weight_floor=natural_residue_min_weight,
            role_weight_overrides=merged_overrides,
        )


def _compute_anchor_signature(filled: List[ResidueCandidate]) -> str:
    """Record the positions of aromatic and cationic anchors."""
    parts: List[str] = []
    for i, c in enumerate(filled):
        if c.primary_role in ("ARO", "CAT"):
            parts.append(f"{c.primary_role}{i}")
    return "_".join(parts) if parts else "none"
