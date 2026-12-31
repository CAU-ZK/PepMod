

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Set

if TYPE_CHECKING:
    from .library import NcaaEntry
    from .roles import NcaaRoleResolver

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResidueCandidate:

    token: str
    is_ncaa: bool
    is_d_type: bool
    primary_role: str
    base_weight: float = 1.0


class MixedCandidatePool:


    def __init__(
        self,
        role_resolver: NcaaRoleResolver,
        natural_role_sets: Dict[str, Set[str]],
        *,
        ncaa_weight_scale: float = 1.0,
        d_type_weight_scale: float = 0.5,
        natural_weight_floor: float = 0.05,
        role_weight_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self._pools: Dict[str, List[ResidueCandidate]] = {}
        self._build_pools(
            role_resolver,
            natural_role_sets,
            ncaa_weight_scale,
            d_type_weight_scale,
            natural_weight_floor,
            role_weight_overrides or {},
        )

    def get_candidates(self, role: str) -> List[ResidueCandidate]:
        return list(self._pools.get(role, []))

    def sample(
        self,
        role: str,
        rng: random.Random,
    ) -> ResidueCandidate:
        candidates = self._pools.get(role)
        if not candidates:
            raise ValueError(f"No residue candidates for role {role!r}")
        weights = [c.base_weight for c in candidates]
        return rng.choices(candidates, weights=weights, k=1)[0]

    def sample_with_ncaa_bias(
        self,
        role: str,
        ncaa_probability: float,
        rng: random.Random,
    ) -> ResidueCandidate:

        candidates = self._pools.get(role)
        if not candidates:
            raise ValueError(f"No residue candidates for role {role!r}")

        ncaa_probability = max(0.0, min(1.0, ncaa_probability))
        if ncaa_probability <= 0.0:
            natural_candidates = [c for c in candidates if not c.is_ncaa]
            if natural_candidates:
                return rng.choices(
                    natural_candidates,
                    weights=[c.base_weight for c in natural_candidates],
                    k=1,
                )[0]
            ncaa_candidates = [c for c in candidates if c.is_ncaa]
            if ncaa_candidates:
                return rng.choices(
                    ncaa_candidates,
                    weights=[c.base_weight for c in ncaa_candidates],
                    k=1,
                )[0]
        if ncaa_probability >= 1.0:
            ncaa_candidates = [c for c in candidates if c.is_ncaa]
            if ncaa_candidates:
                return rng.choices(
                    ncaa_candidates,
                    weights=[c.base_weight for c in ncaa_candidates],
                    k=1,
                )[0]
            natural_candidates = [c for c in candidates if not c.is_ncaa]
            if natural_candidates:
                return rng.choices(
                    natural_candidates,
                    weights=[c.base_weight for c in natural_candidates],
                    k=1,
                )[0]

        nat_scale = 1.0 - ncaa_probability
        ncaa_scale = ncaa_probability

        weights = [
            c.base_weight * (ncaa_scale if c.is_ncaa else nat_scale)
            for c in candidates
        ]
        if not any(weight > 0.0 for weight in weights):
            return rng.choices(candidates, weights=[c.base_weight for c in candidates], k=1)[0]
        return rng.choices(candidates, weights=weights, k=1)[0]


    def _build_pools(
        self,
        role_resolver: NcaaRoleResolver,
        natural_role_sets: Dict[str, Set[str]],
        ncaa_weight_scale: float,
        d_type_weight_scale: float,
        natural_weight_floor: float,
        role_weight_overrides: Dict[str, Dict[str, float]],
    ) -> None:
        from .roles import ROLES

        ncaa_index = role_resolver.build_mixed_role_index()
        library = role_resolver._library

        for role in ROLES:
            candidates: List[ResidueCandidate] = []
            added_codes: Set[str] = set()

            natural_set = natural_role_sets.get(role, set())
            overrides = role_weight_overrides.get(role, {})
            for aa in sorted(natural_set):
                if aa in overrides:
                    w = float(overrides[aa])
                    if w <= 0.0:
                        continue
                    w = max(w, float(natural_weight_floor))
                else:
                    w = max(1.0, float(natural_weight_floor))
                candidates.append(
                    ResidueCandidate(
                        token=aa,
                        is_ncaa=False,
                        is_d_type=False,
                        primary_role=role,
                        base_weight=w,
                    ),
                )

            for entry in ncaa_index.get(role, []):
                w = ncaa_weight_scale
                has_explicit_override = False
                entry_key = f"<{entry.code}>"
                if entry_key in overrides:
                    w = overrides[entry_key]
                    has_explicit_override = True
                elif entry.code in overrides:
                    w = overrides[entry.code]
                    has_explicit_override = True
                if has_explicit_override and float(w) <= 0.0:
                    continue

                if entry.is_d_type and not has_explicit_override:
                    w *= d_type_weight_scale
                if float(w) <= 0.0:
                    continue

                candidates.append(
                    ResidueCandidate(
                        token=entry.code,
                        is_ncaa=True,
                        is_d_type=entry.is_d_type,
                        primary_role=role,
                        base_weight=float(w),
                    ),
                )
                added_codes.add(entry.code)

            for key, w in overrides.items():
                if not (key.startswith("<") and key.endswith(">")):
                    continue
                code = key[1:-1]
                if code in added_codes or key in added_codes:
                    continue
                entry = library.get_entry(code)
                if entry is None:
                    logger.debug(
                        "Skipping override %s for role %s because the residue is absent from the library.",
                        key, role,
                    )
                    continue
                if float(w) <= 0.0:
                    continue
                effective_w = w
                candidates.append(
                    ResidueCandidate(
                        token=entry.code,
                        is_ncaa=True,
                        is_d_type=entry.is_d_type,
                        primary_role=role,
                        base_weight=float(effective_w),
                    ),
                )
                added_codes.add(entry.code)
                logger.debug(
                    "Added residue %s to role %s (weight=%.2f)",
                    code, role, effective_w,
                )

            self._pools[role] = candidates

            logger.debug(
                "MixedCandidatePool: %s = %d natural + %d NCAA",
                role,
                sum(1 for c in candidates if not c.is_ncaa),
                sum(1 for c in candidates if c.is_ncaa),
            )
