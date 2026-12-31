"""NCAA pharmacophore role resolver.

Maps NCAA library entries to one of 5 pharmacophore roles (CAT/ARO/HYD/POL/CON),
preferring the entry.pharmacophore_roles field and falling back to base_aa inference.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .library import NcaaEntry, NcaaLibraryManager

logger = logging.getLogger(__name__)

ROLES = ("CAT", "ARO", "HYD", "POL", "CON")

PHARMACOPHORE_TO_ROLE: Dict[str, Optional[str]] = {
    "cationic": "CAT",
    "aromatic_anchor": "ARO",
    "halogenated_anchor": "ARO",
    "halogenated": "ARO",
    "fluorinated": "ARO",
    "membrane_anchor": "ARO",
    "hydrophobic": "HYD",
    "hydrophobic_anchor": "HYD",
    "hydrophobic_conservative": "HYD",
    "constrained": "CON",
    "polar": "POL",
    "polar_neutral": "POL",
    "d_residue": None,
}

BASE_AA_TO_ROLE: Dict[str, str] = {
    "R": "CAT", "K": "CAT", "H": "CAT",
    "W": "ARO", "F": "ARO", "Y": "ARO",
    "L": "HYD", "I": "HYD", "V": "HYD", "A": "HYD", "M": "HYD",
    "S": "POL", "T": "POL", "N": "POL", "Q": "POL", "G": "POL",
    "D": "POL", "E": "POL", "C": "POL",
    "P": "CON",
}

_TAG_HINTS: Dict[str, str] = {
    "cationic": "CAT",
    "aromatic": "ARO",
    "hydrophobic": "HYD",
    "constrained": "CON",
    "polar": "POL",
    "cyclic": "CON",
}


class NcaaRoleResolver:
    """Resolves NCAA library entries to one of 5 pharmacophore roles.

    Resolution priority:
    1. entry.pharmacophore_roles (explicit library annotation)
    2. entry.base_aa -> BASE_AA_TO_ROLE (fallback)
    3. entry.tags heuristic (last resort)

    Key cases:
    - AIB: pharmacophore_roles=["constrained"] -> CON (not base_aa=A -> HYD)
    - D-ARG: pharmacophore_roles=["d_residue","cationic"] -> CAT (skips d_residue)
    - ORN: pharmacophore_roles=["cationic"] -> CAT
    """

    def __init__(self, library: NcaaLibraryManager) -> None:
        self._library = library
        self._cache: Dict[str, str] = {}
        self._role_index: Dict[str, List[NcaaEntry]] | None = None

    def resolve_primary_role(self, entry: NcaaEntry) -> str:
        """Returns the primary pharmacophore role of an NCAA entry."""
        code = entry.code
        if code in self._cache:
            return self._cache[code]

        role = self._resolve_from_pharmacophore(entry)
        if role is None:
            role = self._resolve_from_base_aa(entry)
        if role is None:
            role = self._resolve_from_tags(entry)
        if role is None:
            logger.warning(
                "Could not resolve pharmacophore role for %s, defaulting to HYD", code,
            )
            role = "HYD"

        self._cache[code] = role
        return role

    def get_entries_for_role(self, role: str) -> List[NcaaEntry]:
        """Returns all backbone NCAA entries matching the given primary role."""
        index = self._get_or_build_role_index()
        return list(index.get(role, []))

    def build_mixed_role_index(self) -> Dict[str, List[NcaaEntry]]:
        """Builds a role -> [NcaaEntry, ...] index."""
        return {
            role: list(entries)
            for role, entries in self._get_or_build_role_index().items()
        }


    def _resolve_from_pharmacophore(self, entry: NcaaEntry) -> Optional[str]:
        pharma_roles = entry.pharmacophore_roles
        if not pharma_roles:
            return None
        fallback: Optional[str] = None
        for pr in pharma_roles:
            mapped = PHARMACOPHORE_TO_ROLE.get(pr)
            if mapped is None:
                continue
            if pr == "hydrophobic":
                if fallback is None:
                    fallback = mapped
            else:
                return mapped
        return fallback

    def _resolve_from_base_aa(self, entry: NcaaEntry) -> Optional[str]:
        base = entry.base_aa.upper() if entry.base_aa else ""
        return BASE_AA_TO_ROLE.get(base)

    def _resolve_from_tags(self, entry: NcaaEntry) -> Optional[str]:
        if not entry.tags:
            return None
        tags_lower = [t.lower() for t in entry.tags]
        for keyword, role in _TAG_HINTS.items():
            if any(keyword in tag for tag in tags_lower):
                return role
        return None

    def _get_or_build_role_index(self) -> Dict[str, List[NcaaEntry]]:
        if self._role_index is not None:
            return self._role_index

        index: Dict[str, List[NcaaEntry]] = {role: [] for role in ROLES}
        for entry in self._library.get_backbone_entries():
            role = self.resolve_primary_role(entry)
            if role in index:
                index[role].append(entry)

        for role, entries in index.items():
            logger.debug(
                "NcaaRoleResolver: %s pool = %d NCAA entries",
                role, len(entries),
            )

        self._role_index = index
        return index
