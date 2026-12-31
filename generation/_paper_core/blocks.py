

import logging
from dataclasses import dataclass, field
from math import sqrt
from typing import Any, Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors

logger = logging.getLogger(__name__)

_AMINO_GROUP_PATTERN = Chem.MolFromSmarts("[NX3;H1,H2;!$(N[C,S]=O)]")
_CARBOXYL_GROUP_PATTERN = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
_PROPERTY_RANGES = {
    "hydrophobicity": 9.0,
    "charge": 2.0,
    "mw": 150.0,
    "aromatic": 1.0,
}
_CATIONIC_TAGS = {"cationic", "basic", "high_charge_density"}
_ANIONIC_TAGS = {"anionic", "acidic"}
_HYDROPHOBIC_TAGS = {"hydrophobic", "lipophilic", "high_hydrophobic"}
_POLAR_TAGS = {"polar", "hydrophilic"}


@dataclass
class AminoAcidBlock:


    code: str
    name: str
    smiles: str

    base_aa: str
    mapped_smiles: Optional[str] = None

    properties: Dict[str, float] = field(default_factory=dict)

    is_d_type: bool = False
    is_ncaa: Optional[bool] = None
    tags: List[str] = field(default_factory=list)

    _mol: Optional[Any] = field(default=None, repr=False)
    _mw: Optional[float] = field(default=None, repr=False)
    _canonical_smiles: Optional[str] = field(default=None, repr=False)

    def __post_init__(self):
        """Post-initialisation"""
        self.properties = dict(self.properties)
        self.tags = list(self.tags)

        if self.is_ncaa is None:
            self.is_ncaa = self.code.startswith("<")
        else:
            self.is_ncaa = bool(self.is_ncaa)

        if not self._validate_smiles():
            logger.warning("Invalid SMILES for residue %s: %s", self.code, self.smiles)

        if "mw" not in self.properties:
            self.properties["mw"] = self.molecular_weight

    def _validate_smiles(self) -> bool:
        """Validate the SMILES"""
        try:
            mol = Chem.MolFromSmiles(self.smiles)
        except Exception:
            return False

        if mol is not None:
            self._mol = mol
            self._canonical_smiles = Chem.MolToSmiles(mol)
            return True
        return False

    @property
    def mol(self):
        """Return the RDKit molecule object"""
        if self._mol is None:
            self._mol = Chem.MolFromSmiles(self.smiles)
            if self._mol is not None and self._canonical_smiles is None:
                self._canonical_smiles = Chem.MolToSmiles(self._mol)
        return self._mol

    @property
    def molecular_weight(self) -> float:
        """Compute the molecular weight"""
        if self._mw is None:
            if self.mol:
                self._mw = round(Descriptors.MolWt(self.mol), 2)
            else:
                self._mw = 0.0
        return self._mw

    @property
    def canonical_smiles(self) -> str:
        """Return the canonical SMILES"""
        if self._canonical_smiles is None and self.mol:
            self._canonical_smiles = Chem.MolToSmiles(self.mol)
        return self._canonical_smiles or self.smiles

    def has_amino_group(self) -> bool:
        """Check for a reactive amino group with SMARTS."""
        return bool(self.mol and self.mol.HasSubstructMatch(_AMINO_GROUP_PATTERN))

    def has_carboxyl_group(self) -> bool:
        """Check for a carboxyl or carboxylate group with SMARTS."""
        return bool(self.mol and self.mol.HasSubstructMatch(_CARBOXYL_GROUP_PATTERN))

    def get_property(self, name: str, default: float = 0.0) -> float:
        """Return the requested property"""
        return self.properties.get(name, default)

    def similarity_to(
        self, other: "AminoAcidBlock", weights: Dict[str, float] = None
    ) -> float:

        if weights is None:
            weights = {"hydrophobicity": 0.4, "charge": 0.3, "mw": 0.2, "aromatic": 0.1}

        distance_sq = 0.0
        for prop, weight in weights.items():
            val1 = self.get_property(prop)
            val2 = other.get_property(prop)
            scale = _PROPERTY_RANGES.get(prop, 1.0) or 1.0
            normalized_delta = (val1 - val2) / scale
            normalized_delta = max(min(normalized_delta, 1.0), -1.0)
            distance_sq += weight * normalized_delta**2

        return sqrt(distance_sq)

    def clone(self) -> "AminoAcidBlock":
        """Return an independent copy to avoid shared mutable state."""
        clone = object.__new__(AminoAcidBlock)
        clone.code = self.code
        clone.name = self.name
        clone.smiles = self.smiles
        clone.base_aa = self.base_aa
        clone.mapped_smiles = self.mapped_smiles
        clone.properties = self.properties.copy()
        clone.is_d_type = self.is_d_type
        clone.is_ncaa = self.is_ncaa
        clone.tags = self.tags.copy()
        clone._mw = self._mw
        clone._canonical_smiles = self._canonical_smiles
        clone._mol = Chem.Mol(self._mol) if self._mol is not None else None
        return clone

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dictionary"""
        return {
            "code": self.code,
            "name": self.name,
            "smiles": self.smiles,
            "mapped_smiles": self.mapped_smiles,
            "base_aa": self.base_aa,
            "properties": self.properties.copy(),
            "is_d_type": self.is_d_type,
            "is_ncaa": self.is_ncaa,
            "tags": self.tags.copy(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AminoAcidBlock":
        """Create from a dictionary"""
        return cls(
            code=data["code"],
            name=data["name"],
            smiles=data["smiles"],
            mapped_smiles=data.get("mapped_smiles"),
            base_aa=data.get("base_aa", "X"),
            properties=dict(data.get("properties", {})),
            is_d_type=data.get("is_d_type", False),
            is_ncaa=data.get("is_ncaa"),
            tags=list(data.get("tags", [])),
        )

    @classmethod
    def from_library_entry(cls, entry: Any) -> "AminoAcidBlock":
        """Build a block from an NCAA library entry with consistent minimal chemistry inference."""
        base_aa = getattr(entry, "base_aa", "X") or "X"
        tags = list(getattr(entry, "tags", []) or [])
        mw = getattr(entry, "mw", None)
        raw_props = getattr(entry, "properties", {}) or {}
        numeric_props: Dict[str, float] = {}
        for key in ("charge", "hydrophobicity", "volume", "mw"):
            value = raw_props.get(key)
            if value is None:
                continue
            try:
                numeric_props[key] = float(value)
            except (TypeError, ValueError):
                continue
        if "aromatic" in raw_props:
            numeric_props["aromatic"] = 1.0 if bool(raw_props.get("aromatic")) else 0.0

        return cls(
            code=entry.code,
            name=entry.name,
            smiles=entry.smiles,
            mapped_smiles=getattr(entry, "mapped_smiles", None),
            base_aa=base_aa,
            properties=(
                numeric_props
                if numeric_props
                else cls._derive_library_properties(base_aa=base_aa, tags=tags, mw=mw)
            ),
            is_d_type=bool(getattr(entry, "is_d_type", False)),
            is_ncaa=True,
            tags=tags,
        )

    @staticmethod
    def _derive_library_properties(
        base_aa: str, tags: List[str], mw: Optional[float]
    ) -> Dict[str, float]:
        """Provide consistent base physicochemical properties for NCAA entries from base_aa and tags."""
        props: Dict[str, float] = {"hydrophobicity": 0.0, "charge": 0.0, "aromatic": 0.0}

        std_block = (
            StandardAminoAcids.get(base_aa)
            if isinstance(base_aa, str) and base_aa in StandardAminoAcids._DEFINITIONS
            else None
        )
        if std_block is not None:
            props.update(std_block.properties.copy())

        tags_lower = {str(tag).strip().lower() for tag in tags if str(tag).strip()}
        if tags_lower & _CATIONIC_TAGS:
            props["charge"] = 1.0
        elif tags_lower & _ANIONIC_TAGS:
            props["charge"] = -1.0

        if "aromatic" in tags_lower:
            props["aromatic"] = 1.0
            props["hydrophobicity"] = max(float(props.get("hydrophobicity", 0.0)), 1.0)
        elif tags_lower & _HYDROPHOBIC_TAGS:
            props["hydrophobicity"] = max(float(props.get("hydrophobicity", 0.0)), 1.0)
        elif std_block is None and tags_lower & _POLAR_TAGS:
            props["hydrophobicity"] = -1.0

        if mw is not None:
            props["mw"] = float(mw)

        return props

    def __hash__(self):
        return hash((self.code, self.canonical_smiles))

    def __eq__(self, other):
        if not isinstance(other, AminoAcidBlock):
            return False
        return self.code == other.code and self.canonical_smiles == other.canonical_smiles


class StandardAminoAcids:

    _DEFINITIONS = {
        "A": (
            "Alanine",
            "N[C@@H](C)C(=O)O",
            {"hydrophobicity": 1.8, "charge": 0, "aromatic": 0},
        ),
        "R": (
            "Arginine",
            "N[C@@H](CCCNC(=N)N)C(=O)O",
            {"hydrophobicity": -4.5, "charge": 1, "aromatic": 0},
        ),
        "N": (
            "Asparagine",
            "N[C@@H](CC(=O)N)C(=O)O",
            {"hydrophobicity": -3.5, "charge": 0, "aromatic": 0},
        ),
        "D": (
            "Aspartic acid",
            "N[C@@H](CC(=O)O)C(=O)O",
            {"hydrophobicity": -3.5, "charge": -1, "aromatic": 0},
        ),
        "C": (
            "Cysteine",
            "N[C@@H](CS)C(=O)O",
            {"hydrophobicity": 2.5, "charge": 0, "aromatic": 0},
        ),
        "Q": (
            "Glutamine",
            "N[C@@H](CCC(=O)N)C(=O)O",
            {"hydrophobicity": -3.5, "charge": 0, "aromatic": 0},
        ),
        "E": (
            "Glutamic acid",
            "N[C@@H](CCC(=O)O)C(=O)O",
            {"hydrophobicity": -3.5, "charge": -1, "aromatic": 0},
        ),
        "G": (
            "Glycine",
            "NCC(=O)O",
            {"hydrophobicity": -0.4, "charge": 0, "aromatic": 0},
        ),
        "H": (
            "Histidine",
            "N[C@@H](Cc1c[nH]cn1)C(=O)O",
            {"hydrophobicity": -3.2, "charge": 0.1, "aromatic": 1},
        ),
        "I": (
            "Isoleucine",
            "N[C@@H]([C@@H](C)CC)C(=O)O",
            {"hydrophobicity": 4.5, "charge": 0, "aromatic": 0},
        ),
        "L": (
            "Leucine",
            "N[C@@H](CC(C)C)C(=O)O",
            {"hydrophobicity": 3.8, "charge": 0, "aromatic": 0},
        ),
        "K": (
            "Lysine",
            "N[C@@H](CCCCN)C(=O)O",
            {"hydrophobicity": -3.9, "charge": 1, "aromatic": 0},
        ),
        "M": (
            "Methionine",
            "N[C@@H](CCSC)C(=O)O",
            {"hydrophobicity": 1.9, "charge": 0, "aromatic": 0},
        ),
        "F": (
            "Phenylalanine",
            "N[C@@H](Cc1ccccc1)C(=O)O",
            {"hydrophobicity": 2.8, "charge": 0, "aromatic": 1},
        ),
        "P": (
            "Proline",
            "O=C(O)[C@@H]1CCCN1",
            {"hydrophobicity": -1.6, "charge": 0, "aromatic": 0},
        ),
        "S": (
            "Serine",
            "N[C@@H](CO)C(=O)O",
            {"hydrophobicity": -0.8, "charge": 0, "aromatic": 0},
        ),
        "T": (
            "Threonine",
            "N[C@@H]([C@H](O)C)C(=O)O",
            {"hydrophobicity": -0.7, "charge": 0, "aromatic": 0},
        ),
        "W": (
            "Tryptophan",
            "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
            {"hydrophobicity": -0.9, "charge": 0, "aromatic": 1},
        ),
        "Y": (
            "Tyrosine",
            "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
            {"hydrophobicity": -1.3, "charge": 0, "aromatic": 1},
        ),
        "V": (
            "Valine",
            "N[C@@H](C(C)C)C(=O)O",
            {"hydrophobicity": 4.2, "charge": 0, "aromatic": 0},
        ),
    }

    _CACHE: Dict[str, AminoAcidBlock] = {}

    @classmethod
    def get(cls, code: str) -> Optional[AminoAcidBlock]:
        """Return a standard amino-acid block"""
        if code in cls._CACHE:
            return cls._CACHE[code].clone()

        if code not in cls._DEFINITIONS:
            return None

        name, smiles, props = cls._DEFINITIONS[code]
        from .alpha_mapping import map_alpha_monomer

        mapped_smiles = map_alpha_monomer(smiles)
        block = AminoAcidBlock(
            code=code,
            name=f"L-{name}",
            smiles=smiles,
            mapped_smiles=mapped_smiles,
            base_aa=code,
            properties=props,
            is_d_type=False,
            is_ncaa=False,
            tags=["standard", "natural"],
        )
        cls._CACHE[code] = block
        return block.clone()

    @classmethod
    def all(cls) -> List[AminoAcidBlock]:
        """Return all standard amino acids"""
        blocks = []
        for code in cls._DEFINITIONS.keys():
            block = cls.get(code)
            if block is not None:
                blocks.append(block)
        return blocks

    @classmethod
    def codes(cls) -> List[str]:
        """Return all codes"""
        return list(cls._DEFINITIONS.keys())

    @classmethod
    def find_most_similar(cls, target: AminoAcidBlock) -> str:
        min_distance = float("inf")
        best_match = "X"

        for code in cls._DEFINITIONS.keys():
            std_block = cls.get(code)
            if std_block is None:
                continue
            distance = target.similarity_to(std_block)
            if distance < min_distance:
                min_distance = distance
                best_match = code

        return best_match
