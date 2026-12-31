"""
Peptide chain object

Maintains both sequence information and chemical structure (SMILES), providing
peptide chain construction and manipulation functionality.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors

from .sequence import tokenize_sequence

from .blocks import AminoAcidBlock, StandardAminoAcids
from .bonds import TerminalModificationReaction

logger = logging.getLogger(__name__)


@dataclass
class PeptideChain:
    """
    Peptide chain object

    Built on amino acid building blocks, simultaneously maintains:
    - Building block sequence
    - Full SMILES
    - Physicochemical properties
    """

    blocks: List[AminoAcidBlock] = field(default_factory=list)

    n_terminal_mod: Optional[str] = None
    c_terminal_mod: Optional[str] = None
    library: Optional[Any] = field(default=None, repr=False, compare=False)

    _smiles: Optional[str] = field(default=None, repr=False)
    _properties: Optional[Dict[str, float]] = field(default=None, repr=False)

    _mod_reaction: TerminalModificationReaction = field(
        default_factory=TerminalModificationReaction, repr=False
    )

    def add_block(self, block: AminoAcidBlock) -> "PeptideChain":
        """
        Append an amino acid building block to the C-terminus

        Performs the peptide bond reaction and updates the SMILES
        """
        self.blocks.append(block)
        self._invalidate_cache()
        return self

    def insert_block(self, position: int, block: AminoAcidBlock) -> "PeptideChain":
        """Insert a building block at the specified position"""
        self.blocks.insert(position, block)
        self._invalidate_cache()
        return self

    def replace_block(self, position: int, block: AminoAcidBlock) -> "PeptideChain":
        """Replace the building block at the specified position"""
        if 0 <= position < len(self.blocks):
            self.blocks[position] = block
            self._invalidate_cache()
        return self

    def remove_block(self, position: int) -> "PeptideChain":
        """Remove the building block at the specified position"""
        if 0 <= position < len(self.blocks):
            self.blocks.pop(position)
            self._invalidate_cache()
        return self

    def _invalidate_cache(self):
        """Clear the cache"""
        self._smiles = None
        self._properties = None

    def _assemble_smiles(self) -> Optional[str]:
        """
        Assemble the peptide chain SMILES

        The main path assembles using explicit alpha-site mapping, then applies
        terminal modifications as needed.
        """
        if not self.blocks:
            return None

        def _is_valid_smiles(smiles: str) -> bool:
            if not smiles or "." in smiles:
                return False
            if len(self.blocks) > 1:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    return False
                amide_pattern = Chem.MolFromSmarts("C(=O)N")
                amide_count = len(mol.GetSubstructMatches(amide_pattern))
                if amide_count < (len(self.blocks) - 1):
                    return False
            return True

        result = None
        try:
            from .assembler import MappedPeptideAssembler

            assembler = MappedPeptideAssembler()
            aa_smiles_list = [b.mapped_smiles for b in self.blocks if b.mapped_smiles]
            if len(aa_smiles_list) != len(self.blocks):
                return None
            result = assembler.assemble(aa_smiles_list=aa_smiles_list, validate=True)
            if result and _is_valid_smiles(result):
                pass
            else:
                result = None
        except Exception:
            result = None

        if not result:
            return None

        c_terminal_code = self._normalize_modifier_code("c_terminal", self.c_terminal_mod)
        if c_terminal_code and result:
            modifier_smiles = self._get_modifier_smiles("c_terminal", c_terminal_code)
            if not modifier_smiles:
                return None
            capped = self._mod_reaction.cap_c_terminal(result, modifier_smiles)
            if not capped or not _is_valid_smiles(capped):
                return None
            result = capped

        n_terminal_code = self._normalize_modifier_code("n_terminal", self.n_terminal_mod)
        if n_terminal_code and result:
            modifier_smiles = self._get_modifier_smiles("n_terminal", n_terminal_code)
            if not modifier_smiles:
                return None
            capped = self._mod_reaction.cap_n_terminal(result, modifier_smiles)
            if not capped or not _is_valid_smiles(capped):
                return None
            result = capped

        if result and not _is_valid_smiles(result):
            return None

        return result

    @property
    def smiles(self) -> Optional[str]:
        """Get the full peptide chain SMILES"""
        if self._smiles is None:
            self._smiles = self._assemble_smiles()
        return self._smiles

    @property
    def sequence(self) -> str:
        """
        Generate the sequence string

        Standard amino acids use single-letter codes, NCAAs use angle-bracket
        format
        """
        parts = []

        if self.n_terminal_mod:
            n_terminal_token = self._format_modifier_token("n_terminal", self.n_terminal_mod)
            if n_terminal_token:
                parts.append(n_terminal_token)

        for block in self.blocks:
            if block.is_ncaa:
                parts.append(block.code)
            else:
                parts.append(block.code)

        if self.c_terminal_mod:
            c_terminal_token = self._format_modifier_token("c_terminal", self.c_terminal_mod)
            if c_terminal_token:
                parts.append(c_terminal_token)

        return "".join(parts)

    @property
    def base_sequence(self) -> str:
        """
        Generate the base sequence (NCAAs mapped to the most similar standard
        amino acid)
        """
        return "".join(block.base_aa for block in self.blocks)

    @property
    def length(self) -> int:
        """Peptide chain length"""
        return len(self.blocks)

    @property
    def properties(self) -> Dict[str, float]:
        """Compute physicochemical properties"""
        if self._properties is not None:
            return self._properties

        props = {
            "length": len(self.blocks),
            "ncaa_count": sum(1 for b in self.blocks if b.is_ncaa),
            "d_aa_count": sum(1 for b in self.blocks if b.is_d_type),
        }

        if self.smiles:
            mol = Chem.MolFromSmiles(self.smiles)
            if mol:
                props["mw"] = round(Descriptors.MolWt(mol), 2)
                props["logP"] = round(Descriptors.MolLogP(mol), 2)
                props["tpsa"] = round(float(Descriptors.TPSA(mol)), 2)
                props["hbd"] = Descriptors.NumHDonors(mol)
                props["hba"] = Descriptors.NumHAcceptors(mol)
                props["rotb"] = int(Descriptors.NumRotatableBonds(mol))
                props["aromatic_rings"] = int(Descriptors.NumAromaticRings(mol))
                props["fsp3"] = round(float(Descriptors.FractionCSP3(mol)), 4)

        props["total_charge"] = sum(b.get_property("charge") for b in self.blocks)
        props["avg_hydrophobicity"] = (
            sum(b.get_property("hydrophobicity") for b in self.blocks)
            / len(self.blocks)
            if self.blocks
            else 0
        )

        self._properties = props
        return props

    def copy(self) -> "PeptideChain":
        """Create a copy"""
        new_chain = PeptideChain()
        new_chain.blocks = [block.clone() for block in self.blocks]
        new_chain.n_terminal_mod = self.n_terminal_mod
        new_chain.c_terminal_mod = self.c_terminal_mod
        new_chain.library = self.library
        new_chain._mod_reaction = TerminalModificationReaction(library=self.library)
        return new_chain

    def _ensure_library(self) -> Optional[Any]:
        if self.library is not None:
            return self.library
        try:
            from .library import NcaaLibraryManager

            self.library = NcaaLibraryManager()
            self._mod_reaction.library = self.library
        except Exception as exc:
            logger.debug(f"Failed to initialize the terminal modification library: {exc}")
            self.library = None
        return self.library

    def _normalize_modifier_code(self, mod_type: str, code: Optional[str]) -> str:
        text = str(code or "").strip()
        if not text:
            return ""
        library = self._ensure_library()
        if library and hasattr(library, "normalize_modifier_code"):
            return str(library.normalize_modifier_code(mod_type, text) or "")
        return ""

    def _get_modifier_smiles(self, mod_type: str, code: str) -> str:
        library = self._ensure_library()
        if library and hasattr(library, "get_modifier_reactive_smiles"):
            return str(library.get_modifier_reactive_smiles(mod_type, code) or "")
        return ""

    def _format_modifier_token(self, mod_type: str, code: Optional[str]) -> str:
        normalized = self._normalize_modifier_code(mod_type, code)
        if not normalized:
            return ""
        library = self._ensure_library()
        if library and hasattr(library, "format_modifier_token"):
            rendered = library.format_modifier_token(mod_type, normalized)
            if rendered:
                return str(rendered)
        return ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dictionary"""
        return {
            "sequence": self.sequence,
            "base_sequence": self.base_sequence,
            "smiles": self.smiles,
            "blocks": [b.to_dict() for b in self.blocks],
            "n_terminal_mod": self.n_terminal_mod,
            "c_terminal_mod": self.c_terminal_mod,
            "properties": self.properties,
        }

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> AminoAcidBlock:
        return self.blocks[index]

    def __iter__(self):
        return iter(self.blocks)

    def __str__(self) -> str:
        return self.sequence

    def __repr__(self) -> str:
        return f"PeptideChain({self.sequence}, length={len(self.blocks)})"


class PeptideChainBuilder:
    """
    Peptide chain builder (fluent interface)
    """

    def __init__(self, library=None):
        """
        Initialize the builder

        Args:
            library: NCAA library (optional)
        """
        self.chain = PeptideChain()
        self.library = library
        self.chain.library = library
        self.chain._mod_reaction = TerminalModificationReaction(library=library)
        self._block_cache: Dict[str, AminoAcidBlock] = {}

    def add(self, code: str) -> "PeptideChainBuilder":
        """
        Add an amino acid

        Args:
            code: amino acid code (e.g. 'K', '<PYA>')
        """
        block = self._get_block(code)
        if block:
            self.chain.add_block(block)
        return self

    def add_many(self, sequence: str) -> "PeptideChainBuilder":
        """
        Add multiple amino acids in bulk

        Args:
            sequence: sequence string
        """
        tokens = self._parse_sequence(sequence)
        for token in tokens:
            self.add(token)
        return self

    def add_tokens(self, tokens: List[str]) -> "PeptideChainBuilder":
        """
        Add a batch of pre-parsed tokens (bypassing string parsing)

        Args:
            tokens: a pre-parsed token list (e.g. ["K", "D-R", "<ORN>"])
        """
        for token in tokens:
            self.add(token)
        return self

    def n_terminal(self, mod: str) -> "PeptideChainBuilder":
        """Set the N-terminal modification"""
        self.chain.n_terminal_mod = mod
        self.chain._invalidate_cache()
        return self

    def c_terminal(self, mod: str) -> "PeptideChainBuilder":
        """Set the C-terminal modification"""
        self.chain.c_terminal_mod = mod
        self.chain._invalidate_cache()
        return self

    def amidify(self) -> "PeptideChainBuilder":
        """C-terminal amidation"""
        return self.c_terminal("NH2")

    def acetylate(self) -> "PeptideChainBuilder":
        """N-terminal acetylation"""
        return self.n_terminal("Acetyl")

    def lipidify(self, chain_length: int = 8) -> "PeptideChainBuilder":
        """N-terminal fatty acid modification"""
        return self.n_terminal(f"C{chain_length}")

    def build(self) -> PeptideChain:
        """Build and return the peptide chain"""
        return self.chain

    def _get_block(self, code: str) -> Optional[AminoAcidBlock]:
        """Get the building block"""
        cached = self._block_cache.get(code)
        if cached is not None:
            return cached.clone()
        if len(code) == 1 and code.isupper():
            prototype = StandardAminoAcids.get(code)
            if prototype:
                self._block_cache[code] = prototype
                return prototype.clone()
            return None

        if code.startswith("D-") and len(code) == 3 and code[2].isalpha():
            base_code = code[2].upper()
            std_block = StandardAminoAcids.get(base_code)
            if std_block:
                from .alpha_mapping import map_alpha_monomer

                d_smiles = self._flip_chirality(std_block.smiles)
                mapped_smiles = map_alpha_monomer(d_smiles)
                block = AminoAcidBlock(
                    code=code,
                    name=f"D-{std_block.name.replace('L-', '')}",
                    smiles=d_smiles,
                    mapped_smiles=mapped_smiles,
                    base_aa=base_code,
                    properties=std_block.properties.copy(),
                    is_d_type=True,
                    is_ncaa=False,
                    tags=["standard", "d_type"],
                )
                self._block_cache[code] = block
                return block.clone()

        if self.library:
            entry = None
            normalized = code
            if not normalized.startswith("<") and len(normalized) > 1:
                normalized = f"<{normalized}>"

            if code.startswith("D-") and len(code) > 3:
                entry = self.library.get_entry(code) or self.library.get_entry(normalized)
            elif code.startswith("<D-") or code.startswith("<d-"):
                entry = self.library.get_entry(code)
            else:
                entry = self.library.get_entry(code) or self.library.get_entry(normalized)

            if not entry and code.startswith("<") and code.endswith(">"):
                stripped_code = code[1:-1]
                entry = self.library.get_entry(stripped_code)

            if entry:
                block = AminoAcidBlock.from_library_entry(entry)
                self._block_cache[code] = block
                return block.clone()

        logger.warning(f"Amino acid not found: {code}")
        return None

    def _parse_sequence(self, sequence: str) -> List[str]:
        """Parse the sequence into a token list"""
        return [
            token
            for token in tokenize_sequence(sequence)
            if token and not token.endswith("-") and not token.startswith("-")
        ]

    @staticmethod
    def _flip_chirality(smiles: str) -> str:
        """Return the enantiomer of a standard amino-acid SMILES.

        Every tetrahedral centre in a standard residue (except glycine) is
        inverted. This is done with RDKit rather than a textual ``@``/``@@``
        substitution, which is unreliable because the marker depends on atom
        traversal order and would also silently flip the beta centre of
        residues such as isoleucine and threonine.
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        alpha_pattern = Chem.MolFromSmarts("[NX3;H2,H1][C;H1]([!#1])[CX3](=O)[OX2H1,OX1-]")
        matches = mol.GetSubstructMatches(alpha_pattern)
        if not matches:
            raise ValueError(f"Cannot locate the alpha centre in {smiles!r}")
        alpha = mol.GetAtomWithIdx(matches[0][1])
        if alpha.GetChiralTag() not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                        Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            return smiles
        alpha.InvertChirality()
        return Chem.MolToSmiles(mol, isomericSmiles=True)
