"""
Peptide-bond reactions and terminal modifications

Implements peptide-bond formation between amino acids (dehydration condensation) and terminal-modification reactions.
"""

import logging
from typing import Optional, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem

from .alpha_mapping import assign_terminal_carboxyl_map, clear_atom_maps, map_alpha_monomer

logger = logging.getLogger(__name__)


class PeptideBondReaction:
    """
    Peptide-bond formation reaction.

    Joins two amino-acid SMILES structures through a dehydration-condensation reaction.
    """

    def __init__(self):
        """Initialise the peptide-bond reactor"""
        self.reaction_smarts = "[C:1](=[O:2])[O;H1,-1].[N;H1,H2:4]>>[C:1](=[O:2])[N:4]"
        try:
            self.reaction = AllChem.ReactionFromSmarts(self.reaction_smarts)
        except Exception as e:
            logger.warning(f"could not create the peptide-bond reaction SMARTS: {e}")
            self.reaction = None

    def couple_smiles(self, smiles1: str, smiles2: str) -> Optional[str]:
        """
        Join two amino-acid SMILES through a peptide bond.

        Args:
            smiles1: first amino-acid SMILES (has the C-terminal carboxyl)
            smiles2: second amino-acid SMILES (has the N-terminal amino group)

        Returns:
            the joined peptide SMILES, or None on failure
        """
        if not smiles1 or not smiles2:
            return None

        try:
            mol1 = Chem.MolFromSmiles(smiles1)
            mol2 = Chem.MolFromSmiles(smiles2)

            if mol1 is None or mol2 is None:
                logger.error(f"could not parse SMILES: {smiles1} or {smiles2}")
                return None

            mapped1 = map_alpha_monomer(smiles1)
            mapped2 = map_alpha_monomer(smiles2)
            if mapped1 and mapped2:
                from .assembler import MappedPeptideAssembler

                assembled = MappedPeptideAssembler().assemble(
                    aa_smiles_list=[mapped1, mapped2],
                    validate=True,
                )
                if assembled:
                    return assembled

            if self.reaction:
                products = self.reaction.RunReactants((mol1, mol2))
                if products and len(products) > 0:
                    product_mol = products[0][0]
                    Chem.SanitizeMol(product_mol)
                    return Chem.MolToSmiles(product_mol)

            logger.debug("No condensation product passed validation")
            return None

        except Exception as e:
            logger.error(f"peptide-bond formation failed: {e}")
            return None

    def _simple_couple(self, smiles1: str, smiles2: str) -> Optional[str]:
        """
        Simplified peptide-bond formation helper.
        """
        return None


class TerminalModificationReaction:
    """
    Terminal-modification reaction.

    Implements N-terminal and C-terminal chemical modifications.
    """

    def __init__(self, library=None):
        """Initialise the terminal-modification reactor"""
        self.library = library

    def _ensure_library(self):
        if self.library is not None:
            return self.library
        try:
            from .library import NcaaLibraryManager

            self.library = NcaaLibraryManager()
        except Exception as exc:
            logger.debug(f"could not initialise the terminal-modification library: {exc}")
            self.library = None
        return self.library

    def _resolve_modifier_smiles(self, mod_type: str, modifier_code: str) -> str:
        library = self._ensure_library()
        if library is None:
            return ""
        if hasattr(library, "get_modifier_reactive_smiles"):
            return str(library.get_modifier_reactive_smiles(mod_type, modifier_code) or "")
        return ""

    @staticmethod
    def _find_mapped_atom_idx(mol: Chem.Mol, map_num: int) -> Optional[int]:
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == map_num:
                return atom.GetIdx()
        return None

    @staticmethod
    def _find_carboxyl_reaction_site(
        mol: Chem.Mol,
        terminal_only: bool = False,
    ) -> Optional[Tuple[int, int]]:
        candidate_indices = []
        if terminal_only:
            if not assign_terminal_carboxyl_map(mol):
                return None
            terminal_idx = TerminalModificationReaction._find_mapped_atom_idx(mol, 2)
            if terminal_idx is None:
                return None
            candidate_indices.append(terminal_idx)
        else:
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() != 6:
                    continue
                has_double_o = False
                leaving_o_idx = None
                for bond in atom.GetBonds():
                    other = bond.GetOtherAtom(atom)
                    if other.GetAtomicNum() != 8:
                        continue
                    if bond.GetBondType() == Chem.rdchem.BondType.DOUBLE:
                        has_double_o = True
                    elif other.GetTotalNumHs() > 0 or other.GetFormalCharge() == -1:
                        leaving_o_idx = other.GetIdx()
                if has_double_o and leaving_o_idx is not None:
                    candidate_indices.append(atom.GetIdx())

        for carbonyl_c_idx in candidate_indices:
            carbonyl_c = mol.GetAtomWithIdx(carbonyl_c_idx)
            leaving_o_idx = None
            for nbr in carbonyl_c.GetNeighbors():
                bond = mol.GetBondBetweenAtoms(carbonyl_c_idx, nbr.GetIdx())
                if (
                    nbr.GetAtomicNum() == 8
                    and bond
                    and bond.GetBondType() == Chem.rdchem.BondType.SINGLE
                    and (nbr.GetTotalNumHs() > 0 or nbr.GetFormalCharge() == -1)
                ):
                    leaving_o_idx = nbr.GetIdx()
                    break
            if leaving_o_idx is not None:
                return carbonyl_c_idx, leaving_o_idx

        return None

    @staticmethod
    def _find_n_terminal_alpha_amino_idx(mol: Chem.Mol) -> Optional[int]:
        def _is_carbonyl_c(atom: Chem.Atom) -> bool:
            if atom.GetAtomicNum() != 6:
                return False
            for bond in atom.GetBonds():
                if bond.GetBondType() != Chem.rdchem.BondType.DOUBLE:
                    continue
                other = bond.GetOtherAtom(atom)
                if other.GetAtomicNum() == 8:
                    return True
            return False

        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 7:
                continue
            if atom.GetTotalNumHs() < 1:
                continue

            if any(_is_carbonyl_c(nbr) for nbr in atom.GetNeighbors()):
                continue

            for nbr in atom.GetNeighbors():
                if nbr.GetAtomicNum() != 6:
                    continue
                if any(_is_carbonyl_c(nn) for nn in nbr.GetNeighbors()):
                    return atom.GetIdx()

        return None

    @staticmethod
    def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
        if atom.GetAtomicNum() != 6:
            return False
        for bond in atom.GetBonds():
            if bond.GetBondType() != Chem.rdchem.BondType.DOUBLE:
                continue
            if bond.GetOtherAtom(atom).GetAtomicNum() == 8:
                return True
        return False

    @classmethod
    def _find_fragment_nucleophile_idx(cls, mol: Chem.Mol) -> Optional[int]:
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() not in {7, 8}:
                continue
            if atom.GetTotalNumHs() < 1:
                continue
            if any(cls._is_carbonyl_carbon(nbr) for nbr in atom.GetNeighbors()):
                continue
            return atom.GetIdx()
        return None

    @staticmethod
    def _find_modifier_attachment_atom(modifier_mol: Chem.Mol) -> Optional[int]:
        candidates: list[tuple[int, int, int]] = []
        for atom in modifier_mol.GetAtoms():
            atomic_num = atom.GetAtomicNum()
            if atomic_num not in {7, 8}:
                continue
            if any(
                bond.GetBondType() == Chem.rdchem.BondType.DOUBLE
                and bond.GetOtherAtom(atom).GetAtomicNum() == 8
                for bond in atom.GetBonds()
            ):
                continue
            hydrogen_count = atom.GetTotalNumHs()
            degree = atom.GetDegree()
            candidates.append((hydrogen_count, -degree, atom.GetIdx()))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][2]

    def _acylate_n_terminal(self, smiles: str, acyl_smiles: str) -> Optional[str]:
        if not smiles or not acyl_smiles:
            return None

        try:
            mol = Chem.MolFromSmiles(smiles)
            acyl_mol = Chem.MolFromSmiles(acyl_smiles)
            if mol is None or acyl_mol is None:
                return None

            n_term_idx = self._find_n_terminal_alpha_amino_idx(mol)
            acyl_site = self._find_carboxyl_reaction_site(acyl_mol, terminal_only=False)
            if n_term_idx is None or acyl_site is None:
                return None

            carbonyl_c_idx, leaving_o_idx = acyl_site
            n_h_count = mol.GetAtomWithIdx(n_term_idx).GetTotalNumHs()
            if n_h_count < 1:
                return None

            combined = Chem.CombineMols(mol, acyl_mol)
            rw_mol = Chem.RWMol(combined)

            offset = mol.GetNumAtoms()
            carbonyl_c_idx += offset
            leaving_o_idx += offset

            rw_mol.AddBond(n_term_idx, carbonyl_c_idx, Chem.rdchem.BondType.SINGLE)
            rw_mol.RemoveAtom(leaving_o_idx)

            n_atom = rw_mol.GetAtomWithIdx(n_term_idx)
            n_atom.SetFormalCharge(0)
            n_atom.SetNumExplicitHs(max(n_h_count - 1, 0))
            n_atom.SetNoImplicit(True)

            product_mol = rw_mol.GetMol()
            clear_atom_maps(product_mol)
            Chem.SanitizeMol(product_mol)
            return Chem.MolToSmiles(product_mol)

        except Exception as e:
            logger.debug(f"N-terminal acylation failed: {e}")
            return None

    def _conjugate_c_terminal(self, smiles: str, nucleophile_smiles: str) -> Optional[str]:
        if not smiles or not nucleophile_smiles:
            return None

        try:
            mol = Chem.MolFromSmiles(smiles)
            nucleophile = Chem.MolFromSmiles(nucleophile_smiles)
            if mol is None or nucleophile is None:
                return None

            site = self._find_carboxyl_reaction_site(mol, terminal_only=True)
            nucleophile_idx = self._find_fragment_nucleophile_idx(nucleophile)
            if site is None or nucleophile_idx is None:
                return None

            carbonyl_c_idx, leaving_o_idx = site
            combined = Chem.CombineMols(mol, nucleophile)
            rw_mol = Chem.RWMol(combined)

            offset = mol.GetNumAtoms()
            nucleophile_idx += offset
            rw_mol.RemoveAtom(leaving_o_idx)
            if leaving_o_idx < carbonyl_c_idx:
                carbonyl_c_idx -= 1
            if leaving_o_idx < nucleophile_idx:
                nucleophile_idx -= 1

            rw_mol.AddBond(carbonyl_c_idx, nucleophile_idx, Chem.rdchem.BondType.SINGLE)
            nucleophile_atom = rw_mol.GetAtomWithIdx(nucleophile_idx)
            h_count = max(nucleophile_atom.GetTotalNumHs() - 1, 0)
            nucleophile_atom.SetFormalCharge(0)
            nucleophile_atom.SetNumExplicitHs(h_count)
            nucleophile_atom.SetNoImplicit(True)

            product_mol = rw_mol.GetMol()
            clear_atom_maps(product_mol)
            Chem.SanitizeMol(product_mol)
            return Chem.MolToSmiles(product_mol)

        except Exception as e:
            logger.debug(f"C-terminal coupling failed: {e}")
            return None

    def apply_n_terminal_modifier(self, smiles: str, modifier_code: str) -> Optional[str]:
        """Apply the library modification code to the N-terminus."""
        modifier_smiles = self._resolve_modifier_smiles("n_terminal", modifier_code)
        return self._acylate_n_terminal(smiles, modifier_smiles)

    def apply_c_terminal_modifier(self, smiles: str, modifier_code: str) -> Optional[str]:
        """Apply the library modification code to the C-terminus."""
        modifier_smiles = self._resolve_modifier_smiles("c_terminal", modifier_code)
        return self._conjugate_c_terminal(smiles, modifier_smiles)

    def amidify_c_terminal(self, smiles: str) -> Optional[str]:
        """
        C-terminal amidation: COOH -> CONH2

        Args:
            smiles: peptide SMILES

        Returns:
            the amidated SMILES
        """
        return self.apply_c_terminal_modifier(smiles, "NH2")

    def cap_c_terminal(self, smiles: str, modifier_smiles: str) -> Optional[str]:
        """
        Cap the C-terminus with a terminal-modification fragment from the library.

        The currently supported library C-terminal modifications are all single-attachment
        heteroatom fragments, e.g. `NH2`, `OCH3`. The algorithm automatically identifies
        the attachment atom in the modifier fragment and condenses it with the terminal carboxyl.
        """
        if not smiles or not modifier_smiles:
            return None

        try:
            mol = Chem.MolFromSmiles(smiles)
            modifier_mol = Chem.MolFromSmiles(modifier_smiles)
            if mol is None or modifier_mol is None:
                return None

            site = self._find_carboxyl_reaction_site(mol, terminal_only=True)
            attachment_idx = self._find_modifier_attachment_atom(modifier_mol)
            if site is None or attachment_idx is None:
                return None

            carbonyl_c_idx, leaving_o_idx = site
            attachment_h_count = modifier_mol.GetAtomWithIdx(attachment_idx).GetTotalNumHs()

            combined = Chem.CombineMols(mol, modifier_mol)
            rw_mol = Chem.RWMol(combined)

            offset = mol.GetNumAtoms()
            attachment_idx += offset
            rw_mol.RemoveAtom(leaving_o_idx)
            if leaving_o_idx < carbonyl_c_idx:
                carbonyl_c_idx -= 1
            if leaving_o_idx < attachment_idx:
                attachment_idx -= 1
            rw_mol.AddBond(
                carbonyl_c_idx,
                attachment_idx,
                Chem.rdchem.BondType.SINGLE,
            )

            attachment_atom = rw_mol.GetAtomWithIdx(attachment_idx)
            attachment_atom.SetFormalCharge(0)
            attachment_atom.SetNumExplicitHs(max(attachment_h_count - 1, 0))
            attachment_atom.SetNoImplicit(True)

            product_mol = rw_mol.GetMol()
            clear_atom_maps(product_mol)
            Chem.SanitizeMol(product_mol)
            return Chem.MolToSmiles(product_mol)

        except Exception as e:
            logger.debug(f"library-driven C-terminal capping failed: {e}")
            return None

    def acetylate_n_terminal(self, smiles: str) -> Optional[str]:
        """
        N-terminal acetylation: NH2 -> NHCOCH3

        Args:
            smiles: peptide SMILES

        Returns:
            the acetylated SMILES
        """
        return self.apply_n_terminal_modifier(smiles, "Acetyl")

    def cap_n_terminal(self, smiles: str, modifier_smiles: str) -> Optional[str]:
        """Cap the N-terminus with an acyl modification fragment from the library."""
        return self._acylate_n_terminal(smiles, modifier_smiles)

    def add_fatty_acid(self, smiles: str, chain_length: int) -> Optional[str]:
        """
        Add an N-terminal fatty acid.

        Args:
            smiles: peptide SMILES
            chain_length: fatty-acid chain length (carbon count)

        Returns:
            the fatty-acid-modified SMILES
        """
        if not smiles or chain_length < 1:
            return None
        return self.apply_n_terminal_modifier(smiles, f"C{chain_length}")
