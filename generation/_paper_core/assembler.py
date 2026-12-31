"""
Full peptide backbone block assembler

Fixed version: uses a more reliable peptide-bond formation strategy
based on SMILES pattern substitution rather than direct atom manipulation
"""

import logging
from functools import lru_cache
from typing import List, Optional

from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4096)
def _mol_from_smiles(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return mol


def _copy_mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.Mol(mol)


@lru_cache(maxsize=4096)
def _canonicalize_smiles(smiles: str) -> Optional[str]:
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


class CompletePeptideAssembler:
    """
    Full peptide chain assembler

    Uses a hybrid strategy:
    1. Standard amino acids: generated via RDKit sequence construction
    2. NCAAs: assembled via optimized SMILES concatenation
    """

    def __init__(self):
        """Initializes the assembler"""
        logger.debug("Peptide chain assembler initialized")

    def assemble(
        self,
        aa_smiles_list: List[str],
        n_term_mod: Optional[str] = None,
        c_term_mod: Optional[str] = None,
        validate: bool = True,
    ) -> Optional[str]:
        """
        Assembles the peptide chain

        Args:
            aa_smiles_list: list of amino acid SMILES (N-terminus to C-terminus)
            n_term_mod: N-terminal modification SMILES
            c_term_mod: C-terminal modification SMILES
            validate: whether to validate

        Returns:
            Full peptide chain SMILES
        """
        if not aa_smiles_list:
            logger.warning("Amino acid list is empty")
            return None

        try:
            if len(aa_smiles_list) == 1:
                peptide_smiles = aa_smiles_list[0]
                if c_term_mod == "N":
                    peptide_smiles = self._apply_c_term_modification(
                        peptide_smiles, "N"
                    )
                return peptide_smiles

            peptide_smiles = self._condensation_strategy(aa_smiles_list)

            if not peptide_smiles:
                logger.error("Peptide chain assembly failed")
                return None

            if c_term_mod == "N":
                peptide_smiles = self._apply_c_term_modification(peptide_smiles, "N")

            if validate:
                mol = Chem.MolFromSmiles(peptide_smiles)
                if mol is None:
                    logger.error("SMILES validation failed")
                    return None
                peptide_smiles = Chem.MolToSmiles(mol)

            logger.debug("Assembled a chain of %d residues", len(aa_smiles_list))
            return peptide_smiles

        except Exception as e:
            logger.error(f"Assembly failed: {e}")
            import traceback

            traceback.print_exc()
            return None

    def _condensation_strategy(self, aa_smiles_list: List[str]) -> Optional[str]:
        """
        Condensation strategy: links residues via SMILES pattern matching

        Principle:
        AA1-COOH + H2N-AA2 -> AA1-CO-NH-AA2 + H2O
        """
        try:
            normalized = []
            for smiles in aa_smiles_list:
                canonical = _canonicalize_smiles(smiles)
                if canonical is None:
                    logger.error(f"Invalid SMILES: {smiles}")
                    return None
                normalized.append(canonical)

            result = normalized[0]
            for i in range(1, len(normalized)):
                result = self._couple_two(result, normalized[i])
                if result is None:
                    logger.error(f"Condensation failed at position {i}")
                    return None

            return result

        except Exception as e:
            logger.error(f"Condensation strategy failed: {e}")
            return None

    def _couple_two(self, smiles1: str, smiles2: str) -> Optional[str]:
        """
        Condenses two amino acids

        Uses SMILES string pattern matching and substitution
        """
        try:
            mol1 = _mol_from_smiles(smiles1)
            mol2 = _mol_from_smiles(smiles2)
            if mol1 is None or mol2 is None:
                logger.error("Input SMILES is invalid")
                return None

            alpha_motif = Chem.MolFromSmarts("[N;H1,H2][C;X4][C](=O)O")
            carboxyl = Chem.MolFromSmarts("[C](=O)[O;H1]")
            amino = Chem.MolFromSmarts("[N;H1,H2]")

            alpha_carboxyl = Chem.MolFromSmarts("[C](=O)[O;H1][C;X4]([N;H1,H2])")
            alpha_amino = Chem.MolFromSmarts("[N;H1,H2][C;X4][C](=O)O")

            carboxyl_count = len(mol1.GetSubstructMatches(carboxyl))
            amino_count = len(mol2.GetSubstructMatches(amino))
            has_alpha_carboxyl = mol1.HasSubstructMatch(alpha_carboxyl) or mol1.HasSubstructMatch(alpha_motif)
            has_alpha_amino = mol2.HasSubstructMatch(alpha_amino) or mol2.HasSubstructMatch(alpha_motif)

            if carboxyl_count > 1 and not has_alpha_carboxyl:
                logger.error(f"smiles1 has no alpha-carboxyl group: {smiles1}")
                return None
            if amino_count > 1 and not has_alpha_amino:
                logger.error(f"smiles2 has no alpha-amino group: {smiles2}")
                return None

            if has_alpha_carboxyl and has_alpha_amino:
                rxn_alpha = AllChem.ReactionFromSmarts(
                    "[C:1](=O)[O;H1:3][C;X4:4]([N;H1,H2:5]).[N;H1,H2:7][C;X4:8]C(=O)O>>[C:1](=O)[N:7][C;X4:8]C(=O)O"
                )
                products = rxn_alpha.RunReactants((mol1, mol2))
                if products:
                    product_mol = products[0][0]
                    try:
                        Chem.SanitizeMol(product_mol)
                        return Chem.MolToSmiles(product_mol)
                    except Exception as e:
                        logger.debug(f"alpha-condensation product validation failed: {e}")
                        return None

            if carboxyl_count == 0:
                logger.error(f"smiles1 has no carboxyl group: {smiles1}")
                return None
            if amino_count == 0:
                logger.error(f"smiles2 has no amino group: {smiles2}")
                return None


            rxn_smarts = "[C:1](=[O:2])[OH].[NH2:3]>>[C:1](=[O:2])[NH:3]"
            rxn = AllChem.ReactionFromSmarts(rxn_smarts)

            products = rxn.RunReactants((mol1, mol2))

            if products:
                product_mol = products[0][0]
                try:
                    Chem.SanitizeMol(product_mol)
                    return Chem.MolToSmiles(product_mol)
                except Exception as e:
                    logger.debug(f"Sanitize failed, trying fallback approach: {e}")

            logger.debug("Using fallback string-concatenation approach")

            temp1 = smiles1.rstrip("O")
            temp2 = smiles2.lstrip("N")

            combined = f"{temp1}N{temp2}"

            test_mol = Chem.MolFromSmiles(combined)
            if test_mol:
                return Chem.MolToSmiles(test_mol)

            logger.warning("All condensation methods failed")
            return None

        except Exception as e:
            logger.error(f"Condensation failed: {e}")
            return None

    def _apply_c_term_modification(self, smiles: str, mod_type: str) -> str:
        """
        Applies the C-terminal modification

        Args:
            smiles: peptide chain SMILES
            mod_type: 'N' indicates amidation

        Returns:
            Modified SMILES
        """
        if mod_type == "N":
            try:
                if "C(=O)O" in smiles:
                    idx = smiles.rfind("C(=O)O")
                    if idx != -1:
                        new_smiles = smiles[:idx] + "C(=O)N" + smiles[idx + 6 :]
                        mol = Chem.MolFromSmiles(new_smiles)
                        if mol:
                            return Chem.MolToSmiles(mol)

                return smiles

            except Exception as e:
                logger.error(f"C-terminal modification failed: {e}")
                return smiles

        return smiles


class MappedPeptideAssembler:
    """
    Assembler based on explicit alpha-position mapping

    Uses only the mapped sites for peptide-bond linkage, avoiding side-chain interference.
    """

    def __init__(self):
        logger.debug("Mapped peptide chain assembler initialized")

    def assemble(
        self,
        aa_smiles_list: List[str],
        validate: bool = True,
    ) -> Optional[str]:
        if not aa_smiles_list:
            logger.warning("Amino acid list is empty")
            return None

        try:
            if len(aa_smiles_list) == 1:
                mol = _copy_mol_from_smiles(aa_smiles_list[0])
                if mol is None:
                    return None
                self._clear_maps(mol)
                return Chem.MolToSmiles(mol)

            chain_mol = _copy_mol_from_smiles(aa_smiles_list[0])
            if chain_mol is None:
                return None

            for i in range(1, len(aa_smiles_list)):
                next_mol = _copy_mol_from_smiles(aa_smiles_list[i])
                if next_mol is None:
                    return None
                chain_mol = self._couple_two_mols(chain_mol, next_mol)
                if chain_mol is None:
                    logger.debug("Mapped condensation failed at position %s", i)
                    return None

            if validate:
                try:
                    Chem.SanitizeMol(chain_mol)
                except Exception:
                    logger.debug("SMILES validation failed")
                    return None

            self._clear_maps(chain_mol)
            chain_smiles = Chem.MolToSmiles(chain_mol)

            return chain_smiles

        except Exception as e:
            logger.warning("Mapped assembly failed: %s", e)
            return None

    @staticmethod
    def _clear_maps(mol: Chem.Mol) -> None:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

    def _assign_terminal_carboxyl_map(self, mol: Chem.Mol) -> bool:
        from .alpha_mapping import assign_terminal_carboxyl_map

        return assign_terminal_carboxyl_map(mol)

    def _assign_alpha_amino_map(self, mol: Chem.Mol) -> bool:
        from .alpha_mapping import assign_alpha_amino_map

        return assign_alpha_amino_map(mol)

    def _couple_two(self, chain_smiles: str, next_smiles: str) -> Optional[str]:
        mol_chain = _copy_mol_from_smiles(chain_smiles)
        mol_next = _copy_mol_from_smiles(next_smiles)
        if mol_chain is None or mol_next is None:
            return None
        product_mol = self._couple_two_mols(mol_chain, mol_next)
        if product_mol is None:
            return None
        self._clear_maps(product_mol)
        return Chem.MolToSmiles(product_mol)

    def _couple_two_mols(
        self,
        mol_chain: Chem.Mol,
        mol_next: Chem.Mol,
    ) -> Optional[Chem.Mol]:
        mol_chain = Chem.Mol(mol_chain)
        mol_next = Chem.Mol(mol_next)

        if not self._assign_terminal_carboxyl_map(mol_chain):
            return None
        if not self._assign_alpha_amino_map(mol_next):
            return None

        chain_c_idx = None
        for atom in mol_chain.GetAtoms():
            if atom.GetAtomMapNum() == 2:
                chain_c_idx = atom.GetIdx()
                break
        next_n_idx = None
        for atom in mol_next.GetAtoms():
            if atom.GetAtomMapNum() == 1:
                next_n_idx = atom.GetIdx()
                break
        if chain_c_idx is None or next_n_idx is None:
            return None

        oh_idx = None
        chain_c_atom = mol_chain.GetAtomWithIdx(chain_c_idx)
        for nbr in chain_c_atom.GetNeighbors():
            bond = mol_chain.GetBondBetweenAtoms(chain_c_idx, nbr.GetIdx())
            if (
                nbr.GetAtomicNum() == 8
                and bond
                and bond.GetBondType() == Chem.rdchem.BondType.SINGLE
                and (nbr.GetTotalNumHs() > 0 or nbr.GetFormalCharge() == -1)
            ):
                oh_idx = nbr.GetIdx()
                break
        if oh_idx is None:
            return None

        combined = Chem.CombineMols(mol_chain, mol_next)
        rw = Chem.RWMol(combined)
        offset = mol_chain.GetNumAtoms()
        rw.AddBond(chain_c_idx, offset + next_n_idx, Chem.rdchem.BondType.SINGLE)
        n_atom = rw.GetAtomWithIdx(offset + next_n_idx)
        current_h = n_atom.GetTotalNumHs()
        if current_h > 0:
            n_atom.SetNumExplicitHs(max(current_h - 1, 0))
            n_atom.SetNoImplicit(True)
        rw.RemoveAtom(oh_idx)

        product_mol = rw.GetMol()
        try:
            Chem.SanitizeMol(product_mol)
        except Exception:
            return None

        self._clear_maps(product_mol)
        if not self._assign_terminal_carboxyl_map(product_mol):
            return None
        return product_mol
