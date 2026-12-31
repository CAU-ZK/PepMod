

from __future__ import annotations

from typing import Optional

from rdkit import Chem

_ALPHA_MONOMER_PATTERNS = (
    Chem.MolFromSmarts("[N;H1,H2;!$(N[C,S,P]=O):1][C;X4:3]([*])[C:2](=O)[O;H1,-1]"),
    Chem.MolFromSmarts("[N;H1,H2;!$(N[C,S,P]=O):1][C;X4:3][C:2](=O)[O;H1,-1]"),
    Chem.MolFromSmarts(
        "[N;H0;X3;!$(N[C,S,P]=O):1]([CH3])[C;X4:3]([*])[C:2](=O)[O;H1,-1]"
    ),
    Chem.MolFromSmarts("[N;H0;X3;!$(N[C,S,P]=O):1]([CH3])[C;X4:3][C:2](=O)[O;H1,-1]"),
    Chem.MolFromSmarts("[N;H0,H1;R;!$(N[C,S,P]=O):1][C;X4;R:3][C:2](=O)[O;H1,-1]"),
    Chem.MolFromSmarts("[N;H0,H1;R;!$(N[C,S,P]=O):1][C;X4:3][C:2](=O)[O;H1,-1]"),
)
_ALPHA_AMINO_PATTERNS = (
    Chem.MolFromSmarts("[N;H1,H2;!$(N[C,S,P]=O):1][C;X4]([*])C(=O)[O;H1,-1]"),
    Chem.MolFromSmarts("[N;H0;X3;!$(N[C,S,P]=O):1]([CH3])[C;X4]C(=O)[O;H1,-1]"),
    Chem.MolFromSmarts("[N;H0,H1;R;!$(N[C,S,P]=O):1][C;X4;R]C(=O)[O;H1,-1]"),
    Chem.MolFromSmarts("[N;H0,H1;R;!$(N[C,S,P]=O):1][C;X4]C(=O)[O;H1,-1]"),
)


def clear_atom_maps(mol: Chem.Mol) -> None:
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)


def map_alpha_monomer(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    clear_atom_maps(mol)

    n_idx = None
    c_idx = None
    for pattern in _ALPHA_MONOMER_PATTERNS:
        matches = mol.GetSubstructMatches(pattern)
        if not matches:
            continue
        match = matches[0]
        for atom_idx, pattern_atom in enumerate(pattern.GetAtoms()):
            map_num = pattern_atom.GetAtomMapNum()
            if map_num == 1:
                n_idx = match[atom_idx]
            elif map_num == 2:
                c_idx = match[atom_idx]
        if n_idx is not None and c_idx is not None:
            break

    if n_idx is None or c_idx is None:
        return None

    mol.GetAtomWithIdx(n_idx).SetAtomMapNum(1)
    mol.GetAtomWithIdx(c_idx).SetAtomMapNum(2)
    return Chem.MolToSmiles(mol)


def assign_terminal_carboxyl_map(mol: Chem.Mol) -> bool:
    clear_atom_maps(mol)
    candidate_c = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        if atom.GetTotalValence() < 3:
            continue
        neighbors = atom.GetNeighbors()
        has_double_o = False
        has_oh = False
        alpha_c = None
        for nbr in neighbors:
            bond = mol.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx())
            if nbr.GetAtomicNum() == 8 and bond and bond.GetBondType() == Chem.rdchem.BondType.DOUBLE:
                has_double_o = True
            elif nbr.GetAtomicNum() == 8 and bond and bond.GetBondType() == Chem.rdchem.BondType.SINGLE:
                if nbr.GetTotalNumHs() > 0 or nbr.GetFormalCharge() == -1:
                    has_oh = True
            elif nbr.GetAtomicNum() == 6:
                alpha_c = nbr
        if has_double_o and has_oh and alpha_c is not None:
            has_n_neighbor = any(n.GetAtomicNum() == 7 for n in alpha_c.GetNeighbors())
            if has_n_neighbor:
                candidate_c.append(atom)

    if not candidate_c:
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 6:
                continue
            neighbors = atom.GetNeighbors()
            has_double_o = any(
                n.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx())
                and mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx()).GetBondType()
                == Chem.rdchem.BondType.DOUBLE
                for n in neighbors
            )
            has_oh = any(
                n.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx())
                and mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx()).GetBondType()
                == Chem.rdchem.BondType.SINGLE
                and (n.GetTotalNumHs() > 0 or n.GetFormalCharge() == -1)
                for n in neighbors
            )
            if has_double_o and has_oh:
                candidate_c.append(atom)

    if len(candidate_c) != 1:
        return False

    candidate_c[0].SetAtomMapNum(2)
    return True


def assign_alpha_amino_map(mol: Chem.Mol) -> bool:

    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum() == 1:
            return True

    for pattern in _ALPHA_AMINO_PATTERNS:
        matches = mol.GetSubstructMatches(pattern)
        if matches:
            mol.GetAtomWithIdx(matches[0][0]).SetAtomMapNum(1)
            return True

    return False
