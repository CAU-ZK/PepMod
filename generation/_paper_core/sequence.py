import logging
import re
from typing import List, Set

logger = logging.getLogger(__name__)

def tokenize_sequence(sequence: str) -> List[str]:
    """
    Tokenizes a peptide sequence into its constituent components.

    Handles:
    - N-terminal caps (e.g., Ac-, C10-, C6-)
    - Angle bracket NCAAs (e.g., <D-ALA>, <5-F-TRP>)
    - D-amino acid prefixes (e.g., D-K)
    - C-terminal modifications (e.g., -NH2)
    - Standard amino acids (e.g., A, K, R)

    Args:
        sequence: The input peptide string.

    Returns:
        A list of string tokens.
    """
    tokens = []

    lipid_match = re.match(r'^([A-Za-z][A-Za-z0-9:]*|C\d+(?::\d+)?(?:-OH)?)-', sequence)
    remaining_seq = sequence
    if lipid_match:
        prefix_token = lipid_match.group(1)
        if len(prefix_token) > 1 and prefix_token.upper() not in {"D", "L"}:
            token = f"{prefix_token}-"
            tokens.append(token)
            remaining_seq = sequence[len(token):]

    i = 0
    n = len(remaining_seq)
    while i < n:
        terminal_match = re.match(r"^-(?:[A-Za-z][A-Za-z0-9]*)$", remaining_seq[i:])
        if terminal_match:
            tokens.append(terminal_match.group(0))
            i = n
            continue

        if remaining_seq[i] == '-':
            i += 1
            continue

        if remaining_seq[i] == '<':
            end_bracket = remaining_seq.find('>', i)
            if end_bracket != -1:
                tokens.append(remaining_seq[i:end_bracket+1])
                i = end_bracket + 1
                continue

        if remaining_seq[i:].startswith("D-") and i+2 < n and remaining_seq[i+2].isalpha():
             tokens.append(remaining_seq[i:i+3])
             i += 3
             continue

        if remaining_seq[i].isupper():
            tokens.append(remaining_seq[i])
            i += 1
            continue

        logger.warning(
            "Skipping unrecognized character '%s' at position %d in '%s'",
            remaining_seq[i], i, sequence,
        )
        i += 1

    return tokens

def calculate_net_charge(sequence: str) -> float:
    """
    Calculates the net charge of a peptide sequence at neutral pH.

    Uses tokenize_sequence to parse the sequence.
    Handles:
    - N-terminus (+1 unless lipidated)
    - C-terminus (-1 unless amidated)
    - Positive residues: K, R, H, D-K, D-R, D-H, <Orn>, <Dab>, <Dap>, <Harg>
    - Negative residues: D, E, D-D, D-E
    """
    tokens = tokenize_sequence(sequence)
    charge = 0.0

    positive_bases = {'K', 'R', 'H', 'ORN', 'DAB', 'DAP', 'HARG'}
    negative_bases = {'D', 'E'}

    has_lipid = False
    if tokens and tokens[0].endswith('-'):
         has_lipid = True

    if not has_lipid:
        charge += 1.0

    has_amidated_cterm = False
    if tokens and tokens[-1].startswith("-"):
        has_amidated_cterm = True

    if not has_amidated_cterm:
        charge -= 1.0

    for token in tokens:
        identity = ""

        if token.startswith('<') and token.endswith('>'):
            content = token[1:-1].upper()
            if content.startswith('D-') and len(content) > 2:
                content = content[2:]
            identity = content

        elif token.startswith('D-') and len(token) == 3:
            identity = token[2].upper()

        elif len(token) == 1 and token.isalpha():
            identity = token.upper()
        else:
            continue

        if identity in positive_bases or identity in {'LYS', 'ARG', 'HIS'}:
            charge += 1.0
        elif identity in negative_bases or identity in {'ASP', 'GLU'}:
            charge -= 1.0

    return charge

def count_residues(sequence: str) -> int:
    """
    Counts the number of amino acid residues in the sequence.
    Ignores lipid prefixes and C-terminal caps.
    """
    tokens = tokenize_sequence(sequence)
    count = 0
    for token in tokens:
        if token.endswith("-"):
            continue
        if token.startswith("-"):
            continue
        count += 1
    return count
