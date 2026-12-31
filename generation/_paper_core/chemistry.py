"""Assemble peptide structures and return sequence and SMILES records."""

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .blocks import AminoAcidBlock
from .chain import PeptideChain, PeptideChainBuilder

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """
    Generation result.

    Holds the generated peptide chains and related metadata.
    """

    chains: List[PeptideChain] = field(default_factory=list)
    success: bool = True
    message: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def sequences(self) -> List[str]:
        """Return all sequence strings"""
        return [chain.sequence for chain in self.chains]

    @property
    def smiles_list(self) -> List[str]:
        """Return all SMILES"""
        return [chain.smiles for chain in self.chains if chain.smiles]

    @property
    def chain(self) -> Optional[PeptideChain]:
        """Return the first peptide chain (single-generation case)"""
        return self.chains[0] if self.chains else None

    @property
    def sequence(self) -> str:
        """Return the first sequence string (single-generation case)"""
        return self.chain.sequence if self.chain else ""

    @property
    def smiles(self) -> str:
        """Return the first SMILES (single-generation case)"""
        return self.chain.smiles if self.chain else ""

    @property
    def ncaa_positions(self) -> Dict[int, str]:
        """Return the NCAA position map (single-generation case)"""
        if not self.chain:
            return {}
        return {i: b.code for i, b in enumerate(self.chain.blocks) if b.is_ncaa}

    def __len__(self) -> int:
        return len(self.chains)


class ChemicalPeptideGenerator:
    """Build peptide chains and their molecular structures."""

    def __init__(self, library=None):
        """
        Initialise the generator.

        Args:
            library: NCAA library manager (optional)
        """
        self.library = library
        self._ncaa_blocks: Dict[str, AminoAcidBlock] = {}
        self._cationic_pool: List[AminoAcidBlock] = []
        self._hydrophobic_pool: List[AminoAcidBlock] = []
        self._polar_pool: List[AminoAcidBlock] = []
        self._build_ncaa_pools()

    def _build_ncaa_pools(self) -> None:
        """Build the NCAA cache pool and category pool"""
        if not self.library:
            return

        if hasattr(self.library, "get_backbone_entries"):
            entries = list(self.library.get_backbone_entries())
        else:
            entries = list(getattr(self.library, "entries", {}).values())

        for entry in entries:
            code = entry.code
            block = AminoAcidBlock.from_library_entry(entry)
            self._ncaa_blocks[code] = block

            tags = set(t.lower() for t in block.tags)
            if "cationic" in tags or "basic" in tags:
                self._cationic_pool.append(block)
            elif "hydrophobic" in tags or "aromatic" in tags or "lipophilic" in tags:
                self._hydrophobic_pool.append(block)
            else:
                self._polar_pool.append(block)

    def generate_from_sequence(
        self,
        sequence: str,
        n_terminal_mod: Optional[str] = None,
        c_terminal_mod: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate a peptide chain from a sequence string.

        Args:
            sequence: peptide sequence (e.g. 'WRWR' or 'W<D-1-Nal>R')
            n_terminal_mod: explicit N-terminal modification override; `None` means this layer does not add one automatically
            c_terminal_mod: explicit C-terminal modification override; `None` means this layer does not add one automatically

        Returns:
            a GenerationResult object
        """
        try:
            chain = self.assemble_chain(
                sequence=sequence,
                tokens=None,
                n_terminal_mod=n_terminal_mod,
                c_terminal_mod=c_terminal_mod,
            )

            if not chain.smiles:
                return GenerationResult(
                    chains=[chain],
                    success=False,
                    message=f"Peptide chain built but chemical assembly failed: {chain.sequence}",
                    metadata={"input_sequence": sequence},
                )

            return GenerationResult(
                chains=[chain],
                success=True,
                message=f"Peptide chain generated: {chain.sequence}",
                metadata={"input_sequence": sequence},
            )

        except Exception as e:
            logger.error(f"Peptide chain generation failed: {e}")
            return GenerationResult(
                chains=[],
                success=False,
                message=f"Generation failed: {str(e)}",
                metadata={"input_sequence": sequence},
            )

    def generate_from_tokens(
        self,
        tokens: List[str],
        n_terminal_mod: Optional[str] = None,
        c_terminal_mod: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate a peptide chain from a pre-parsed token list (bypassing string parsing).

        Args:
            tokens: pre-parsed token list (e.g. ["K", "D-R", "<ORN>"])
            n_terminal_mod: explicit N-terminal modification override; `None` means this layer does not add one automatically
            c_terminal_mod: explicit C-terminal modification override; `None` means this layer does not add one automatically

        Returns:
            a GenerationResult object
        """
        try:
            chain = self.assemble_chain(
                sequence=None,
                tokens=tokens,
                n_terminal_mod=n_terminal_mod,
                c_terminal_mod=c_terminal_mod,
            )

            if not chain.smiles:
                return GenerationResult(
                    chains=[chain],
                    success=False,
                    message=f"Peptide chain built but chemical assembly failed: {chain.sequence}",
                    metadata={"input_tokens": tokens},
                )

            return GenerationResult(
                chains=[chain],
                success=True,
                message=f"Peptide chain generated: {chain.sequence}",
                metadata={"input_tokens": tokens},
            )

        except Exception as e:
            logger.error(f"Peptide chain generation failed: {e}")
            return GenerationResult(
                chains=[],
                success=False,
                message=f"Generation failed: {str(e)}",
                metadata={"input_tokens": tokens},
            )

    def assemble_chain(
        self,
        sequence: Optional[str] = None,
        tokens: Optional[List[str]] = None,
        n_terminal_mod: Optional[str] = None,
        c_terminal_mod: Optional[str] = None,
    ) -> PeptideChain:
        """
        Unified assembly entry point: accepts either a sequence string or pre-parsed tokens.

        Args:
            sequence: peptide sequence string (optional)
            tokens: pre-parsed token list (takes priority)
            n_terminal_mod: explicit N-terminal modification override; automatic recommendation under formal mode is not done at this layer
            c_terminal_mod: explicit C-terminal modification override; automatic recommendation under formal mode is not done at this layer

        Returns:
            a PeptideChain object
        """
        if tokens is None and sequence is None:
            raise ValueError("Either sequence or tokens must be provided")

        builder = PeptideChainBuilder(library=self.library)
        if tokens is not None:
            builder.add_tokens(tokens)
        else:
            builder.add_many(sequence)

        if n_terminal_mod:
            builder.n_terminal(n_terminal_mod)
        if c_terminal_mod:
            builder.c_terminal(c_terminal_mod)

        return builder.build()

    def generate_batch(
        self,
        sequences: List[str],
        n_terminal_mod: Optional[str] = None,
        c_terminal_mod: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate peptide chains in batch.

        Args:
            sequences: list of peptide sequences
            n_terminal_mod: N-terminal modification (optional)
            c_terminal_mod: C-terminal modification (optional)

        Returns:
            a GenerationResult object
        """
        chains = []
        failed = 0

        for seq in sequences:
            result = self.generate_from_sequence(seq, n_terminal_mod, c_terminal_mod)
            if result.success:
                chains.extend(result.chains)
            else:
                failed += 1

        return GenerationResult(
            chains=chains,
            success=failed == 0,
            message=f"Generated {len(chains)} peptide chains, {failed} failed",
            metadata={
                "total_input": len(sequences),
                "success_count": len(chains),
                "failed_count": failed,
            },
        )

    def generate_from_template(
        self,
        template: str,
        n_terminal_mod: Optional[str] = None,
        c_term_mod: Optional[str] = None,
    ) -> Optional[GenerationResult]:
        """
        Generate a peptide chain from a standard-AA template (no NCAA substitution).

        Args:
            template: standard-AA template sequence
            n_terminal_mod: N-terminal modification
            c_term_mod: C-terminal modification
        """
        return self.generate_from_sequence(
            sequence=template,
            n_terminal_mod=n_terminal_mod,
            c_terminal_mod=c_term_mod,
        )

    def generate_random(
        self,
        length: int,
        ncaa_ratio: float = 0.3,
        n_terminal_mod: Optional[str] = None,
        c_term_mod: Optional[str] = None,
        use_weighted_sampling: bool = True,
        weights: Optional[Dict[str, float]] = None,
    ) -> Optional[GenerationResult]:
        """
        Generate a random peptide chain (supports NCAA substitution).
        """
        if length <= 0:
            return None

        weights = weights or {"cationic": 0.4, "hydrophobic": 0.4, "polar": 0.2}
        std_pools = {
            "cationic": list("KRH"),
            "hydrophobic": list("FILVWY"),
            "polar": list("ACDEGNQST"),
        }

        template = []
        for _ in range(length):
            if use_weighted_sampling:
                category = random.choices(
                    list(weights.keys()), weights=list(weights.values()), k=1
                )[0]
                template.append(random.choice(std_pools.get(category, list("ACDEFGHIKLMNPQRSTVWY"))))
            else:
                template.append(random.choice(list("ACDEFGHIKLMNPQRSTVWY")))

        tokens = template[:]

        num_replace = max(0, int(length * ncaa_ratio))
        if num_replace > 0 and self._ncaa_blocks:
            positions = random.sample(range(length), k=min(num_replace, length))
            for pos in positions:
                base = tokens[pos]
                candidates = [
                    b
                    for b in self._ncaa_blocks.values()
                    if b.base_aa == base and not b.is_d_type
                ]
                if not candidates:
                    candidates = [b for b in self._ncaa_blocks.values() if not b.is_d_type]
                if candidates:
                    tokens[pos] = random.choice(candidates).code

        return self.generate_from_tokens(
            tokens=tokens,
            n_terminal_mod=n_terminal_mod,
            c_terminal_mod=c_term_mod,
        )
