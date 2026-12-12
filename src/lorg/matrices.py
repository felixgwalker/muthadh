"""Reference tables used across the toolkit.

Everything here is a published constant or derived from a published formula.
Sources are named in the docstring of each table so that a user can check the
numbers against the paper rather than trusting the file.
"""

from __future__ import annotations

import math

# Standard genetic code (translation table 1). Stop codons map to "*".
CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Three-letter codes, for protein-level variant notation.
AA_THREE_LETTER: dict[str, str] = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
    "*": "Ter",
}

# Grantham (1974), Science 185:862, Table 1: composition (c), polarity (p),
# and molecular volume (v) for each amino acid. The distance itself is
# computed from these three, so no 20x20 matrix is stored.
GRANTHAM_PROPERTIES: dict[str, tuple[float, float, float]] = {
    "S": (1.42, 9.2, 32.0), "R": (0.65, 10.5, 124.0), "L": (0.0, 4.9, 111.0),
    "P": (0.39, 8.0, 32.5), "T": (0.71, 8.6, 61.0), "A": (0.0, 8.1, 31.0),
    "V": (0.0, 5.9, 84.0), "G": (0.74, 9.0, 3.0), "I": (0.0, 5.2, 111.0),
    "F": (0.0, 5.2, 132.0), "Y": (0.20, 6.2, 136.0), "C": (2.75, 5.5, 55.0),
    "H": (0.58, 10.4, 96.0), "Q": (0.89, 10.5, 85.0), "N": (1.33, 11.6, 56.0),
    "K": (0.33, 11.3, 119.0), "D": (1.38, 13.0, 54.0), "E": (0.92, 12.3, 83.0),
    "M": (0.0, 5.7, 105.0), "W": (0.13, 5.4, 170.0),
}

# Grantham's weights and scaling constant.
_GRANTHAM_ALPHA = 1.833
_GRANTHAM_BETA = 0.1018
_GRANTHAM_GAMMA = 0.000399
_GRANTHAM_SCALE = 50.723

# Kyte and Doolittle (1982), J Mol Biol 157:105, hydropathy index.
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Net charge of the side chain at pH 7.
SIDE_CHAIN_CHARGE: dict[str, int] = {aa: 0 for aa in AMINO_ACIDS} | {
    "D": -1, "E": -1, "K": 1, "R": 1, "H": 1,
}

# Hsu et al. (2013), Nat Biotechnol 31:827: position-specific mismatch
# penalties for the MIT off-target score, 5' to 3' along the 20mer spacer.
MIT_MISMATCH_WEIGHTS: tuple[float, ...] = (
    0.0, 0.0, 0.014, 0.0, 0.0, 0.395, 0.317, 0.0, 0.389, 0.079,
    0.445, 0.508, 0.613, 0.851, 0.732, 0.828, 0.615, 0.804, 0.685, 0.583,
)

# IUPAC nucleotide ambiguity codes, used for PAM matching.
IUPAC: dict[str, str] = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}

# PAM and spacer geometry for the nucleases the CRISPR module knows about.
# pam_side is "3prime" when the PAM follows the spacer, as for Cas9.
CAS_VARIANTS: dict[str, dict] = {
    "SpCas9": {"pam": "NGG", "spacer_length": 20, "pam_side": "3prime"},
    "SpCas9-NG": {"pam": "NGN", "spacer_length": 20, "pam_side": "3prime"},
    "SaCas9": {"pam": "NNGRRT", "spacer_length": 21, "pam_side": "3prime"},
    "Nme2Cas9": {"pam": "NNNNCC", "spacer_length": 23, "pam_side": "3prime"},
    "AsCas12a": {"pam": "TTTV", "spacer_length": 23, "pam_side": "5prime"},
    "LbCas12a": {"pam": "TTTV", "spacer_length": 23, "pam_side": "5prime"},
}

# Base editor windows, numbered along the protospacer from its PAM-distal end
# (position 1 = the 5' base of a Cas9 spacer). Ranges are inclusive and follow
# the windows reported for the canonical constructs.
BASE_EDITORS: dict[str, dict] = {
    "BE4max": {"target": "C", "product": "T", "window": (4, 8)},
    "ABE8e": {"target": "A", "product": "G", "window": (4, 8)},
    "ABE7.10": {"target": "A", "product": "G", "window": (4, 7)},
    "evoAPOBEC1-BE4max": {"target": "C", "product": "T", "window": (3, 10)},
}


def grantham_distance(aa1: str, aa2: str) -> float:
    """Grantham (1974) chemical distance between two amino acids.

    Computed from the published composition, polarity, and volume values
    rather than read from a stored matrix, so the formula is visible:

        D = scale * sqrt(alpha*dc^2 + beta*dp^2 + gamma*dv^2)

    Returns 0.0 when the two residues are the same.
    """
    aa1, aa2 = aa1.upper(), aa2.upper()
    if aa1 == aa2:
        return 0.0
    try:
        c1, p1, v1 = GRANTHAM_PROPERTIES[aa1]
        c2, p2, v2 = GRANTHAM_PROPERTIES[aa2]
    except KeyError as exc:
        raise ValueError(f"not a standard amino acid: {exc.args[0]}") from exc
    inner = (
        _GRANTHAM_ALPHA * (c1 - c2) ** 2
        + _GRANTHAM_BETA * (p1 - p2) ** 2
        + _GRANTHAM_GAMMA * (v1 - v2) ** 2
    )
    return _GRANTHAM_SCALE * math.sqrt(inner)


def iupac_matches(pattern: str, sequence: str) -> bool:
    """True when ``sequence`` satisfies an IUPAC ``pattern`` of equal length."""
    if len(pattern) != len(sequence):
        return False
    for code, base in zip(pattern.upper(), sequence.upper()):
        allowed = IUPAC.get(code)
        if allowed is None:
            raise ValueError(f"not an IUPAC code: {code}")
        if base not in allowed:
            return False
    return True
