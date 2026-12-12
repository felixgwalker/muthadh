"""Variant interpretation: coding consequence, missense cost, splice motifs."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .matrices import (
    AA_THREE_LETTER,
    CODON_TABLE,
    GRANTHAM_PROPERTIES,
    KYTE_DOOLITTLE,
    SIDE_CHAIN_CHARGE,
    grantham_distance,
)
from .sequence import translate, validate_dna


@dataclass
class Consequence:
    """The consequence of one variant on a coding sequence."""

    consequence: str
    cds_position: int
    codon_number: int
    reference_codon: str
    alternative_codon: str
    reference_aa: str
    alternative_aa: str
    protein_notation: str
    cds_notation: str
    length_change: int

    def as_dict(self) -> dict:
        return asdict(self)


def cds_consequence(cds: str, position: int, reference: str,
                    alternative: str) -> Consequence:
    """Classify a variant on a coding sequence.

    ``position`` is 1-based within the CDS, which must start at the A of the
    initiator codon. ``reference`` is the base or bases the variant replaces
    and ``alternative`` what replaces them, in VCF style, so a deletion has a
    shorter alternative and an insertion a longer one.

    Consequences returned: synonymous_variant, missense_variant,
    stop_gained, stop_lost, start_lost, frameshift_variant,
    inframe_deletion, and inframe_insertion. Notation follows HGVS loosely
    enough to read, with c. for the coding change and p. for the protein one;
    it is not a full HGVS implementation, and a clinical submission should go
    through a dedicated validator.
    """
    seq = validate_dna(cds, allow_n=False)
    ref = validate_dna(reference, allow_n=False)
    alt = validate_dna(alternative, allow_n=False) if alternative else ""
    if len(seq) % 3:
        raise ValueError("coding sequence length is not a multiple of three")
    if position < 1 or position + len(ref) - 1 > len(seq):
        raise ValueError("variant falls outside the coding sequence")
    start = position - 1
    if seq[start : start + len(ref)] != ref:
        raise ValueError(
            f"reference allele {ref} does not match the CDS at position {position} "
            f"({seq[start:start + len(ref)]})"
        )

    altered = seq[:start] + alt + seq[start + len(ref) :]
    length_change = len(alt) - len(ref)
    codon_number = start // 3 + 1
    ref_codon = seq[(codon_number - 1) * 3 : codon_number * 3]
    cds_note = (
        f"c.{position}{ref}>{alt}" if len(ref) == len(alt) == 1
        else f"c.{position}_{position + len(ref) - 1}del{ref}ins{alt or '-'}"
    )

    if length_change % 3 != 0:
        return Consequence(
            consequence="frameshift_variant",
            cds_position=position,
            codon_number=codon_number,
            reference_codon=ref_codon,
            alternative_codon="",
            reference_aa=CODON_TABLE.get(ref_codon, "X"),
            alternative_aa="",
            protein_notation=(
                f"p.{AA_THREE_LETTER.get(CODON_TABLE.get(ref_codon, 'X'), 'Xaa')}"
                f"{codon_number}fs"
            ),
            cds_notation=cds_note,
            length_change=length_change,
        )

    if len(ref) != len(alt):
        kind = "inframe_insertion" if length_change > 0 else "inframe_deletion"
        return Consequence(
            consequence=kind,
            cds_position=position,
            codon_number=codon_number,
            reference_codon=ref_codon,
            alternative_codon="",
            reference_aa=CODON_TABLE.get(ref_codon, "X"),
            alternative_aa="",
            protein_notation=(
                f"p.{AA_THREE_LETTER.get(CODON_TABLE.get(ref_codon, 'X'), 'Xaa')}"
                f"{codon_number}{'ins' if length_change > 0 else 'del'}"
            ),
            cds_notation=cds_note,
            length_change=length_change,
        )

    alt_codon = altered[(codon_number - 1) * 3 : codon_number * 3]
    ref_aa = CODON_TABLE.get(ref_codon, "X")
    alt_aa = CODON_TABLE.get(alt_codon, "X")

    if codon_number == 1 and alt_aa != "M":
        kind = "start_lost"
    elif ref_aa == alt_aa:
        kind = "synonymous_variant"
    elif alt_aa == "*":
        kind = "stop_gained"
    elif ref_aa == "*":
        kind = "stop_lost"
    else:
        kind = "missense_variant"

    notation = (
        f"p.{AA_THREE_LETTER.get(ref_aa, 'Xaa')}{codon_number}"
        f"{AA_THREE_LETTER.get(alt_aa, 'Xaa')}"
    )
    if kind == "synonymous_variant":
        notation = f"p.{AA_THREE_LETTER.get(ref_aa, 'Xaa')}{codon_number}="
    return Consequence(
        consequence=kind,
        cds_position=position,
        codon_number=codon_number,
        reference_codon=ref_codon,
        alternative_codon=alt_codon,
        reference_aa=ref_aa,
        alternative_aa=alt_aa,
        protein_notation=notation,
        cds_notation=cds_note,
        length_change=0,
    )


def missense_cost(reference_aa: str, alternative_aa: str) -> dict:
    """Physicochemical cost of an amino acid substitution.

    Returns the Grantham distance, the change in Kyte-Doolittle hydropathy,
    the change in side-chain charge, the change in residue volume, and a
    composite on 0 to 1. The composite is the mean of the Grantham distance
    scaled by its maximum of 215, the absolute hydropathy change scaled by
    9, and the absolute charge change scaled by 2. It is a transparent
    ranking aid, not a pathogenicity predictor: no conservation, no
    structure, and no training data go into it.
    """
    ref = reference_aa.upper()
    alt = alternative_aa.upper()
    for aa in (ref, alt):
        if aa not in GRANTHAM_PROPERTIES:
            raise ValueError(f"not a standard amino acid: {aa}")
    grantham = grantham_distance(ref, alt)
    hydropathy = KYTE_DOOLITTLE[alt] - KYTE_DOOLITTLE[ref]
    charge = SIDE_CHAIN_CHARGE[alt] - SIDE_CHAIN_CHARGE[ref]
    volume = GRANTHAM_PROPERTIES[alt][2] - GRANTHAM_PROPERTIES[ref][2]
    composite = float(np.mean([
        min(1.0, grantham / 215),
        min(1.0, abs(hydropathy) / 9),
        min(1.0, abs(charge) / 2),
    ]))
    return {
        "reference_aa": ref,
        "alternative_aa": alt,
        "grantham_distance": grantham,
        "hydropathy_change": hydropathy,
        "charge_change": charge,
        "volume_change": volume,
        "proline_introduced": alt == "P",
        "glycine_lost": ref == "G",
        "cysteine_lost": ref == "C",
        "composite_cost": composite,
    }


def build_pwm(sequences, pseudocount: float = 0.25) -> np.ndarray:
    """Build a position weight matrix from aligned, equal-length sequences.

    Returns a 4 by L array of log2 odds against a uniform background, with
    rows ordered A, C, G, T. The pseudocount keeps unobserved bases finite.
    """
    cleaned = [validate_dna(s, allow_n=False) for s in sequences]
    if not cleaned:
        raise ValueError("no training sequences supplied")
    width = len(cleaned[0])
    if any(len(s) != width for s in cleaned):
        raise ValueError("training sequences must all be the same length")
    if pseudocount <= 0:
        raise ValueError("pseudocount must be positive")
    order = "ACGT"
    counts = np.full((4, width), pseudocount)
    for seq in cleaned:
        for j, base in enumerate(seq):
            counts[order.index(base), j] += 1
    freqs = counts / counts.sum(axis=0, keepdims=True)
    return np.log2(freqs / 0.25)


def score_motif(sequence: str, pwm: np.ndarray) -> float:
    """Sum of PWM log-odds for a sequence of the matrix's own width."""
    seq = validate_dna(sequence, allow_n=False)
    if pwm.shape[0] != 4:
        raise ValueError("a PWM must have four rows, ordered A, C, G, T")
    if len(seq) != pwm.shape[1]:
        raise ValueError("sequence length must match the PWM width")
    order = "ACGT"
    return float(sum(pwm[order.index(base), j] for j, base in enumerate(seq)))


def scan_motif(sequence: str, pwm: np.ndarray, threshold: float | None = None):
    """Score every window of a sequence against a PWM.

    Returns ``(start, score, window)`` tuples, sorted by decreasing score and
    filtered to scores at or above ``threshold`` when one is given.
    """
    seq = validate_dna(sequence, allow_n=False)
    width = pwm.shape[1]
    if len(seq) < width:
        raise ValueError("sequence is shorter than the PWM")
    hits = []
    for start in range(len(seq) - width + 1):
        window = seq[start : start + width]
        score = score_motif(window, pwm)
        if threshold is None or score >= threshold:
            hits.append((start, score, window))
    hits.sort(key=lambda h: -h[1])
    return hits


def splice_site_delta(reference_window: str, alternative_window: str,
                      pwm: np.ndarray) -> dict:
    """Change in splice-site strength between a reference and variant window.

    Both windows must be the width of the PWM and cover the same positions of
    the motif, with the variant inside them. A negative delta means the site
    is weakened. Interpretation is relative: compare the delta for a variant
    against deltas for variants known to disrupt the same site, since the
    absolute log-odds scale depends on the training set behind the matrix.
    """
    ref_score = score_motif(reference_window, pwm)
    alt_score = score_motif(alternative_window, pwm)
    delta = alt_score - ref_score
    if delta <= -2:
        call = "likely weakened"
    elif delta >= 2:
        call = "likely strengthened"
    else:
        call = "little change"
    return {
        "reference_score": ref_score,
        "alternative_score": alt_score,
        "delta": delta,
        "interpretation": call,
    }


def synonymous_context(cds: str, position: int, reference: str,
                       alternative: str, codon_weights: dict[str, float] | None = None
                       ) -> dict:
    """Context for a synonymous variant, which is not the same as inert.

    Reports the codon change, the change in relative adaptiveness when a
    codon weight table is supplied, the local GC change, and whether the
    variant falls within three bases of an exon boundary as supplied through
    ``cds``, which it cannot know, so that part is left to the caller. The
    point of this function is to collect the quantities that bear on whether
    a silent change is really silent: codon usage, GC, and proximity to
    splice signals.
    """
    result = cds_consequence(cds, position, reference, alternative)
    if result.consequence != "synonymous_variant":
        raise ValueError(
            f"variant is {result.consequence}, not synonymous"
        )
    weights = codon_weights or {}
    before = weights.get(result.reference_codon)
    after = weights.get(result.alternative_codon)
    seq = validate_dna(cds, allow_n=False)
    low = max(0, position - 1 - 15)
    high = min(len(seq), position + 15)
    window = seq[low:high]
    gc = (window.count("G") + window.count("C")) / len(window)
    return {
        "codon_change": f"{result.reference_codon}>{result.alternative_codon}",
        "amino_acid": result.reference_aa,
        "protein_notation": result.protein_notation,
        "weight_before": before,
        "weight_after": after,
        "weight_change": (after - before) if (before is not None and after is not None)
        else None,
        "local_gc_31bp": gc,
        "distance_to_cds_start": position - 1,
        "distance_to_cds_end": len(seq) - position,
    }


def translate_and_compare(cds: str, altered_cds: str) -> dict:
    """Translate two coding sequences and describe how the proteins differ."""
    ref_protein = translate(cds, to_stop=True)
    alt_protein = translate(altered_cds, to_stop=True)
    first = None
    for i, (a, b) in enumerate(zip(ref_protein, alt_protein), start=1):
        if a != b:
            first = i
            break
    if first is None and len(ref_protein) != len(alt_protein):
        first = min(len(ref_protein), len(alt_protein)) + 1
    return {
        "reference_protein": ref_protein,
        "alternative_protein": alt_protein,
        "identical": ref_protein == alt_protein,
        "first_difference": first,
        "reference_length": len(ref_protein),
        "alternative_length": len(alt_protein),
    }
