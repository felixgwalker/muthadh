"""Core sequence handling: composition, translation, ORFs, and codon usage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .matrices import CODON_TABLE

DNA_COMPLEMENT = str.maketrans("ACGTURYSWKMBDHVNacgtyrswkmbdhvn",
                               "TGCAAYRSWMKVHDBNtgcarywsmkvhdbn")

_VALID_DNA = set("ACGTN")


def clean_sequence(sequence: str) -> str:
    """Upper-case a sequence and strip whitespace, including line breaks."""
    return "".join(sequence.split()).upper()


def validate_dna(sequence: str, allow_n: bool = True) -> str:
    """Return a cleaned sequence, raising ``ValueError`` on unexpected bases."""
    seq = clean_sequence(sequence)
    allowed = _VALID_DNA if allow_n else _VALID_DNA - {"N"}
    bad = sorted(set(seq) - allowed)
    if bad:
        raise ValueError(f"unexpected bases in sequence: {', '.join(bad)}")
    return seq


def reverse_complement(sequence: str) -> str:
    """Reverse complement of a DNA sequence, ambiguity codes included."""
    return clean_sequence(sequence).translate(DNA_COMPLEMENT)[::-1]


def gc_content(sequence: str) -> float:
    """Fraction of G and C among the unambiguous bases of ``sequence``.

    Ns are excluded from both numerator and denominator, so a half-masked
    sequence reports the GC of the part that was actually called.
    """
    seq = validate_dna(sequence)
    counts = Counter(seq)
    called = counts["A"] + counts["C"] + counts["G"] + counts["T"]
    if called == 0:
        raise ValueError("sequence contains no called bases")
    return (counts["G"] + counts["C"]) / called


def gc_windows(sequence: str, window: int, step: int | None = None):
    """Sliding-window GC content.

    Returns a list of ``(start, end, gc)`` tuples with zero-based, half-open
    coordinates. Windows made up entirely of Ns report ``float('nan')``.
    """
    seq = validate_dna(sequence)
    if window <= 0:
        raise ValueError("window must be positive")
    if len(seq) < window:
        raise ValueError("sequence is shorter than the window")
    step = window if step is None else step
    if step <= 0:
        raise ValueError("step must be positive")
    out = []
    for start in range(0, len(seq) - window + 1, step):
        chunk = seq[start : start + window]
        try:
            value = gc_content(chunk)
        except ValueError:
            value = float("nan")
        out.append((start, start + window, value))
    return out


def gc_skew(sequence: str) -> float:
    """(G - C) / (G + C), the standard strand-asymmetry measure."""
    seq = validate_dna(sequence)
    g, c = seq.count("G"), seq.count("C")
    if g + c == 0:
        raise ValueError("sequence contains no G or C")
    return (g - c) / (g + c)


def translate(sequence: str, to_stop: bool = False) -> str:
    """Translate a DNA sequence in frame 1.

    Trailing bases that do not complete a codon are ignored. Codons holding an
    N, or any other ambiguity code, translate to "X".
    """
    seq = clean_sequence(sequence)
    protein = []
    for i in range(0, len(seq) - len(seq) % 3, 3):
        residue = CODON_TABLE.get(seq[i : i + 3], "X")
        if residue == "*" and to_stop:
            break
        protein.append(residue)
    return "".join(protein)


@dataclass(frozen=True)
class ORF:
    """An open reading frame on one strand of a sequence."""

    start: int
    end: int
    strand: str
    frame: int
    nucleotides: str
    protein: str

    @property
    def length_nt(self) -> int:
        return self.end - self.start


def find_orfs(sequence: str, min_protein_length: int = 30,
              both_strands: bool = True) -> list[ORF]:
    """Find ATG-initiated, stop-terminated ORFs.

    Coordinates are zero-based and half-open, and always refer to the forward
    strand of the sequence as supplied. Only ORFs with an in-frame stop codon
    are returned, so a truncated 3' end does not produce a hit. Results are
    sorted by decreasing protein length.
    """
    seq = validate_dna(sequence)
    strands = [("+", seq)]
    if both_strands:
        strands.append(("-", reverse_complement(seq)))
    orfs: list[ORF] = []
    for strand, working in strands:
        n = len(working)
        for frame in range(3):
            i = frame
            while i < n - 2:
                if working[i : i + 3] != "ATG":
                    i += 3
                    continue
                for j in range(i, n - 2, 3):
                    if CODON_TABLE.get(working[j : j + 3]) == "*":
                        nt = working[i : j + 3]
                        protein = translate(nt, to_stop=True)
                        if len(protein) >= min_protein_length:
                            if strand == "+":
                                start, end = i, j + 3
                            else:
                                start, end = n - (j + 3), n - i
                            orfs.append(
                                ORF(start, end, strand, frame, nt, protein)
                            )
                        i = j + 3
                        break
                else:
                    i = n
    orfs.sort(key=lambda o: (-len(o.protein), o.start))
    return orfs


def codon_counts(cds: str) -> dict[str, int]:
    """Count codons in a coding sequence, ignoring codons holding an N."""
    seq = validate_dna(cds)
    if len(seq) % 3:
        raise ValueError("coding sequence length is not a multiple of three")
    counts = Counter(
        seq[i : i + 3] for i in range(0, len(seq), 3) if "N" not in seq[i : i + 3]
    )
    return dict(counts)


def relative_adaptiveness(reference_counts: dict[str, int]) -> dict[str, float]:
    """Relative adaptiveness (w) per codon, as in Sharp and Li (1987).

    For each synonymous family, w is the codon's frequency divided by the
    frequency of the commonest codon in that family. Codons absent from the
    reference are given a small non-zero value so that the CAI of a sequence
    using them stays finite.
    """
    families: dict[str, list[str]] = {}
    for codon, aa in CODON_TABLE.items():
        families.setdefault(aa, []).append(codon)
    weights: dict[str, float] = {}
    for _aa, codons in families.items():
        counts = {c: reference_counts.get(c, 0) for c in codons}
        top = max(counts.values())
        for codon, count in counts.items():
            if top == 0:
                weights[codon] = 1.0
            elif count == 0:
                weights[codon] = 0.5 / top
            else:
                weights[codon] = count / top
    return weights


def codon_adaptation_index(cds: str, weights: dict[str, float]) -> float:
    """Codon adaptation index: the geometric mean of the codon weights.

    Single-codon families (Met and Trp) and stop codons are excluded, as in
    the original definition, since they carry no choice of codon.
    """
    seq = validate_dna(cds)
    if len(seq) % 3:
        raise ValueError("coding sequence length is not a multiple of three")
    logs = []
    for i in range(0, len(seq), 3):
        codon = seq[i : i + 3]
        aa = CODON_TABLE.get(codon)
        if aa is None or aa in {"*", "M", "W"}:
            continue
        w = weights.get(codon)
        if w is None or w <= 0:
            continue
        logs.append(np.log(w))
    if not logs:
        raise ValueError("no scorable codons in the coding sequence")
    return float(np.exp(np.mean(logs)))


def optimise_codons(cds: str, reference_counts: dict[str, int],
                    avoid_motifs: tuple[str, ...] = ()) -> dict:
    """Recode a CDS towards a host's preferred codons, keeping the protein.

    Each codon is replaced by the highest-weighted synonymous codon for the
    same residue. Where that choice would create one of ``avoid_motifs``, for
    example a restriction site, the next-best synonymous codon is taken
    instead; if every synonymous codon creates the motif, the original is
    kept. Returns the recoded sequence with the CAI before and after.
    """
    seq = validate_dna(cds, allow_n=False)
    if len(seq) % 3:
        raise ValueError("coding sequence length is not a multiple of three")
    weights = relative_adaptiveness(reference_counts)
    by_aa: dict[str, list[str]] = {}
    for codon, aa in CODON_TABLE.items():
        by_aa.setdefault(aa, []).append(codon)
    for aa in by_aa:
        by_aa[aa].sort(key=lambda c: weights[c], reverse=True)

    motifs = tuple(m.upper() for m in avoid_motifs)
    out: list[str] = []
    changed = 0
    for i in range(0, len(seq), 3):
        codon = seq[i : i + 3]
        aa = CODON_TABLE.get(codon)
        if aa is None:
            out.append(codon)
            continue
        chosen = codon
        for candidate in by_aa[aa]:
            tail = "".join(out[-2:]) + candidate
            if motifs and any(m in tail for m in motifs):
                continue
            chosen = candidate
            break
        if chosen != codon:
            changed += 1
        out.append(chosen)
    recoded = "".join(out)
    if translate(recoded) != translate(seq):
        raise RuntimeError("recoding changed the protein sequence")
    return {
        "sequence": recoded,
        "codons_changed": changed,
        "cai_before": codon_adaptation_index(seq, weights),
        "cai_after": codon_adaptation_index(recoded, weights),
        "gc_before": gc_content(seq),
        "gc_after": gc_content(recoded),
    }
