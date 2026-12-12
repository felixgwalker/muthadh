"""CRISPR design: guide finding, specificity, repair outcomes, and donors."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import combinations

import numpy as np

from .matrices import (
    BASE_EDITORS,
    CAS_VARIANTS,
    MIT_MISMATCH_WEIGHTS,
    iupac_matches,
)
from .sequence import reverse_complement, validate_dna


@dataclass(frozen=True)
class Guide:
    """A candidate guide RNA target site on a reference sequence."""

    spacer: str
    pam: str
    strand: str
    start: int
    end: int
    cut_site: int
    gc: float

    def as_dict(self) -> dict:
        return asdict(self)


def list_cas_variants() -> dict[str, dict]:
    """The nucleases this module knows the PAM and spacer geometry for."""
    return {name: dict(spec) for name, spec in CAS_VARIANTS.items()}


def find_guides(sequence: str, cas: str = "SpCas9",
                gc_range: tuple[float, float] | None = (0.30, 0.80),
                forbid_poly_t: bool = True) -> list[Guide]:
    """Find guide target sites for a nuclease on both strands.

    Coordinates are zero-based, half-open, and always on the forward strand of
    the sequence as supplied. ``start`` and ``end`` bound the spacer, not the
    PAM. The cut site is the position of the nick: three bases 5' of the PAM
    for Cas9, and after the nineteenth spacer base for Cas12a, which leaves a
    staggered cut, so treat it as approximate for Cas12a.

    ``gc_range`` drops guides outside a GC window, and ``forbid_poly_t``
    drops guides holding TTTT, which terminates transcription from a U6
    promoter. Pass ``gc_range=None`` to keep everything.
    """
    if cas not in CAS_VARIANTS:
        raise ValueError(f"unknown nuclease: {cas}. Known: {', '.join(CAS_VARIANTS)}")
    spec = CAS_VARIANTS[cas]
    pam, spacer_len, side = spec["pam"], spec["spacer_length"], spec["pam_side"]
    forward = validate_dna(sequence)
    n = len(forward)
    reverse = reverse_complement(forward)

    guides: list[Guide] = []
    for strand, working in (("+", forward), ("-", reverse)):
        for i in range(len(working) - len(pam) + 1):
            window = working[i : i + len(pam)]
            if "N" in window or not iupac_matches(pam, window):
                continue
            if side == "3prime":
                s_start, s_end = i - spacer_len, i
            else:
                s_start, s_end = i + len(pam), i + len(pam) + spacer_len
            if s_start < 0 or s_end > len(working):
                continue
            spacer = working[s_start:s_end]
            if "N" in spacer:
                continue
            gc = (spacer.count("G") + spacer.count("C")) / len(spacer)
            if gc_range is not None and not gc_range[0] <= gc <= gc_range[1]:
                continue
            if forbid_poly_t and "TTTT" in spacer:
                continue
            cut_local = s_end - 3 if side == "3prime" else s_start + 19
            if strand == "+":
                start, end, cut = s_start, s_end, cut_local
            else:
                start, end, cut = n - s_end, n - s_start, n - cut_local
            guides.append(Guide(spacer, window, strand, start, end, cut, gc))
    guides.sort(key=lambda g: (g.start, g.strand))
    return guides


def screen_guide(spacer: str) -> dict:
    """Sequence-composition checks on a spacer, with the reasons listed.

    Flags are the ones worth checking before ordering an oligo: GC outside
    30 to 80 per cent, a homopolymer run of four or more, a TTTT that would
    terminate U6 transcription, and a G at the 3' end next to the PAM, which
    is associated with higher Cas9 activity and so counts in the guide's
    favour rather than against it.
    """
    seq = validate_dna(spacer, allow_n=False)
    gc = (seq.count("G") + seq.count("C")) / len(seq)
    runs = {}
    longest = 1
    current = 1
    for a, b in zip(seq, seq[1:]):
        current = current + 1 if a == b else 1
        longest = max(longest, current)
        if a == b:
            runs[a] = max(runs.get(a, 2), current)
    warnings = []
    if gc < 0.30:
        warnings.append("GC below 30 per cent")
    if gc > 0.80:
        warnings.append("GC above 80 per cent")
    if longest >= 4:
        warnings.append(f"homopolymer run of {longest}")
    if "TTTT" in seq:
        warnings.append("TTTT may terminate U6 transcription")
    return {
        "spacer": seq,
        "length": len(seq),
        "gc": gc,
        "longest_homopolymer": longest,
        "homopolymers": runs,
        "ends_in_g": seq.endswith("G"),
        "warnings": warnings,
        "passes": not warnings,
    }


def mit_score(spacer: str, protospacer: str) -> float:
    """Single-site MIT specificity score (Hsu et al. 2013), 0 to 100.

    Both sequences must be the same length and 20 bases or shorter, counted
    5' to 3' with the PAM to the 3' side. The score multiplies a
    position-weighted term, a term for how spread out the mismatches are, and
    a term penalising their number. An exact match scores 100.
    """
    a = validate_dna(spacer, allow_n=False)
    b = validate_dna(protospacer, allow_n=False)
    if len(a) != len(b):
        raise ValueError("spacer and protospacer must be the same length")
    if len(a) > len(MIT_MISMATCH_WEIGHTS):
        raise ValueError("the MIT score is defined for spacers of 20 bases or fewer")
    offset = len(MIT_MISMATCH_WEIGHTS) - len(a)
    positions = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if not positions:
        return 100.0
    product = 1.0
    for i in positions:
        product *= 1 - MIT_MISMATCH_WEIGHTS[i + offset]
    n = len(positions)
    if n > 1:
        mean_distance = float(np.mean([j - i for i, j in combinations(positions, 2)]))
        spread = 1 / (((19 - mean_distance) / 19) * 4 + 1)
        count_term = 1 / (n**2)
    else:
        spread = 1.0
        count_term = 1.0
    return float(100 * product * spread * count_term)


@dataclass(frozen=True)
class OffTarget:
    """A potential off-target site for a spacer."""

    protospacer: str
    pam: str
    strand: str
    start: int
    mismatches: int
    mismatch_positions: tuple[int, ...]
    score: float


def find_off_targets(spacer: str, sequence: str, cas: str = "SpCas9",
                     max_mismatches: int = 4) -> dict:
    """Enumerate off-target sites for a spacer in a reference sequence.

    This is an exhaustive scan, so it suits a plasmid, a gene, a BAC, or a
    bacterial genome. It is not a substitute for an indexed whole-genome
    search in a large eukaryotic genome; the point is an exact answer over a
    sequence you supply rather than an approximate one over a genome you do
    not.

    The aggregate specificity score is the MIT guide score,
    100 / (100 + sum of the per-site scores) expressed as a percentage, with
    the on-target site itself excluded from the sum.
    """
    spacer_seq = validate_dna(spacer, allow_n=False)
    if cas not in CAS_VARIANTS:
        raise ValueError(f"unknown nuclease: {cas}")
    spec = CAS_VARIANTS[cas]
    if len(spacer_seq) != spec["spacer_length"]:
        raise ValueError(
            f"{cas} uses a spacer of {spec['spacer_length']} bases, "
            f"not {len(spacer_seq)}"
        )
    hits: list[OffTarget] = []
    for guide in find_guides(sequence, cas=cas, gc_range=None, forbid_poly_t=False):
        positions = tuple(
            i for i, (x, y) in enumerate(zip(spacer_seq, guide.spacer)) if x != y
        )
        if len(positions) > max_mismatches:
            continue
        try:
            score = mit_score(spacer_seq, guide.spacer)
        except ValueError:
            score = float("nan")
        hits.append(OffTarget(
            protospacer=guide.spacer,
            pam=guide.pam,
            strand=guide.strand,
            start=guide.start,
            mismatches=len(positions),
            mismatch_positions=positions,
            score=score,
        ))
    hits.sort(key=lambda h: (h.mismatches, -h.score))
    off_sum = sum(h.score for h in hits if h.mismatches > 0 and np.isfinite(h.score))
    return {
        "spacer": spacer_seq,
        "n_sites": len(hits),
        "n_perfect_matches": sum(1 for h in hits if h.mismatches == 0),
        "n_off_targets": sum(1 for h in hits if h.mismatches > 0),
        "specificity_score": 100 * 100 / (100 + off_sum),
        "sites": hits,
    }


def microhomology_deletions(sequence: str, cut_site: int, min_length: int = 2,
                            max_length: int = 20, max_deletion: int = 60) -> dict:
    """Enumerate microhomology-mediated deletions at a double-strand break.

    Follows the structure of the microhomology predictor of Bae et al.
    (2014): every pair of identical stretches flanking the cut is a candidate,
    and each candidate is weighted by its length, its GC content, and the
    length of the deletion it produces. The weight used here is

        100 * exp(-deletion_length / 20) * (AT bases + 2 * GC bases)

    which is this package's own formulation of that scheme rather than a
    reproduction of the published weights, so compare patterns between sites
    rather than treating a single number as an efficiency.

    The out-of-frame share is the weight of deletions not divisible by three
    as a percentage of the total, which is what matters when the aim is a
    knockout.
    """
    seq = validate_dna(sequence, allow_n=False)
    if not 0 < cut_site < len(seq):
        raise ValueError("cut_site must fall inside the sequence")
    if min_length < 1 or max_length < min_length:
        raise ValueError("invalid microhomology length bounds")

    patterns = []
    for length in range(min_length, max_length + 1):
        for left in range(max(0, cut_site - max_deletion), cut_site - length + 1):
            motif = seq[left : left + length]
            for right in range(cut_site, min(len(seq), cut_site + max_deletion) - length + 1):
                if seq[right : right + length] != motif:
                    continue
                deletion_length = right - left
                if deletion_length <= 0 or deletion_length > max_deletion:
                    continue
                gc = motif.count("G") + motif.count("C")
                weight = (
                    100
                    * float(np.exp(-deletion_length / 20))
                    * ((length - gc) + 2 * gc)
                )
                patterns.append({
                    "microhomology": motif,
                    "length": length,
                    "left_start": left,
                    "right_start": right,
                    "deletion_length": deletion_length,
                    "in_frame": deletion_length % 3 == 0,
                    "weight": weight,
                    "deleted_sequence": seq[left:right],
                    "product": seq[:left] + motif + seq[right + length :],
                })
    total = sum(p["weight"] for p in patterns)
    out_of_frame = sum(p["weight"] for p in patterns if not p["in_frame"])
    patterns.sort(key=lambda p: -p["weight"])
    return {
        "cut_site": cut_site,
        "n_patterns": len(patterns),
        "total_weight": total,
        "out_of_frame_percent": (100 * out_of_frame / total) if total else float("nan"),
        "patterns": patterns,
    }


def design_hdr_template(sequence: str, cut_site: int, edit: str = "",
                        replace_length: int = 0, arm_length: int = 60) -> dict:
    """Build a homology-directed repair donor around a cut site.

    ``replace_length`` bases starting at ``cut_site`` are replaced by
    ``edit``; an empty edit with a non-zero length is a deletion, and a
    non-empty edit with a length of zero is an insertion. Arms are symmetric
    and taken from the reference. The returned ``pam_in_donor`` flag matters:
    when the donor still carries the PAM, the repaired allele can be cut
    again, so a silent PAM change is usually wanted.
    """
    seq = validate_dna(sequence, allow_n=False)
    edit_seq = validate_dna(edit, allow_n=False) if edit else ""
    if not 0 <= cut_site <= len(seq):
        raise ValueError("cut_site must fall inside the sequence")
    if replace_length < 0:
        raise ValueError("replace_length cannot be negative")
    if arm_length <= 0:
        raise ValueError("arm_length must be positive")
    left_start = cut_site - arm_length
    right_end = cut_site + replace_length + arm_length
    if left_start < 0 or right_end > len(seq):
        raise ValueError("the reference is too short for these homology arms")

    left = seq[left_start:cut_site]
    right = seq[cut_site + replace_length : right_end]
    donor = left + edit_seq + right
    altered = seq[:cut_site] + edit_seq + seq[cut_site + replace_length :]
    return {
        "donor": donor,
        "left_arm": left,
        "right_arm": right,
        "edit": edit_seq,
        "replaced": seq[cut_site : cut_site + replace_length],
        "donor_length": len(donor),
        "altered_locus": altered,
        "net_length_change": len(edit_seq) - replace_length,
        "arm_gc": {
            "left": (left.count("G") + left.count("C")) / len(left),
            "right": (right.count("G") + right.count("C")) / len(right),
        },
    }


def base_edit_window(protospacer: str, editor: str = "BE4max") -> dict:
    """Map the editable bases of a protospacer for a base editor.

    Positions are 1-based along the protospacer, counting from its PAM-distal
    end, which is how base editor windows are reported. Bases of the target
    identity inside the window are the intended edits; those outside it are
    listed as bystanders, since they are edited at a lower but non-zero rate.
    """
    if editor not in BASE_EDITORS:
        raise ValueError(f"unknown editor: {editor}. Known: {', '.join(BASE_EDITORS)}")
    spec = BASE_EDITORS[editor]
    seq = validate_dna(protospacer, allow_n=False)
    low, high = spec["window"]
    target, product = spec["target"], spec["product"]

    in_window, bystanders = [], []
    edited = list(seq)
    for i, base in enumerate(seq, start=1):
        if base != target:
            continue
        if low <= i <= high:
            in_window.append(i)
            edited[i - 1] = product
        else:
            bystanders.append(i)
    return {
        "editor": editor,
        "protospacer": seq,
        "window": (low, high),
        "substitution": f"{target}>{product}",
        "target_positions": in_window,
        "bystander_positions": bystanders,
        "edited_protospacer": "".join(edited),
        "n_edits": len(in_window),
    }
