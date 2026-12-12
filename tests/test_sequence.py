import math

import pytest

from lorg import sequence
from lorg.matrices import grantham_distance


def test_gc_content_simple():
    assert sequence.gc_content("GGCC") == 1.0
    assert sequence.gc_content("ATAT") == 0.0
    assert sequence.gc_content("ATGC") == 0.5


def test_gc_content_ignores_ns_and_whitespace():
    # Two called bases, one of them G.
    assert sequence.gc_content("gN\nnA\nG") == pytest.approx(2 / 3)


def test_gc_content_rejects_rubbish():
    with pytest.raises(ValueError):
        sequence.gc_content("ACGTX")
    with pytest.raises(ValueError):
        sequence.gc_content("NNNN")


def test_gc_windows_coordinates():
    windows = sequence.gc_windows("AAAAGGGG", window=4)
    assert windows == [(0, 4, 0.0), (4, 8, 1.0)]
    overlapping = sequence.gc_windows("AAAAGGGG", window=4, step=2)
    assert [w[0] for w in overlapping] == [0, 2, 4]


def test_gc_skew():
    assert sequence.gc_skew("GGGC") == pytest.approx(0.5)
    assert sequence.gc_skew("GC") == 0.0


def test_reverse_complement():
    assert sequence.reverse_complement("ATGC") == "GCAT"
    assert sequence.reverse_complement("AAAN") == "NTTT"


def test_translate_and_stop():
    assert sequence.translate("ATGGCCTAA") == "MA*"
    assert sequence.translate("ATGGCCTAA", to_stop=True) == "MA"
    # A trailing partial codon is dropped, and an N makes the codon unknown.
    assert sequence.translate("ATGNNNGC") == "MX"


def test_find_orfs_picks_the_long_frame():
    cds = "ATG" + "GCT" * 40 + "TAA"
    padded = "TTTT" + cds + "CCCC"
    orfs = sequence.find_orfs(padded, min_protein_length=10)
    best = orfs[0]
    assert best.strand == "+"
    assert best.start == 4
    assert best.end == 4 + len(cds)
    assert best.nucleotides == cds
    assert best.protein == "M" + "A" * 40


def test_find_orfs_reads_the_reverse_strand():
    cds = "ATG" + "TTT" * 35 + "TGA"
    reverse = sequence.reverse_complement(cds)
    orfs = sequence.find_orfs(reverse, min_protein_length=20)
    assert orfs[0].strand == "-"
    assert orfs[0].protein == "M" + "F" * 35
    assert orfs[0].start == 0
    assert orfs[0].end == len(cds)


def test_find_orfs_needs_a_stop():
    assert sequence.find_orfs("ATG" + "GCT" * 40, min_protein_length=10) == []


def test_codon_counts_and_cai():
    counts = sequence.codon_counts("ATGGCCGCCTAA")
    assert counts == {"ATG": 1, "GCC": 2, "TAA": 1}
    weights = sequence.relative_adaptiveness({"GCC": 100, "GCT": 1})
    assert weights["GCC"] == 1.0
    assert weights["GCT"] == pytest.approx(0.01)
    # A sequence using only the preferred codon has a CAI of 1.
    assert sequence.codon_adaptation_index("GCCGCC", weights) == pytest.approx(1.0)
    worse = sequence.codon_adaptation_index("GCTGCT", weights)
    assert worse == pytest.approx(0.01)


def test_codon_counts_rejects_partial_codons():
    with pytest.raises(ValueError):
        sequence.codon_counts("ATGG")


def test_optimise_codons_keeps_the_protein():
    reference = {"GCC": 100, "GCT": 5, "AAG": 100, "AAA": 5, "ATG": 10, "TAA": 10}
    cds = "ATGGCTAAATAA"
    result = sequence.optimise_codons(cds, reference)
    assert sequence.translate(result["sequence"]) == sequence.translate(cds)
    assert result["sequence"] == "ATGGCCAAGTAA"
    assert result["codons_changed"] == 2
    assert result["cai_after"] > result["cai_before"]


def test_optimise_codons_avoids_a_motif():
    reference = {"GCC": 100, "GCT": 50, "ATG": 10, "TAA": 10}
    result = sequence.optimise_codons("ATGGCTTAA", reference, avoid_motifs=("GGCC",))
    assert "GGCC" not in result["sequence"]
    assert sequence.translate(result["sequence"]) == "MA*"


def test_grantham_matches_published_values():
    # Grantham (1974), Table 2.
    assert grantham_distance("S", "R") == pytest.approx(110, abs=1.5)
    assert grantham_distance("I", "V") == pytest.approx(29, abs=1.5)
    assert grantham_distance("G", "W") == pytest.approx(184, abs=1.5)
    assert grantham_distance("L", "L") == 0.0
    assert math.isclose(grantham_distance("A", "C"), grantham_distance("C", "A"))
