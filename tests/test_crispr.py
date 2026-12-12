import numpy as np
import pytest

from lorg import crispr
from lorg.matrices import MIT_MISMATCH_WEIGHTS
from lorg.sequence import reverse_complement


SPACER = "ACGTACGTACGTACGTACGT"


def test_list_cas_variants():
    variants = crispr.list_cas_variants()
    assert variants["SpCas9"] == {"pam": "NGG", "spacer_length": 20,
                                  "pam_side": "3prime"}
    assert "AsCas12a" in variants


def test_find_guides_on_the_forward_strand():
    # Spacer, then an AGG PAM, with padding either side.
    target = "TTTT" + SPACER + "AGG" + "TTTT"
    guides = [g for g in crispr.find_guides(target, gc_range=None) if g.strand == "+"]
    assert len(guides) == 1
    guide = guides[0]
    assert guide.spacer == SPACER
    assert guide.pam == "AGG"
    assert (guide.start, guide.end) == (4, 24)
    # Cas9 cuts three bases 5' of the PAM.
    assert guide.cut_site == 21
    assert guide.gc == pytest.approx(0.5)


def test_find_guides_on_the_reverse_strand():
    target = "TTTT" + reverse_complement(SPACER + "AGG") + "TTTT"
    guides = [g for g in crispr.find_guides(target, gc_range=None) if g.strand == "-"]
    assert len(guides) == 1
    guide = guides[0]
    assert guide.spacer == SPACER
    # The spacer sits on the minus strand, so forward coordinates run from the
    # end of the padded PAM.
    assert (guide.start, guide.end) == (7, 27)


def test_find_guides_applies_the_filters():
    gc_rich = "GGCCGGCCGGCCGGCCGGCC" + "AGG"
    assert crispr.find_guides(gc_rich, gc_range=(0.3, 0.8)) == []
    assert len(crispr.find_guides(gc_rich, gc_range=None)) >= 1

    poly_t = "ACGTTTTTACGTACGTACGT" + "AGG"
    assert crispr.find_guides(poly_t, gc_range=None, forbid_poly_t=True) == []
    assert crispr.find_guides(poly_t, gc_range=None, forbid_poly_t=False)


def test_find_guides_handles_cas12a_geometry():
    target = "AAAA" + "TTTA" + "G" * 23 + "AAAA"
    guides = [g for g in crispr.find_guides(target, cas="AsCas12a", gc_range=None)
              if g.strand == "+"]
    assert len(guides) == 1
    assert guides[0].pam == "TTTA"
    assert guides[0].spacer == "G" * 23
    assert guides[0].start == 8


def test_find_guides_rejects_an_unknown_nuclease():
    with pytest.raises(ValueError):
        crispr.find_guides("ACGT" * 10, cas="NotACas")


def test_screen_guide_flags_what_it_should():
    clean = crispr.screen_guide(SPACER)
    assert clean["passes"]
    assert clean["longest_homopolymer"] == 1

    poly = crispr.screen_guide("ACGTTTTTACGTACGTACGT")
    assert not poly["passes"]
    assert any("TTTT" in w for w in poly["warnings"])
    assert poly["longest_homopolymer"] == 5

    gc_poor = crispr.screen_guide("ATATATATATATATATATAT")
    assert "GC below 30 per cent" in gc_poor["warnings"]


def test_mit_score_exact_match_and_single_mismatch():
    assert crispr.mit_score(SPACER, SPACER) == 100.0
    # A mismatch at the PAM-proximal end carries the heaviest weight.
    altered = SPACER[:-1] + ("A" if SPACER[-1] != "A" else "C")
    expected = 100 * (1 - MIT_MISMATCH_WEIGHTS[19])
    assert crispr.mit_score(SPACER, altered) == pytest.approx(expected)
    # A mismatch at the PAM-distal end is unweighted, so the score stays 100.
    distal = ("T" if SPACER[0] != "T" else "G") + SPACER[1:]
    assert crispr.mit_score(SPACER, distal) == pytest.approx(100.0)


def test_mit_score_falls_with_more_mismatches():
    two = SPACER[:17] + "TTT" if SPACER[17:] != "TTT" else SPACER[:17] + "AAA"
    one = SPACER[:19] + ("A" if SPACER[19] != "A" else "C")
    assert crispr.mit_score(SPACER, two) < crispr.mit_score(SPACER, one)
    with pytest.raises(ValueError):
        crispr.mit_score(SPACER, SPACER[:-1])


def test_find_off_targets_finds_the_on_target_and_scores_specificity():
    on_target = SPACER + "AGG"
    result = crispr.find_off_targets(SPACER, "TTTT" + on_target + "TTTT")
    assert result["n_perfect_matches"] == 1
    assert result["n_off_targets"] == 0
    assert result["specificity_score"] == pytest.approx(100.0)

    # Add a site with one mismatch at the PAM-proximal end.
    near = SPACER[:-1] + "A" + "TGG"
    with_off = "TTTT" + on_target + "TTTT" + near + "TTTT"
    result = crispr.find_off_targets(SPACER, with_off)
    assert result["n_off_targets"] == 1
    assert result["sites"][0].mismatches == 0
    assert result["sites"][1].mismatches == 1
    assert result["specificity_score"] < 100


def test_find_off_targets_checks_the_spacer_length():
    with pytest.raises(ValueError):
        crispr.find_off_targets("ACGT", SPACER + "AGG")


def test_microhomology_finds_a_planted_repeat():
    left_arm = "GCTTAGCATG"
    motif = "CCGGAA"
    sequence = left_arm + motif + "ATATATATAT" + motif + "TTGCATGCAT"
    cut = len(left_arm + motif + "ATATA")
    result = crispr.microhomology_deletions(sequence, cut, min_length=4,
                                            max_deletion=40)
    hits = [p for p in result["patterns"] if p["microhomology"] == motif]
    assert hits, "the planted microhomology should be found"
    best = hits[0]
    assert best["deletion_length"] == 16
    assert best["in_frame"] is False
    assert motif in best["product"]
    assert 0 <= result["out_of_frame_percent"] <= 100


def test_microhomology_weight_falls_with_deletion_length():
    motif = "CCGGAA"
    near = "AAAA" + motif + "TT" + motif + "AAAA"
    far = "AAAA" + motif + "TT" * 12 + motif + "AAAA"
    cut_near = len("AAAA" + motif) + 1
    cut_far = len("AAAA" + motif) + 1
    best_near = crispr.microhomology_deletions(near, cut_near, min_length=6)["patterns"][0]
    best_far = crispr.microhomology_deletions(far, cut_far, min_length=6)["patterns"][0]
    assert best_near["weight"] > best_far["weight"]


def test_microhomology_validates_the_cut_site():
    with pytest.raises(ValueError):
        crispr.microhomology_deletions("ACGTACGT", 0)
    with pytest.raises(ValueError):
        crispr.microhomology_deletions("ACGTACGT", 99)


def test_design_hdr_template_insertion():
    rng = np.random.default_rng(5)
    reference = "".join(rng.choice(list("ACGT"), size=400))
    result = crispr.design_hdr_template(reference, cut_site=200, edit="GGGGG",
                                        arm_length=50)
    assert result["left_arm"] == reference[150:200]
    assert result["right_arm"] == reference[200:250]
    assert result["donor"] == reference[150:200] + "GGGGG" + reference[200:250]
    assert result["donor_length"] == 105
    assert result["net_length_change"] == 5
    assert result["altered_locus"] == reference[:200] + "GGGGG" + reference[200:]


def test_design_hdr_template_replacement_and_deletion():
    reference = "ACGT" * 50
    replaced = crispr.design_hdr_template(reference, cut_site=100, edit="TTT",
                                          replace_length=3, arm_length=40)
    assert replaced["replaced"] == reference[100:103]
    assert replaced["net_length_change"] == 0

    deleted = crispr.design_hdr_template(reference, cut_site=100, edit="",
                                         replace_length=6, arm_length=40)
    assert deleted["net_length_change"] == -6
    assert deleted["donor"] == reference[60:100] + reference[106:146]


def test_design_hdr_template_needs_room_for_the_arms():
    with pytest.raises(ValueError):
        crispr.design_hdr_template("ACGT" * 10, cut_site=20, arm_length=60)


def test_base_edit_window_cytosine_editor():
    protospacer = "AACCAACCAACCAACCAACC"
    result = crispr.base_edit_window(protospacer, editor="BE4max")
    # BE4max edits C in positions 4 to 8; the Cs here sit at 3, 4, 7, 8, ...
    assert result["target_positions"] == [4, 7, 8]
    assert 3 in result["bystander_positions"]
    assert result["substitution"] == "C>T"
    assert result["edited_protospacer"][3] == "T"
    assert result["edited_protospacer"][2] == "C"
    assert result["n_edits"] == 3


def test_base_edit_window_adenine_editor_and_unknown_editor():
    result = crispr.base_edit_window("TTTAAAATTTTTTTTTTTTT", editor="ABE8e")
    assert result["substitution"] == "A>G"
    assert result["target_positions"] == [4, 5, 6, 7]
    with pytest.raises(ValueError):
        crispr.base_edit_window("ACGT", editor="NotAnEditor")
