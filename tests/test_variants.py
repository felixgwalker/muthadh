import numpy as np
import pytest

from lorg import sequence, variants


# Met Ala Lys Trp Ser Stop
CDS = "ATG" "GCT" "AAA" "TGG" "TCT" "TAA"


def test_synonymous_variant():
    result = variants.cds_consequence(CDS, position=6, reference="T", alternative="C")
    assert result.consequence == "synonymous_variant"
    assert result.codon_number == 2
    assert result.reference_codon == "GCT"
    assert result.alternative_codon == "GCC"
    assert result.reference_aa == result.alternative_aa == "A"
    assert result.protein_notation == "p.Ala2="
    assert result.cds_notation == "c.6T>C"


def test_missense_variant():
    result = variants.cds_consequence(CDS, position=5, reference="C", alternative="A")
    assert result.consequence == "missense_variant"
    assert result.reference_aa == "A"
    assert result.alternative_aa == "D"
    assert result.protein_notation == "p.Ala2Asp"


def test_stop_gained_and_stop_lost():
    gained = variants.cds_consequence(CDS, position=7, reference="A", alternative="T")
    assert gained.consequence == "stop_gained"
    assert gained.protein_notation == "p.Lys3Ter"

    lost = variants.cds_consequence(CDS, position=16, reference="T", alternative="C")
    assert lost.consequence == "stop_lost"
    assert lost.reference_aa == "*"


def test_start_lost():
    result = variants.cds_consequence(CDS, position=1, reference="A", alternative="G")
    assert result.consequence == "start_lost"
    assert result.codon_number == 1


def test_frameshift_and_inframe_indels():
    frameshift = variants.cds_consequence(CDS, position=4, reference="G",
                                          alternative="GA")
    assert frameshift.consequence == "frameshift_variant"
    assert frameshift.length_change == 1
    assert frameshift.protein_notation.endswith("fs")

    insertion = variants.cds_consequence(CDS, position=4, reference="G",
                                         alternative="GAAA")
    assert insertion.consequence == "inframe_insertion"
    assert insertion.length_change == 3

    # Two bases out of frame, three in frame.
    two_base = variants.cds_consequence(CDS, position=4, reference="GCT",
                                        alternative="G")
    assert two_base.consequence == "frameshift_variant"

    deletion = variants.cds_consequence(CDS, position=4, reference="GCTA",
                                        alternative="A")
    assert deletion.consequence == "inframe_deletion"
    assert deletion.length_change == -3


def test_consequence_checks_the_reference_allele():
    with pytest.raises(ValueError, match="does not match"):
        variants.cds_consequence(CDS, position=1, reference="C", alternative="T")
    with pytest.raises(ValueError):
        variants.cds_consequence(CDS, position=999, reference="A", alternative="T")
    with pytest.raises(ValueError):
        variants.cds_consequence("ATGG", position=1, reference="A", alternative="T")


def test_missense_cost_orders_substitutions_sensibly():
    conservative = variants.missense_cost("I", "V")
    radical = variants.missense_cost("G", "W")
    assert conservative["grantham_distance"] < radical["grantham_distance"]
    assert conservative["composite_cost"] < radical["composite_cost"]
    assert radical["glycine_lost"] is True

    charged = variants.missense_cost("D", "K")
    assert charged["charge_change"] == 2
    assert variants.missense_cost("A", "P")["proline_introduced"] is True
    with pytest.raises(ValueError):
        variants.missense_cost("A", "Z")


def test_build_pwm_and_score_motif():
    training = ["ACGT"] * 9 + ["TCGT"]
    pwm = variants.build_pwm(training)
    assert pwm.shape == (4, 4)
    # The consensus must score above any single-base departure from it.
    consensus = variants.score_motif("ACGT", pwm)
    assert consensus > variants.score_motif("TCGT", pwm)
    assert consensus > variants.score_motif("CCGT", pwm)
    with pytest.raises(ValueError):
        variants.score_motif("ACG", pwm)
    with pytest.raises(ValueError):
        variants.build_pwm(["ACGT", "ACG"])


def test_scan_motif_finds_the_best_window():
    pwm = variants.build_pwm(["GTAAGT"] * 20)
    hits = variants.scan_motif("CCCCGTAAGTCCCC", pwm)
    assert hits[0][0] == 4
    assert hits[0][2] == "GTAAGT"
    thresholded = variants.scan_motif("CCCCGTAAGTCCCC", pwm, threshold=hits[0][1])
    assert len(thresholded) == 1


def test_splice_site_delta_direction():
    # A donor-site matrix built from canonical GT dinucleotide examples.
    rng = np.random.default_rng(3)
    training = []
    for _ in range(200):
        flank = "".join(rng.choice(list("ACGT"), size=3))
        tail = "".join(rng.choice(list("ACGT"), size=3))
        training.append(flank + "GT" + tail)
    pwm = variants.build_pwm(training)
    weakened = variants.splice_site_delta("AAAGTCCC"[:8], "AAAATCCC"[:8], pwm)
    assert weakened["delta"] < 0
    assert weakened["interpretation"] in {"likely weakened", "little change"}
    same = variants.splice_site_delta("AAAGTCCC"[:8], "AAAGTCCC"[:8], pwm)
    assert same["delta"] == 0
    assert same["interpretation"] == "little change"


def test_synonymous_context_reports_codon_weights():
    counts = {"GCT": 5, "GCC": 100, "ATG": 10, "AAA": 10, "TGG": 10, "TCT": 10,
              "TAA": 10}
    weights = sequence.relative_adaptiveness(counts)
    context = variants.synonymous_context(CDS, 6, "T", "C", weights)
    assert context["codon_change"] == "GCT>GCC"
    assert context["weight_before"] == pytest.approx(0.05)
    assert context["weight_after"] == pytest.approx(1.0)
    assert context["weight_change"] == pytest.approx(0.95)
    assert 0 <= context["local_gc_31bp"] <= 1
    assert context["distance_to_cds_end"] == len(CDS) - 6

    with pytest.raises(ValueError, match="not synonymous"):
        variants.synonymous_context(CDS, 5, "C", "A")


def test_translate_and_compare():
    altered = CDS[:4] + "A" + CDS[5:]
    result = variants.translate_and_compare(CDS, altered)
    assert result["reference_protein"] == "MAKWS"
    assert not result["identical"]
    assert result["first_difference"] == 2
    assert variants.translate_and_compare(CDS, CDS)["identical"]
