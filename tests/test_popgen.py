import numpy as np
import pandas as pd
import pytest

from lorg import popgen


def frame(matrix, samples=None, variants=None):
    matrix = np.asarray(matrix, dtype=float)
    samples = samples or [f"s{i + 1}" for i in range(matrix.shape[1])]
    variants = variants or [f"v{i + 1}" for i in range(matrix.shape[0])]
    return pd.DataFrame(matrix, index=variants, columns=samples)


def test_allele_frequencies_handle_missing():
    genotypes = frame([[0, 1, 2], [np.nan, 2, 2], [0, 0, 0]])
    freqs = popgen.allele_frequencies(genotypes)
    assert freqs[0] == pytest.approx(0.5)
    assert freqs[1] == pytest.approx(1.0)
    assert freqs[2] == pytest.approx(0.0)


def test_harmonic_number():
    assert popgen.harmonic_number(4) == pytest.approx(1 + 1 / 2 + 1 / 3)
    with pytest.raises(ValueError):
        popgen.harmonic_number(1)


def test_diversity_counts_segregating_sites():
    # Four diploid samples, eight chromosomes; two variable sites, one fixed.
    genotypes = frame([[0, 1, 1, 2], [0, 0, 1, 0], [2, 2, 2, 2]])
    summary = popgen.diversity(genotypes, sites=1000)
    assert summary.n_variants == 3
    assert summary.n_segregating == 2
    assert summary.theta_watterson == pytest.approx(
        2 / popgen.harmonic_number(8)
    )
    assert summary.theta_pi_per_site == pytest.approx(summary.theta_pi / 1000)
    assert 0 <= summary.observed_heterozygosity <= 1


def test_diversity_tajima_is_negative_with_only_singletons():
    rng = np.random.default_rng(0)
    n_samples = 20
    rows = []
    for _ in range(60):
        row = np.zeros(n_samples)
        row[rng.integers(0, n_samples)] = 1  # one heterozygote: a singleton
        rows.append(row)
    summary = popgen.diversity(frame(rows))
    assert summary.tajimas_d < 0


def test_weir_cockerham_fst_is_one_for_a_fixed_difference():
    genotypes = frame([[0, 0, 0, 2, 2, 2]] * 10)
    labels = ["A", "A", "A", "B", "B", "B"]
    result = popgen.weir_cockerham_fst(genotypes, labels)
    assert result["fst"] == pytest.approx(1.0)
    assert result["n_variants_used"] == 10
    assert result["populations"] == ["A", "B"]


def test_weir_cockerham_fst_is_near_zero_without_structure():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(300):
        p = rng.uniform(0.2, 0.8)
        rows.append(rng.binomial(2, p, size=40).astype(float))
    labels = ["A"] * 20 + ["B"] * 20
    result = popgen.weir_cockerham_fst(frame(rows), labels)
    assert abs(result["fst"]) < 0.02


def test_hudson_fst_matches_the_fixed_difference_case():
    genotypes = frame([[0, 0, 2, 2]] * 5)
    result = popgen.hudson_fst(genotypes, ["A", "A", "B", "B"])
    assert result["fst"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        popgen.hudson_fst(genotypes, ["A", "B", "C", "C"])


def test_king_kinship_recovers_known_relationships():
    rng = np.random.default_rng(2)
    n = 4000
    freqs = rng.uniform(0.15, 0.85, size=n)

    def unrelated():
        return rng.binomial(2, freqs).astype(float)

    def child(parent_a, parent_b):
        def transmit(dosage):
            return np.where(dosage == 1, rng.binomial(1, 0.5, size=n), dosage / 2)
        return transmit(parent_a) + transmit(parent_b)

    mother = unrelated()
    father = unrelated()
    kid = child(mother, father)
    stranger = unrelated()
    genotypes = frame(
        np.column_stack([mother, father, kid, kid.copy(), stranger]),
        samples=["mother", "father", "child", "child_duplicate", "stranger"],
    )
    kinship = popgen.king_kinship(genotypes)
    assert kinship.loc["child", "child_duplicate"] == pytest.approx(0.5, abs=0.02)
    assert kinship.loc["mother", "child"] == pytest.approx(0.25, abs=0.04)
    assert abs(kinship.loc["mother", "stranger"]) < 0.05
    assert popgen.classify_relationship(0.5) == "duplicate or monozygotic twin"
    assert popgen.classify_relationship(0.25) == "first degree"
    assert popgen.classify_relationship(0.01) == "unrelated"


def test_runs_of_homozygosity_and_f_roh():
    n_variants = 200
    positions = [i * 10_000 for i in range(n_variants)]
    homozygous = np.zeros(n_variants)
    heterozygous = np.ones(n_variants)
    genotypes = frame(
        np.column_stack([homozygous, heterozygous]),
        samples=["inbred", "outbred"],
        variants=[f"v{i}" for i in range(n_variants)],
    )
    runs = popgen.runs_of_homozygosity(genotypes, positions, window=50,
                                       min_length=100_000)
    assert [r.sample for r in runs] == ["inbred"]
    assert runs[0].start == 0
    assert runs[0].end == positions[-1]
    assert runs[0].n_heterozygous == 0
    shares = popgen.f_roh(runs, genome_length=positions[-1] * 2)
    assert shares["inbred"] == pytest.approx(0.5, abs=0.01)
    assert "outbred" not in shares


def test_runs_of_homozygosity_checks_its_inputs():
    genotypes = frame([[0, 0], [0, 0]])
    with pytest.raises(ValueError):
        popgen.runs_of_homozygosity(genotypes, [0], window=2)
    with pytest.raises(ValueError):
        popgen.runs_of_homozygosity(genotypes, [100, 0], window=2)


def test_ne_from_ld_on_unlinked_variants():
    rng = np.random.default_rng(3)
    n_samples = 60
    rows = [rng.binomial(2, 0.5, size=n_samples).astype(float) for _ in range(80)]
    result = popgen.ne_from_ld(frame(rows))
    expected = 1 / n_samples + 3.19 / n_samples**2
    assert result["r2_expected_from_sampling"] == pytest.approx(expected)
    assert result["n_samples"] == n_samples
    # Independently drawn genotypes carry no drift signal, so Ne is large.
    assert result["ne"] > 100 or result["ne"] == float("inf")


def test_ne_from_ld_falls_with_correlated_variants():
    rng = np.random.default_rng(4)
    n_samples = 50
    base = rng.binomial(2, 0.5, size=n_samples).astype(float)
    rows = []
    for _ in range(40):
        row = base.copy()
        flip = rng.random(n_samples) < 0.1
        row[flip] = rng.binomial(2, 0.5, size=int(flip.sum()))
        rows.append(row)
    result = popgen.ne_from_ld(frame(rows))
    assert result["r2_mean"] > 0.3
    assert 0 < result["ne"] < 10


def test_hwe_exact_test_known_behaviour():
    # Genotypes in exact Hardy-Weinberg proportions give a high p-value.
    assert popgen.hwe_exact_test(25, 50, 25) > 0.9
    # Every individual a heterozygote is the clearest possible departure.
    assert popgen.hwe_exact_test(0, 100, 0) < 1e-20
    # A monomorphic site cannot depart from the expectation.
    assert popgen.hwe_exact_test(40, 0, 0) == 1.0
    with pytest.raises(ValueError):
        popgen.hwe_exact_test(-1, 0, 0)


def test_hwe_table_shape():
    genotypes = frame([[0, 1, 1, 2], [0, 0, 0, 1]])
    table = popgen.hwe_table(genotypes)
    assert list(table["variant"]) == ["v1", "v2"]
    assert table.loc[0, "het"] == 2
    assert table.loc[0, "alt_frequency"] == pytest.approx(0.5)
    assert ((table["hwe_p"] >= 0) & (table["hwe_p"] <= 1)).all()


def test_matrix_validation():
    with pytest.raises(ValueError):
        popgen.diversity(frame([[0, 3]]))
    with pytest.raises(ValueError):
        popgen.diversity(np.array([0.0, 1.0]))
