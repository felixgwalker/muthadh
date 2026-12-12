import numpy as np
import pytest

from lorg import ancient


def test_damage_profile_counts_only_the_right_substitutions():
    # Position 1 of the reference is C and the read has T: a 5' C to T.
    # The last reference base is G and the read has A: a 3' G to A.
    alignments = [("CAAAG", "TAAAA"), ("CAAAG", "CAAAG")]
    profile = ancient.damage_profile(alignments, n_terminal=5)
    assert profile.n_reads == 2
    assert profile.five_prime_ct[0] == pytest.approx(0.5)
    assert profile.three_prime_ga[0] == pytest.approx(0.5)
    assert profile.five_prime_opportunities[0] == 2
    # No other mismatches, so the background rate is zero.
    assert profile.other_mismatch_rate == pytest.approx(0.0)


def test_damage_profile_reports_nan_without_opportunity():
    profile = ancient.damage_profile([("AAAA", "AAAA")], n_terminal=2)
    assert np.isnan(profile.five_prime_ct[0])
    assert profile.five_prime_opportunities == [0, 0]


def test_damage_profile_tracks_background_mismatches():
    profile = ancient.damage_profile([("AAAA", "AGAA")], n_terminal=2)
    assert profile.other_mismatch_rate == pytest.approx(0.25)


def test_damage_profile_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        ancient.damage_profile([("AAA", "AA")])


def test_fit_damage_decay_recovers_known_parameters():
    d0, lam, background = 0.25, 0.3, 0.01
    rates = [d0 * np.exp(-lam * i) + background for i in range(15)]
    fit = ancient.fit_damage_decay(rates, background=background)
    assert fit["d0"] == pytest.approx(d0, rel=1e-6)
    assert fit["lambda"] == pytest.approx(lam, rel=1e-6)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert fit["half_decay_positions"] == pytest.approx(np.log(2) / lam, rel=1e-6)


def test_fit_damage_decay_without_a_given_background():
    rates = [0.2 * np.exp(-0.25 * i) + 0.005 for i in range(20)]
    fit = ancient.fit_damage_decay(rates)
    # Estimating the background from the tail steepens lambda a little.
    assert fit["lambda"] == pytest.approx(0.25, rel=0.25)
    assert fit["background"] < 0.01


def test_fit_damage_decay_refuses_a_flat_profile():
    with pytest.raises(ValueError):
        ancient.fit_damage_decay([0.01] * 10)
    with pytest.raises(ValueError):
        ancient.fit_damage_decay([0.1, 0.2])


def test_fragment_statistics_on_a_known_distribution():
    lengths = [30] * 10 + [60] * 5 + [200] * 5
    stats = ancient.fragment_statistics(lengths)
    assert stats["n_fragments"] == 20
    assert stats["mode"] == 30
    assert stats["median"] == pytest.approx(45.0)
    assert stats["fraction_under_50bp"] == pytest.approx(0.5)
    assert stats["fraction_over_150bp"] == pytest.approx(0.25)
    assert stats["min"] == 30 and stats["max"] == 200


def test_fragment_statistics_rejects_nonsense():
    with pytest.raises(ValueError):
        ancient.fragment_statistics([])
    with pytest.raises(ValueError):
        ancient.fragment_statistics([10, 0])


def test_estimate_contamination_interval_covers_the_truth():
    # 2 per cent of reads carry a non-consensus base, over 50 sites.
    good = [98] * 50
    bad = [2] * 50
    result = ancient.estimate_contamination(good, bad)
    assert result["contamination"] == pytest.approx(0.02)
    assert result["ci95_low"] < 0.02 < result["ci95_high"]
    assert result["n_sites"] == 50
    assert result["n_reads"] == 5000


def test_estimate_contamination_checks_inputs():
    with pytest.raises(ValueError):
        ancient.estimate_contamination([1, 2], [1])
    with pytest.raises(ValueError):
        ancient.estimate_contamination([0], [0])


def test_authenticity_score_separates_ancient_from_modern():
    ancient_library = ancient.authenticity_score(
        five_prime_ct=0.18, decay_lambda=0.28,
        median_fragment_length=55, contamination=0.01,
    )
    modern_library = ancient.authenticity_score(
        five_prime_ct=0.002, decay_lambda=0.01,
        median_fragment_length=170, contamination=0.30,
    )
    assert ancient_library["score"] > 0.8
    assert ancient_library["verdict"] == "consistent with authentic ancient DNA"
    assert modern_library["score"] < 0.1
    assert modern_library["verdict"] == "not consistent with authentic ancient DNA"
    assert set(ancient_library["components"]) == set(
        ancient.DEFAULT_AUTHENTICITY_WEIGHTS
    )


def test_authenticity_score_needs_all_weights():
    with pytest.raises(ValueError):
        ancient.authenticity_score(0.1, 0.2, 60, 0.01, weights={"contamination": 1.0})


def test_simulate_damage_round_trips_through_the_estimators():
    rng = np.random.default_rng(7)
    reference = "".join(rng.choice(list("ACGT"), size=20_000))
    alignments, lengths = ancient.simulate_damage(
        reference, n_fragments=3000, mean_length=60, deamination_rate=0.30,
        decay_lambda=0.25, background_error=0.0, random_state=11,
    )
    assert len(alignments) == 3000
    assert all(len(ref) == len(read) for ref, read in alignments)

    profile = ancient.damage_profile(alignments, n_terminal=12)
    # The outermost base should show close to the simulated deamination rate.
    assert profile.five_prime_ct[0] == pytest.approx(0.30, abs=0.04)
    assert profile.three_prime_ga[0] == pytest.approx(0.30, abs=0.04)
    # With no background error, nothing else should be mutated.
    assert profile.other_mismatch_rate == pytest.approx(0.0)

    fit = ancient.fit_damage_decay(profile.five_prime_ct, background=0.0)
    assert fit["lambda"] == pytest.approx(0.25, rel=0.25)

    stats = ancient.fragment_statistics(lengths)
    assert 50 < stats["mean"] < 90
    assert stats["min"] >= 25


def test_simulate_damage_validates_arguments():
    with pytest.raises(ValueError):
        ancient.simulate_damage("ACGT", min_length=25)
    with pytest.raises(ValueError):
        ancient.simulate_damage("ACGT" * 20, deamination_rate=1.5)
