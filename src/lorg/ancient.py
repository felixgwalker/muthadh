"""Ancient DNA: damage profiles, fragment length, contamination, and screening.

The functions take aligned reference and read strings rather than a BAM file.
That keeps the package free of a samtools dependency, and any aligner's output
can be reduced to pairs of strings. ``simulate_damage`` generates such pairs
with known parameters, which is how the estimators here are tested.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

from .sequence import reverse_complement, validate_dna


@dataclass
class DamageProfile:
    """Terminal misincorporation rates for a set of aligned reads."""

    n_reads: int
    n_terminal: int
    five_prime_ct: list[float] = field(default_factory=list)
    three_prime_ga: list[float] = field(default_factory=list)
    five_prime_opportunities: list[int] = field(default_factory=list)
    three_prime_opportunities: list[int] = field(default_factory=list)
    other_mismatch_rate: float = float("nan")

    def as_dict(self) -> dict:
        return asdict(self)


def damage_profile(alignments, n_terminal: int = 15) -> DamageProfile:
    """Per-position C to T and G to A rates at the ends of aligned reads.

    ``alignments`` is an iterable of ``(reference, read)`` pairs of equal
    length, already in the orientation of the read. Position 1 is the
    outermost base of each end. The rate at a position is the number of
    observed substitutions divided by the number of reference C (5' end) or
    reference G (3' end) bases seen there, so positions with no opportunity
    report NaN rather than zero. ``other_mismatch_rate`` covers every
    mismatch that is neither C to T nor G to A, which is the background any
    real deamination signal has to stand above.
    """
    if n_terminal <= 0:
        raise ValueError("n_terminal must be positive")
    ct = np.zeros(n_terminal)
    ct_opp = np.zeros(n_terminal)
    ga = np.zeros(n_terminal)
    ga_opp = np.zeros(n_terminal)
    other = 0
    other_opp = 0
    n_reads = 0

    for reference, read in alignments:
        ref = validate_dna(reference)
        obs = validate_dna(read)
        if len(ref) != len(obs):
            raise ValueError("reference and read must be the same length")
        if not ref:
            continue
        n_reads += 1
        for i in range(min(n_terminal, len(ref))):
            if ref[i] == "C":
                ct_opp[i] += 1
                if obs[i] == "T":
                    ct[i] += 1
        for i in range(min(n_terminal, len(ref))):
            j = len(ref) - 1 - i
            if ref[j] == "G":
                ga_opp[i] += 1
                if obs[j] == "A":
                    ga[i] += 1
        for r, o in zip(ref, obs):
            if r == "N" or o == "N":
                continue
            if (r, o) in {("C", "T"), ("G", "A")}:
                continue
            other_opp += 1
            if r != o:
                other += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        ct_rate = np.where(ct_opp > 0, ct / ct_opp, np.nan)
        ga_rate = np.where(ga_opp > 0, ga / ga_opp, np.nan)
    return DamageProfile(
        n_reads=n_reads,
        n_terminal=n_terminal,
        five_prime_ct=[float(v) for v in ct_rate],
        three_prime_ga=[float(v) for v in ga_rate],
        five_prime_opportunities=[int(v) for v in ct_opp],
        three_prime_opportunities=[int(v) for v in ga_opp],
        other_mismatch_rate=(other / other_opp) if other_opp else float("nan"),
    )


def fit_damage_decay(rates, background: float | None = None) -> dict:
    """Fit a geometric decay to a terminal misincorporation profile.

    The model is rate(i) = d0 * exp(-lambda * (i - 1)) + background, for
    position i counted from the end of the read. The fit is a least-squares
    line through the logged, background-subtracted rates, so it needs at
    least three usable positions.

    ``background`` defaults to the lowest rate in the last third of the
    profile, where deamination has usually flattened out. Because the signal
    decays rather than vanishing, any estimate taken from the tail sits a
    little above the true background, which steepens lambda; pass the
    background measured from the middle of long reads when you have it.

    Returns d0, lambda, the position at which the excess rate halves, the
    background used, and the r squared of the log-linear fit.
    """
    values = np.asarray(list(rates), dtype=float)
    if values.size < 3:
        raise ValueError("need at least three positions to fit a decay")
    if background is None:
        tail = values[-max(2, values.size // 3):]
        background = float(np.nanmin(tail))
    excess = values - background
    positions = np.arange(1, values.size + 1)
    usable = np.isfinite(excess) & (excess > 0)
    if usable.sum() < 3:
        raise ValueError("profile has no decaying signal above the background")
    x = positions[usable] - 1
    y = np.log(excess[usable])
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    lam = float(-slope)
    return {
        "d0": float(np.exp(intercept)),
        "lambda": lam,
        "half_decay_positions": float(np.log(2) / lam) if lam > 0 else float("inf"),
        "background": float(background),
        "r_squared": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "n_positions_fitted": int(usable.sum()),
    }


def fragment_statistics(lengths) -> dict:
    """Summarise a fragment length distribution.

    Alongside the usual moments, this fits an exponential tail to the counts
    above the modal length. Post-mortem fragmentation leaves an
    approximately exponential tail, and its rate is a more comparable number
    between libraries than the mean, which shifts with the size selection a
    library went through.
    """
    values = np.asarray(list(lengths), dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("no fragment lengths supplied")
    if np.any(values <= 0):
        raise ValueError("fragment lengths must be positive")

    counts = np.bincount(values.astype(int))
    mode = int(np.argmax(counts))
    tail_lengths = np.arange(mode, counts.size)
    tail_counts = counts[mode:]
    keep = tail_counts > 0
    decay = float("nan")
    if keep.sum() >= 3:
        slope, _ = np.polyfit(tail_lengths[keep] - mode, np.log(tail_counts[keep]), 1)
        decay = float(-slope)
    return {
        "n_fragments": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "mode": mode,
        "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
        "min": int(values.min()),
        "max": int(values.max()),
        "fraction_under_50bp": float(np.mean(values < 50)),
        "fraction_over_150bp": float(np.mean(values > 150)),
        "exponential_decay_rate": decay,
        "mean_length_from_decay": 1 / decay if decay and decay > 0 else float("nan"),
    }


def estimate_contamination(consensus_counts, non_consensus_counts) -> dict:
    """Contamination from the non-consensus fraction at diagnostic sites.

    Each site contributes its count of reads carrying the consensus base and
    its count of reads carrying any other base. The point estimate is the
    pooled non-consensus fraction, with a Wilson score interval at 95 per
    cent. This assumes the sites chosen are ones where the endogenous
    individual is homozygous and any contaminant is likely to differ, which
    is how mitochondrial diagnostic positions are normally used. It cannot
    separate contamination from sequencing error, so the estimate is an upper
    bound on contamination.
    """
    good = np.asarray(list(consensus_counts), dtype=float)
    bad = np.asarray(list(non_consensus_counts), dtype=float)
    if good.shape != bad.shape:
        raise ValueError("the two count arrays must be the same length")
    if good.size == 0:
        raise ValueError("no sites supplied")
    if np.any(good < 0) or np.any(bad < 0):
        raise ValueError("counts cannot be negative")
    total = float(good.sum() + bad.sum())
    if total == 0:
        raise ValueError("no reads at any site")
    p = float(bad.sum() / total)
    z = 1.959964
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    spread = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return {
        "contamination": p,
        "ci95_low": float(max(0.0, centre - spread)),
        "ci95_high": float(min(1.0, centre + spread)),
        "n_sites": int(good.size),
        "n_reads": int(total),
    }


# Weights for the authenticity score below. They are a rubric, not a fitted
# model: each criterion is scored from 0 to 1 and the weights say how much
# each one counts. Change them in the call if your library type calls for it.
DEFAULT_AUTHENTICITY_WEIGHTS = {
    "terminal_deamination": 0.35,
    "damage_decay": 0.20,
    "fragment_length": 0.25,
    "contamination": 0.20,
}


def authenticity_score(five_prime_ct: float, decay_lambda: float,
                       median_fragment_length: float, contamination: float,
                       weights: dict[str, float] | None = None) -> dict:
    """Score how well a library's statistics match authentic ancient DNA.

    This is an explicit rubric, not a trained classifier, and it is for
    triage rather than publication. Each criterion is mapped onto 0 to 1:

    * terminal deamination: the 5' C to T rate, saturating at 0.20
    * damage decay: lambda, saturating at 0.30 per position, since authentic
      damage falls away sharply from the end of the read
    * fragment length: 1 for a median of 50 bp or less, falling to 0 at 150 bp
    * contamination: 1 at zero, falling to 0 at 10 per cent

    The weighted mean is returned with a plain verdict at 0.7 and 0.4. Every
    component is returned too, because the components are what a reviewer
    will want, not the single number.
    """
    weights = dict(weights or DEFAULT_AUTHENTICITY_WEIGHTS)
    missing = set(DEFAULT_AUTHENTICITY_WEIGHTS) - set(weights)
    if missing:
        raise ValueError(f"missing weights for: {', '.join(sorted(missing))}")
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive number")

    def clamp(value: float) -> float:
        return float(min(1.0, max(0.0, value)))

    components = {
        "terminal_deamination": clamp(five_prime_ct / 0.20),
        "damage_decay": clamp(decay_lambda / 0.30),
        "fragment_length": clamp((150 - median_fragment_length) / 100),
        "contamination": clamp(1 - contamination / 0.10),
    }
    score = sum(components[k] * weights[k] for k in components) / total_weight
    if score >= 0.7:
        verdict = "consistent with authentic ancient DNA"
    elif score >= 0.4:
        verdict = "equivocal, needs further checks"
    else:
        verdict = "not consistent with authentic ancient DNA"
    return {
        "score": float(score),
        "verdict": verdict,
        "components": components,
        "weights": weights,
    }


def simulate_damage(sequence: str, n_fragments: int = 500,
                    mean_length: float = 60.0, deamination_rate: float = 0.30,
                    decay_lambda: float = 0.25, background_error: float = 0.001,
                    min_length: int = 25, random_state: int | None = 0):
    """Simulate fragmented, deaminated reads from a reference sequence.

    Fragment lengths are drawn from a geometric distribution with the given
    mean and truncated at ``min_length``. Each fragment is deaminated with a
    position-dependent probability ``deamination_rate * exp(-lambda * i)``
    counted inwards from each end, C to T at the 5' end and G to A at the 3',
    and every base is then subject to a uniform ``background_error``. Half
    the fragments are returned from the reverse strand.

    Returns ``(alignments, lengths)``, where alignments are
    ``(reference, read)`` string pairs ready for ``damage_profile``.
    """
    ref = validate_dna(sequence, allow_n=False)
    if len(ref) < min_length:
        raise ValueError("reference is shorter than the minimum fragment length")
    if not 0 <= deamination_rate <= 1:
        raise ValueError("deamination_rate must be a probability")
    rng = np.random.default_rng(random_state)
    bases = "ACGT"

    alignments: list[tuple[str, str]] = []
    lengths: list[int] = []
    attempts = 0
    while len(alignments) < n_fragments and attempts < n_fragments * 100:
        attempts += 1
        length = int(rng.geometric(1 / mean_length))
        if length < min_length or length > len(ref):
            continue
        start = int(rng.integers(0, len(ref) - length + 1))
        template = ref[start : start + length]
        if rng.random() < 0.5:
            template = reverse_complement(template)
        read = list(template)
        for i, base in enumerate(template):
            from_five = i
            from_three = length - 1 - i
            if base == "C":
                p = deamination_rate * np.exp(-decay_lambda * from_five)
                if rng.random() < p:
                    read[i] = "T"
                    continue
            if base == "G":
                p = deamination_rate * np.exp(-decay_lambda * from_three)
                if rng.random() < p:
                    read[i] = "A"
                    continue
            if background_error > 0 and rng.random() < background_error:
                read[i] = bases[int(rng.integers(0, 4))]
        alignments.append((template, "".join(read)))
        lengths.append(length)
    return alignments, lengths
