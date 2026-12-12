"""Population genetics on diploid allele dosages.

Every function here takes a variants-by-samples matrix of allele dosages
(0, 1, 2, or NaN for missing) and estimates a quantity with a published
estimator, named in the docstring. Where an estimator can be averaged in more
than one way, these use the ratio of averages rather than the average of
ratios, which is the less biased choice for sparse data (Bhatia et al. 2013).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


def _as_matrix(genotypes) -> np.ndarray:
    matrix = np.asarray(
        genotypes.to_numpy(dtype=float) if isinstance(genotypes, pd.DataFrame)
        else genotypes, dtype=float
    )
    if matrix.ndim != 2:
        raise ValueError("genotypes must be a two-dimensional matrix")
    finite = matrix[~np.isnan(matrix)]
    if finite.size and (finite.min() < 0 or finite.max() > 2):
        raise ValueError("allele dosages must lie between 0 and 2")
    return matrix


def allele_frequencies(genotypes) -> np.ndarray:
    """Alternative allele frequency per variant, missing calls dropped."""
    matrix = _as_matrix(genotypes)
    called = np.sum(~np.isnan(matrix), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = np.nansum(matrix, axis=1) / (2 * called)
    freq[called == 0] = np.nan
    return freq


def harmonic_number(n: int) -> float:
    """a1 = sum of 1/i for i in 1..n-1, the Watterson normalising constant."""
    if n < 2:
        raise ValueError("need at least two sampled chromosomes")
    return float(np.sum(1.0 / np.arange(1, n)))


@dataclass
class DiversitySummary:
    """Diversity statistics for one set of samples."""

    n_samples: int
    n_variants: int
    n_segregating: int
    theta_pi: float
    theta_watterson: float
    tajimas_d: float
    observed_heterozygosity: float
    expected_heterozygosity: float
    fis: float
    sites: int | None = None
    theta_pi_per_site: float | None = None
    theta_watterson_per_site: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def diversity(genotypes, sites: int | None = None) -> DiversitySummary:
    """Nucleotide diversity, Watterson's theta, Tajima's D, and F_IS.

    ``theta_pi`` is the sum over variants of the unbiased per-variant
    heterozygosity 2pq * 2n/(2n-1), with n the number of diploid samples
    called at that variant; ``theta_watterson`` is S / a1. Tajima's D uses
    the variance of their difference as given in Tajima (1989). Pass
    ``sites`` (the number of base pairs the variants were called over) to get
    both thetas per site as well.
    """
    matrix = _as_matrix(genotypes)
    n_variants, n_samples = matrix.shape
    if n_samples < 2:
        raise ValueError("need at least two samples")
    called = np.sum(~np.isnan(matrix), axis=1)
    freq = allele_frequencies(matrix)
    usable = called >= 2

    chroms = 2 * called[usable]
    p = freq[usable]
    het_unbiased = 2 * p * (1 - p) * chroms / (chroms - 1)
    segregating = (p > 0) & (p < 1)
    theta_pi = float(np.nansum(het_unbiased))
    n_seg = int(np.sum(segregating))

    # Watterson and Tajima use a single sample size; take the commonest one.
    n_chrom = int(np.median(chroms)) if chroms.size else 0
    if n_chrom < 2:
        raise ValueError("no variant has two or more called samples")
    a1 = harmonic_number(n_chrom)
    a2 = float(np.sum(1.0 / np.arange(1, n_chrom) ** 2))
    theta_w = n_seg / a1

    b1 = (n_chrom + 1) / (3 * (n_chrom - 1))
    b2 = 2 * (n_chrom**2 + n_chrom + 3) / (9 * n_chrom * (n_chrom - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n_chrom + 2) / (a1 * n_chrom) + a2 / a1**2
    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)
    variance = e1 * n_seg + e2 * n_seg * (n_seg - 1)
    tajima = (theta_pi - theta_w) / np.sqrt(variance) if variance > 0 else float("nan")

    het_calls = matrix == 1
    observed = float(np.nanmean(np.where(np.isnan(matrix), np.nan, het_calls)))
    expected = float(np.nanmean(het_unbiased)) if het_unbiased.size else float("nan")
    fis = 1 - observed / expected if expected > 0 else float("nan")

    summary = DiversitySummary(
        n_samples=n_samples,
        n_variants=n_variants,
        n_segregating=n_seg,
        theta_pi=theta_pi,
        theta_watterson=theta_w,
        tajimas_d=float(tajima),
        observed_heterozygosity=observed,
        expected_heterozygosity=expected,
        fis=float(fis),
    )
    if sites is not None:
        if sites <= 0:
            raise ValueError("sites must be positive")
        summary.sites = sites
        summary.theta_pi_per_site = theta_pi / sites
        summary.theta_watterson_per_site = theta_w / sites
    return summary


def weir_cockerham_fst(genotypes, populations) -> dict:
    """Weir and Cockerham (1984) F_ST from allele dosages.

    ``populations`` is a sequence of labels, one per sample column. Returns
    the genome-wide estimate as the ratio of the summed a and (a + b + c)
    variance components, plus the per-variant values.
    """
    matrix = _as_matrix(genotypes)
    labels = np.asarray(list(populations))
    if labels.size != matrix.shape[1]:
        raise ValueError("one population label is needed per sample")
    groups = [np.flatnonzero(labels == lab) for lab in pd.unique(labels)]
    r = len(groups)
    if r < 2:
        raise ValueError("need at least two populations")

    a_terms, b_terms, c_terms = [], [], []
    for row in matrix:
        n_i, p_i, h_i = [], [], []
        for idx in groups:
            calls = row[idx]
            calls = calls[~np.isnan(calls)]
            if calls.size == 0:
                break
            n_i.append(calls.size)
            p_i.append(float(np.sum(calls) / (2 * calls.size)))
            h_i.append(float(np.mean(calls == 1)))
        else:
            n_i = np.asarray(n_i, dtype=float)
            p_i = np.asarray(p_i)
            h_i = np.asarray(h_i)
            n_bar = n_i.mean()
            if n_bar <= 1:
                continue
            total = n_i.sum()
            p_bar = float(np.sum(n_i * p_i) / total)
            h_bar = float(np.sum(n_i * h_i) / total)
            s2 = float(np.sum(n_i * (p_i - p_bar) ** 2) / ((r - 1) * n_bar))
            n_c = (r * n_bar - np.sum(n_i**2) / (r * n_bar)) / (r - 1)
            common = p_bar * (1 - p_bar) - (r - 1) / r * s2
            a = n_bar / n_c * (s2 - (common - h_bar / 4) / (n_bar - 1))
            b = n_bar / (n_bar - 1) * (common - (2 * n_bar - 1) / (4 * n_bar) * h_bar)
            c = h_bar / 2
            a_terms.append(a)
            b_terms.append(b)
            c_terms.append(c)

    a_sum = float(np.sum(a_terms))
    denom = a_sum + float(np.sum(b_terms)) + float(np.sum(c_terms))
    per_variant = [
        (a / (a + b + c)) if (a + b + c) != 0 else float("nan")
        for a, b, c in zip(a_terms, b_terms, c_terms)
    ]
    return {
        "fst": a_sum / denom if denom != 0 else float("nan"),
        "n_variants_used": len(a_terms),
        "populations": [str(lab) for lab in pd.unique(labels)],
        "per_variant_fst": per_variant,
    }


def hudson_fst(genotypes, populations) -> dict:
    """Hudson's F_ST for two populations, as recommended by Bhatia et al. (2013).

    Uses the ratio of the summed numerator and denominator across variants.
    """
    matrix = _as_matrix(genotypes)
    labels = np.asarray(list(populations))
    names = list(pd.unique(labels))
    if len(names) != 2:
        raise ValueError("Hudson's estimator here handles exactly two populations")
    idx1 = np.flatnonzero(labels == names[0])
    idx2 = np.flatnonzero(labels == names[1])

    num_total = 0.0
    den_total = 0.0
    used = 0
    for row in matrix:
        g1 = row[idx1][~np.isnan(row[idx1])]
        g2 = row[idx2][~np.isnan(row[idx2])]
        n1, n2 = 2 * g1.size, 2 * g2.size
        if n1 < 2 or n2 < 2:
            continue
        p1 = float(np.sum(g1) / n1)
        p2 = float(np.sum(g2) / n2)
        num = (p1 - p2) ** 2 - p1 * (1 - p1) / (n1 - 1) - p2 * (1 - p2) / (n2 - 1)
        den = p1 * (1 - p2) + p2 * (1 - p1)
        if den == 0:
            continue
        num_total += num
        den_total += den
        used += 1
    return {
        "fst": num_total / den_total if den_total != 0 else float("nan"),
        "n_variants_used": used,
        "populations": [str(n) for n in names],
    }


def king_kinship(genotypes) -> pd.DataFrame:
    """Pairwise kinship with the KING-robust estimator (Manichaikul et al. 2010).

    phi = (N_AaAa - 2*N_AAaa) / (N_Aa_i + N_Aa_j), computed over variants
    called in both samples. Expected values are 0.5 for a duplicate sample,
    0.25 for a parent and child or full siblings, 0.125 for second degree,
    and about 0 for unrelated pairs.
    """
    matrix = _as_matrix(genotypes)
    names = (list(genotypes.columns) if isinstance(genotypes, pd.DataFrame)
             else [f"sample{i + 1}" for i in range(matrix.shape[1])])
    n = matrix.shape[1]
    out = np.full((n, n), np.nan)
    for i in range(n):
        out[i, i] = 0.5
        for j in range(i + 1, n):
            gi, gj = matrix[:, i], matrix[:, j]
            both = ~np.isnan(gi) & ~np.isnan(gj)
            a, b = gi[both], gj[both]
            het_i = int(np.sum(a == 1))
            het_j = int(np.sum(b == 1))
            if het_i + het_j == 0:
                continue
            both_het = int(np.sum((a == 1) & (b == 1)))
            opposite = int(np.sum(((a == 0) & (b == 2)) | ((a == 2) & (b == 0))))
            out[i, j] = out[j, i] = (both_het - 2 * opposite) / (het_i + het_j)
    return pd.DataFrame(out, index=names, columns=names)


def classify_relationship(kinship: float) -> str:
    """Label a kinship coefficient with the usual KING degree cut-offs."""
    if np.isnan(kinship):
        return "unknown"
    if kinship > 0.354:
        return "duplicate or monozygotic twin"
    if kinship > 0.177:
        return "first degree"
    if kinship > 0.0884:
        return "second degree"
    if kinship > 0.0442:
        return "third degree"
    return "unrelated"


@dataclass(frozen=True)
class ROH:
    """A run of homozygosity in one sample."""

    sample: str
    start: int
    end: int
    n_variants: int
    n_heterozygous: int

    @property
    def length(self) -> int:
        return self.end - self.start


def runs_of_homozygosity(genotypes, positions, window: int = 50,
                         max_heterozygous: int = 1, max_missing: int = 5,
                         min_length: int = 1_000_000) -> list[ROH]:
    """Sliding-window runs of homozygosity, in the style of PLINK's --homozyg.

    A window of ``window`` consecutive variants counts as homozygous when it
    holds no more than ``max_heterozygous`` heterozygous and ``max_missing``
    missing calls. Overlapping homozygous windows are merged, and merged runs
    shorter than ``min_length`` base pairs are dropped. ``positions`` must be
    sorted ascending and match the variant rows.
    """
    matrix = _as_matrix(genotypes)
    pos = np.asarray(positions, dtype=np.int64)
    if pos.size != matrix.shape[0]:
        raise ValueError("one position is needed per variant")
    if np.any(np.diff(pos) < 0):
        raise ValueError("positions must be sorted ascending")
    if window <= 0:
        raise ValueError("window must be positive")
    if matrix.shape[0] < window:
        return []
    names = (list(genotypes.columns) if isinstance(genotypes, pd.DataFrame)
             else [f"sample{i + 1}" for i in range(matrix.shape[1])])

    runs: list[ROH] = []
    for col, name in enumerate(names):
        calls = matrix[:, col]
        het = (calls == 1).astype(int)
        missing = np.isnan(calls).astype(int)
        het_cum = np.concatenate(([0], np.cumsum(het)))
        miss_cum = np.concatenate(([0], np.cumsum(missing)))
        current: list[int] | None = None
        for start in range(0, matrix.shape[0] - window + 1):
            end = start + window
            n_het = het_cum[end] - het_cum[start]
            n_miss = miss_cum[end] - miss_cum[start]
            if n_het <= max_heterozygous and n_miss <= max_missing:
                if current is None:
                    current = [start, end]
                else:
                    current[1] = end
            elif current is not None:
                runs.append(_finalise_run(name, current, pos, het_cum))
                current = None
        if current is not None:
            runs.append(_finalise_run(name, current, pos, het_cum))
    return [r for r in runs if r.length >= min_length]


def _finalise_run(name: str, span: list[int], pos: np.ndarray,
                  het_cum: np.ndarray) -> ROH:
    first, last = span[0], span[1]
    return ROH(
        sample=name,
        start=int(pos[first]),
        end=int(pos[last - 1]),
        n_variants=last - first,
        n_heterozygous=int(het_cum[last] - het_cum[first]),
    )


def f_roh(runs: list[ROH], genome_length: int) -> dict[str, float]:
    """F_ROH per sample: the share of the genome inside runs of homozygosity."""
    if genome_length <= 0:
        raise ValueError("genome_length must be positive")
    totals: dict[str, int] = {}
    for run in runs:
        totals[run.sample] = totals.get(run.sample, 0) + run.length
    return {sample: total / genome_length for sample, total in totals.items()}


def ne_from_ld(genotypes, max_pairs: int = 20_000,
               random_state: int | None = 0) -> dict:
    """Effective population size from linkage disequilibrium.

    Mean squared correlation between loci is corrected for the sample-size
    expectation given by Waples (2006), then Ne is taken as 1 / (3 r^2_drift)
    for loci assumed unlinked. The estimate is only meaningful when the
    variants really are scattered across the genome: linked pairs inflate r^2
    and so deflate Ne. Variant pairs are subsampled when there are more than
    ``max_pairs`` of them.
    """
    matrix = _as_matrix(genotypes)
    n_variants, n_samples = matrix.shape
    if n_variants < 2:
        raise ValueError("need at least two variants")
    if n_samples < 2:
        raise ValueError("need at least two samples")

    freq = allele_frequencies(matrix)
    keep = np.flatnonzero((freq > 0.05) & (freq < 0.95))
    if keep.size < 2:
        raise ValueError("fewer than two variants pass the 5 per cent frequency filter")
    kept = matrix[keep]

    pairs = [(i, j) for i in range(kept.shape[0]) for j in range(i + 1, kept.shape[0])]
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(random_state)
        chosen = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[k] for k in chosen]

    r2_values = []
    for i, j in pairs:
        a, b = kept[i], kept[j]
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.sum() < 3:
            continue
        x, y = a[both], b[both]
        if x.std() == 0 or y.std() == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        r2_values.append(r * r)
    if not r2_values:
        raise ValueError("no variant pair had enough shared calls to correlate")

    r2_mean = float(np.mean(r2_values))
    s = n_samples
    if s >= 30:
        expected = 1 / s + 3.19 / s**2
    else:
        expected = 0.0018 + 0.907 / s + 4.44 / s**2
    r2_drift = r2_mean - expected
    ne = 1 / (3 * r2_drift) if r2_drift > 0 else float("inf")
    return {
        "ne": ne,
        "r2_mean": r2_mean,
        "r2_expected_from_sampling": expected,
        "r2_drift": r2_drift,
        "n_variant_pairs": len(r2_values),
        "n_samples": n_samples,
    }


def hwe_exact_test(n_hom_ref: int, n_het: int, n_hom_alt: int) -> float:
    """Exact test of Hardy-Weinberg proportions (Wigginton et al. 2005).

    Returns the two-sided p-value: the summed probability of every
    heterozygote count no more likely than the observed one, conditional on
    the allele counts.
    """
    for count in (n_hom_ref, n_het, n_hom_alt):
        if count < 0:
            raise ValueError("genotype counts cannot be negative")
    n = n_hom_ref + n_het + n_hom_alt
    if n == 0:
        raise ValueError("no genotypes supplied")
    rare = 2 * min(n_hom_ref, n_hom_alt) + n_het
    if rare == 0 or rare == 2 * n:
        return 1.0

    probs = np.zeros(rare + 1)
    mid = int(rare * (2 * n - rare) / (2 * n))
    if (mid % 2) != (rare % 2):
        mid += 1
    probs[mid] = 1.0
    total = probs[mid]

    curr_het = mid
    curr_hom_rare = (rare - mid) // 2
    curr_hom_common = n - curr_het - curr_hom_rare
    while curr_het >= 2:
        probs[curr_het - 2] = (
            probs[curr_het] * curr_het * (curr_het - 1.0)
            / (4.0 * (curr_hom_rare + 1.0) * (curr_hom_common + 1.0))
        )
        total += probs[curr_het - 2]
        curr_het -= 2
        curr_hom_rare += 1
        curr_hom_common += 1

    curr_het = mid
    curr_hom_rare = (rare - mid) // 2
    curr_hom_common = n - curr_het - curr_hom_rare
    while curr_het <= rare - 2:
        probs[curr_het + 2] = (
            probs[curr_het] * 4.0 * curr_hom_rare * curr_hom_common
            / ((curr_het + 2.0) * (curr_het + 1.0))
        )
        total += probs[curr_het + 2]
        curr_het += 2
        curr_hom_rare -= 1
        curr_hom_common -= 1

    probs /= total
    observed = probs[n_het]
    # Relative tolerance, since these probabilities run very small: an
    # absolute one would sweep in every tail outcome.
    p_value = float(np.sum(probs[probs <= observed * (1 + 1e-7)]))
    return min(1.0, p_value)


def hwe_table(genotypes) -> pd.DataFrame:
    """Per-variant genotype counts, allele frequency, and exact HWE p-value."""
    matrix = _as_matrix(genotypes)
    index = (list(genotypes.index) if isinstance(genotypes, pd.DataFrame)
             else list(range(matrix.shape[0])))
    rows = []
    for name, row in zip(index, matrix):
        called = row[~np.isnan(row)]
        hom_ref = int(np.sum(called == 0))
        het = int(np.sum(called == 1))
        hom_alt = int(np.sum(called == 2))
        n = hom_ref + het + hom_alt
        freq = (het + 2 * hom_alt) / (2 * n) if n else float("nan")
        p = hwe_exact_test(hom_ref, het, hom_alt) if n else float("nan")
        rows.append({
            "variant": name,
            "n_called": n,
            "hom_ref": hom_ref,
            "het": het,
            "hom_alt": hom_alt,
            "alt_frequency": freq,
            "hwe_p": p,
        })
    return pd.DataFrame(rows)
