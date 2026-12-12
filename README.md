# lorg

Bioinformatics tools for conservation genomics, ancient DNA, CRISPR design, and
variant interpretation, as one installable Python package with a single command
line interface.

*Lorg* is Gàidhlig for a trace or a track. That is what these tools follow: the
signal left in genomic data that is damaged, fragmentary, or drawn from a
population small enough that every individual counts.

## Install

```bash
pip install lorg
```

From a clone, for development:

```bash
pip install -e ".[dev]"
pytest
```

Python 3.11 or newer. The only runtime dependencies are numpy and pandas.

## Use it from the command line

```bash
lorg --help                      # every tool, grouped
lorg find-guides --fasta locus.fasta --cas SpCas9
lorg diversity --vcf population.vcf --sites 2000000
lorg damage-profile --alignments aligned_reads.tsv
```

Each tool writes JSON to standard output, so results pipe into `jq` or straight
into a dataframe. Tools whose result is a table also take `--format tsv`.

```bash
lorg fst --vcf population.vcf --populations samples.tsv | jq .fst
lorg find-guides --fasta locus.fasta --format tsv > guides.tsv
```

## Use it from Python

A worked example: find a guide, check it, and see what microhomology-mediated
repair would do at its cut site.

```python
import lorg

locus = lorg.read_fasta("locus.fasta")["chr1"]

guides = lorg.find_guides(locus, cas="SpCas9")
best = max(guides, key=lambda g: lorg.find_off_targets(g.spacer, locus)["specificity_score"])
print(best.spacer, best.cut_site, lorg.screen_guide(best.spacer)["warnings"])

repair = lorg.microhomology_deletions(locus, best.cut_site)
print(f"{repair['out_of_frame_percent']:.0f} per cent of the predicted deletions are out of frame")
```

And one on the ancient DNA side, which also shows how the estimators are
tested: simulate reads with known damage, then measure it back.

```python
import lorg

reads, lengths = lorg.simulate_damage(reference, deamination_rate=0.30, decay_lambda=0.25)
profile = lorg.damage_profile(reads)
fit = lorg.fit_damage_decay(profile.five_prime_ct)

print(profile.five_prime_ct[0], fit["lambda"])
print(lorg.authenticity_score(
    five_prime_ct=profile.five_prime_ct[0],
    decay_lambda=fit["lambda"],
    median_fragment_length=lorg.fragment_statistics(lengths)["median"],
    contamination=0.01,
))
```

## The tools

### Conservation genomics

| Tool | What it does |
| --- | --- |
| `diversity` | Nucleotide diversity, Watterson's theta, Tajima's D, and F_IS from allele dosages |
| `fst` | Population differentiation, Weir and Cockerham (1984) or Hudson's estimator |
| `kinship` | Pairwise kinship with the KING-robust estimator, with relationship calls |
| `roh` | Sliding-window runs of homozygosity, and F_ROH per sample |
| `ne-ld` | Effective population size from linkage disequilibrium, corrected for sample size |
| `hwe` | Exact test of Hardy-Weinberg proportions |

### Ancient DNA

| Tool | What it does |
| --- | --- |
| `damage-profile` | Per-position C to T and G to A rates at read ends, against the background mismatch rate |
| `damage-decay` | Fits a geometric decay to a damage profile, giving d0 and lambda |
| `fragment-stats` | Fragment length distribution and the exponential decay rate of its tail |
| `contamination` | Contamination from non-consensus read fractions, with a Wilson interval |
| `authenticate` | Scores a library against ancient DNA expectations, components shown |
| `simulate-damage` | Simulates fragmented, deaminated reads with known parameters |

### CRISPR

| Tool | What it does |
| --- | --- |
| `cas-variants` | Lists the nucleases, their PAMs, and their spacer lengths |
| `find-guides` | Guide target sites on both strands, with cut sites and GC |
| `screen-guide` | Composition checks on a spacer, with the reason for each flag |
| `off-targets` | Exhaustive off-target scan with MIT per-site and aggregate scoring |
| `microhomology` | Microhomology-mediated deletion patterns and the out-of-frame share |
| `hdr-template` | Homology-directed repair donors for an insertion, deletion, or replacement |
| `base-edit-window` | Editable and bystander bases for a base editor |

### Variant interpretation

| Tool | What it does |
| --- | --- |
| `consequence` | Coding consequence of a variant, with c. and p. notation |
| `missense-cost` | Grantham distance, hydropathy, charge, and volume change |
| `splice-delta` | Change in splice-site strength against a position weight matrix |
| `synonymous-context` | Codon usage and GC context of a silent variant |

### Sequence and assembly

| Tool | What it does |
| --- | --- |
| `gc`, `gc-windows`, `gc-skew` | GC content, in whole or in windows, and strand asymmetry |
| `revcomp`, `translate` | Reverse complement, and translation |
| `orfs` | Open reading frames on both strands, longest first |
| `codon-usage` | Codon counts and relative adaptiveness |
| `optimise-codons` | Recodes a CDS for a host's codon usage, with motifs to avoid |
| `assembly-stats` | N50, N90, L50, L90, GC, and gap statistics |
| `gaps` | Locates runs of N |

## What these tools are and are not

Every estimator names its source in its docstring, and the formula is in the
code rather than behind a stored matrix wherever that was possible: Grantham
distances are computed from the published composition, polarity, and volume
values, and the MIT off-target score from the published position weights.

Three of the outputs are rubrics rather than fitted models, and say so in
their docstrings: the ancient DNA authenticity score, the microhomology
pattern weight, and the composite missense cost. They are for triage and for
ranking sites against each other. They are not trained classifiers, and
nothing here predicts pathogenicity.

Two further limits worth knowing before you rely on a number. The off-target
scan is exhaustive over the sequence you pass it, which suits a plasmid, a
gene, or a bacterial genome, and is not a substitute for an indexed search of
a large eukaryotic genome. The LD estimate of Ne assumes the variants you give
it are effectively unlinked; linked pairs inflate r squared and so deflate Ne.

## Tests

```bash
pytest
```

The suite checks estimators against values that can be worked out
independently: Grantham distances against the published table, F_ST of 1 for a
fixed difference between populations, kinship of 0.5 for a duplicated sample
and 0.25 for a parent and child from simulated transmission, Hardy-Weinberg
p-values against a hand calculation, N50 from a four-contig assembly, and
damage parameters recovered from reads simulated with known deamination.

## Version 0.2.0

This release replaces the earlier layout of one directory per tool, which held
101 separate scripts with no package, no shared interface, and no tests. That
scaffold is still in the history at commit `7415ac8` if any of it is wanted
back. What is here instead is one importable package, one CLI, and a test for
every tool.

## Licence

MIT. See `LICENSE`.
