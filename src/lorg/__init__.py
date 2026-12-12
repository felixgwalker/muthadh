"""Lorg: bioinformatics tools for degraded, ancient, and incomplete genomes.

*Lorg* is Gàidhlig for a trace or a track, which is the thing these tools
follow: the signal left in genomic data that is damaged, fragmentary, or
drawn from a population small enough that every individual counts.

The package is a set of independent tools over four areas, reachable as
Python functions or through the ``lorg`` command line:

* conservation genomics, in :mod:`lorg.popgen`
* ancient DNA, in :mod:`lorg.ancient`
* CRISPR design, in :mod:`lorg.crispr`
* variant interpretation, in :mod:`lorg.variants`

with sequence handling in :mod:`lorg.sequence`, assembly statistics in
:mod:`lorg.assembly`, and file readers in :mod:`lorg.io`.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .ancient import (
    authenticity_score,
    damage_profile,
    estimate_contamination,
    fit_damage_decay,
    fragment_statistics,
    simulate_damage,
)
from .assembly import assembly_statistics, find_gaps, nx_statistic
from .crispr import (
    base_edit_window,
    design_hdr_template,
    find_guides,
    find_off_targets,
    list_cas_variants,
    microhomology_deletions,
    mit_score,
    screen_guide,
)
from .io import (
    read_fasta,
    read_genotypes,
    read_populations,
    read_vcf_dosages,
    write_fasta,
)
from .matrices import grantham_distance
from .popgen import (
    allele_frequencies,
    classify_relationship,
    diversity,
    f_roh,
    hudson_fst,
    hwe_exact_test,
    hwe_table,
    king_kinship,
    ne_from_ld,
    runs_of_homozygosity,
    weir_cockerham_fst,
)
from .sequence import (
    codon_adaptation_index,
    codon_counts,
    find_orfs,
    gc_content,
    gc_skew,
    gc_windows,
    optimise_codons,
    relative_adaptiveness,
    reverse_complement,
    translate,
)
from .variants import (
    build_pwm,
    cds_consequence,
    missense_cost,
    scan_motif,
    score_motif,
    splice_site_delta,
    synonymous_context,
)

__all__ = [
    "__version__",
    # sequence
    "gc_content",
    "gc_windows",
    "gc_skew",
    "reverse_complement",
    "translate",
    "find_orfs",
    "codon_counts",
    "relative_adaptiveness",
    "codon_adaptation_index",
    "optimise_codons",
    # assembly
    "assembly_statistics",
    "nx_statistic",
    "find_gaps",
    # population genetics
    "allele_frequencies",
    "diversity",
    "weir_cockerham_fst",
    "hudson_fst",
    "king_kinship",
    "classify_relationship",
    "runs_of_homozygosity",
    "f_roh",
    "ne_from_ld",
    "hwe_exact_test",
    "hwe_table",
    # ancient DNA
    "damage_profile",
    "fit_damage_decay",
    "fragment_statistics",
    "estimate_contamination",
    "authenticity_score",
    "simulate_damage",
    # CRISPR
    "list_cas_variants",
    "find_guides",
    "screen_guide",
    "mit_score",
    "find_off_targets",
    "microhomology_deletions",
    "design_hdr_template",
    "base_edit_window",
    # variants
    "cds_consequence",
    "missense_cost",
    "build_pwm",
    "score_motif",
    "scan_motif",
    "splice_site_delta",
    "synonymous_context",
    "grantham_distance",
    # io
    "read_fasta",
    "write_fasta",
    "read_genotypes",
    "read_vcf_dosages",
    "read_populations",
]
