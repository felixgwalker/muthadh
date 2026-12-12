"""Command line interface: ``lorg <tool> [options]``.

Every tool writes JSON to standard output by default, so results pipe into
jq or straight into pandas. Tools whose result is a table take
``--format tsv`` as well.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, ancient, assembly, crispr, io as lorg_io, popgen, sequence, variants

TOOL_GROUPS: dict[str, list[tuple[str, str]]] = {
    "Sequence": [
        ("gc", "GC content of a sequence"),
        ("gc-windows", "Sliding-window GC content"),
        ("gc-skew", "Strand asymmetry, (G - C) / (G + C)"),
        ("revcomp", "Reverse complement"),
        ("translate", "Translate a coding sequence"),
        ("orfs", "Find open reading frames on both strands"),
        ("codon-usage", "Codon counts and relative adaptiveness"),
        ("optimise-codons", "Recode a CDS for a host's codon usage"),
    ],
    "Assembly": [
        ("assembly-stats", "N50, N90, L50, L90, GC, and gap statistics"),
        ("gaps", "Locate runs of N in an assembly"),
    ],
    "Conservation genomics": [
        ("diversity", "Nucleotide diversity, Watterson's theta, Tajima's D, F_IS"),
        ("fst", "Population differentiation (Weir-Cockerham or Hudson)"),
        ("kinship", "Pairwise kinship with the KING-robust estimator"),
        ("roh", "Runs of homozygosity and F_ROH"),
        ("ne-ld", "Effective population size from linkage disequilibrium"),
        ("hwe", "Exact test of Hardy-Weinberg proportions"),
    ],
    "Ancient DNA": [
        ("damage-profile", "Terminal C to T and G to A misincorporation rates"),
        ("damage-decay", "Fit a geometric decay to a damage profile"),
        ("fragment-stats", "Fragment length distribution and its decay rate"),
        ("contamination", "Contamination from non-consensus read fractions"),
        ("authenticate", "Score a library against ancient DNA expectations"),
        ("simulate-damage", "Simulate fragmented, deaminated reads"),
    ],
    "CRISPR": [
        ("cas-variants", "List the nucleases and their PAMs"),
        ("find-guides", "Find guide RNA target sites"),
        ("screen-guide", "Composition checks on a spacer"),
        ("off-targets", "Exhaustive off-target scan with MIT scoring"),
        ("microhomology", "Microhomology-mediated deletion patterns"),
        ("hdr-template", "Design a homology-directed repair donor"),
        ("base-edit-window", "Editable and bystander bases for a base editor"),
    ],
    "Variant interpretation": [
        ("consequence", "Coding consequence of a variant"),
        ("missense-cost", "Physicochemical cost of a substitution"),
        ("splice-delta", "Change in splice-site strength from a PWM"),
        ("synonymous-context", "Codon usage and GC context of a silent variant"),
    ],
}


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.asdict(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, pd.DataFrame):
            return json.loads(o.to_json(orient="split"))
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def _emit(result, fmt: str = "json") -> None:
    if fmt == "tsv":
        if isinstance(result, pd.DataFrame):
            sys.stdout.write(result.to_csv(sep="\t", index=True))
            return
        if isinstance(result, list):
            rows = [
                dataclasses.asdict(r) if dataclasses.is_dataclass(r) and not isinstance(r, type)
                else r
                for r in result
            ]
            sys.stdout.write(pd.DataFrame(rows).to_csv(sep="\t", index=False))
            return
    print(json.dumps(result, indent=2, cls=_Encoder, allow_nan=True))


def _sequence_from(args) -> str:
    if getattr(args, "sequence", None):
        return args.sequence
    if getattr(args, "fasta", None):
        records = lorg_io.read_fasta(args.fasta)
        name = getattr(args, "record", None)
        if name:
            if name not in records:
                raise SystemExit(f"no record named {name} in {args.fasta}")
            return records[name]
        return next(iter(records.values()))
    raise SystemExit("give either --sequence or --fasta")


def _genotypes_from(args) -> pd.DataFrame:
    if getattr(args, "vcf", None):
        return lorg_io.read_vcf_dosages(args.vcf)
    if getattr(args, "genotypes", None):
        return lorg_io.read_genotypes(args.genotypes)
    raise SystemExit("give either --genotypes or --vcf")


def _numbers_from(path_or_values: str) -> list[float]:
    """Read numbers from a file (one per line or comma separated) or a string."""
    text = path_or_values
    try:
        candidate = Path(path_or_values)
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8")
    except OSError:
        pass  # too long or otherwise not a path: treat it as a list of numbers
    out: list[float] = []
    for chunk in text.replace(",", " ").split():
        out.append(float(chunk))
    if not out:
        raise SystemExit("no numbers found")
    return out


def _add_sequence_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sequence", help="sequence given directly on the command line")
    parser.add_argument("--fasta", help="FASTA file to read the sequence from")
    parser.add_argument("--record", help="identifier of the FASTA record to use")


def _add_genotype_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--genotypes", help="allele dosage table (variants by samples)")
    parser.add_argument("--vcf", help="VCF file to read diploid genotypes from")


def build_parser() -> argparse.ArgumentParser:
    epilog_lines = []
    for group, tools in TOOL_GROUPS.items():
        epilog_lines.append(f"\n{group}:")
        for name, description in tools:
            epilog_lines.append(f"  {name:<20} {description}")
    parser = argparse.ArgumentParser(
        prog="lorg",
        description=(
            "Bioinformatics tools for conservation genomics, ancient DNA, "
            "CRISPR design, and variant interpretation."
        ),
        epilog="\n".join(epilog_lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"lorg {__version__}")
    subparsers = parser.add_subparsers(dest="tool", metavar="tool")

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        return subparsers.add_parser(name, help=help_text, description=help_text)

    # Sequence tools
    p = add("gc", "GC content of a sequence")
    _add_sequence_inputs(p)
    p = add("gc-windows", "Sliding-window GC content")
    _add_sequence_inputs(p)
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--step", type=int)
    p.add_argument("--format", choices=["json", "tsv"], default="json")
    p = add("gc-skew", "Strand asymmetry, (G - C) / (G + C)")
    _add_sequence_inputs(p)
    p = add("revcomp", "Reverse complement")
    _add_sequence_inputs(p)
    p = add("translate", "Translate a coding sequence in frame 1")
    _add_sequence_inputs(p)
    p.add_argument("--to-stop", action="store_true", help="stop at the first stop codon")
    p = add("orfs", "Find open reading frames on both strands")
    _add_sequence_inputs(p)
    p.add_argument("--min-protein-length", type=int, default=30)
    p.add_argument("--forward-only", action="store_true")
    p.add_argument("--format", choices=["json", "tsv"], default="json")
    p = add("codon-usage", "Codon counts and relative adaptiveness for a CDS")
    _add_sequence_inputs(p)
    p = add("optimise-codons", "Recode a CDS for a host's codon usage")
    _add_sequence_inputs(p)
    p.add_argument("--reference-cds", required=True,
                   help="FASTA of highly expressed host genes, for the usage table")
    p.add_argument("--avoid", nargs="*", default=[],
                   help="motifs to keep out of the recoded sequence")

    # Assembly tools
    p = add("assembly-stats", "N50, N90, L50, L90, GC, and gap statistics")
    p.add_argument("--fasta", required=True)
    p = add("gaps", "Locate runs of N in an assembly")
    p.add_argument("--fasta", required=True)
    p.add_argument("--min-length", type=int, default=1)
    p.add_argument("--format", choices=["json", "tsv"], default="json")

    # Conservation genomics
    p = add("diversity", "Nucleotide diversity, Watterson's theta, Tajima's D, F_IS")
    _add_genotype_inputs(p)
    p.add_argument("--sites", type=int, help="base pairs the variants were called over")
    p = add("fst", "Population differentiation")
    _add_genotype_inputs(p)
    p.add_argument("--populations", required=True,
                   help="two-column file mapping sample to population")
    p.add_argument("--method", choices=["weir-cockerham", "hudson"],
                   default="weir-cockerham")
    p.add_argument("--per-variant", action="store_true",
                   help="include the per-variant estimates in the output")
    p = add("kinship", "Pairwise kinship with the KING-robust estimator")
    _add_genotype_inputs(p)
    p.add_argument("--format", choices=["json", "tsv"], default="tsv")
    p.add_argument("--pairs", action="store_true",
                   help="list pairs with a relationship call instead of a matrix")
    p = add("roh", "Runs of homozygosity and F_ROH")
    _add_genotype_inputs(p)
    p.add_argument("--positions", required=True,
                   help="file of variant positions, one per line, sorted ascending")
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--max-heterozygous", type=int, default=1)
    p.add_argument("--max-missing", type=int, default=5)
    p.add_argument("--min-length", type=int, default=1_000_000)
    p.add_argument("--genome-length", type=int, help="for F_ROH")
    p.add_argument("--format", choices=["json", "tsv"], default="json")
    p = add("ne-ld", "Effective population size from linkage disequilibrium")
    _add_genotype_inputs(p)
    p.add_argument("--max-pairs", type=int, default=20_000)
    p = add("hwe", "Exact test of Hardy-Weinberg proportions")
    _add_genotype_inputs(p)
    p.add_argument("--counts", nargs=3, type=int, metavar=("HOM_REF", "HET", "HOM_ALT"),
                   help="test a single set of genotype counts instead of a file")
    p.add_argument("--format", choices=["json", "tsv"], default="tsv")

    # Ancient DNA
    p = add("damage-profile", "Terminal C to T and G to A misincorporation rates")
    p.add_argument("--alignments", required=True,
                   help="TSV of reference and read columns, one aligned pair per line")
    p.add_argument("--n-terminal", type=int, default=15)
    p = add("damage-decay", "Fit a geometric decay to a damage profile")
    p.add_argument("--rates", required=True,
                   help="file or comma-separated list of per-position rates")
    p.add_argument("--background", type=float)
    p = add("fragment-stats", "Fragment length distribution and its decay rate")
    p.add_argument("--lengths", required=True,
                   help="file or comma-separated list of fragment lengths")
    p = add("contamination", "Contamination from non-consensus read fractions")
    p.add_argument("--counts", required=True,
                   help="TSV with consensus and non-consensus counts per site")
    p = add("authenticate", "Score a library against ancient DNA expectations")
    p.add_argument("--five-prime-ct", type=float, required=True)
    p.add_argument("--decay-lambda", type=float, required=True)
    p.add_argument("--median-fragment-length", type=float, required=True)
    p.add_argument("--contamination", type=float, required=True)
    p = add("simulate-damage", "Simulate fragmented, deaminated reads")
    _add_sequence_inputs(p)
    p.add_argument("--n-fragments", type=int, default=500)
    p.add_argument("--mean-length", type=float, default=60.0)
    p.add_argument("--deamination-rate", type=float, default=0.30)
    p.add_argument("--decay-lambda", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the aligned pairs to this TSV")

    # CRISPR
    add("cas-variants", "List the nucleases and their PAMs")
    p = add("find-guides", "Find guide RNA target sites")
    _add_sequence_inputs(p)
    p.add_argument("--cas", default="SpCas9")
    p.add_argument("--min-gc", type=float, default=0.30)
    p.add_argument("--max-gc", type=float, default=0.80)
    p.add_argument("--allow-poly-t", action="store_true")
    p.add_argument("--format", choices=["json", "tsv"], default="tsv")
    p = add("screen-guide", "Composition checks on a spacer")
    p.add_argument("--spacer", required=True)
    p = add("off-targets", "Exhaustive off-target scan with MIT scoring")
    p.add_argument("--spacer", required=True)
    _add_sequence_inputs(p)
    p.add_argument("--cas", default="SpCas9")
    p.add_argument("--max-mismatches", type=int, default=4)
    p.add_argument("--format", choices=["json", "tsv"], default="json")
    p = add("microhomology", "Microhomology-mediated deletion patterns")
    _add_sequence_inputs(p)
    p.add_argument("--cut-site", type=int, required=True)
    p.add_argument("--min-length", type=int, default=2)
    p.add_argument("--max-length", type=int, default=20)
    p.add_argument("--max-deletion", type=int, default=60)
    p.add_argument("--top", type=int, default=10, help="patterns to report")
    p = add("hdr-template", "Design a homology-directed repair donor")
    _add_sequence_inputs(p)
    p.add_argument("--cut-site", type=int, required=True)
    p.add_argument("--edit", default="", help="sequence to insert")
    p.add_argument("--replace-length", type=int, default=0)
    p.add_argument("--arm-length", type=int, default=60)
    p = add("base-edit-window", "Editable and bystander bases for a base editor")
    p.add_argument("--protospacer", required=True)
    p.add_argument("--editor", default="BE4max")

    # Variant interpretation
    p = add("consequence", "Coding consequence of a variant")
    _add_sequence_inputs(p)
    p.add_argument("--position", type=int, required=True, help="1-based CDS position")
    p.add_argument("--ref", required=True)
    p.add_argument("--alt", default="")
    p = add("missense-cost", "Physicochemical cost of a substitution")
    p.add_argument("--from", dest="from_aa", required=True)
    p.add_argument("--to", dest="to_aa", required=True)
    p = add("splice-delta", "Change in splice-site strength from a PWM")
    p.add_argument("--training", required=True,
                   help="FASTA of aligned, equal-length splice site sequences")
    p.add_argument("--reference-window", required=True)
    p.add_argument("--alternative-window", required=True)
    p = add("synonymous-context", "Codon usage and GC context of a silent variant")
    _add_sequence_inputs(p)
    p.add_argument("--position", type=int, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--alt", required=True)
    p.add_argument("--reference-cds", help="FASTA of host genes, for codon weights")

    return parser


def _read_alignments(path: str) -> list[tuple[str, str]]:
    frame = pd.read_csv(path, sep=None, engine="python")
    columns = {c.lower(): c for c in frame.columns}
    ref_col = columns.get("reference") or columns.get("ref") or frame.columns[0]
    read_col = columns.get("read") or columns.get("observed") or frame.columns[1]
    return list(zip(frame[ref_col].astype(str), frame[read_col].astype(str)))


def _codon_weights_from(path: str) -> dict[str, float]:
    counts: dict[str, int] = {}
    for _name, seq in lorg_io.iter_fasta(path):
        trimmed = seq[: len(seq) - len(seq) % 3]
        for codon, count in sequence.codon_counts(trimmed).items():
            counts[codon] = counts.get(codon, 0) + count
    return sequence.relative_adaptiveness(counts)


def _reference_counts_from(path: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _name, seq in lorg_io.iter_fasta(path):
        trimmed = seq[: len(seq) - len(seq) % 3]
        for codon, count in sequence.codon_counts(trimmed).items():
            counts[codon] = counts.get(codon, 0) + count
    if not counts:
        raise SystemExit(f"no codons read from {path}")
    return counts


def run(args) -> None:  # noqa: C901 - a flat dispatch table reads better here
    tool = args.tool

    if tool == "gc":
        seq = _sequence_from(args)
        _emit({"gc": sequence.gc_content(seq), "length": len(sequence.clean_sequence(seq))})
    elif tool == "gc-windows":
        rows = sequence.gc_windows(_sequence_from(args), args.window, args.step)
        table = pd.DataFrame(rows, columns=["start", "end", "gc"])
        _emit(table if args.format == "tsv" else table.to_dict(orient="records"),
              args.format)
    elif tool == "gc-skew":
        _emit({"gc_skew": sequence.gc_skew(_sequence_from(args))})
    elif tool == "revcomp":
        print(sequence.reverse_complement(_sequence_from(args)))
    elif tool == "translate":
        print(sequence.translate(_sequence_from(args), to_stop=args.to_stop))
    elif tool == "orfs":
        orfs = sequence.find_orfs(
            _sequence_from(args),
            min_protein_length=args.min_protein_length,
            both_strands=not args.forward_only,
        )
        _emit(orfs, args.format)
    elif tool == "codon-usage":
        counts = sequence.codon_counts(_sequence_from(args))
        _emit({
            "counts": counts,
            "relative_adaptiveness": sequence.relative_adaptiveness(counts),
        })
    elif tool == "optimise-codons":
        _emit(sequence.optimise_codons(
            _sequence_from(args),
            _reference_counts_from(args.reference_cds),
            tuple(args.avoid),
        ))
    elif tool == "assembly-stats":
        _emit(assembly.assembly_statistics(lorg_io.read_fasta(args.fasta)))
    elif tool == "gaps":
        rows = []
        for name, seq in lorg_io.iter_fasta(args.fasta):
            for start, end in assembly.find_gaps(seq, args.min_length):
                rows.append({"sequence": name, "start": start, "end": end,
                             "length": end - start})
        table = pd.DataFrame(rows, columns=["sequence", "start", "end", "length"])
        _emit(table if args.format == "tsv" else rows, args.format)
    elif tool == "diversity":
        _emit(popgen.diversity(_genotypes_from(args), sites=args.sites))
    elif tool == "fst":
        genotypes = _genotypes_from(args)
        mapping = lorg_io.read_populations(args.populations)
        missing = [s for s in genotypes.columns if str(s) not in mapping]
        if missing:
            raise SystemExit(
                f"no population given for: {', '.join(str(m) for m in missing[:5])}"
            )
        labels = [mapping[str(s)] for s in genotypes.columns]
        if args.method == "hudson":
            result = popgen.hudson_fst(genotypes, labels)
        else:
            result = popgen.weir_cockerham_fst(genotypes, labels)
            if not args.per_variant:
                result.pop("per_variant_fst", None)
        _emit(result)
    elif tool == "kinship":
        matrix = popgen.king_kinship(_genotypes_from(args))
        if args.pairs:
            rows = []
            names = list(matrix.columns)
            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    value = float(matrix.loc[a, b])
                    rows.append({"sample_1": a, "sample_2": b, "kinship": value,
                                 "relationship": popgen.classify_relationship(value)})
            table = pd.DataFrame(rows).sort_values("kinship", ascending=False)
            _emit(table.set_index("sample_1") if args.format == "tsv" else rows,
                  args.format)
        else:
            _emit(matrix, args.format)
    elif tool == "roh":
        genotypes = _genotypes_from(args)
        positions = [int(v) for v in _numbers_from(args.positions)]
        runs = popgen.runs_of_homozygosity(
            genotypes, positions, window=args.window,
            max_heterozygous=args.max_heterozygous, max_missing=args.max_missing,
            min_length=args.min_length,
        )
        if args.format == "tsv":
            rows = [dataclasses.asdict(r) | {"length": r.length} for r in runs]
            _emit(pd.DataFrame(rows), "tsv")
        else:
            payload: dict = {
                "n_runs": len(runs),
                "runs": [dataclasses.asdict(r) | {"length": r.length} for r in runs],
            }
            if args.genome_length:
                payload["f_roh"] = popgen.f_roh(runs, args.genome_length)
            _emit(payload)
    elif tool == "ne-ld":
        _emit(popgen.ne_from_ld(_genotypes_from(args), max_pairs=args.max_pairs))
    elif tool == "hwe":
        if args.counts:
            hom_ref, het, hom_alt = args.counts
            _emit({
                "hom_ref": hom_ref, "het": het, "hom_alt": hom_alt,
                "hwe_p": popgen.hwe_exact_test(hom_ref, het, hom_alt),
            })
        else:
            table = popgen.hwe_table(_genotypes_from(args))
            _emit(table.set_index("variant") if args.format == "tsv"
                  else table.to_dict(orient="records"), args.format)
    elif tool == "damage-profile":
        _emit(ancient.damage_profile(_read_alignments(args.alignments),
                                     n_terminal=args.n_terminal))
    elif tool == "damage-decay":
        _emit(ancient.fit_damage_decay(_numbers_from(args.rates),
                                       background=args.background))
    elif tool == "fragment-stats":
        _emit(ancient.fragment_statistics(_numbers_from(args.lengths)))
    elif tool == "contamination":
        frame = pd.read_csv(args.counts, sep=None, engine="python")
        _emit(ancient.estimate_contamination(frame.iloc[:, 0], frame.iloc[:, 1]))
    elif tool == "authenticate":
        _emit(ancient.authenticity_score(
            args.five_prime_ct, args.decay_lambda,
            args.median_fragment_length, args.contamination,
        ))
    elif tool == "simulate-damage":
        alignments, lengths = ancient.simulate_damage(
            _sequence_from(args), n_fragments=args.n_fragments,
            mean_length=args.mean_length, deamination_rate=args.deamination_rate,
            decay_lambda=args.decay_lambda, random_state=args.seed,
        )
        if args.out:
            pd.DataFrame(alignments, columns=["reference", "read"]).to_csv(
                args.out, sep="\t", index=False
            )
        _emit({
            "n_fragments": len(alignments),
            "written_to": args.out,
            "fragment_statistics": ancient.fragment_statistics(lengths),
            "damage_profile": ancient.damage_profile(alignments),
        })
    elif tool == "cas-variants":
        _emit(crispr.list_cas_variants())
    elif tool == "find-guides":
        guides = crispr.find_guides(
            _sequence_from(args), cas=args.cas,
            gc_range=(args.min_gc, args.max_gc),
            forbid_poly_t=not args.allow_poly_t,
        )
        _emit(guides, args.format)
    elif tool == "screen-guide":
        _emit(crispr.screen_guide(args.spacer))
    elif tool == "off-targets":
        result = crispr.find_off_targets(
            args.spacer, _sequence_from(args), cas=args.cas,
            max_mismatches=args.max_mismatches,
        )
        if args.format == "tsv":
            _emit(result["sites"], "tsv")
        else:
            _emit(result)
    elif tool == "microhomology":
        result = crispr.microhomology_deletions(
            _sequence_from(args), args.cut_site, min_length=args.min_length,
            max_length=args.max_length, max_deletion=args.max_deletion,
        )
        result["patterns"] = result["patterns"][: args.top]
        _emit(result)
    elif tool == "hdr-template":
        _emit(crispr.design_hdr_template(
            _sequence_from(args), args.cut_site, edit=args.edit,
            replace_length=args.replace_length, arm_length=args.arm_length,
        ))
    elif tool == "base-edit-window":
        _emit(crispr.base_edit_window(args.protospacer, editor=args.editor))
    elif tool == "consequence":
        _emit(variants.cds_consequence(
            _sequence_from(args), args.position, args.ref, args.alt
        ))
    elif tool == "missense-cost":
        _emit(variants.missense_cost(args.from_aa, args.to_aa))
    elif tool == "splice-delta":
        training = list(lorg_io.read_fasta(args.training).values())
        pwm = variants.build_pwm(training)
        _emit(variants.splice_site_delta(
            args.reference_window, args.alternative_window, pwm
        ))
    elif tool == "synonymous-context":
        weights = _codon_weights_from(args.reference_cds) if args.reference_cds else None
        _emit(variants.synonymous_context(
            _sequence_from(args), args.position, args.ref, args.alt, weights
        ))
    else:  # pragma: no cover - argparse rejects unknown tools first
        raise SystemExit(f"unknown tool: {tool}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "tool", None):
        parser.print_help()
        return 1
    try:
        run(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"lorg {args.tool}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
