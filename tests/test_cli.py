import json

import pytest

from lorg import __version__
from lorg.cli import TOOL_GROUPS, build_parser, main


def run(args, capsys):
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_every_advertised_tool_is_a_real_subcommand():
    parser = build_parser()
    actions = [a for a in parser._actions if a.dest == "tool"]
    registered = set(actions[0].choices)
    advertised = {name for tools in TOOL_GROUPS.values() for name, _ in tools}
    assert advertised <= registered
    assert len(advertised) >= 20, "the package advertises more than twenty tools"


def test_no_tool_prints_help(capsys):
    code, out, _ = run([], capsys)
    assert code == 1
    assert "usage: lorg" in out


def test_version():
    with pytest.raises(SystemExit):
        main(["--version"])


def test_gc_tool(capsys):
    code, out, _ = run(["gc", "--sequence", "GGCCATAT"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload == {"gc": 0.5, "length": 8}


def test_gc_tool_without_input(capsys):
    with pytest.raises(SystemExit):
        main(["gc"])


def test_sequence_tools_from_a_fasta(tmp_path, capsys):
    fasta = tmp_path / "seq.fasta"
    fasta.write_text(">a\nATGGCCTAA\n>b\nGGGG\n")
    code, out, _ = run(["translate", "--fasta", str(fasta)], capsys)
    assert code == 0 and out.strip() == "MA*"
    code, out, _ = run(["gc", "--fasta", str(fasta), "--record", "b"], capsys)
    assert json.loads(out)["gc"] == 1.0
    with pytest.raises(SystemExit):
        main(["gc", "--fasta", str(fasta), "--record", "missing"])


def test_revcomp_and_gc_skew(capsys):
    code, out, _ = run(["revcomp", "--sequence", "ATGC"], capsys)
    assert out.strip() == "GCAT"
    code, out, _ = run(["gc-skew", "--sequence", "GGGC"], capsys)
    assert json.loads(out)["gc_skew"] == 0.5


def test_gc_windows_tsv(capsys):
    code, out, _ = run(
        ["gc-windows", "--sequence", "AAAAGGGG", "--window", "4", "--format", "tsv"],
        capsys,
    )
    lines = out.strip().splitlines()
    assert lines[0].split("\t")[-3:] == ["start", "end", "gc"]
    assert len(lines) == 3


def test_assembly_stats_tool(tmp_path, capsys):
    fasta = tmp_path / "asm.fasta"
    fasta.write_text(">c1\n" + "A" * 400 + "\n>c2\n" + "G" * 300 + "\n>c3\n" + "T" * 300 + "\n")
    code, out, _ = run(["assembly-stats", "--fasta", str(fasta)], capsys)
    payload = json.loads(out)
    assert payload["total_length"] == 1000
    assert payload["n50"] == 300


def test_gaps_tool(tmp_path, capsys):
    fasta = tmp_path / "gappy.fasta"
    fasta.write_text(">c1\nAANNNAA\n")
    code, out, _ = run(["gaps", "--fasta", str(fasta), "--format", "json"], capsys)
    assert json.loads(out) == [{"sequence": "c1", "start": 2, "end": 5, "length": 3}]


def test_population_genetics_tools(tmp_path, capsys):
    genotypes = tmp_path / "g.tsv"
    genotypes.write_text(
        "variant\ts1\ts2\ts3\ts4\n"
        + "".join(f"v{i}\t0\t0\t2\t2\n" for i in range(1, 11))
    )
    pops = tmp_path / "pops.tsv"
    pops.write_text("s1\tA\ns2\tA\ns3\tB\ns4\tB\n")

    code, out, _ = run(["fst", "--genotypes", str(genotypes),
                        "--populations", str(pops)], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["fst"] == pytest.approx(1.0)
    assert "per_variant_fst" not in payload

    code, out, _ = run(["fst", "--genotypes", str(genotypes),
                        "--populations", str(pops), "--method", "hudson"], capsys)
    assert json.loads(out)["fst"] == pytest.approx(1.0)

    code, out, _ = run(["diversity", "--genotypes", str(genotypes)], capsys)
    assert json.loads(out)["n_segregating"] == 10

    code, out, _ = run(["kinship", "--genotypes", str(genotypes),
                        "--pairs", "--format", "json"], capsys)
    pairs = json.loads(out)
    assert {p["sample_1"] for p in pairs} | {p["sample_2"] for p in pairs} == {
        "s1", "s2", "s3", "s4"
    }

    code, out, err = run(["hwe", "--counts", "25", "50", "25"], capsys)
    assert json.loads(out)["hwe_p"] > 0.9


def test_fst_reports_a_missing_population(tmp_path, capsys):
    genotypes = tmp_path / "g.tsv"
    genotypes.write_text("variant\ts1\ts2\nv1\t0\t2\n")
    pops = tmp_path / "pops.tsv"
    pops.write_text("s1\tA\n")
    with pytest.raises(SystemExit):
        main(["fst", "--genotypes", str(genotypes), "--populations", str(pops)])


def test_roh_tool(tmp_path, capsys):
    n = 120
    genotypes = tmp_path / "g.tsv"
    genotypes.write_text(
        "variant\tinbred\toutbred\n"
        + "".join(f"v{i}\t0\t1\n" for i in range(n))
    )
    positions = tmp_path / "pos.txt"
    positions.write_text("\n".join(str(i * 10_000) for i in range(n)))
    code, out, _ = run(["roh", "--genotypes", str(genotypes),
                        "--positions", str(positions), "--window", "50",
                        "--min-length", "100000", "--genome-length", "2000000"],
                       capsys)
    payload = json.loads(out)
    assert payload["n_runs"] == 1
    assert payload["runs"][0]["sample"] == "inbred"
    assert "inbred" in payload["f_roh"]


def test_crispr_tools(capsys):
    spacer = "ACGTACGTACGTACGTACGT"
    target = "TTTT" + spacer + "AGG" + "TTTT"

    code, out, _ = run(["cas-variants"], capsys)
    assert "SpCas9" in json.loads(out)

    code, out, _ = run(["find-guides", "--sequence", target, "--format", "json"],
                       capsys)
    guides = json.loads(out)
    assert any(g["spacer"] == spacer for g in guides)

    code, out, _ = run(["screen-guide", "--spacer", spacer], capsys)
    assert json.loads(out)["passes"] is True

    code, out, _ = run(["off-targets", "--spacer", spacer, "--sequence", target],
                       capsys)
    payload = json.loads(out)
    assert payload["n_perfect_matches"] == 1
    assert payload["specificity_score"] == pytest.approx(100.0)

    code, out, _ = run(["base-edit-window", "--protospacer", "AACCAACCAACCAACCAACC"],
                       capsys)
    assert json.loads(out)["target_positions"] == [4, 7, 8]

    code, out, _ = run(["hdr-template", "--sequence", "ACGT" * 50,
                        "--cut-site", "100", "--edit", "GGG",
                        "--arm-length", "40"], capsys)
    assert json.loads(out)["net_length_change"] == 3

    code, out, _ = run(["microhomology", "--sequence", "AAAACCGGAATTCCGGAAAAAA",
                        "--cut-site", "12", "--min-length", "4", "--top", "3"],
                       capsys)
    payload = json.loads(out)
    assert payload["n_patterns"] >= 1
    assert len(payload["patterns"]) <= 3


def test_variant_tools(tmp_path, capsys):
    cds = "ATGGCTAAATGGTCTTAA"
    code, out, _ = run(["consequence", "--sequence", cds, "--position", "5",
                        "--ref", "C", "--alt", "A"], capsys)
    assert json.loads(out)["consequence"] == "missense_variant"

    code, out, _ = run(["missense-cost", "--from", "G", "--to", "W"], capsys)
    assert json.loads(out)["grantham_distance"] == pytest.approx(184, abs=1.5)

    training = tmp_path / "donors.fasta"
    training.write_text("".join(f">d{i}\nAAGTCC\n" for i in range(10)))
    code, out, _ = run(["splice-delta", "--training", str(training),
                        "--reference-window", "AAGTCC",
                        "--alternative-window", "AAATCC"], capsys)
    assert json.loads(out)["delta"] < 0

    reference = tmp_path / "host.fasta"
    reference.write_text(">h1\n" + "GCC" * 20 + "AAG" * 20 + "\n")
    code, out, _ = run(["synonymous-context", "--sequence", cds, "--position", "6",
                        "--ref", "T", "--alt", "C",
                        "--reference-cds", str(reference)], capsys)
    payload = json.loads(out)
    assert payload["codon_change"] == "GCT>GCC"
    assert payload["weight_after"] == pytest.approx(1.0)


def test_optimise_codons_tool(tmp_path, capsys):
    reference = tmp_path / "host.fasta"
    reference.write_text(">h1\n" + "GCC" * 20 + "AAG" * 20 + "\n")
    code, out, _ = run(["optimise-codons", "--sequence", "ATGGCTAAATAA",
                        "--reference-cds", str(reference)], capsys)
    payload = json.loads(out)
    assert payload["sequence"] == "ATGGCCAAGTAA"
    assert payload["cai_after"] >= payload["cai_before"]


def test_ancient_dna_tools(tmp_path, capsys):
    alignments = tmp_path / "aln.tsv"
    alignments.write_text("reference\tread\nCAAAG\tTAAAA\nCAAAG\tCAAAG\n")
    code, out, _ = run(["damage-profile", "--alignments", str(alignments),
                        "--n-terminal", "5"], capsys)
    payload = json.loads(out)
    assert payload["five_prime_ct"][0] == pytest.approx(0.5)

    rates = ",".join(str(0.25 * 2.718281828 ** (-0.3 * i) + 0.01) for i in range(15))
    code, out, _ = run(["damage-decay", "--rates", rates, "--background", "0.01"],
                       capsys)
    assert json.loads(out)["lambda"] == pytest.approx(0.3, rel=1e-3)

    lengths = tmp_path / "lengths.txt"
    lengths.write_text("\n".join(["30"] * 10 + ["60"] * 5 + ["200"] * 5))
    code, out, _ = run(["fragment-stats", "--lengths", str(lengths)], capsys)
    assert json.loads(out)["mode"] == 30

    counts = tmp_path / "counts.tsv"
    counts.write_text("consensus\tnon_consensus\n98\t2\n98\t2\n")
    code, out, _ = run(["contamination", "--counts", str(counts)], capsys)
    assert json.loads(out)["contamination"] == pytest.approx(0.02)

    code, out, _ = run(["authenticate", "--five-prime-ct", "0.18",
                        "--decay-lambda", "0.28",
                        "--median-fragment-length", "55",
                        "--contamination", "0.01"], capsys)
    assert json.loads(out)["score"] > 0.8


def test_simulate_damage_writes_a_file(tmp_path, capsys):
    out_path = tmp_path / "sim.tsv"
    sequence = "ACGTTGCA" * 50
    code, out, _ = run(["simulate-damage", "--sequence", sequence,
                        "--n-fragments", "50", "--mean-length", "60",
                        "--out", str(out_path)], capsys)
    payload = json.loads(out)
    assert payload["n_fragments"] == 50
    assert out_path.exists()
    assert out_path.read_text().splitlines()[0] == "reference\tread"


def test_errors_are_reported_without_a_traceback(capsys):
    code, _, err = run(["gc", "--sequence", "ACGTX"], capsys)
    assert code == 2
    assert "unexpected bases" in err


def test_version_string_matches_the_package():
    assert __version__.count(".") == 2
