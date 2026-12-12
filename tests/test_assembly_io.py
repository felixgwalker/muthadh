import numpy as np
import pandas as pd
import pytest

from lorg import assembly, io as lorg_io


def test_nx_statistic_known_case():
    lengths = [400, 300, 200, 100]  # 1000 bp in total
    assert assembly.nx_statistic(lengths, 0.5) == (300, 2)
    assert assembly.nx_statistic(lengths, 0.9) == (200, 3)
    assert assembly.nx_statistic(lengths, 1.0) == (100, 4)
    with pytest.raises(ValueError):
        assembly.nx_statistic([])
    with pytest.raises(ValueError):
        assembly.nx_statistic(lengths, 0)


def test_assembly_statistics():
    records = {
        "contig1": "A" * 400,
        "contig2": "G" * 300,
        "contig3": "C" * 100 + "N" * 50 + "C" * 50,
        "contig4": "T" * 100,
    }
    stats = assembly.assembly_statistics(records)
    assert stats.n_sequences == 4
    assert stats.total_length == 1000
    assert stats.n50 == 300
    assert stats.l50 == 2
    assert stats.largest == 400
    assert stats.shortest == 100
    assert stats.n_bases == 50
    assert stats.n_gaps == 1
    assert stats.n_fraction == pytest.approx(0.05)
    # GC over called bases only: 300 G and 150 C out of 950.
    assert stats.gc == pytest.approx(450 / 950)
    assert stats.as_dict()["n50"] == 300


def test_assembly_statistics_needs_records():
    with pytest.raises(ValueError):
        assembly.assembly_statistics({})


def test_find_gaps():
    assert assembly.find_gaps("AANNNAAN") == [(2, 5), (7, 8)]
    assert assembly.find_gaps("AANNNAAN", min_length=2) == [(2, 5)]
    assert assembly.find_gaps("ACGT") == []
    assert assembly.find_gaps("NNN") == [(0, 3)]


def test_fasta_round_trip(tmp_path):
    records = {"one": "ACGTACGTAC", "two": "GGGGCCCC"}
    path = tmp_path / "test.fasta"
    lorg_io.write_fasta(path, records, wrap=4)
    assert path.read_text().splitlines()[1] == "ACGT"
    assert lorg_io.read_fasta(path) == records
    assert list(lorg_io.iter_fasta(path)) == list(records.items())


def test_read_fasta_handles_descriptions_and_rejects_duplicates(tmp_path):
    path = tmp_path / "desc.fasta"
    path.write_text(">chr1 a contig description\nACGT\n>chr2\nTTTT\n")
    records = lorg_io.read_fasta(path)
    assert list(records) == ["chr1", "chr2"]

    duplicate = tmp_path / "dupe.fasta"
    duplicate.write_text(">chr1\nACGT\n>chr1\nTTTT\n")
    with pytest.raises(ValueError, match="duplicate"):
        lorg_io.read_fasta(duplicate)

    empty = tmp_path / "empty.fasta"
    empty.write_text("")
    with pytest.raises(ValueError, match="no FASTA records"):
        lorg_io.read_fasta(empty)


def test_read_genotypes_table(tmp_path):
    path = tmp_path / "genotypes.tsv"
    path.write_text("variant\ts1\ts2\ts3\nv1\t0\t1\t2\nv2\t2\tNA\t0\n")
    frame = lorg_io.read_genotypes(path)
    assert list(frame.columns) == ["s1", "s2", "s3"]
    assert list(frame.index) == ["v1", "v2"]
    assert frame.loc["v1", "s2"] == 1
    assert np.isnan(frame.loc["v2", "s2"])


def test_read_genotypes_rejects_bad_dosages(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("variant,s1\nv1,3\n")
    with pytest.raises(ValueError, match="allele dosages"):
        lorg_io.read_genotypes(path)


def test_read_vcf_dosages(tmp_path):
    path = tmp_path / "test.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\n"
        "1\t100\trs1\tA\tG\t.\t.\t.\tGT\t0/0\t0|1\n"
        "1\t200\t.\tC\tT\t.\t.\t.\tGT:DP\t1/1:30\t./.:0\n"
        "1\t300\t.\tC\tT,G\t.\t.\t.\tGT\t0/1\t0/1\n"
    )
    frame = lorg_io.read_vcf_dosages(path)
    # The multi-allelic record is skipped.
    assert list(frame.index) == ["rs1", "1:200"]
    assert list(frame.columns) == ["s1", "s2"]
    assert frame.loc["rs1", "s1"] == 0
    assert frame.loc["rs1", "s2"] == 1
    assert frame.loc["1:200", "s1"] == 2
    assert np.isnan(frame.loc["1:200", "s2"])


def test_read_vcf_needs_a_header(tmp_path):
    path = tmp_path / "noheader.vcf"
    path.write_text("1\t100\trs1\tA\tG\t.\t.\t.\tGT\t0/0\n")
    with pytest.raises(ValueError, match="#CHROM"):
        lorg_io.read_vcf_dosages(path)


def test_read_populations(tmp_path):
    path = tmp_path / "pops.tsv"
    path.write_text("# sample, population\ns1\tnorth\ns2\tsouth\n")
    assert lorg_io.read_populations(path) == {"s1": "north", "s2": "south"}


def test_read_genotypes_without_an_index_column(tmp_path):
    path = tmp_path / "plain.csv"
    path.write_text("s1,s2\n0,1\n2,2\n")
    frame = lorg_io.read_genotypes(path)
    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (2, 2)
