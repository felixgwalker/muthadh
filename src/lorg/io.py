"""Readers and writers for the plain-text formats the tools accept.

Only FASTA, a tab- or comma-separated genotype table, and a minimal VCF
reader are handled here. Nothing in the package needs a binary format, which
keeps the dependency list to numpy and pandas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


def read_fasta(path: str | Path) -> dict[str, str]:
    """Read a FASTA file into an ordered ``{identifier: sequence}`` mapping.

    The identifier is the first whitespace-delimited token of the header.
    Duplicate identifiers raise ``ValueError`` rather than silently
    overwriting an earlier record.
    """
    records: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records[name] = "".join(chunks).upper()
                name = line[1:].split()[0] if len(line) > 1 else ""
                if name in records:
                    raise ValueError(f"duplicate FASTA identifier: {name}")
                chunks = []
            elif line:
                chunks.append(line.strip())
    if name is not None:
        records[name] = "".join(chunks).upper()
    if not records:
        raise ValueError(f"no FASTA records found in {path}")
    return records


def iter_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Stream a FASTA file one record at a time, for large assemblies."""
    name: str | None = None
    chunks: list[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks).upper()
                name = line[1:].split()[0] if len(line) > 1 else ""
                chunks = []
            elif line:
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks).upper()


def write_fasta(path: str | Path, records: dict[str, str], wrap: int = 60) -> None:
    """Write records to FASTA, wrapping sequence lines at ``wrap`` characters."""
    if wrap <= 0:
        raise ValueError("wrap must be positive")
    with open(path, "w", encoding="utf-8") as handle:
        for name, seq in records.items():
            handle.write(f">{name}\n")
            for i in range(0, len(seq), wrap):
                handle.write(seq[i : i + wrap] + "\n")


def read_genotypes(path: str | Path) -> pd.DataFrame:
    """Read a genotype table into a DataFrame of allele dosages.

    The expected layout is one row per variant and one column per sample,
    with an optional leading ``variant`` column of identifiers. Genotypes are
    allele dosages counted against the alternative allele: 0, 1, or 2, with
    ``-1``, ``NA``, or an empty cell meaning missing. Separator is sniffed
    between tab and comma.
    """
    text = Path(path).read_text(encoding="utf-8")
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    frame = pd.read_csv(path, sep=sep)
    first = frame.columns[0]
    if frame[first].dtype == object or first.lower() in {"variant", "id", "snp"}:
        frame = frame.set_index(first)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    values = np.array(frame.to_numpy(dtype=float), copy=True)
    values[values < 0] = np.nan
    bad = np.unique(values[~np.isnan(values)])
    if bad.size and not set(bad.tolist()) <= {0.0, 1.0, 2.0}:
        raise ValueError("genotypes must be allele dosages of 0, 1, or 2")
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def read_vcf_dosages(path: str | Path) -> pd.DataFrame:
    """Read a diploid VCF into allele dosages, one row per variant.

    This is a deliberately small reader: it takes the GT field of each sample
    column, counts alternative alleles, and ignores everything else. Phasing
    is accepted and ignored. Multi-allelic records are skipped, since a
    dosage of 0 to 2 cannot represent them.
    """
    rows: list[list[float]] = []
    ids: list[str] = []
    samples: list[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("##"):
                continue
            fields = line.rstrip("\n").split("\t")
            if line.startswith("#CHROM"):
                samples = fields[9:]
                continue
            if not samples:
                raise ValueError("VCF has no #CHROM header line")
            if "," in fields[4]:
                continue
            gt_index = fields[8].split(":").index("GT")
            dosages: list[float] = []
            for call in fields[9:]:
                gt = call.split(":")[gt_index].replace("|", "/")
                alleles = [a for a in gt.split("/") if a != "."]
                if len(alleles) < 2:
                    dosages.append(np.nan)
                else:
                    dosages.append(float(sum(int(a) > 0 for a in alleles)))
            rows.append(dosages)
            name = fields[2] if fields[2] not in {".", ""} else f"{fields[0]}:{fields[1]}"
            ids.append(name)
    if not rows:
        raise ValueError(f"no usable variants in {path}")
    return pd.DataFrame(rows, index=ids, columns=samples)


def read_populations(path: str | Path) -> dict[str, str]:
    """Read a two-column sample-to-population map (sample, population)."""
    frame = pd.read_csv(path, sep=None, engine="python", header=None,
                        names=["sample", "population"], comment="#")
    if frame.empty:
        raise ValueError(f"no sample assignments in {path}")
    return dict(zip(frame["sample"].astype(str), frame["population"].astype(str)))
