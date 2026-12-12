"""Assembly statistics and gap analysis."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .sequence import validate_dna


@dataclass
class AssemblyStats:
    """Contiguity and composition of an assembly."""

    n_sequences: int
    total_length: int
    largest: int
    shortest: int
    mean_length: float
    median_length: float
    n50: int
    n90: int
    l50: int
    l90: int
    gc: float
    n_bases: int
    n_fraction: float
    n_gaps: int
    gap_bases: int

    def as_dict(self) -> dict:
        return asdict(self)


def nx_statistic(lengths, fraction: float = 0.5) -> tuple[int, int]:
    """N and L statistics at a given fraction of the assembly.

    Returns ``(nx, lx)``: the length of the sequence at which the cumulative
    length first reaches ``fraction`` of the total, and the number of
    sequences needed to get there. ``fraction=0.5`` gives N50 and L50.
    """
    values = sorted((int(v) for v in lengths), reverse=True)
    if not values:
        raise ValueError("no sequence lengths supplied")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    target = fraction * sum(values)
    running = 0
    for count, length in enumerate(values, start=1):
        running += length
        if running >= target:
            return length, count
    return values[-1], len(values)


def assembly_statistics(records: dict[str, str]) -> AssemblyStats:
    """Contiguity, GC, and gap statistics for a set of sequences.

    Gaps are runs of one or more N. ``gap_bases`` counts every N, while
    ``n_gaps`` counts the runs, so a single 10 kb gap and ten 1 kb gaps are
    told apart.
    """
    if not records:
        raise ValueError("no sequences supplied")
    lengths = []
    gc_count = 0
    acgt = 0
    n_count = 0
    gaps = 0
    for seq in records.values():
        clean = validate_dna(seq)
        lengths.append(len(clean))
        gc_count += clean.count("G") + clean.count("C")
        acgt += len(clean) - clean.count("N")
        n_count += clean.count("N")
        in_gap = False
        for base in clean:
            if base == "N":
                if not in_gap:
                    gaps += 1
                    in_gap = True
            else:
                in_gap = False
    total = int(sum(lengths))
    n50, l50 = nx_statistic(lengths, 0.5)
    n90, l90 = nx_statistic(lengths, 0.9)
    return AssemblyStats(
        n_sequences=len(lengths),
        total_length=total,
        largest=int(max(lengths)),
        shortest=int(min(lengths)),
        mean_length=float(np.mean(lengths)),
        median_length=float(np.median(lengths)),
        n50=n50,
        n90=n90,
        l50=l50,
        l90=l90,
        gc=gc_count / acgt if acgt else float("nan"),
        n_bases=n_count,
        n_fraction=n_count / total if total else float("nan"),
        n_gaps=gaps,
        gap_bases=n_count,
    )


def find_gaps(sequence: str, min_length: int = 1) -> list[tuple[int, int]]:
    """Locate runs of N as zero-based, half-open ``(start, end)`` intervals."""
    seq = validate_dna(sequence)
    gaps = []
    start = None
    for i, base in enumerate(seq):
        if base == "N":
            if start is None:
                start = i
        elif start is not None:
            if i - start >= min_length:
                gaps.append((start, i))
            start = None
    if start is not None and len(seq) - start >= min_length:
        gaps.append((start, len(seq)))
    return gaps
