"""Helpers for streaming paired records from two FASTA files."""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Iterator

from .io import FastaReader, FastqReader, Record


def _paired_record_batches(
    reference_path: str | Path,
    query_path: str | Path,
    batch_size: int,
    reader_type: type[FastaReader] | type[FastqReader],
    record_format: str,
) -> Iterator[list[tuple[Record, Record]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    sentinel = object()
    position = 0
    with reader_type(reference_path) as refs, reader_type(query_path) as queries:
        paired = itertools.zip_longest(iter(refs), iter(queries), fillvalue=sentinel)
        while True:
            batch = list(itertools.islice(paired, batch_size))
            if not batch:
                return
            for offset, (ref, query) in enumerate(batch, start=1):
                if ref is sentinel:
                    raise ValueError(
                        f"{query_path}: extra {record_format} record at position {position + offset}; "
                        f"record counts differ from {reference_path}"
                    )
                if query is sentinel:
                    raise ValueError(
                        f"{reference_path}: extra {record_format} record at position {position + offset}; "
                        f"record counts differ from {query_path}"
                    )
            position += len(batch)
            yield batch


def paired_fasta_batches(
    reference_path: str | Path,
    query_path: str | Path,
    batch_size: int,
) -> Iterator[list[tuple[Record, Record]]]:
    """Yield same-position FASTA record pairs in bounded batches.

    Raise a useful error at the first position where the files contain a
    different number of records. Empty sequences are valid records.
    """
    yield from _paired_record_batches(reference_path, query_path, batch_size,
                                      FastaReader, "FASTA")


def mean_phred33(record: Record) -> float:
    """Return a read's mean Phred+33 quality score (empty qualities are 0)."""
    if record.qual is None:
        raise ValueError(f"record {record.id!r} has no FASTQ quality string")
    total = 0
    for char in record.qual:
        score = ord(char) - 33
        if score < 0 or score > 93:
            raise ValueError(f"record {record.id!r} has a quality character outside Phred+33 range")
        total += score
    return total / len(record.qual) if record.qual else 0.0


def paired_fastq_batches(
    reference_path: str | Path,
    query_path: str | Path,
    batch_size: int,
    *,
    min_mean_quality: float = 20.0,
) -> Iterator[tuple[list[tuple[Record, Record]], int]]:
    """Yield accepted read pairs and the number filtered from each batch.

    A pair is kept only when both mates' mean Phred+33 scores meet the
    threshold. Reads with an empty quality string have a mean score of zero.
    """
    if not math.isfinite(min_mean_quality) or not 0 <= min_mean_quality <= 93:
        raise ValueError("min_mean_quality must be between 0 and 93")
    for raw_batch in _paired_record_batches(
        reference_path, query_path, batch_size, FastqReader, "FASTQ"
    ):
        accepted = []
        filtered = 0
        for reference, query in raw_batch:
            reference_quality = mean_phred33(reference)
            query_quality = mean_phred33(query)
            if reference_quality >= min_mean_quality and query_quality >= min_mean_quality:
                accepted.append((reference, query))
            else:
                filtered += 1
        yield accepted, filtered
