"""Helpers for streaming paired records from two FASTA files."""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Iterator

from .io import FastaReader, Record


def paired_fasta_batches(
    reference_path: str | Path,
    query_path: str | Path,
    batch_size: int,
) -> Iterator[list[tuple[Record, Record]]]:
    """Yield same-position FASTA record pairs in bounded batches.

    Raise a useful error at the first position where the files contain a
    different number of records. Empty sequences are valid records.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    sentinel = object()
    position = 0
    with FastaReader(reference_path) as refs, FastaReader(query_path) as queries:
        paired = itertools.zip_longest(iter(refs), iter(queries), fillvalue=sentinel)
        while True:
            batch = list(itertools.islice(paired, batch_size))
            if not batch:
                return
            for offset, (ref, query) in enumerate(batch, start=1):
                if ref is sentinel:
                    raise ValueError(
                        f"{query_path}: extra FASTA record at position {position + offset}; "
                        f"record counts differ from {reference_path}"
                    )
                if query is sentinel:
                    raise ValueError(
                        f"{reference_path}: extra FASTA record at position {position + offset}; "
                        f"record counts differ from {query_path}"
                    )
            position += len(batch)
            yield batch
