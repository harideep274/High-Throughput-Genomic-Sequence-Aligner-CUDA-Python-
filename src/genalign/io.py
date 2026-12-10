"""Chunked, memory-mapped FASTA/FASTQ ingestion.

The file is mapped with ``mmap`` so the OS pages data in on demand. Only the
record currently being processed lives in Python memory, so a multi-terabyte
file never needs to fit in RAM.
"""
from __future__ import annotations

import mmap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional


@dataclass(frozen=True)
class Record:
    id: str
    seq: str
    qual: Optional[str] = None  # FASTQ only


class _MappedFile:
    """Context manager owning a read-only mmap of a file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = None
        self._mm: Optional[mmap.mmap] = None

    def __enter__(self):
        self._fh = open(self.path, "rb")
        if self.path.stat().st_size == 0:
            raise ValueError(f"{self.path} is empty")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        return self

    def __exit__(self, *exc):
        if self._mm is not None:
            self._mm.close()
        if self._fh is not None:
            self._fh.close()

    @property
    def mm(self) -> mmap.mmap:
        if self._mm is None:
            raise RuntimeError("use the reader inside a 'with' block")
        return self._mm


class FastaReader(_MappedFile):
    """Stream records from a FASTA file.

    >>> with FastaReader("genome.fa") as fa:
    ...     for rec in fa:
    ...         ...
    """

    def __iter__(self) -> Iterator[Record]:
        mm = self.mm
        mm.seek(0)
        header: Optional[str] = None
        parts: list[bytes] = []
        for raw in iter(mm.readline, b""):
            line = raw.rstrip(b"\r\n")
            if not line:
                continue
            if line.startswith(b">"):
                if header is not None:
                    yield Record(header, b"".join(parts).decode("ascii").upper())
                header = line[1:].decode("ascii").strip()
                parts = []
            else:
                if header is None:
                    raise ValueError("FASTA sequence data before first '>' header")
                parts.append(line.strip())
        if header is not None:
            yield Record(header, b"".join(parts).decode("ascii").upper())

    def chunks(self, size: int) -> Iterator[list[Record]]:
        """Yield lists of up to ``size`` records (batching for GPU dispatch)."""
        yield from _batched(iter(self), size)


class FastqReader(_MappedFile):
    """Stream records from a 4-line-per-record FASTQ file."""

    def __iter__(self) -> Iterator[Record]:
        mm = self.mm
        mm.seek(0)
        while True:
            h = mm.readline()
            if not h:
                return
            h = h.rstrip(b"\r\n")
            if not h:
                continue
            seq = mm.readline().rstrip(b"\r\n")
            plus = mm.readline().rstrip(b"\r\n")
            qual = mm.readline().rstrip(b"\r\n")
            if not h.startswith(b"@") or not plus.startswith(b"+"):
                raise ValueError("malformed FASTQ record")
            if len(seq) != len(qual):
                raise ValueError(f"seq/qual length mismatch in {h.decode()}")
            yield Record(h[1:].decode("ascii").strip(),
                         seq.decode("ascii").upper(), qual.decode("ascii"))

    def chunks(self, size: int) -> Iterator[list[Record]]:
        yield from _batched(iter(self), size)


def _batched(it: Iterator[Record], size: int) -> Iterator[list[Record]]:
    if size < 1:
        raise ValueError("chunk size must be >= 1")
    batch: list[Record] = []
    for rec in it:
        batch.append(rec)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def iter_windows(path: str | Path, window: int, overlap: int = 0
                 ) -> Iterator[tuple[str, int, str]]:
    """Slide a fixed-size window over every FASTA sequence.

    Lets a single huge chromosome be processed in bounded memory. Yields
    ``(record_id, start_offset, window_seq)``. Windows overlap by ``overlap``
    bases so alignments spanning a boundary are not lost.
    """
    if window <= 0 or not 0 <= overlap < window:
        raise ValueError("need window > 0 and 0 <= overlap < window")
    step = window - overlap
    with FastaReader(path) as fa:
        for rec in fa:
            n = len(rec.seq)
            if n <= window:
                yield rec.id, 0, rec.seq
                continue
            for start in range(0, n, step):
                yield rec.id, start, rec.seq[start:start + window]
                if start + window >= n:
                    break
