"""genalign: high-throughput genomic sequence aligner."""
from .io import FastaReader, FastqReader, iter_windows, Record
from .smith_waterman import smith_waterman, sw_score, Scoring, Alignment

__all__ = [
    "FastaReader", "FastqReader", "iter_windows", "Record",
    "smith_waterman", "sw_score", "Scoring", "Alignment",
]
__version__ = "0.1.0"
