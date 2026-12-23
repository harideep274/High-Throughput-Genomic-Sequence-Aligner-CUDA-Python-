"""genalign: high-throughput genomic sequence aligner."""
from .io import FastaReader, FastqReader, iter_windows, Record
from .pairing import paired_fasta_batches, paired_fastq_batches, mean_phred33
from .smith_waterman import smith_waterman, sw_score, Scoring, Alignment

__all__ = [
    "FastaReader", "FastqReader", "iter_windows", "Record",
    "paired_fasta_batches", "paired_fastq_batches", "mean_phred33",
    "smith_waterman", "sw_score", "Scoring", "Alignment",
]
__version__ = "0.1.0"
