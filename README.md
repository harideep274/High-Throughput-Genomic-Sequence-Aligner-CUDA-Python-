# genalign - High-Throughput Genomic Sequence Aligner (CUDA/Python)

Zaalima Development internship, Project 2. Status: **Week 1 complete**.

## Week 1 scope
- Chunked, memory-mapped FASTA/FASTQ ingestion (`genalign.io`)
- Pure-Python Smith-Waterman baseline = accuracy benchmark (`genalign.smith_waterman`)
- Branch/commit rules separating Python from C/CUDA kernels (`docs/BRANCHING.md`)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python scripts/demo.py
```

Before using the CUDA scoring branch, check whether this machine has the
optional dependencies and a visible CUDA device:

```bash
python scripts/check_cuda.py
```

The checker exits with status `0` when CUDA is ready and `1` when a dependency,
device, or driver is missing. On a CUDA-enabled machine, install the optional
dependencies first with `pip install -e ".[gpu]"`.

## Usage
```python
from genalign import FastaReader, smith_waterman
with FastaReader("data/genome.fa") as fa:
    for rec in fa:          # one record in RAM at a time
        ...
print(smith_waterman("TGTTACGG", "GGTTGACTA").score)
```

## Roadmap
- Week 2: Numba `@cuda.jit` kernels, memory pooling, parity tests vs baseline
- Week 3: threaded I/O overlap, Cython BWT pre-filter, Rich dashboard
- Week 4: benchmarks vs Bowtie2/BWA, VCF output, final report
