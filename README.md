# genalign - High-Throughput Genomic Sequence Aligner (CUDA/Python)

Zaalima Development internship, Project 2. Status: **Weeks 1–2 implemented**.

## Week 1 scope
- Chunked, memory-mapped FASTA/FASTQ ingestion (`genalign.io`)
- Pure-Python Smith-Waterman baseline = accuracy benchmark (`genalign.smith_waterman`)
- Branch/commit rules separating Python from C/CUDA kernels (`docs/BRANCHING.md`)

## Week 2 scope
- CUDA score-only Smith-Waterman kernel for batches of paired sequences
- Reusable host and device buffers that grow to fit larger batches
- Optional parity checks against the CPU score baseline (`tests/test_cuda.py`)

## Quick start
From the project folder in VS Code, you can run a small CPU demo immediately
with Python 3.11 or newer; it does not require a CUDA GPU or package install:

```bash
python scripts/demo_cpu.py
```

To run the CPU aligner on two FASTA files paired by record order:

```bash
python scripts/demo_cpu.py --reference data/reference.fa --query data/reads.fa
```

The CPU baseline is meant for small examples and short reads. The CUDA commands
below are for GPU-enabled machines.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

For a CUDA-enabled machine, install the optional GPU dependency and run the
paired-record demo. Records are paired by their order in the two FASTA files;
use short reads or windows that fit in GPU memory.

```bash
pip install -e ".[gpu]"
python scripts/demo_cuda.py data/reference.fa data/reads.fa --batch-size 64
```

The demo writes a CSV table of record IDs and local-alignment scores to stdout,
and reports total throughput to stderr. Week 2 CUDA checks need a working
Numba-compatible GPU and driver. CPU-only input checks can run without a GPU.

For paired FASTQ files, add the format and quality threshold options. A pair is
kept only when both reads have a mean Phred+33 score at or above the threshold.

```bash
python scripts/demo_cuda.py data/reads_1.fastq data/reads_2.fastq \
  --input-format fastq --min-mean-quality 20
```

Use `--check-inputs` to stream the FASTQ pairs and count accepted/filtered
records without initializing CUDA.

To compare throughput across batch sizes, run the benchmark after installing
the GPU extra:

```bash
python scripts/benchmark_cuda.py data/reference.fa data/reads.fa \
  --batch-sizes 16,64,128 --warmup-batches 2 --repeats 5 > data/benchmark.csv
```

The benchmark warms each batch size before timing repeated full-file passes.
Its CSV reports total pairs per second, including FASTA reading, host/device
transfers, and kernel execution. Use the same files and machine when comparing
batch sizes.

The Python API also streams paired FASTQ records and filters at pair level.
Both mates must meet the mean Phred+33 threshold for the pair to pass:

```python
from genalign import paired_fastq_batches

with open("accepted-counts.txt", "w", encoding="utf-8") as report:
    for accepted, filtered in paired_fastq_batches(
        "data/reads_1.fastq", "data/reads_2.fastq", 128, min_mean_quality=20
    ):
        report.write(f"accepted={len(accepted)}, filtered={filtered}\n")
```

## Usage
```python
from genalign import FastaReader, smith_waterman
with FastaReader("data/genome.fa") as fa:
    for rec in fa:          # one record in RAM at a time
        ...
print(smith_waterman("TGTTACGG", "GGTTGACTA").score)
```

## Roadmap
- Week 3: threaded I/O overlap, Cython BWT pre-filter, Rich dashboard
- Week 4: benchmarks vs Bowtie2/BWA, VCF output, final report

See [`docs/NEXT_7_DAYS.md`](docs/NEXT_7_DAYS.md) for the next commit-sized tasks.
