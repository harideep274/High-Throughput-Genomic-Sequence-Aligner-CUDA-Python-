# Next 7 Days: Commit Plan

Week 2 implementation is pushed on feature branches. The tasks below are
planned work, not completed commits. Each day should end with one focused,
reviewable commit on a branch from `develop`; keep kernel changes and Python
orchestration in separate pull requests as described in `BRANCHING.md`.

| Date | Planned work | Expected commit |
|---|---|---|
| Dec 19 | Run the CUDA parity checks on a CUDA machine, fix any score mismatches, and record the GPU/driver setup. | `test(sw): validate CUDA scores on device` |
| Dec 20 | Build and install a wheel in a clean environment; fix package discovery or optional GPU dependency issues. | `build(repo): verify installable GPU package` |
| Dec 21 | Exercise the FASTA demo on generated batches, including unequal file lengths and empty sequences; improve error messages found. | `fix(cli): handle malformed FASTA pairs clearly` |
| Dec 22 | Add a repeatable GPU benchmark with warm-up, batch-size selection, and pairs-per-second output. | `perf(cli): add CUDA batch benchmark` |
| Dec 23 | Measure memory use across increasing sequence lengths and batch sizes; document safe limits and tune scratch sizing. | `perf(kernel): tune CUDA batch memory limits` |
| Dec 24 | Add paired FASTQ input with basic quality filtering to the Python workflow, keeping I/O changes separate from kernels. | `feat(io): stream paired FASTQ reads` |
| Dec 25 | Publish a reproducible Week 2 results note with hardware, dataset generation settings, correctness results, and CPU/GPU timings. | `docs(bench): record Week 2 results` |

Use generated or public test reads only; never commit large FASTA/FASTQ/BAM
datasets. If a CUDA machine is unavailable on a planned day, make a useful
CPU-side or documentation commit and keep the GPU validation task open.

## Dec 21 progress

The demo now has a `--check-inputs` mode that validates record pairing without
loading CUDA, and reports the first unmatched record with both file paths. CLI
checks passed for equal files with an empty sequence and for unequal record
counts. Automated coverage is in `tests/test_demo_cuda.py`; pytest itself was
not available on this host. Scoring valid inputs on a GPU remains pending CUDA
hardware.

## Dec 22 progress

Added a CUDA benchmark command with configurable batch sizes, untimed warm-up
batches, repeated full-file passes, and CSV pairs-per-second output. Help and
invalid batch-size handling passed CPU-side checks. Actual GPU throughput
remains unmeasured because this host has no CUDA device or driver.

## Dec 23 progress

Updated the CUDA scratch check to account for the scorer’s retained pooled
capacity, and added CPU-side estimators for retained host and device arrays.
The estimates and examples are documented in `docs/CUDA_MEMORY.md`; pure CPU
checks confirmed the example values and retained-capacity case. Automated
coverage is in `tests/test_cuda_memory.py`, but pytest is unavailable here.
Actual GPU memory profiling remains pending CUDA hardware.

## Dec 24 progress

Added paired FASTQ batching with a Phred+33 mean-quality filter. Both mates
must pass the threshold; rejected pair counts are reported separately. Small
generated files were used for CPU-side checks; GPU scoring remains pending
hardware and pytest is unavailable on this host.
