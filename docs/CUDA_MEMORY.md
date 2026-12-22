# CUDA Buffer Memory Sizing

## Current estimate

The estimator accounts for the arrays retained by one scorer at its padded
capacity. For a batch with `P` pairs, maximum reference length `A`, and maximum
query length `B`, the GPU buffers use:

```text
device bytes = P * (A + B + 12 + 8 * (B + 1))
host bytes   = P * (A + B + 8)
DP scratch   = P * 2 * (B + 1) * 4
```

The device total includes both ASCII sequence matrices, two 32-bit length
arrays, one 32-bit score array, and the two 32-bit Smith-Waterman rows. The
host total includes the two ASCII matrices and length arrays. Each dimension
is padded to the largest input seen by the scorer and has a minimum capacity
of one. The scorer keeps that capacity for its lifetime, even when later
batches are smaller.

Examples when both sequence lengths have the listed maximum:

| Pairs | Max length | DP scratch | Device arrays | Host arrays |
|---:|---:|---:|---:|---:|
| 64 | 150 | 77,312 B | 97,280 B | 19,712 B |
| 64 | 1,000 | 512,512 B | 641,280 B | 128,512 B |

These values are calculated from array shapes and dtypes; they are not GPU
measurements. They exclude CUDA context, compiled kernel code, allocator
overhead, and other application memory. Query lengths drive the DP scratch
because each pair uses two rows sized to its query batch capacity.

## Scratch limit

`CudaSmithWatermanScorer` defaults to a 512 MiB limit for the pooled DP rows.
The limit check now uses the scorer’s retained capacity plus the proposed
batch, so a new allocation cannot exceed the limit just because the current
batch is smaller in one dimension. Sequence matrices and metadata are outside
that DP-only limit; use the estimates above to budget full device memory.

For example, a 64-pair batch where both maximum lengths are 1,000 bases uses
about 0.49 MiB of DP scratch and about 0.61 MiB across all listed device arrays.
A large reference length adds sequence-matrix memory without increasing the DP
row width.

## Hardware measurements still needed

This host has no CUDA device or driver, so actual peak memory and throughput
have not been measured. On a CUDA machine, run the [benchmark](../README.md)
at increasing batch sizes and sequence lengths, and compare these estimates
with the device’s reported memory use. Record GPU model and driver versions
with the results. The CSV throughput is end-to-end for FASTA reading, transfers,
and kernel calls; it does not report peak memory by itself.
