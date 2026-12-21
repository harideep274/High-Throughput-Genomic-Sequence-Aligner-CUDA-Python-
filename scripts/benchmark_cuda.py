"""Benchmark CUDA Smith-Waterman throughput for paired FASTA records."""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from genalign.pairing import paired_fasta_batches  # noqa: E402


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return parsed


def batch_sizes(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated positive integers, e.g. 16,64,128") from exc
    if not values or any(size < 1 for size in values):
        raise argparse.ArgumentTypeError("batch sizes must all be at least 1")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("batch sizes must not repeat")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare CUDA throughput for paired FASTA records at several batch sizes."
    )
    parser.add_argument("reference", help="reference/read FASTA file")
    parser.add_argument("query", help="query/read FASTA file, paired by record order")
    parser.add_argument("--batch-sizes", type=batch_sizes, default=[16, 64, 128],
                        help="comma-separated GPU batch sizes (default: 16,64,128)")
    parser.add_argument("--warmup-batches", type=non_negative_int, default=1,
                        help="untimed batches per batch size (default: 1)")
    parser.add_argument("--repeats", type=positive_int, default=3,
                        help="timed full-file passes per batch size (default: 3)")
    parser.add_argument("--match", type=int, default=2)
    parser.add_argument("--mismatch", type=int, default=-1)
    parser.add_argument("--gap", type=int, default=-2)
    args = parser.parse_args()

    try:
        scorer = None

        def get_scorer():
            nonlocal scorer
            if scorer is None:
                from kernels.sw_cuda import CudaSmithWatermanScorer

                scorer = CudaSmithWatermanScorer()
            return scorer

        writer = csv.writer(sys.stdout)
        writer.writerow(("batch_size", "warmup_batches", "repeats", "pairs_per_pass",
                         "elapsed_seconds", "pairs_per_second"))
        for size in args.batch_sizes:
            if args.warmup_batches:
                warmups = paired_fasta_batches(args.reference, args.query, size)
                try:
                    for batch in itertools.islice(warmups, args.warmup_batches):
                        get_scorer().score_batch(
                            [ref.seq for ref, _ in batch], [query.seq for _, query in batch],
                            match=args.match, mismatch=args.mismatch, gap=args.gap,
                        )
                finally:
                    warmups.close()

            elapsed_total = 0.0
            pairs_per_pass = None
            for _ in range(args.repeats):
                processed = 0
                started = time.perf_counter()
                for batch in paired_fasta_batches(args.reference, args.query, size):
                    get_scorer().score_batch(
                        [ref.seq for ref, _ in batch], [query.seq for _, query in batch],
                        match=args.match, mismatch=args.mismatch, gap=args.gap,
                    )
                    processed += len(batch)
                elapsed_total += time.perf_counter() - started
                if pairs_per_pass is None:
                    pairs_per_pass = processed
                elif processed != pairs_per_pass:
                    raise RuntimeError("FASTA record counts changed between benchmark passes")

            if pairs_per_pass is None:
                pairs_per_pass = 0
            total_pairs = pairs_per_pass * args.repeats
            rate = total_pairs / elapsed_total if elapsed_total else 0.0
            writer.writerow((size, args.warmup_batches, args.repeats, pairs_per_pass,
                             f"{elapsed_total:.6f}", f"{rate:.2f}"))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"genalign CUDA benchmark: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
