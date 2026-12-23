"""Align paired FASTA records in batches with the CUDA score kernel."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from genalign.pairing import paired_fasta_batches, paired_fastq_batches  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score matching FASTA records in pairs using CUDA Smith-Waterman."
    )
    parser.add_argument("reference", help="reference/read FASTA file")
    parser.add_argument("query", help="query/read FASTA file, paired by record order")
    parser.add_argument("--batch-size", type=positive_int, default=64,
                        help="sequence pairs per GPU dispatch (default: 64)")
    parser.add_argument("--check-inputs", action="store_true",
                        help="validate paired records without requiring CUDA")
    parser.add_argument("--input-format", choices=("fasta", "fastq"), default="fasta",
                        help="input format for both files (default: fasta)")
    parser.add_argument("--min-mean-quality", type=float, default=None,
                        help="FASTQ only: minimum mean Phred+33 score for each mate (default: 20)")
    parser.add_argument("--match", type=int, default=2)
    parser.add_argument("--mismatch", type=int, default=-1)
    parser.add_argument("--gap", type=int, default=-2)
    args = parser.parse_args()
    if args.input_format == "fasta" and args.min_mean_quality is not None:
        parser.error("--min-mean-quality can only be used with --input-format fastq")

    started = time.perf_counter()
    processed = 0
    filtered = 0
    try:
        if args.input_format == "fastq":
            threshold = 20.0 if args.min_mean_quality is None else args.min_mean_quality
            batches = paired_fastq_batches(
                args.reference, args.query, args.batch_size,
                min_mean_quality=threshold,
            )
        else:
            batches = ((batch, 0) for batch in paired_fasta_batches(
                args.reference, args.query, args.batch_size
            ))
        if args.check_inputs:
            for batch, removed in batches:
                processed += len(batch)
                filtered += removed
            if args.input_format == "fasta":
                message = f"Input check passed: {processed:,} paired FASTA records"
            else:
                message = (f"Input check passed: {processed:,} FASTQ pairs pass; "
                           f"{filtered:,} filtered")
            print(message, file=sys.stderr)
            return 0

        scorer = None
        writer = csv.writer(sys.stdout)
        for batch, removed in batches:
            filtered += removed
            if not batch:
                continue
            if scorer is None:
                from kernels.sw_cuda import CudaSmithWatermanScorer

                scorer = CudaSmithWatermanScorer()
                writer.writerow(("reference_id", "query_id", "smith_waterman_score"))
            ref_records, query_records = zip(*batch)
            scores = scorer.score_batch(
                [record.seq for record in ref_records],
                [record.seq for record in query_records],
                match=args.match, mismatch=args.mismatch, gap=args.gap,
            )
            writer.writerows((ref.id, query.id, score)
                             for ref, query, score in zip(ref_records, query_records, scores))
            processed += len(batch)
        if scorer is None:
            writer.writerow(("reference_id", "query_id", "smith_waterman_score"))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"genalign CUDA demo: {exc}", file=sys.stderr)
        return 2

    elapsed = time.perf_counter() - started
    rate = processed / elapsed if elapsed else 0.0
    print(f"Scored {processed:,} pairs in {elapsed:.2f}s ({rate:,.1f} pairs/s); "
          f"filtered {filtered:,}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
