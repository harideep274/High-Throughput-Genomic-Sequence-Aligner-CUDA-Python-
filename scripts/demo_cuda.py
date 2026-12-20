"""Align paired FASTA records in batches with the CUDA score kernel."""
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

from genalign.io import FastaReader  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def paired_batches(reference_path: str, query_path: str, batch_size: int):
    """Yield paired FASTA record batches, reporting the first unmatched record."""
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score matching FASTA records in pairs using CUDA Smith-Waterman."
    )
    parser.add_argument("reference", help="reference/read FASTA file")
    parser.add_argument("query", help="query/read FASTA file, paired by record order")
    parser.add_argument("--batch-size", type=positive_int, default=64,
                        help="sequence pairs per GPU dispatch (default: 64)")
    parser.add_argument("--check-inputs", action="store_true",
                        help="validate paired FASTA records without requiring CUDA")
    parser.add_argument("--match", type=int, default=2)
    parser.add_argument("--mismatch", type=int, default=-1)
    parser.add_argument("--gap", type=int, default=-2)
    args = parser.parse_args()

    started = time.perf_counter()
    processed = 0
    try:
        batches = paired_batches(args.reference, args.query, args.batch_size)
        if args.check_inputs:
            processed = sum(len(batch) for batch in batches)
            print(f"Input check passed: {processed:,} paired FASTA records", file=sys.stderr)
            return 0

        scorer = None
        writer = csv.writer(sys.stdout)
        for batch in batches:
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
    print(f"Scored {processed:,} sequence pairs in {elapsed:.2f}s ({rate:,.1f} pairs/s)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
