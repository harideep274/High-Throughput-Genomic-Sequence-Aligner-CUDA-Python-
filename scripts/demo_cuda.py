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
from kernels.sw_cuda import CudaSmithWatermanScorer  # noqa: E402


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
    parser.add_argument("--match", type=int, default=2)
    parser.add_argument("--mismatch", type=int, default=-1)
    parser.add_argument("--gap", type=int, default=-2)
    args = parser.parse_args()

    sentinel = object()
    started = time.perf_counter()
    processed = 0
    try:
        scorer = CudaSmithWatermanScorer()
        writer = csv.writer(sys.stdout)
        writer.writerow(("reference_id", "query_id", "smith_waterman_score"))
        with FastaReader(args.reference) as refs, FastaReader(args.query) as queries:
            paired = itertools.zip_longest(iter(refs), iter(queries), fillvalue=sentinel)
            while True:
                batch = list(itertools.islice(paired, args.batch_size))
                if not batch:
                    break
                if any(ref is sentinel or query is sentinel for ref, query in batch):
                    raise ValueError("the FASTA files contain different numbers of records")
                ref_records, query_records = zip(*batch)
                scores = scorer.score_batch(
                    [record.seq for record in ref_records],
                    [record.seq for record in query_records],
                    match=args.match, mismatch=args.mismatch, gap=args.gap,
                )
                writer.writerows((ref.id, query.id, score)
                                 for ref, query, score in zip(ref_records, query_records, scores))
                processed += len(batch)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"genalign CUDA demo: {exc}", file=sys.stderr)
        return 2

    elapsed = time.perf_counter() - started
    rate = processed / elapsed if elapsed else 0.0
    print(f"Scored {processed:,} sequence pairs in {elapsed:.2f}s ({rate:,.1f} pairs/s)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
