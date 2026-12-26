"""Run a small Smith-Waterman demo from a source checkout, without CUDA."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genalign import paired_fasta_batches, smith_waterman  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the CPU Smith-Waterman demo without installing GPU dependencies."
    )
    parser.add_argument("--reference", help="optional reference FASTA file")
    parser.add_argument("--query", help="optional query FASTA file, paired by record order")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="FASTA records to read per batch (default: 64)")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if bool(args.reference) != bool(args.query):
        parser.error("provide both --reference and --query, or neither")

    if args.reference:
        try:
            count = 0
            for batch in paired_fasta_batches(args.reference, args.query, args.batch_size):
                for reference, query in batch:
                    result = smith_waterman(reference.seq, query.seq)
                    print(f"{reference.id}\t{query.id}\t{result.score}")
                    count += 1
            print(f"Aligned {count:,} FASTA record pairs with the CPU baseline.", file=sys.stderr)
        except (OSError, ValueError) as exc:
            print(f"genalign CPU demo: {exc}", file=sys.stderr)
            return 2
        return 0

    examples = (
        ("example-1", "TGTTACGG", "GGTTGACTA"),
        ("example-2", "ACGTACGT", "ACGT"),
        ("example-3", "AAAA", "TTTT"),
    )
    for label, reference, query in examples:
        result = smith_waterman(reference, query)
        print(f"{label}: score={result.score}")
        print(f"  reference: {result.aligned_a}")
        print(f"  query:     {result.aligned_b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
