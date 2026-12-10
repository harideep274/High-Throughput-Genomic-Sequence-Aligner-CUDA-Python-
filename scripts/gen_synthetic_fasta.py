"""Generate a large synthetic FASTA to test memory-bounded ingestion."""
import random, sys
out, mb = sys.argv[1], int(sys.argv[2])
rng = random.Random(1)
with open(out, "w") as f:
    written, i = 0, 0
    while written < mb * 1_000_000:
        f.write(f">read{i}\n")
        for _ in range(10):
            line = "".join(rng.choices("ACGT", k=80)) + "\n"
            f.write(line); written += len(line)
        i += 1
