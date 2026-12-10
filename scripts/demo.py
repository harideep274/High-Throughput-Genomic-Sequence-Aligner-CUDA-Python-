"""Stream a FASTA and report peak memory, then run one alignment."""
import resource, sys, time
from genalign import FastaReader, smith_waterman

if len(sys.argv) > 1:
    t = time.time(); n = bases = 0
    with FastaReader(sys.argv[1]) as fa:
        for rec in fa:
            n += 1; bases += len(rec.seq)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{n:,} records, {bases:,} bases in {time.time()-t:.1f}s, peak RSS ~{peak:.0f} MB")
a = smith_waterman("TGTTACGG", "GGTTGACTA")
print(a.score); print(a.aligned_a); print(a.aligned_b)
