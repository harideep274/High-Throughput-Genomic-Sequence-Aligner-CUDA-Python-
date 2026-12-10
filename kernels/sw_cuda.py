"""Week 2 CUDA score-only Smith-Waterman kernel.

Each CUDA thread processes one independent sequence pair. The dynamic-programming
rows live in a reusable two-row device buffer, so memory use is linear in query
length rather than storing a full traceback matrix. This is a first GPU baseline;
it is intended for batches of short reads, not single chromosome-scale sequences.
"""
from __future__ import annotations


def _load_cuda():
    try:
        import numpy as np
        from numba import cuda
    except ImportError as exc:
        raise RuntimeError(
            "CUDA support needs the optional dependencies: pip install -e '.[gpu]'"
        ) from exc
    if not cuda.is_available():
        raise RuntimeError("Numba could not find a usable CUDA GPU and driver")
    return np, cuda


def smith_waterman_scores_cuda(
    sequences_a: list[str],
    sequences_b: list[str],
    *,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
    max_scratch_bytes: int = 512 * 1024 * 1024,
) -> list[int]:
    """Return Smith-Waterman scores for pairs of sequences on a CUDA GPU.

    ``sequences_a[i]`` is compared with ``sequences_b[i]``. The inputs must be
    equal-sized batches. The implementation returns scores only (no traceback).
    """
    if len(sequences_a) != len(sequences_b):
        raise ValueError("the two sequence batches must have the same number of records")
    if not sequences_a:
        return []
    if min(match, mismatch, gap) < -32768 or max(match, mismatch, gap) > 32767:
        raise ValueError("scoring values must fit in a signed 16-bit integer")

    np, cuda = _load_cuda()
    batch_size = len(sequences_a)
    a_lengths = np.asarray([len(seq) for seq in sequences_a], dtype=np.int32)
    b_lengths = np.asarray([len(seq) for seq in sequences_b], dtype=np.int32)
    max_a = int(a_lengths.max(initial=0))
    max_b = int(b_lengths.max(initial=0))
    scratch_bytes = batch_size * 2 * (max_b + 1) * np.dtype(np.int32).itemsize
    if scratch_bytes > max_scratch_bytes:
        raise ValueError(
            f"GPU scratch needs {scratch_bytes:,} bytes; limit is {max_scratch_bytes:,}. "
            "Use smaller batches or shorter query sequences."
        )

    # DNA bases are encoded as ASCII bytes; padding is never read past each length.
    a_host = np.zeros((batch_size, max_a), dtype=np.uint8)
    b_host = np.zeros((batch_size, max_b), dtype=np.uint8)
    for i, (a, b) in enumerate(zip(sequences_a, sequences_b)):
        a_host[i, :len(a)] = np.frombuffer(a.upper().encode("ascii"), dtype=np.uint8)
        b_host[i, :len(b)] = np.frombuffer(b.upper().encode("ascii"), dtype=np.uint8)

    @cuda.jit
    def score_batch(a_data, b_data, a_len, b_len, rows, scores, match_score, mismatch_score, gap_score):
        pair = cuda.grid(1)
        if pair >= a_data.shape[0]:
            return
        rows[pair, 0, 0] = 0
        rows[pair, 1, 0] = 0
        best = 0
        for i in range(1, a_len[pair] + 1):
            current = i & 1
            previous = (i - 1) & 1
            for j in range(1, b_len[pair] + 1):
                substitution = match_score if a_data[pair, i - 1] == b_data[pair, j - 1] else mismatch_score
                diagonal = rows[pair, previous, j - 1] + substitution
                deletion = rows[pair, previous, j] + gap_score
                insertion = rows[pair, current, j - 1] + gap_score
                value = max(0, diagonal, deletion, insertion)
                rows[pair, current, j] = value
                if value > best:
                    best = value
            # Clear the unused tail so it cannot carry stale values into a later row.
            for j in range(b_len[pair] + 1, b_data.shape[1] + 1):
                rows[pair, current, j] = 0
        scores[pair] = best

    a_device = cuda.to_device(a_host)
    b_device = cuda.to_device(b_host)
    a_len_device = cuda.to_device(a_lengths)
    b_len_device = cuda.to_device(b_lengths)
    rows_device = cuda.to_device(np.zeros((batch_size, 2, max_b + 1), dtype=np.int32))
    scores_device = cuda.device_array(batch_size, dtype=np.int32)
    threads = 128
    blocks = (batch_size + threads - 1) // threads
    score_batch[blocks, threads](
        a_device, b_device, a_len_device, b_len_device, rows_device, scores_device,
        match, mismatch, gap,
    )
    return [int(score) for score in scores_device.copy_to_host()]
