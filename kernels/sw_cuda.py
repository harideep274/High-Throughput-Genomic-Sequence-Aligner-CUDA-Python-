"""CUDA score-only Smith-Waterman kernel with reusable GPU buffers.

Each CUDA thread processes one independent sequence pair. The dynamic
programming rows use a reusable two-row device buffer, so scratch memory grows
with the batch and the longest query rather than the full alignment matrix.
This is intended for batches of short reads, not chromosome-scale pairs.
"""
from __future__ import annotations


def _capacity_dimensions(pairs: int, max_a: int, max_b: int) -> tuple[int, int, int]:
    if min(pairs, max_a, max_b) < 0:
        raise ValueError("batch size and sequence lengths must be non-negative")
    return max(1, pairs), max(1, max_a), max(1, max_b)


def estimate_cuda_device_bytes(pairs: int, max_a: int, max_b: int) -> int:
    """Estimate persistent device arrays for a padded batch, in bytes.

    Counts both ASCII input matrices, two int32 length arrays, one int32 score
    array, and two int32 dynamic-programming rows per pair.
    """
    cap_pairs, cap_a, cap_b = _capacity_dimensions(pairs, max_a, max_b)
    per_pair = cap_a + cap_b + 8 + 4 + 2 * (cap_b + 1) * 4
    return cap_pairs * per_pair


def estimate_cuda_host_bytes(pairs: int, max_a: int, max_b: int) -> int:
    """Estimate retained host-side ASCII input and length arrays, in bytes."""
    cap_pairs, cap_a, cap_b = _capacity_dimensions(pairs, max_a, max_b)
    return cap_pairs * (cap_a + cap_b + 8)


def estimate_pooled_cuda_scratch_bytes(
    current_pairs: int,
    current_query_length: int,
    batch_pairs: int,
    max_query_length: int,
) -> int:
    """Estimate DP scratch after growing or reusing an existing scorer pool."""
    current_pairs, _, current_query_length = _capacity_dimensions(
        current_pairs, 0, current_query_length
    )
    batch_pairs, _, max_query_length = _capacity_dimensions(batch_pairs, 0, max_query_length)
    cap_pairs = max(current_pairs, batch_pairs)
    cap_query = max(current_query_length, max_query_length)
    return cap_pairs * 2 * (cap_query + 1) * 4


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


class CudaSmithWatermanScorer:
    """Score batches while retaining input and scratch buffers between calls.

    Buffers grow on demand and are reused for subsequent batches on this scorer.
    They are released with the scorer or its owning process. Create one scorer
    per worker thread because the retained host and device buffers are mutable.
    """

    def __init__(self, *, max_scratch_bytes: int = 512 * 1024 * 1024):
        if max_scratch_bytes < 1:
            raise ValueError("max_scratch_bytes must be positive")
        self.max_scratch_bytes = max_scratch_bytes
        self._np, self._cuda = _load_cuda()
        self._capacity = (0, 0, 0)  # pairs, reference length, query length
        self._buffers = None
        self._kernel = self._build_kernel()

    def _build_kernel(self):
        cuda = self._cuda

        @cuda.jit
        def score_batch(a_data, b_data, a_len, b_len, rows, scores,
                        match_score, mismatch_score, gap_score, pair_count):
            pair = cuda.grid(1)
            if pair >= pair_count:
                return
            # The retained scratch may contain a prior batch's values. Smith-
            # Waterman starts with an all-zero boundary row on every pair.
            for j in range(b_len[pair] + 1):
                rows[pair, 0, j] = 0
                rows[pair, 1, j] = 0
            best = 0
            for i in range(1, a_len[pair] + 1):
                current = i & 1
                previous = (i - 1) & 1
                for j in range(1, b_len[pair] + 1):
                    substitution = (match_score if a_data[pair, i - 1] == b_data[pair, j - 1]
                                    else mismatch_score)
                    diagonal = rows[pair, previous, j - 1] + substitution
                    deletion = rows[pair, previous, j] + gap_score
                    insertion = rows[pair, current, j - 1] + gap_score
                    value = max(0, diagonal, deletion, insertion)
                    rows[pair, current, j] = value
                    if value > best:
                        best = value
                for j in range(b_len[pair] + 1, b_data.shape[1] + 1):
                    rows[pair, current, j] = 0
            scores[pair] = best

        return score_batch

    def _ensure_capacity(self, pairs: int, max_a: int, max_b: int) -> None:
        old_pairs, old_a, old_b = self._capacity
        if pairs <= old_pairs and max_a <= old_a and max_b <= old_b:
            return
        np, cuda = self._np, self._cuda
        cap_pairs, cap_a, cap_b = _capacity_dimensions(
            max(pairs, old_pairs), max(max_a, old_a), max(max_b, old_b)
        )
        self._buffers = (
            np.zeros((cap_pairs, cap_a), dtype=np.uint8),
            np.zeros((cap_pairs, cap_b), dtype=np.uint8),
            np.zeros(cap_pairs, dtype=np.int32),
            np.zeros(cap_pairs, dtype=np.int32),
            cuda.device_array((cap_pairs, cap_a), dtype=np.uint8),
            cuda.device_array((cap_pairs, cap_b), dtype=np.uint8),
            cuda.device_array(cap_pairs, dtype=np.int32),
            cuda.device_array(cap_pairs, dtype=np.int32),
            cuda.device_array((cap_pairs, 2, cap_b + 1), dtype=np.int32),
            cuda.device_array(cap_pairs, dtype=np.int32),
        )
        self._capacity = (cap_pairs, cap_a, cap_b)

    def score_batch(self, sequences_a: list[str], sequences_b: list[str], *,
                    match: int = 2, mismatch: int = -1, gap: int = -2) -> list[int]:
        """Return local-alignment scores for equally sized sequence batches."""
        if len(sequences_a) != len(sequences_b):
            raise ValueError("the two sequence batches must have the same number of records")
        if not sequences_a:
            return []
        if min(match, mismatch, gap) < -32768 or max(match, mismatch, gap) > 32767:
            raise ValueError("scoring values must fit in a signed 16-bit integer")

        np, cuda = self._np, self._cuda
        batch_size = len(sequences_a)
        max_a = max(map(len, sequences_a), default=0)
        max_b = max(map(len, sequences_b), default=0)
        old_pairs, old_a, old_b = self._capacity
        scratch_bytes = estimate_pooled_cuda_scratch_bytes(
            old_pairs, old_b, batch_size, max_b
        )
        cap_pairs, cap_a, cap_b = _capacity_dimensions(
            max(batch_size, old_pairs), max(max_a, old_a), max(max_b, old_b)
        )
        if scratch_bytes > self.max_scratch_bytes:
            raise ValueError(
                f"Pooled GPU DP scratch needs {scratch_bytes:,} bytes for capacity "
                f"({cap_pairs} pairs, query length {cap_b}); limit is "
                f"{self.max_scratch_bytes:,}. Use smaller batches or shorter queries."
            )
        self._ensure_capacity(batch_size, max_a, max_b)
        (a_host, b_host, a_lengths, b_lengths, a_device, b_device,
         a_len_device, b_len_device, rows_device, scores_device) = self._buffers
        a_host.fill(0)
        b_host.fill(0)
        a_lengths.fill(0)
        b_lengths.fill(0)
        for i, (a, b) in enumerate(zip(sequences_a, sequences_b)):
            try:
                a_bytes, b_bytes = a.upper().encode("ascii"), b.upper().encode("ascii")
            except UnicodeEncodeError as exc:
                raise ValueError("sequences must contain ASCII characters") from exc
            a_lengths[i], b_lengths[i] = len(a_bytes), len(b_bytes)
            a_host[i, :len(a_bytes)] = np.frombuffer(a_bytes, dtype=np.uint8)
            b_host[i, :len(b_bytes)] = np.frombuffer(b_bytes, dtype=np.uint8)

        # Copy full retained buffers, including zero padding, before each launch.
        a_device.copy_to_device(a_host)
        b_device.copy_to_device(b_host)
        a_len_device.copy_to_device(a_lengths)
        b_len_device.copy_to_device(b_lengths)
        threads = 128
        blocks = (batch_size + threads - 1) // threads
        self._kernel[blocks, threads](
            a_device, b_device, a_len_device, b_len_device, rows_device,
            scores_device, match, mismatch, gap, batch_size,
        )
        return [int(score) for score in scores_device[:batch_size].copy_to_host()]


def smith_waterman_scores_cuda(
    sequences_a: list[str], sequences_b: list[str], *, match: int = 2,
    mismatch: int = -1, gap: int = -2,
    max_scratch_bytes: int = 512 * 1024 * 1024,
) -> list[int]:
    """Compatibility helper that scores one batch with a temporary scorer."""
    if len(sequences_a) != len(sequences_b):
        raise ValueError("the two sequence batches must have the same number of records")
    if not sequences_a and not sequences_b:
        return []
    scorer = CudaSmithWatermanScorer(max_scratch_bytes=max_scratch_bytes)
    return scorer.score_batch(sequences_a, sequences_b, match=match,
                              mismatch=mismatch, gap=gap)
