"""CUDA score parity checks and device-independent input validation."""
import pytest

from genalign.smith_waterman import Scoring, sw_score
from kernels.sw_cuda import CudaSmithWatermanScorer, smith_waterman_scores_cuda


def _cuda_available():
    try:
        from numba import cuda
    except ImportError:
        return False
    return cuda.is_available()


@pytest.mark.skipif(not _cuda_available(), reason="CUDA device is not available")
def test_cuda_scores_match_cpu_and_reuse_buffers():
    scorer = CudaSmithWatermanScorer()
    scoring = Scoring(match=2, mismatch=-1, gap=-2)
    batches = [
        (["TGTTACGG", "AAAA", ""], ["GGTTGACTA", "TTTT", "ACGT"]),
        (["ACGTACGTACGT", "GATTACA"], ["ACGT", "GACTATA"]),
        (["AC", "TGCA"], ["AC", "TGCA"]),
    ]
    for reference, query in batches:
        gpu_scores = scorer.score_batch(reference, query)
        cpu_scores = [sw_score(a, b, scoring) for a, b in zip(reference, query)]
        assert gpu_scores == cpu_scores


def test_cuda_rejects_mismatched_batch_sizes():
    with pytest.raises(ValueError, match="same number"):
        smith_waterman_scores_cuda(["AC"], [])
