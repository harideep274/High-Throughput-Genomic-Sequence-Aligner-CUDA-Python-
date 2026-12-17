"""CUDA score parity checks; skipped when Numba or a CUDA device is unavailable."""
import pytest

np = pytest.importorskip("numpy")
numba = pytest.importorskip("numba")
if not numba.cuda.is_available():
    pytest.skip("CUDA device is not available", allow_module_level=True)

from genalign.smith_waterman import Scoring, sw_score
from kernels.sw_cuda import CudaSmithWatermanScorer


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
    scorer = CudaSmithWatermanScorer()
    with pytest.raises(ValueError, match="same number"):
        scorer.score_batch(["AC"], [])
