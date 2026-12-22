"""CPU-only checks for the CUDA scorer's allocation estimates."""
import pytest

from kernels.sw_cuda import (
    estimate_cuda_device_bytes,
    estimate_cuda_host_bytes,
    estimate_pooled_cuda_scratch_bytes,
)


def test_memory_estimate_for_64_pairs_of_150_base_sequences():
    assert estimate_cuda_device_bytes(64, 150, 150) == 97_280
    assert estimate_cuda_host_bytes(64, 150, 150) == 19_712


def test_pooled_scratch_estimate_keeps_largest_previous_capacity():
    assert estimate_pooled_cuda_scratch_bytes(64, 150, 8, 1000) == 512_512
    assert estimate_pooled_cuda_scratch_bytes(64, 1000, 8, 150) == 512_512


@pytest.mark.parametrize("dimensions", [(-1, 150, 150), (64, -1, 150), (64, 150, -1)])
def test_memory_estimates_reject_negative_dimensions(dimensions):
    with pytest.raises(ValueError, match="non-negative"):
        estimate_cuda_device_bytes(*dimensions)
