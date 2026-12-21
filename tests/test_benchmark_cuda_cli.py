"""Argument handling checks for the CUDA benchmark command."""
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "scripts" / "benchmark_cuda.py"


def run_benchmark(*options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BENCHMARK), "reference.fa", "query.fa", *options],
        capture_output=True,
        text=True,
        check=False,
    )


def test_benchmark_help_lists_warmup_and_batch_size_options():
    result = run_benchmark("--help")

    assert result.returncode == 0
    assert "--batch-sizes" in result.stdout
    assert "--warmup-batches" in result.stdout
    assert "--repeats" in result.stdout


def test_benchmark_rejects_zero_or_duplicate_batch_sizes_without_cuda():
    zero = run_benchmark("--batch-sizes", "16,0")
    duplicate = run_benchmark("--batch-sizes", "16,16")

    assert zero.returncode == 2
    assert "must all be at least 1" in zero.stderr
    assert duplicate.returncode == 2
    assert "must not repeat" in duplicate.stderr
