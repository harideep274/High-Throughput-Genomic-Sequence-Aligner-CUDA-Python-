"""CPU-only checks for FASTA pairing behavior in the CUDA demo."""
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts" / "demo_cuda.py"


def run_demo(reference: Path, query: Path, *options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DEMO), str(reference), str(query), *options],
        capture_output=True,
        text=True,
        check=False,
    )


def test_input_check_accepts_empty_sequences_without_cuda(tmp_path):
    reference = tmp_path / "reference.fa"
    query = tmp_path / "query.fa"
    reference.write_text(">r1\nAC\n>r2\n\n>r3\nTT\n", encoding="ascii")
    query.write_text(">q1\nAC\n>q2\n\n>q3\nTT\n", encoding="ascii")

    result = run_demo(reference, query, "--check-inputs", "--batch-size", "2")

    assert result.returncode == 0
    assert "3 paired FASTA records" in result.stderr


def test_unequal_fasta_counts_report_first_extra_record_without_cuda(tmp_path):
    reference = tmp_path / "reference.fa"
    query = tmp_path / "query.fa"
    reference.write_text(">r1\nAC\n>r2\n\n>r3\nTT\n", encoding="ascii")
    query.write_text(">q1\nAC\n>q2\n\n", encoding="ascii")

    result = run_demo(reference, query)

    assert result.returncode == 2
    assert "extra FASTA record at position 3" in result.stderr
    assert str(reference) in result.stderr
    assert str(query) in result.stderr
    assert "CUDA support needs" not in result.stderr
