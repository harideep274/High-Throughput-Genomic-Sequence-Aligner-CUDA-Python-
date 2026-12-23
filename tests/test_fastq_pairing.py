"""CPU-only tests for paired FASTQ streaming and quality filtering."""
import pytest

from genalign.pairing import paired_fastq_batches


def write_fastq(path, records):
    path.write_text("".join(f"@{name}\n{seq}\n+\n{qual}\n" for name, seq, qual in records),
                    encoding="ascii")


def test_paired_fastq_filter_keeps_pair_only_when_both_mates_pass(tmp_path):
    reference = tmp_path / "reference.fastq"
    query = tmp_path / "query.fastq"
    write_fastq(reference, [("r1", "ACGT", "IIII"), ("r2", "TGCA", "++++")])
    write_fastq(query, [("q1", "ACGT", "IIII"), ("q2", "TGCA", "IIII")])

    batches = list(paired_fastq_batches(reference, query, 1, min_mean_quality=30))

    assert len(batches) == 2
    assert [len(accepted) for accepted, _ in batches] == [1, 0]
    assert [filtered for _, filtered in batches] == [0, 1]


def test_paired_fastq_rejects_different_record_counts(tmp_path):
    reference = tmp_path / "reference.fastq"
    query = tmp_path / "query.fastq"
    write_fastq(reference, [("r1", "AC", "II"), ("r2", "GT", "II")])
    write_fastq(query, [("q1", "AC", "II")])

    with pytest.raises(ValueError, match="extra FASTQ record at position 2"):
        list(paired_fastq_batches(reference, query, 2, min_mean_quality=20))


def test_paired_fastq_validates_quality_threshold(tmp_path):
    with pytest.raises(ValueError, match="between 0 and 93"):
        list(paired_fastq_batches(tmp_path / "r.fastq", tmp_path / "q.fastq", 1,
                                  min_mean_quality=94))
