import pytest
from genalign import FastaReader, FastqReader, iter_windows


def test_fasta_multiline_and_case(tmp_path):
    p = tmp_path / "x.fa"
    p.write_text(">s1 desc\nacgt\nACGT\n\n>s2\nTTTT\n")
    with FastaReader(p) as fa:
        recs = list(fa)
    assert [r.id for r in recs] == ["s1 desc", "s2"]
    assert recs[0].seq == "ACGTACGT" and recs[1].seq == "TTTT"


def test_fasta_chunks(tmp_path):
    p = tmp_path / "x.fa"
    p.write_text("".join(f">r{i}\nACGT\n" for i in range(5)))
    with FastaReader(p) as fa:
        sizes = [len(c) for c in fa.chunks(2)]
    assert sizes == [2, 2, 1]


def test_fasta_bad_start(tmp_path):
    p = tmp_path / "x.fa"
    p.write_text("ACGT\n")
    with pytest.raises(ValueError), FastaReader(p) as fa:
        list(fa)


def test_fastq(tmp_path):
    p = tmp_path / "x.fq"
    p.write_text("@r1\nACGT\n+\nIIII\n@r2\nGG\n+\n!!\n")
    with FastqReader(p) as fq:
        recs = list(fq)
    assert recs[0].qual == "IIII" and recs[1].seq == "GG"


def test_fastq_length_mismatch(tmp_path):
    p = tmp_path / "x.fq"
    p.write_text("@r1\nACGT\n+\nII\n")
    with pytest.raises(ValueError), FastqReader(p) as fq:
        list(fq)


def test_windows_cover_sequence(tmp_path):
    p = tmp_path / "x.fa"
    seq = "ACGT" * 25  # 100 bp
    p.write_text(f">c\n{seq}\n")
    wins = list(iter_windows(p, window=40, overlap=10))
    assert wins[0][1] == 0 and wins[1][1] == 30
    # last window reaches the end, and overlaps rebuild the sequence
    rebuilt = wins[0][2] + "".join(w[2][10:] for w in wins[1:])
    assert rebuilt == seq


def test_empty_file(tmp_path):
    p = tmp_path / "e.fa"
    p.write_text("")
    with pytest.raises(ValueError), FastaReader(p):
        pass
