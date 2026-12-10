import random
from genalign import smith_waterman, sw_score, Scoring


def test_classic_example():
    a = smith_waterman("TGTTACGG", "GGTTGACTA", Scoring(match=3, mismatch=-3, gap=-2))
    assert a.score == 13
    assert a.aligned_a == "GTT-AC" and a.aligned_b == "GTTGAC"


def test_identical():
    a = smith_waterman("ACGTACGT", "ACGTACGT")
    assert a.score == 16 and a.aligned_a == a.aligned_b == "ACGTACGT"


def test_no_similarity():
    assert smith_waterman("AAAA", "TTTT").score == 0


def test_empty():
    assert smith_waterman("", "ACGT").score == 0
    assert sw_score("ACGT", "") == 0


def test_local_substring():
    a = smith_waterman("GGGGACGTACGTGGGG", "ACGTACGT")
    assert a.score == 16 and a.start_a == 4 and a.end_a == 12


def test_score_only_matches_traceback_version():
    rng = random.Random(0)
    for _ in range(50):
        x = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 40)))
        y = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 40)))
        assert sw_score(x, y) == smith_waterman(x, y).score
