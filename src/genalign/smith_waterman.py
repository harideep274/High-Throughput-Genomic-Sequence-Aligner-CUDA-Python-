"""Pure-Python Smith-Waterman local alignment.

This is the *accuracy benchmark*: the Week 2 GPU kernels must produce
identical scores. Deliberately simple and unoptimised.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scoring:
    match: int = 2
    mismatch: int = -1
    gap: int = -2  # linear gap penalty (per gap position)


@dataclass(frozen=True)
class Alignment:
    score: int
    aligned_a: str
    aligned_b: str
    start_a: int  # 0-based start in a
    end_a: int    # exclusive
    start_b: int
    end_b: int


def sw_score(a: str, b: str, s: Scoring = Scoring()) -> int:
    """Best local alignment score using O(len(b)) memory (score only)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            diag = prev[j - 1] + (s.match if ai == b[j - 1] else s.mismatch)
            v = max(0, diag, prev[j] + s.gap, cur[j - 1] + s.gap)
            cur[j] = v
            if v > best:
                best = v
        prev = cur
    return best


def smith_waterman(a: str, b: str, s: Scoring = Scoring()) -> Alignment:
    """Full local alignment with traceback (O(len(a)*len(b)) memory)."""
    if not a or not b:
        return Alignment(0, "", "", 0, 0, 0, 0)
    n, m = len(a), len(b)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    best, bi, bj = 0, 0, 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = H[i - 1][j - 1] + (s.match if a[i - 1] == b[j - 1] else s.mismatch)
            v = max(0, diag, H[i - 1][j] + s.gap, H[i][j - 1] + s.gap)
            H[i][j] = v
            if v > best:
                best, bi, bj = v, i, j
    if best == 0:
        return Alignment(0, "", "", 0, 0, 0, 0)

    out_a, out_b = [], []
    i, j = bi, bj
    while i > 0 and j > 0 and H[i][j] > 0:
        cur = H[i][j]
        sub = s.match if a[i - 1] == b[j - 1] else s.mismatch
        if cur == H[i - 1][j - 1] + sub:
            out_a.append(a[i - 1]); out_b.append(b[j - 1]); i -= 1; j -= 1
        elif cur == H[i - 1][j] + s.gap:
            out_a.append(a[i - 1]); out_b.append("-"); i -= 1
        else:
            out_a.append("-"); out_b.append(b[j - 1]); j -= 1
    return Alignment(best, "".join(reversed(out_a)), "".join(reversed(out_b)),
                     i, bi, j, bj)
