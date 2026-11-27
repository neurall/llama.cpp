#!/usr/bin/env python3
"""tokdiff.py A.tok.json B.tok.json: the first answer token two runs differ at (run.py RUN_DBG_TOKENS=2 dumps), and how close each run's pick was there.
A gap of a few hundredths of a nat between top 1 and top 2 is a near-tie (rounding flips it); a large gap, or a pick the other run ranks low, is a real difference."""
import json, sys


def first_split(a, b):
    """index of the first token the two answers differ at, or None when one is a prefix of the other"""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0]), None)


def gap(tok):
    """top 1 minus top 2 log probability of a dumped token [token, logprob, [[tok, lp], ...]]"""
    alts = sorted((lp for _, lp in tok[2]), reverse=True)
    return alts[0] - alts[1] if len(alts) > 1 else float("nan")


assert first_split([["a", 0, []], ["b", 0, []]], [["a", 0, []], ["c", 0, []]]) == 1
assert abs(gap(["x", -0.1, [["x", -0.1], ["y", -0.3]]]) - 0.2) < 1e-9

if __name__ == "__main__":
    A, B = (json.load(open(f)) for f in sys.argv[1:3])
    i = first_split(A, B)
    if i is None:
        print(f"same tokens for {min(len(A), len(B))} tokens"); sys.exit(0)
    ctx = "".join(t[0] for t in A[max(0, i - 12):i])
    print(f"first split at answer token {i}, after {ctx!r}")
    for name, R in (("A", A), ("B", B)):
        t = R[i]
        print(f"  {name}: picked {t[0]!r} ({t[1]:.4f}); top 2 {[(x, round(lp, 4)) for x, lp in t[2]]}; gap {gap(t):.4f}")
