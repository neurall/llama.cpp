# bug-log 29: a repeat of the cell's first answer that parts in its first 2% is a failed row (it was a note with ok=1)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runcheck import repeat_parts_early

A = "The function parses the header, then walks the list of items and keeps every rule it finds. " * 10

def test_early_parting_fails():
    assert repeat_parts_early(A, "The functi" + "x" * (len(A) - 10)) == 10

def test_late_drift_and_same_pass():
    assert repeat_parts_early(A, A) == -1
    assert repeat_parts_early(A, A[:600] + "another ending") == -1
    assert repeat_parts_early("", A) == -1 and repeat_parts_early(A, "") == -1

def test_first_sentence_tie_passes():   # DeepSeek parts at 54 of ~3500 every run: a near tie, not a damaged prompt
    assert repeat_parts_early(A, A[:54] + "y" * (len(A) - 54)) == -1
    assert repeat_parts_early(A * 2, A[:23] + "y" * (2 * len(A) - 23)) == 23

def test_vary_never_fails():
    assert repeat_parts_early(A, "x" + A[1:], vary=True) == -1
