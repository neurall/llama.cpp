# a clock-boxed row that counted no decoded token is not a measurement (stock-b12921 Inkling / Qwen3.6, 2026-12-02: "t 0 tok", 82.8 o/s stored ok=1)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runcheck import box_ok

NONE = "no answer: 0 of 1024 tokens | boxed: pp 0 tok, 27.0 s from the first token; t 0 tok, 25.2 s from the first token bp2=b19k1k-ink2m"
SOME = "boxed: pp 18642 tok whole; t 312 tok, 25.0 s from the first token"


def test_box_without_decoded_tokens_fails():
    assert not box_ok(NONE, 82.8)


def test_box_with_decoded_tokens_passes():
    assert box_ok(SOME, 12.5)
    assert not box_ok(SOME, 0)
