# a canary answer with every record named ends by itself before the token limit: not a flagged row (2026-12-08: t18 rows 43553-43560 all 60/60 yet FAILED as "short")
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runcheck import flags

def row(note, ok=1): return {"ok": ok, "note": note, "n_gen": 720, "out_chars": 3000, "uniq4": 0.9}

def test_full_canary_short_is_clean():
    assert flags(row("short: 720 of 1024 tokens | canary 60/60; passes 8576+8572")) == []

def test_partial_or_cut_canary_stays_flagged():
    assert any(x.startswith("short: ") for x in flags(row("short: 216 of 1024 tokens | canary 18/60 LOST from prompt tokens 5268 on")))
    assert any(x.startswith("short: ") for x in flags(row("short: 500 of 1024 tokens | canary 60/60 CUT")))

def test_plain_short_stays_flagged():
    assert flags(row("short: 300 of 1024 tokens | prompt_n=17152")) == ["short: 300 of 1024 tokens"]

def test_failed_row_stays_failed():
    assert any(x.startswith("FAILED") for x in flags(row("short: 720 of 1024 tokens | canary 60/60", ok=0)))
