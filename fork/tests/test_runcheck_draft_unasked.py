# bug-log 31: a row without draft args whose server picked a draft by itself is not a no-draft row
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runcheck import draft_unasked

def test_unasked_pick_flags():
    log = "x\n0.01.6 W DECISION spec_auto: mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf (never measured)\ny"
    assert draft_unasked("-np 1", log).startswith("DECISION spec_auto: mtp-")

def test_none_pick_and_asked_draft_pass():
    assert draft_unasked("-np 1", "DECISION spec_auto: none (the fastest measured)") == ""
    assert draft_unasked("-np 1 -md /m/x.gguf", "DECISION spec_auto: mtp-x.gguf") == ""
    assert draft_unasked("-np 1", "no decision") == ""

def test_spec_auto_asked_passes():
    log = "DECISION spec_auto: dspark-Inkling-2-Mini-Q8_0.gguf (never measured on these GPUs)"
    assert draft_unasked("-np 1 --moe spec-auto=1", log) == ""
    assert draft_unasked("-np 1 --moe layer-major=1,spec-auto=1", log) == ""
    assert draft_unasked("-np 1 --moe spec-auto=0", log).startswith("DECISION")
