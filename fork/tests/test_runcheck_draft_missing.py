# bug-log 20 (silent-fallback): a draft row whose server ran without the draft fails (runcheck.draft_missing)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import runcheck as rc

HY4 = ("0.13.861.636 E llama_init_from_model: failed to initialize the context: hy_v4_flash: the MTP block is not supported yet\n"
       "0.13.861.643 E common_speculative_init_result: failed to create MTP context\n"
       "0.13.861.656 W srv    load_model: failed to create MTP context: serving without the MTP draft\n")

def test_hy4_draft_row_fails():
    assert rc.draft_missing("--spec-type draft-mtp", HY4)

def test_no_draft_row_ignores():
    assert rc.draft_missing("-np 1", HY4) == ""

def test_md_row_size_guess_drop():
    log = "W common_spec_auto: model is 2.3x free VRAM: speculative decoding would be slower here, not loading it (--spec-draft-n-max N to force)\n"
    assert rc.draft_missing("-md /m/x/draft.gguf", log)

def test_draft_running_passes():
    assert rc.draft_missing("-md /m/x/d.gguf --spec-type draft-dspark", "I common_speculative_init_result: creating draft context\n") == ""

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f()
    print("test_runcheck_draft_missing: all passed")
