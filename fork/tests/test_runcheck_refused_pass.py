# bug-log 29: a layer-major chunk the KV slot refused must not run (class two-fits)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runcheck import refused_pass_ran

BAD = ("W moe-cache: layer-major hold: one entry a layer (the layer held over its chunks, uploaded once a call): chunks of at most 7008 tokens\n"
       "W moe-cache: kv-tail CUDA1: a 7008-token pass ending at 14080 cells is refused: its graph is sized 6122.6 MiB\n"
       "W decode: layer-major: 15778 tokens in 64 groups of 1 layers, state 493.1 MiB\n")

def test_refused_chunk_that_ran_flags():
    assert "7008-token pass" in refused_pass_ran(BAD)

def test_clean_and_shrunk_pass():
    assert refused_pass_ran("") == "" and refused_pass_ran(None) == ""
    assert refused_pass_ran(BAD.replace("chunks of at most 7008", "chunks of at most 6912")) == ""      # another size refused: the passes path shrinks it
    assert refused_pass_ran(BAD.split("W decode")[0]) == ""                                              # refused and nothing ran
