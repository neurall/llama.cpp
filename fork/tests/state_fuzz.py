"""Writes learned-state copies for the state-fuzz list (fork/runs/statefuzz.csv): every stored value the engine reads (moe-state.ini, the model's
globalhot.ini) replaced by junk of one kind, so a start shows how each reader copes when a value is missing or wrong. User 2026-11-27: "are there many
ini vals we depend on being present? if so do unit tests for correct behavior if not present". A start must load, answer, and measure again what it cannot read.
run: python3 fork/tests/state_fuzz.py [OUT_DIR]   (no GPU; reads ~/.cache/llama.cpp)"""
import glob, os, shutil, sys

SRC = os.path.expanduser("~/.cache/llama.cpp")
KINDS = {"empty": "", "text": "x y z", "zero": "0", "negative": "-1", "huge": "99999999999999999999", "half": None}   # half: the value cut in the middle

def junk(v, kind):
    return v[: len(v) // 2] if kind == "half" else KINDS[kind]

def fuzz_ini(text, kind):
    out = []
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith(("[", "#", ";")):
            k, v = line.split("=", 1)
            line = f"{k}={junk(v.strip(), kind)}"
        out.append(line)
    return "\n".join(out) + "\n"

def main(out):
    for kind in KINDS:
        d = os.path.join(out, kind)
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        with open(os.path.join(SRC, "moe-state.ini")) as fh: txt = fh.read()
        with open(os.path.join(d, "moe-state.ini"), "w") as fh: fh.write(fuzz_ini(txt, kind))
        for g in glob.glob(os.path.join(SRC, "*", "globalhot.ini")):
            os.makedirs(os.path.join(d, os.path.basename(os.path.dirname(g))), exist_ok=True)
            with open(g) as fh: t = fh.read()
            with open(os.path.join(d, os.path.basename(os.path.dirname(g)), "globalhot.ini"), "w") as fh: fh.write(fuzz_ini(t, kind))
        print(f"{kind}: {d}")

def self_check():
    t = "[a]\nk=1 2 3\n# c=1\nn=abcd\n"
    assert fuzz_ini(t, "zero") == "[a]\nk=0\n# c=1\nn=0\n"
    assert fuzz_ini(t, "half") == "[a]\nk=1 \n# c=1\nn=ab\n"
    assert fuzz_ini(t, "empty") == "[a]\nk=\n# c=1\nn=\n"

if __name__ == "__main__":
    self_check()
    main(sys.argv[1] if len(sys.argv) > 1 else "/p/bw/data/statefuzz")
