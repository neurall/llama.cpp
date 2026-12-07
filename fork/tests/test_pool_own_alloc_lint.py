"""bug-log 30 follow-up (class: the RAM pool's own memory counted outside its account): every pinned chunk of the RAM pool (its fill, pieces, regrowth at
repay) is allocated through rp_pin_buffer, which marks it as the pool's (ggml_pheap_lent_fork) for the outside ledger; a chunk allocated another way shows up as
pinned memory outside the pool and fires INV pool-owner (t12 K3.1: 7 GiB of the repay's regrowth). ENGINE_TREE: default /p/bw/build-tmp/k31ds.
run: python3 fork/tests/test_pool_own_alloc_lint.py"""
import os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
ALLOW = {"rp_pin_buffer": "the one place", "pin_alloc": "the pinr budget's chunks (pin_used): not the RAM pool's chunks; asked of the pool at the door like any host buffer"}
bad = []
for f in sorted(os.listdir(f"{TREE}/src")):
    if not f.endswith(".cpp"): continue
    fn = "?"
    for i, l in enumerate(open(f"{TREE}/src/{f}", errors="replace")):
        m = re.match(r"^(?:static |extern \"C\" )*[A-Za-z_][\w:<>\*& ]*?\b([A-Za-z_]\w*)\s*\(", l)
        if m and not l.rstrip().endswith(";"): fn = m.group(1)
        code = l.split("//", 1)[0]
        if re.search(r"ggml_backend_buft_alloc_buffer\(\s*\w+(->|\.)pin_buft", code) and fn not in ALLOW:
            bad.append(f"src/{f}:{i + 1} ({fn}): {l.strip()[:100]}")
for b in bad: print(f"FAIL: a RAM pool chunk allocated outside rp_pin_buffer: {b}")
if bad: sys.exit(1)
print("test_pool_own_alloc_lint: every RAM pool chunk goes through rp_pin_buffer")
