# bug-log class pool-owner (entries 14, 17, 23): every buffer allocation in the engine (device VRAM or pinned host) sits on an allowlist with the reason it
# may live outside the pools. A new allocation site fails here until it goes through the pool (or is added with its reason after review).
# ENGINE_TREE: the engine tree (default /p/bw/build-tmp/k31ds). Allowlist: tests/pool_alloc_allow.tsv (file, function, count, reason).
import glob, os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
ALLOW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool_alloc_allow.tsv")
PAT = re.compile(r"\b(ggml_backend_alloc_ctx_tensors_from_buft|ggml_backend_buft_alloc_buffer|ggml_backend_alloc_ctx_tensors)\s*\(")
FN = re.compile(r"^[A-Za-z].*?([A-Za-z_][A-Za-z0-9_:~]*)\s*\([^;]*$")

def sites(tree):
    out = {}
    for f in sorted(glob.glob(f"{tree}/src/*.cpp") + glob.glob(f"{tree}/src/models/*.cpp") + glob.glob(f"{tree}/common/*.cpp") + glob.glob(f"{tree}/tools/server/*.cpp")):
        fn = "?"
        for l in open(f, errors="replace"):
            m = FN.match(l)
            if m and not l.startswith(("if", "for", "while", "return", "#")): fn = m.group(1)
            if PAT.search(l) and not l.strip().startswith("//"):
                k = (os.path.relpath(f, tree), fn)
                out[k] = out.get(k, 0) + 1
    return out

# pinned host memory (bug-log #470: the cross-card staging grew to about 7 GiB pinned outside the RAM pool): every pin site in ggml's backends is listed
# with the bound of what it pins (a fixed ring, the pool's own chunks, a size known at load); a new site fails until it states one
HPAT = re.compile(r"\b(cudaHostRegister|cudaHostAlloc|cudaMallocHost|hipHostRegister|hipHostMalloc)\s*\(")

def host_sites(tree):
    out = {}
    for f in sorted(glob.glob(f"{tree}/ggml/src/**/*.cu", recursive=True) + glob.glob(f"{tree}/ggml/src/**/*.cpp", recursive=True) + glob.glob(f"{tree}/src/*.cpp")):
        if "/vendors/" in f: continue
        fn = "?"
        for l in open(f, errors="replace"):
            m = FN.match(l)
            if m and not l.startswith(("if", "for", "while", "return", "#")): fn = m.group(1)
            if HPAT.search(l) and not l.strip().startswith("//") and "#define" not in l:
                k = ("host:" + os.path.relpath(f, tree), fn)
                out[k] = out.get(k, 0) + 1
    return out

def allowed():
    a = {}
    for l in open(ALLOW):
        if l.startswith("#") or not l.strip(): continue
        f, fn, n, why = l.rstrip("\n").split("\t", 3)
        a[(f, fn)] = int(n)
    return a

def test_no_new_alloc_site():
    s, a = sites(TREE), allowed()
    new = {k: v for k, v in s.items() if v > a.get(k, 0)}
    assert not new, "buffer allocations outside the allowlist (route them through the pool or add them with a reason): " + \
        "; ".join(f"{f} {fn} x{v} (allowed {a.get((f, fn), 0)})" for (f, fn), v in new.items())

def test_no_new_host_pin_site():
    s, a = host_sites(TREE), allowed()
    new = {k: v for k, v in s.items() if v > a.get(k, 0)}
    assert not new, "pinned host memory outside the allowlist (state the bound of what it pins, or pin through the RAM pool): " + \
        "; ".join(f"{f} {fn} x{v} (allowed {a.get((f, fn), 0)})" for (f, fn), v in new.items())

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--baseline":
        for (f, fn), n in sorted({**sites(TREE), **host_sites(TREE)}.items()): print(f"{f}\t{fn}\t{n}\tbaseline 2026-12-07 (review)")
        sys.exit(0)
    test_no_new_alloc_site()
    print("test_pool_alloc_lint: all passed")
