"""bug-log 30 class pool-owner, host side: every host buffer asks the RAM pool first in ONE place, ggml_backend_buft_alloc_buffer (ggml-backend.cpp), for
the part the RAM over the floor does not cover, and is marked as asked (ggml_pheap_lent_fork) for the outside ledger. Before, each caller had its own ask (the
state rows, the carried rows, the cross-card staging) and the scheduler's regrowth of a 3 GiB pinned compute buffer inside a Kimi K3.1 32k layer-major call
had none (t12: "OUTSIDE the RAM pool: 3072.0 MiB ... ggml_backend_sched_alloc_graph"), while the same buffer's first allocation had been asked.
Checks: (1) the door asks before it allocates and clears the mark after; (2) no other code calls a buffer type's alloc_buffer directly; (3) pinned host memory
taken outside any buffer (cudaHostAlloc, cudaMallocHost, cudaHostRegister) stays at the reviewed sites below: a new one fails until it is reviewed (it must ask
ggml_backend_host_pin_ask_fork itself, or be small and fixed by the model, said in REVIEWED). ENGINE_TREE: default /p/bw/build-tmp/k31ds.
run: python3 fork/tests/test_host_alloc_one_door_lint.py"""
import os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
bad = []

# (1) the door
src = open(f"{TREE}/ggml/src/ggml-backend.cpp", errors="replace").read()
m = re.search(r"\nggml_backend_buffer_t ggml_backend_buft_alloc_buffer\(ggml_backend_buffer_type_t buft, size_t size\) \{(.*?)\n\}\n", src, re.S)
if not m:
    bad.append("ggml_backend_buft_alloc_buffer not found")
else:
    body = m.group(1)
    # the ask's one body (host_ask), behind both entries: ggml_backend_host_ask_fork (from a pool block up) and ggml_backend_host_ask_pinned_fork (any size)
    h = re.search(r"\nstatic bool host_ask\(size_t size, bool any_size, size_t \* gave\) \{(.*?)\n\}\n", src, re.S)
    hb = h.group(1) if h else ""
    if not re.search(r"ggml_backend_host_ask_fork\(size_t size\) \{ return host_ask\(size, false, nullptr\); \}", src): hb = ""
    if "g_host_pin_hook(" not in hb or "ggml_pheap_lent_fork(true)" not in hb or "ggml_pheap_lent_is_fork()" not in hb or "size > over" not in hb:
        bad.append("ggml_backend_host_ask_fork does not ask the pool, mark the bytes and pass a caller that asked already")
    ask = mark = body.find("ggml_backend_host_ask_fork(")
    first = body.find("buft_alloc_once(")
    clear = body.rfind("ggml_pheap_lent_fork(false)")
    if ask < 0 or mark < 0 or first < 0 or not (ask < first and mark < first):
        bad.append("the door does not ask the RAM pool (ggml_backend_host_ask_fork) before it allocates")
    if clear < first:
        bad.append("the door does not clear the mark (ggml_pheap_lent_fork(false)) after it allocates")

# (2) no side door
SIDE_OK = {"ggml/src/ggml-backend.cpp": "buft_alloc_once: the door's own call",
           "ggml/src/ggml-virtgpu/backend/backend-dispatched-buffer-type.cpp": "a remote host's dispatcher: its process has no RAM pool",
           "ggml/src/ggml-cuda/ggml-cuda.cu": "compares the function pointer, no call"}
for root in ("src", "ggml/src", "common", "tools"):
    for d, _, fs in os.walk(f"{TREE}/{root}"):
        for f in fs:
            if not f.endswith((".cpp", ".cu", ".c", ".h", ".cuh")): continue
            p = os.path.join(d, f); rel = os.path.relpath(p, TREE)
            for i, l in enumerate(open(p, errors="replace")):
                code = l.split("//", 1)[0]
                if re.search(r"iface\.alloc_buffer\b", code) and rel not in SIDE_OK:
                    bad.append(f"{rel}:{i + 1}: a buffer type's alloc_buffer called past ggml_backend_buft_alloc_buffer: {l.strip()[:100]}")

# (3) pinned memory outside any buffer: reviewed sites per file (count)
REVIEWED = {
    "ggml/src/ggml-cuda/ggml-cuda.cu": (9, "host_malloc (behind the door), the registered heap and its chunks (behind the door), the xstage block's register (under "
                                           "its ask), a device-sized probe pair (freed at once, at start), registers in place of memory that exists (the model's "
                                           "own bytes, a pool chunk), and ggml_cuda_host_alloc_mapped_fork (check 3b)"),
    "ggml/src/ggml-cuda/batch-copy.cu": (1, "registers a buffer that came through the door"),
    "ggml/src/ggml-cuda/allreduce.cu": (1, "upstream's all-reduce exchange buffer (not on the fork's paths)"),
}
seen = {}
for d, _, fs in os.walk(f"{TREE}/ggml/src"):
    for f in fs:
        if not f.endswith((".cpp", ".cu", ".c", ".cuh", ".h")) or "/vendors" in d: continue   # vendors/: the HIP and MUSA name maps
        p = os.path.join(d, f); rel = os.path.relpath(p, TREE)
        for l in open(p, errors="replace"):
            code = l.split("//", 1)[0]
            if re.search(r"\b(cudaHostAlloc|cudaMallocHost|cudaHostRegister)\s*\(", code):
                seen[rel] = seen.get(rel, 0) + 1
for rel, n in sorted(seen.items()):
    want = REVIEWED.get(rel, (0, ""))[0]
    if n > want:
        bad.append(f"{rel}: {n} pinned host allocations outside a buffer, {want} reviewed: review the new one (does it ask the RAM pool?) and add it here")
# (3b) bug-log 40 (t29): mapped pinned memory outside a buffer (cudaHostAlloc: a bell, a ring, a request slot, a staging block) is allocated in one place, which
# asks the pool whatever the size. Size was never a reason to pass the pool by: "small" (the bells, one pm_req record) and "fixed by the cards" (the staging
# rings) were reviewed reasons here, and the driver maps 2 MiB for a record of 40 bytes; the INV counts every mapping of a pool block or more
ha = []
for d, _, fs in os.walk(f"{TREE}/ggml/src"):
    for f in fs:
        if not f.endswith((".cpp", ".cu", ".c", ".cuh", ".h")) or "/vendors" in d: continue
        pth = os.path.join(d, f); rel = os.path.relpath(pth, TREE)
        if rel == "ggml/src/ggml-cuda/allreduce.cu": continue   # upstream
        for i, l in enumerate(open(pth, errors="replace")):
            if re.search(r"\bcudaHostAlloc\s*\(", l.split("//", 1)[0]): ha.append((rel, i + 1))
cu = open(f"{TREE}/ggml/src/ggml-cuda/ggml-cuda.cu", errors="replace").read()
mh = re.search(r"cudaError_t ggml_cuda_host_alloc_mapped_fork\((.*?)\n\}", cu, re.S)
hb = mh.group(1) if mh else ""
if "ggml_backend_host_ask_pinned_fork(" not in hb or "ggml_pheap_lent_fork(false)" not in hb or "cudaHostAlloc(" not in hb:
    bad.append("ggml/src/ggml-cuda/ggml-cuda.cu: ggml_cuda_host_alloc_mapped_fork does not ask the RAM pool around its cudaHostAlloc")
if len(ha) != 1 or ha[0][0] != "ggml/src/ggml-cuda/ggml-cuda.cu":
    bad.append(f"cudaHostAlloc called outside ggml_cuda_host_alloc_mapped_fork: {ha}")
be = open(f"{TREE}/ggml/src/ggml-backend.cpp", errors="replace").read()
if not re.search(r"ggml_backend_host_ask_pinned_fork\(size_t size, size_t \* gave\) \{ return host_ask\(size, true, gave\); \}", be):
    bad.append("ggml/src/ggml-backend.cpp: the pinned ask must mark whatever the size (host_ask(size, true, gave))")

# (4) bug-log 40: host memory kept past a request outside any buffer (a thread's bounce buffer, a slot's checkpoint, a saved prompt state) asks the door
# before it allocates and clears the mark after. Each kept site, by the function that allocates it:
KEPT = {"src/llama-rowread-fork.cpp": r"uint8_t \* page_alloc\(size_t n\) \{(.*?)\n\}",
        "common/common.cpp": r"void common_prompt_checkpoint::update_tgt\((.*?)\n\}",
        "common/common.cpp#dft": r"void common_prompt_checkpoint::update_dft\((.*?)\n\}",
        "tools/server/server-slot-sched.cpp": r"(const bool asked = ggml_backend_host_ask_fork\(state_size_tgt \+ state_size_dft\);.*?ggml_pheap_lent_fork\(false\))"}
# bug-log 40 (t25): tables sized by the graph and kept across requests ask the door too (the allocator's node and leaf tables and stored plans, CUDA's graph table)
KEPT["ggml/src/ggml-rampool-fork.cpp"] = r"(const bool asked = ggml_backend_host_ask_fork\(cap \+ 3 \* RP_SECTOR\);.*?ggml_pheap_lent_fork\(false\))"   # the readers' run buffers, between reads
KEPT["ggml/src/ggml-alloc.c"] = r"static void \* galloc_kept_alloc\((.*?)\n\}"
KEPT["src/llama-moecache-fork.cpp#bellctx"] = r"(const bool asked = ggml_backend_host_ask_fork\(GGML_PAD\(ip\.mem_size, GGML_MEM_ALIGN\)\);\s*g_bell_gctx = ggml_init\(ip\);.*?ggml_pheap_lent_fork\(false\))"   # the bells' host-chain graph context: kept until the next graph build
KEPT["ggml/src/ggml-cuda/ggml-cuda.cu"] = r"(const bool asked = ggml_backend_host_ask_fork\(sizeof\(ggml_cuda_graph::node_properties\).*?ggml_pheap_lent_fork\(false\))"
alloc_c = open(f"{TREE}/ggml/src/ggml-alloc.c", errors="replace").read()
for what in ("galloc->node_allocs = ", "galloc->leaf_allocs = ", "p->na   = ", "p->la   = ", "p->need = "):
    m = re.search(re.escape(what) + r"[^;]*;", alloc_c)
    if not m or "galloc_kept_alloc(" not in m.group(0):
        bad.append(f"ggml/src/ggml-alloc.c: {what.strip()} is allocated past the door (galloc_kept_alloc)")
# (5) no ask or mark under a size rule (t25: the small cross-card staging blocks skipped the ask, `small ? 0 : ask`, while the ledger counts them)
for d, _, fs in os.walk(f"{TREE}/ggml/src"):
    for f in fs:
        if not f.endswith((".cpp", ".cu", ".c")): continue
        p = os.path.join(d, f); rel = os.path.relpath(p, TREE)
        for i, l in enumerate(open(p, errors="replace")):
            code = l.split("//", 1)[0]
            if re.search(r"\?\s*0\s*:\s*ggml_backend_host_(pin_)?ask_fork\(|if\s*\(\s*!?\s*small\s*\)\s*\{\s*ggml_pheap_lent_fork\(true\)", code):
                bad.append(f"{rel}:{i + 1}: the pool's ask skipped by a size rule: {l.strip()[:100]}")
for rel, rx in KEPT.items():
    f = rel.split("#")[0]
    m = re.search(rx, open(f"{TREE}/{f}", errors="replace").read(), re.S)
    body = m.group(1) if m else ""
    if "ggml_backend_host_ask_fork(" not in body or "ggml_pheap_lent_fork(false)" not in body:
        bad.append(f"{rel}: host memory kept past a request is not asked of the RAM pool (ggml_backend_host_ask_fork ... ggml_pheap_lent_fork(false))")

# (6) bug-log 40 (t28): a backend's pinned allocator reached by proc address (the bells' "ggml_backend_bell_alloc", host-mapped memory a card reads by pointer)
# is called only through bell_pin_alloc, which asks the pool first: the REVIEWED count above saw the cudaHostAlloc in moe-bell.cu as "small", 14 x 2 MiB were
# the INV's last outside bytes
mc = open(f"{TREE}/src/llama-moecache-fork.cpp", errors="replace").read()
m = re.search(r"static void \* bell_pin_alloc\((.*?)\n\}", mc, re.S)
if not m or "ggml_backend_host_ask_pinned_fork(" not in m.group(1) or "ggml_pheap_lent_fork(false)" not in m.group(1):
    bad.append("src/llama-moecache-fork.cpp: bell_pin_alloc does not ask the RAM pool (ggml_backend_host_ask_pinned_fork ... ggml_pheap_lent_fork(false))")
for d in ("src", "common", "tools"):
    for dp, _, fs in os.walk(f"{TREE}/{d}"):
        for f in fs:
            if not f.endswith((".cpp", ".c", ".h")): continue
            pth = os.path.join(dp, f); rel = os.path.relpath(pth, TREE)
            txt = open(pth, errors="replace").read()
            if '"ggml_backend_bell_alloc"' not in txt: continue
            body = m.group(1) if (m and rel == "src/llama-moecache-fork.cpp") else ""
            for i, l in enumerate(txt.replace(body, "").split("\n")):
                code = l.split("//", 1)[0]
                if re.search(r"\balloc\s*\(\s*dev\s*,", code):
                    bad.append(f"{rel}: a bell allocated past bell_pin_alloc: {l.strip()[:100]}")

# (7) bug-log 47: the full ask (ggml_backend_host_pin_ask_fork: a shrink of the pool by the bytes, whatever RAM is free) is called only inside the floor-aware
# ask in ggml-backend.cpp. A direct call freed a whole pool chunk (about 1 GiB) for 30 MiB of driver mappings and for 1 MiB staging blocks
for d in ("src", "common", "tools", "ggml/src"):
    for dp, _, fs in os.walk(f"{TREE}/{d}"):
        for f in fs:
            if not f.endswith((".cpp", ".cu", ".c", ".h", ".cuh")): continue
            pth = os.path.join(dp, f); rel = os.path.relpath(pth, TREE)
            if rel == "ggml/src/ggml-backend.cpp": continue
            for i, l in enumerate(open(pth, errors="replace")):
                if re.search(r"ggml_backend_host_pin_ask_fork\s*\(", l.split("//", 1)[0]):
                    bad.append(f"{rel}:{i + 1}: the pool's full ask called past the floor-aware one (ggml_backend_host_ask_fork): {l.strip()[:100]}")

for b in bad: print(f"FAIL: {b}")
if bad: sys.exit(1)
print(f"test_host_alloc_one_door_lint: host buffers ask the RAM pool in one place; {sum(seen.values())} reviewed pinned sites outside buffers")
