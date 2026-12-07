"""bug-log 29 class: an async copy whose host bytes someone else touches before it ran. A copy between host memory and a card is queued on the card's stream and
touches its host bytes when the stream gets there. Layer-major queues its chunks' graphs back to back with no synchronize between them, so chunk 3's set_inputs
rewrote the host input memory while chunk 2's upload still waited behind chunk 1 (kv-dump, rel_ergo_t15, row 8000 = the passes run's row 13728 bit for bit).
The design (branch robust): the host hazard map (ggml/src/ggml-hazard-fork.h; unit test tests/test-hazard-fork.cpp). Checks:
(1) the backend interface's async copies, drains and events are called only inside their doors in ggml-backend.cpp, and each door talks to the map;
(2) the scheduler keeps the host range of every input it uploads async, records the batch's event behind a split's copies, and the settle asks the map;
(3) every set_inputs call in the engine settles first (inputs are written through raw pointers; the training path through ggml_opt is reviewed);
(4) raw async copies in the CUDA backend outside the interface's own functions are a reviewed count: a new one fails until it is classified.
ENGINE_TREE: default /p/bw/build-tmp/k31ds. run: python3 fork/tests/test_host_input_upload_lint.py"""
import os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
bad = []
src = open(f"{TREE}/ggml/src/ggml-backend.cpp", errors="replace").read()

def fn_of(pos):
    """the name of the function (a line starting at column 0 with an opening brace) that holds pos"""
    heads = [m for m in re.finditer(r"^(?!//)[A-Za-z_][^\n;]*?\b(\w+)\([^;{]*\)\s*(?:const\s*)?\{[^\n]*$", src[:pos], re.M)]
    return heads[-1].group(1) if heads else "?"

# (1) the doors: interface call -> the functions allowed to make it, and what each must say to the map
DOORS = {
    "set_tensor_async":    ({"ggml_backend_tensor_set_async"}, "ggml_hz_op hz(backend, data"),
    "get_tensor_async":    ({"ggml_backend_tensor_get_async"}, "ggml_hz_op hz(backend, data"),
    "set_tensor_2d_async": ({"ggml_backend_tensor_set_2d_async"}, "ggml_hz_op hz(backend, data"),
    "get_tensor_2d_async": ({"ggml_backend_tensor_get_2d_async"}, "ggml_hz_op hz(backend, data"),
    "cpy_tensor_async":    ({"ggml_backend_cpy_tensor_async_hz"}, "ggml_hz_op hz_s("),
    "synchronize":         ({"ggml_backend_synchronize", "ggml_hz_wait"}, "g_hz.passed("),
    "event_record":        ({"ggml_backend_event_record", "ggml_hz_record", "ggml_hz_wait"}, "g_hz.close("),
    "event_synchronize":   ({"ggml_backend_event_synchronize", "ggml_hz_wait"}, "g_hz.passed("),
}
for name, (allowed, word) in DOORS.items():
    calls = list(re.finditer(r"iface\." + name + r"\(", src))
    if not calls:
        bad.append(f"no call of iface.{name} found (the lint is out of date)")
    for m in calls:
        f, line = fn_of(m.start()), src[:m.start()].count("\n") + 1
        if f not in allowed:
            bad.append(f"ggml-backend.cpp:{line}: iface.{name} called in {f}, outside its door ({', '.join(sorted(allowed))}): the hazard map does not see it")
            continue
        body = src[max(0, m.start() - 2500):m.end() + 800]
        if word not in body:
            bad.append(f"ggml-backend.cpp:{line}: the door {f} does not tell the hazard map ({word})")
for door, word in (("ggml_backend_tensor_set", "ggml_backend_host_touch_fork((const char *) tensor->data + offset, size, 1)"),
                   ("ggml_backend_tensor_get", "ggml_backend_host_touch_fork(data, size, 1)"),
                   ("ggml_backend_buffer_free", "ggml_backend_host_touch_fork(buffer->iface.get_base(buffer), buffer->size, 1)")):
    m = re.search(r"\nvoid " + door + r"\((.*?)\n\}\n", src, re.S)
    if not m or word not in m.group(1):
        bad.append(f"{door} does not ask the hazard map before it touches host bytes ({word})")

# (2) the scheduler: the range of each async input upload is kept, the batch event recorded, the settle asks about the ranges, a synchronize clears them
m = re.search(r"\nstatic void ggml_backend_sched_copy_input\((.*?)\n\}\n", src, re.S)
if not m:
    bad.append("ggml_backend_sched_copy_input not found")
else:
    body = m.group(1)
    ups = list(re.finditer(r"ggml_backend_tensor_set_async\(split_backend, input_cpy, input->data", body))
    if len(ups) < 2:
        bad.append("ggml_backend_sched_copy_input: the async input uploads were not found (the lint is out of date)")
    for mm in ups:
        tail = body[mm.end():mm.end() + 1200]
        end = tail.find("return;")
        if "ggml_backend_sched_in_mark(sched, input)" not in tail[:end if end >= 0 else len(tail)]:
            line = src[:src.find(body) + mm.start()].count("\n") + 1
            bad.append(f"ggml-backend.cpp:{line}: an async upload of host input memory whose range the scheduler does not keep (the caller may rewrite the source before it runs)")
s2 = re.search(r"\nextern \"C\" GGML_API void ggml_backend_sched_inputs_settle_fork\(ggml_backend_sched_t sched\) \{(.*?)\n\}\n", src, re.S)
if not s2 or "ggml_backend_host_touch_fork(r.first, r.second, 1)" not in s2.group(1) or "in_host->clear()" not in s2.group(1):
    bad.append("ggml_backend_sched_inputs_settle_fork does not ask the hazard map about the uploaded inputs' ranges")
if src.count("ggml_backend_sched_in_record(sched);") < 2:
    bad.append("the split loop does not record the upload event behind a split's input copies (own and ahead)")
y = re.search(r"\nvoid ggml_backend_sched_synchronize\(ggml_backend_sched_t sched\) \{(.*?)\n\}\n", src, re.S)
if not y or "in_host->clear()" not in y.group(1):
    bad.append("ggml_backend_sched_synchronize does not clear the kept input ranges")

# (4) raw async copies in the CUDA backend: the interface's own functions are behind the doors; the rest are reviewed by count (2026-12-07, 8c827c326 + robust):
# kernels' device-to-device copies on the backend's stream, the pool's and the stream ring's DMAs (range map of the pool, src/llama-poolalloc-fork.h), id lists
# from pageable memory (read at the call). A new one: classify it (host side? which stream? who may touch the host bytes before it ran?), then raise the count.
RAW_REVIEWED = {"ggml-cuda.cu": 42, "allreduce.cu": 8, "mmq.cu": 5, "cpy.cu": 3, "mmf.cu": 3, "batch-copy.cu": 2, "concat.cu": 2, "mmvq.cu": 2,
                "argsort.cu": 1, "count-equal.cu": 1, "solve_tri.cu": 1, "top-k.cu": 1}
cdir = f"{TREE}/ggml/src/ggml-cuda"
for f in sorted(os.listdir(cdir)):
    if not f.endswith((".cu", ".cuh", ".cpp")):
        continue
    n = len(re.findall(r"cudaMemcpyAsync|cudaMemcpy2DAsync|cudaMemsetAsync", open(os.path.join(cdir, f), errors="replace").read()))
    if n > RAW_REVIEWED.get(f, 0):
        bad.append(f"ggml-cuda/{f}: {n} raw async copies, {RAW_REVIEWED.get(f, 0)} reviewed: classify the new one against the hazard map and the pool's range map")

# (3) every caller of set_inputs settles within the 6 lines before it
REVIEWED = {("src/llama-context.cpp", "ggml_opt_alloc(opt_ctx, train);")}   # training: ggml_opt's own scheduler, graph computed synchronously
for root, _, files in os.walk(f"{TREE}/src"):
    for f in files:
        if not f.endswith(".cpp"):
            continue
        path = os.path.join(root, f)
        rel = os.path.relpath(path, TREE)
        lines = open(path, errors="replace").read().split("\n")
        for i, l in enumerate(lines):
            code = l.split("//", 1)[0]
            if not re.search(r"(->|\.)set_inputs\(", code) or "::set_inputs" in code:
                continue
            before = "\n".join(lines[max(0, i - 6):i])
            if "ggml_backend_sched_inputs_settle_fork(" in before:
                continue
            if any(rel == r and k in "\n".join(lines[max(0, i - 3):i]) for r, k in REVIEWED):
                continue
            bad.append(f"{rel}:{i + 1}: set_inputs without ggml_backend_sched_inputs_settle_fork before it (an earlier graph's upload may still read that memory)")

for b in bad:
    print("FAIL", b)
print("ok" if not bad else f"{len(bad)} problem(s)")
sys.exit(1 if bad else 0)
