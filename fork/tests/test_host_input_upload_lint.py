"""bug-log 29 class: an async upload whose host source the caller rewrites before the copy ran. The scheduler queues a user input that sits in host memory
(positions, masks, the layer-major state rows) as an async upload on the card's stream, behind everything queued there; the copy reads the host bytes when it
runs. Layer-major queues its chunks' graphs back to back with no synchronize between them, so chunk 3's set_inputs rewrote the host input memory while chunk 2's
upload still waited behind chunk 1: chunk 2's KV cells held chunk 3's rows (kv-dump, rel_ergo_t15, row 8000 = the passes run's row 13728 bit for bit).
Checks: (1) every async upload from host memory in the scheduler's input copy marks the backend pending (ggml_backend_sched_in_mark for user inputs,
h2d_pending for CPU split outputs); (2) the settle waits for the marked uploads and a scheduler synchronize clears the marks; (3) every set_inputs call in the
engine settles first (the training path through ggml_opt is reviewed: its graph runs synchronously). ENGINE_TREE: default /p/bw/build-tmp/k31ds.
run: python3 fork/tests/test_host_input_upload_lint.py"""
import os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
bad = []
src = open(f"{TREE}/ggml/src/ggml-backend.cpp", errors="replace").read()

# (1) the input copy: each set_tensor_async / upload of a host source is followed, inside its branch, by a pending mark
m = re.search(r"\nstatic void ggml_backend_sched_copy_input\((.*?)\n\}\n", src, re.S)
if not m:
    bad.append("ggml_backend_sched_copy_input not found")
else:
    body = m.group(1)
    for mm in re.finditer(r"ggml_backend_tensor_set_async\(split_backend, input_cpy, input->data", body):
        tail = body[mm.end():mm.end() + 1200]
        end = tail.find("return;")
        branch = tail[:end if end >= 0 else len(tail)]
        if "ggml_backend_sched_in_mark(" not in branch:
            line = src[:src.find(body) + mm.start()].count("\n") + 1
            bad.append(f"ggml-backend.cpp:{line}: an async upload of host input memory without a pending mark (the caller may rewrite the source before it runs)")

# (2) the settle and the synchronize
s = re.search(r"\nextern \"C\" GGML_API void ggml_backend_sched_inputs_settle_fork\(ggml_backend_sched_t sched\) \{(.*?)\n\}\n", src, re.S)
if not s or "ggml_backend_event_synchronize(sched->in_ev[b])" not in s.group(1) or "sched->in_pending = 0" not in s.group(1):
    bad.append("ggml_backend_sched_inputs_settle_fork does not wait for the marked uploads and clear the marks")
# the record: every split's input copies (its own and those issued ahead for the next split) are followed by the event record
if src.count("ggml_backend_sched_in_record(sched);") < 2:
    bad.append("the split loop does not record the upload event behind a split's input copies (own and ahead)")
y = re.search(r"\nvoid ggml_backend_sched_synchronize\(ggml_backend_sched_t sched\) \{(.*?)\n\}\n", src, re.S)
if not y or "in_pending = 0" not in y.group(1):
    bad.append("ggml_backend_sched_synchronize does not clear the upload marks")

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
