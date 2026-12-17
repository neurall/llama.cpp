#!/usr/bin/env python3
# Windows ggml-cuda.dll / ggml-hip.dll built on Linux with clang, host side only: the GPU code ships as kernel files (kernels/nv, kernels/amd), so each .cu file
# needs only its launch stubs and kernel registration. clang emits the registration only with a GPU binary, so a dummy one is given (no embedded fallback).
# Usage (inside the llama-xwin image): hostonly.py cuda|hip TREE COMPILE_COMMANDS OUTDIR BASE_LIB. Python 3.6 (EL8).
import json, os, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
mode, tree, cc, out, base_lib = sys.argv[1:6]
X = os.environ["XWIN_ROOT"]
obj = os.path.join(out, mode + "obj"); os.makedirs(obj, exist_ok=True)
ents = [e for e in json.load(open(cc)) if "/ggml-cuda/" in e["file"] and e["file"].endswith((".cu", ".cpp"))]
sysinc = ["msvc/include", "sdk/Include/ucrt", "sdk/Include/um", "sdk/Include/shared"]
dummy = os.path.join(X, "empty.fatbin")
if mode == "cuda":
    # clang-cl; -fclang-abi-compat=17: clang 18+ mangles template parameter types (Tn...), nvcc (the kernel files) does not
    base = ["clang-cl", "--target=x86_64-pc-windows-msvc", "/EHsc", "/std:c++17", "/O2", "/MD", "-w", "-DNOMINMAX", "-DNDEBUG", f"-I{X}/cuda/include/cccl", f"-I{X}/cuda/include"]
    base += [y for d in sysinc for y in ("/imsvc", f"{X}/{d}")]
    gpu = ["-x", "cuda", "--cuda-host-only", f"--cuda-path={X}/cuda", "--cuda-gpu-arch=sm_75", "-Wno-unknown-cuda-version",
           "-Xclang", "-fcuda-include-gpubinary", "-Xclang", dummy, "-Xclang", "-fclang-abi-compat=17"]
    oflag = lambda src, o: ["/c", src, f"/Fo{o}"]
    libs = [f"/libpath:{X}/cuda/lib/x64", "cudart.lib", "cublas.lib", "cublasLt.lib", "cuda.lib"]
else:
    # W10's own HIP build flags (clang++ with the MSVC target); the .hsaco files come from clang as well, so its own mangling matches
    base = ["clang++", "--target=x86_64-pc-windows-msvc", "-std=c++17", "-O3", "-w", "-DNOMINMAX", "-DNDEBUG", "-D_DLL", "-D_MT", "-D_CRT_SECURE_NO_WARNINGS",
            "-Xclang", "--dependent-lib=msvcrt", "-Xclang", "-fno-cuda-host-device-constexpr"]
    base += [y for d in sysinc for y in ("-idirafter", f"{X}/{d}")]   # after clang's cuda_wrappers
    gpu = ["-x", "hip", "--cuda-host-only", f"--rocm-path={X}/rocm", "--offload-arch=gfx1103", "-Xclang", "-fcuda-include-gpubinary", "-Xclang", dummy]
    oflag = lambda src, o: ["-c", src, "-o", o]
    libs = [f"/libpath:{X}/rocm/lib", "amdhip64.lib", "hipblas.lib", "rocblas.lib", "clang_rt.builtins-x86_64.lib"]
base += [f"-I{tree}/ggml/src", f"-I{tree}/ggml/include"]
if mode == "cuda":   # the host arch list of the kernel files (CUB's dispatch, ggml's launch tuning), written by the configure
    base += ["/FI" + os.path.join(os.path.dirname(os.path.abspath(cc)), "ggml", "src", "ggml-cuda", "kf-host-archs.h")]
base += ["-DGGML_KF_HOST_ONLY"]   # kfile-fork.cpp: no embedded images, so kernel files of other device code stop the run with a clear message
base += [f"-I{os.path.join(os.path.dirname(os.path.abspath(cc)), 'ggml', 'src', 'ggml-cuda' if mode == 'cuda' else 'ggml-hip')}"]   # kf-stamp.h, written by the configure

def one(e):
    o = os.path.join(obj, os.path.basename(e["file"]).rsplit(".", 1)[0] + ".obj")
    defs = [x for x in shlex.split(e["command"]) if x.startswith("-D") and not x.startswith(("-D_GNU", "-D_XOPEN", "-D__cuda"))]
    lang = gpu if e["file"].endswith(".cu") or mode == "hip" else []   # HIP compiles kfile-fork.cpp as HIP too
    r = subprocess.run(base + defs + lang + oflag(e["file"], o), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, cwd=tree)
    return e["file"], r.returncode, r.stdout[-700:]

bad = 0
with ThreadPoolExecutor(os.cpu_count()) as p:
    for i, (f, rc, msg) in enumerate(p.map(one, ents)):
        if rc: bad += 1; print("FAIL", os.path.basename(f), *msg.strip().splitlines()[-4:], sep="\n  ", flush=True)
        if i % 32 == 0: print(f"[{i + 1}/{len(ents)}] {mode} {os.path.basename(f)}", flush=True)
print(f"{mode}: {len(ents) - bad}/{len(ents)} compiled", flush=True)
if bad: sys.exit(1)
objs = sorted(os.path.join(obj, f) for f in os.listdir(obj) if f.endswith(".obj"))
if mode == "cuda":   # clang calls the runtime's registration by its own names; kfile-fork.cpp takes them as ggml_kf_* (HIP's take the real names on Windows)
    ren = os.path.join(out, "kf-renames.txt")
    open(ren, "w").write("\n".join(f"__cuda{a} ggml_kf_{b}" for a, b in (("RegisterFatBinary", "register_fatbin"), ("RegisterFatBinaryEnd", "register_fatbin_end"),
                         ("UnregisterFatBinary", "unregister_fatbin"), ("RegisterFunction", "register_function"), ("RegisterVar", "register_var"))) + "\n")
    with ThreadPoolExecutor(os.cpu_count()) as p:
        list(p.map(lambda o: subprocess.run(["llvm-objcopy", "--redefine-syms=" + ren, o], check=True), [o for o in objs if not o.endswith("kfile-fork.obj")]))
dll = os.path.join(out, f"ggml-{mode}.dll")
r = subprocess.run(["/usr/bin/lld-link", "/nologo", "/dll", f"/out:{dll}", f"/implib:{dll[:-4]}.lib"] + objs + [base_lib,
                    f"/libpath:{X}/msvc/lib/x64", f"/libpath:{X}/sdk/Lib/ucrt/x64", f"/libpath:{X}/sdk/Lib/um/x64"] + libs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
print(r.stdout[-3000:], flush=True)
if r.returncode: sys.exit(r.returncode)
print(f"{dll}: {os.path.getsize(dll) >> 20} MiB", flush=True)
