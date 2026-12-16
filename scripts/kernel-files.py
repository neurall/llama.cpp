#!/usr/bin/env python3
"""Kernel files of a configured build tree, on Linux or Windows, with only the compilers that tree already uses.

    python scripts/kernel-files.py BUILD_DIR OUT_DIR [--archs 86 89 120a | gfx1100 gfx1103] [--jobs N]

BUILD_DIR is a configured (cmake) tree with CMAKE_EXPORT_COMPILE_COMMANDS=ON:
  - CUDA (GGML_CUDA=ON):     OUT_DIR/kernels/nv/sm<arch>/<source>.fatbin and kernels/nv/kernels.idx (nvcc, cuobjdump)
  - HIP  (GGML_HIP=ON):      OUT_DIR/kernels/amd/<gfx>/<source>.hsaco and kernels/amd/kernels.idx (the tree's clang)
  - Vulkan (GGML_VULKAN_KERNEL_FILES=ON, built): OUT_DIR/kernels/vk/<shader>.spv, copied from the tree
Unpack the folder kernels/ beside the ggml-cuda / ggml-hip / ggml-vulkan module; the loader (ggml-cuda/kfile-fork.cpp) takes a file only when
kernels.idx names the device code of the module (the "rev" line, kf-stamp.txt of the tree).

A kernel file already in OUT_DIR is kept: one this script compiled is compiled again only when a source or header of the tree is newer
(its depfile); one without a depfile (unpacked from kernels.zip) is kept while kernels.idx carries this tree's stamp. Missing ones are compiled.
"""
import argparse, glob, json, os, re, shlex, shutil, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

WIN = os.name == "nt"


def split(cmd):
    # Windows commands keep their backslashes and quotes: tokens are joined back as they were written
    return cmd.split() if WIN and '"' not in cmd else shlex.split(cmd, posix=not WIN)


def join(tokens):
    return " ".join(tokens if WIN else map(shlex.quote, tokens))


def q(path):
    return subprocess.list2cmdline([path]) if WIN else path


def cache(build, key):
    m = re.search(rf"^{key}:[A-Z]+=(.*)$", open(os.path.join(build, "CMakeCache.txt"), encoding="utf-8", errors="replace").read(), re.M)
    return m.group(1).strip() if m else ""


def stamp_of(build, kind):
    try:
        return open(os.path.join(build, "ggml", "src", "ggml-cuda" if kind == "nv" else "ggml-hip", "kf-stamp.txt")).read().strip()
    except OSError:
        return ""


def idx_rev(folder):
    try:
        with open(os.path.join(folder, "kernels.idx")) as f:
            line = f.readline().split()
        return line[1] if len(line) == 2 and line[0] == "rev" else ""
    except OSError:
        return ""


def stale(out, root, same_rev):
    """compile again: missing; compiled here and older than a source or header of the tree; or not compiled here and of other device code"""
    if not os.path.exists(out):
        return True
    try:
        text = open(out + ".d", encoding="utf-8", errors="replace").read().replace("\\\n", " ")
    except OSError:
        return not same_rev
    t = os.path.getmtime(out)
    root = os.path.normcase(os.path.abspath(root))
    for d in text.split(": ", 1)[-1].split():   # "target: deps" (": " also with a Windows drive letter in the target)
        p = os.path.normcase(os.path.abspath(d))
        if p.startswith(root) and os.path.exists(p) and os.path.getmtime(p) > t:
            return True
    return False


def nv_command(cmd, arch, out):
    """an nvcc compile of the tree made into the device code of one architecture: no host object, the tree's arch list and output replaced"""
    t, o, i = split(cmd), [], 0
    while i < len(t):
        x = t[i]
        if x in ("-c", "-MD", "ccache", "sccache") or x.startswith(("--generate-code=", "-gencode=", "-arch=")):
            i += 1
            continue
        if x in ("-o", "-gencode", "--generate-code", "-arch", "-Xcicc", "-MF", "-MT"):
            i += 2
            continue
        o.append(x)
        i += 1
    return o + ["--fatbin", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-MD", "-MF", q(out + ".d"), "-o", q(out)]


def amd_command(cmd, gfx, out):
    """a HIP clang compile of the tree made into the code object of one target"""
    t, o, i = split(cmd), [], 0
    while i < len(t):
        x = t[i]
        if x.startswith(("--offload-arch=", "--offload-jobs=", "--amdgpu-target=")) or x in ("-MD", "-MMD", "ccache", "sccache"):
            i += 1
            continue
        if x in ("-o", "-MF", "-MT", "--offload-arch"):
            i += 2
            continue
        o.append(x)
        i += 1
    return o + ["--cuda-device-only", "--no-gpu-bundle-output", f"--offload-arch={gfx}", "-o", q(out),
                "-Xclang", "-dependency-file", "-Xclang", q(out + ".d"), "-Xclang", "-MT", "-Xclang", q(out)]


def elf_symbol_names(blob):
    """kernel and device variable names of an ELF code object: its FUNC and OBJECT symbols"""
    shoff, = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, _ = struct.unpack_from("<HHH", blob, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", blob, shoff + k * shentsize) for k in range(shnum)]
    out = set()
    for _n, typ, _f, _a, off, size, link, _i, _al, _e in sh:
        if typ != 2:   # SHT_SYMTAB
            continue
        so = sh[link][4]
        for k in range(size // 24):
            nm, info = struct.unpack_from("<IB", blob, off + k * 24)
            if (info & 15) in (1, 2) and nm:
                n = blob[so + nm:blob.index(b"\0", so + nm)].decode()
                if n and n[0] not in ".$":
                    out.add(n)
    return out


def nv_names(folder, cuobjdump):
    out = {}
    with tempfile.TemporaryDirectory() as t:
        for f in sorted(glob.glob(os.path.join(folder, "*.fatbin"))):
            subprocess.run([cuobjdump, "-xelf", "all", f], cwd=t, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            for c in glob.glob(os.path.join(t, "*.cubin")):
                out.setdefault(os.path.basename(f)[:-7], set()).update(elf_symbol_names(open(c, "rb").read()))
                os.unlink(c)
    return out


def amd_names(folder):
    return {os.path.basename(f)[:-6]: elf_symbol_names(open(f, "rb").read()) for f in sorted(glob.glob(os.path.join(folder, "*.hsaco")))}


def write_index(top, folders, names_of, stamp):
    """kernels.idx: "rev <stamp>", "<source> <name>" from the first folder, then "<folder>/<source> <name>" for every other folder's name
    that differs (files of another OS or CUB's architecture tag); the loader matches names by their OS-neutral form"""
    ref = names_of(folders[0])
    lines = [f"{s} {k}" for s in sorted(ref) for k in sorted(ref[s])]
    for f in folders[1:]:
        for s, ks in sorted(names_of(f).items()):
            lines += [f"{os.path.basename(f)}/{s} {k}" for k in sorted(ks - ref.get(s, set()))]
    with open(os.path.join(top, "kernels.idx"), "w", newline="\n") as fh:
        fh.write(f"rev {stamp}\n" + "\n".join(lines) + "\n")
    print(f"{top}/kernels.idx: {len(lines)} names, stamp {stamp}", flush=True)


def gpu_kernels(build, out, kind, archs, jobs):
    cc = json.load(open(os.path.join(build, "compile_commands.json")))
    ents = [e for e in cc if e["file"].endswith(".cu") and re.search(r"[\\/]ggml-cuda[\\/]", e["file"])]
    stamp = stamp_of(build, kind)
    if not ents or not stamp:
        sys.exit(f"{build}: no ggml-cuda sources in compile_commands.json or no kf-stamp.txt (configure with CMAKE_EXPORT_COMPILE_COMMANDS=ON)")
    if not archs:
        if kind == "nv":
            archs = [re.match(r"\d+[af]?", a).group(0) for a in re.split(r"[;,]", cache(build, "CMAKE_CUDA_ARCHITECTURES")) if re.match(r"\d", a)]
        else:
            archs = [a for a in re.split(r"[;,]", cache(build, "GPU_TARGETS") or cache(build, "CMAKE_HIP_ARCHITECTURES")) if a]
    if not archs:
        sys.exit(f"{build}: no architectures in CMakeCache.txt; give --archs")
    top = os.path.join(out, "kernels", kind)
    root = cache(build, "CMAKE_HOME_DIRECTORY") or os.path.dirname(os.path.abspath(build))
    same = idx_rev(top) == stamp
    jobs_list, folders = [], []
    for a in archs:
        d = os.path.join(top, f"sm{a}" if kind == "nv" else a)
        os.makedirs(d, exist_ok=True)
        folders.append(d)
        for e in ents:
            o = os.path.join(d, os.path.basename(e["file"])[:-3] + (".fatbin" if kind == "nv" else ".hsaco"))
            if stale(o, root, same):
                c = nv_command(e["command"], a, o + ".part") if kind == "nv" else amd_command(e["command"], a, o + ".part")
                jobs_list.append((e["directory"], c, o))
    print(f"{kind}: {len(jobs_list)} kernel files to compile, {len(ents) * len(archs) - len(jobs_list)} kept ({len(ents)} sources x {len(archs)} architectures)", flush=True)

    def run(j):
        cwd, c, o = j
        r = subprocess.run(join(c) if WIN else c, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)   # Python 3.6: the release images
        if r.returncode:
            return f"{o}: {(r.stderr or r.stdout).strip()[-600:]}"
        if os.path.exists(o + ".part.d"):
            os.replace(o + ".part.d", o + ".d")
        os.replace(o + ".part", o)
        return ""

    bad = []
    with ThreadPoolExecutor(jobs) as p:
        for k, err in enumerate(p.map(run, jobs_list)):
            if err:
                bad.append(err)
                print("FAILED", err, flush=True)
            if (k + 1) % 50 == 0:
                print(f"{kind}: {k + 1}/{len(jobs_list)}", flush=True)
    if bad:
        sys.exit(f"{kind}: {len(bad)} files failed; they are compiled again on the next run")
    if kind == "nv":
        nvcc = split(ents[0]["command"])[0].strip('"')
        tool = os.path.join(os.path.dirname(nvcc), "cuobjdump" + (".exe" if WIN else ""))
        write_index(top, folders, lambda f: nv_names(f, tool if os.path.exists(tool) else "cuobjdump"), stamp)
    else:
        write_index(top, folders, amd_names, stamp)


def vk_kernels(build, out):
    src = os.path.join(build, "ggml", "src", "ggml-vulkan", "vulkan-shaders.spv")
    files = glob.glob(os.path.join(src, "*.spv"))
    if not files:
        sys.exit(f"{src}: no shaders (build the tree with GGML_VULKAN_KERNEL_FILES=ON first)")
    d = os.path.join(out, "kernels", "vk")
    os.makedirs(d, exist_ok=True)
    n = 0
    for f in files:
        o = os.path.join(d, os.path.basename(f))
        if not os.path.exists(o) or open(o, "rb").read() != open(f, "rb").read():
            shutil.copyfile(f, o)
            n += 1
    print(f"vk: {n} shaders copied, {len(files) - n} kept", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("out")
    ap.add_argument("--archs", nargs="*", help="CUDA architectures (86, 120a) or gfx targets; default: the tree's own")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    b = os.path.abspath(a.build)
    did = False
    if cache(b, "GGML_CUDA") == "ON":
        gpu_kernels(b, a.out, "nv", a.archs, a.jobs); did = True
    if cache(b, "GGML_HIP") == "ON":
        gpu_kernels(b, a.out, "amd", a.archs, a.jobs); did = True
    if cache(b, "GGML_VULKAN") == "ON" and cache(b, "GGML_VULKAN_KERNEL_FILES") == "ON":
        vk_kernels(b, a.out); did = True
    if not did:
        sys.exit(f"{b}: neither GGML_CUDA, GGML_HIP nor GGML_VULKAN_KERNEL_FILES is ON in CMakeCache.txt")


if __name__ == "__main__":
    main()
