#!/usr/bin/env python3
"""Kernel files of a configured build tree, on Linux or Windows, with only the compilers that tree already uses.

    python scripts/kernel-files.py BUILD_DIR OUT_DIR [--archs 86 89 120a | gfx1100 gfx1103] [--jobs N]

BUILD_DIR is a configured (cmake) tree with CMAKE_EXPORT_COMPILE_COMMANDS=ON:
  - CUDA (GGML_CUDA=ON):     OUT_DIR/kernels/nv/sm<arch>/<source>.fatbin and kernels/nv/kernels.idx (nvcc, cuobjdump)
  - HIP  (GGML_HIP=ON):      OUT_DIR/kernels/amd/<gfx>/<source>.hsaco and kernels/amd/kernels.idx (the tree's clang)
  - Vulkan (GGML_SHARED_KERNELS=ON, built): OUT_DIR/kernels/vk/<shader>.spv, copied from the tree
Unpack the folder kernels/ beside the ggml-cuda / ggml-hip / ggml-vulkan module; the loader (ggml-cuda/kfile-fork.cpp) takes a file only when
kernels.idx names the device code of the module (the "rev" line, kf-stamp.txt of the tree).

Which files are compiled: each kernel file has a key (kernels/<kind>/kernels.keys), a hash of what its device code is made of: the contents of
every in-tree file it includes (its depfile's list, kept in kernels.keys), the compile flags without paths, of the -D flags only the macros
some of those files name, the architecture and the compiler version. A file is compiled when it is missing or its key changed; an unused -D,
a commit elsewhere or a fresh checkout's file times change nothing. --reuse DIR hard-links files of equal key from another output folder
(dev and release builds share their kernels).
"""
import argparse, glob, hashlib, json, os, re, shlex, shutil, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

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


_sha = {}


def content_sha(path):
    """the hash of a file's text with Windows line ends normalized, and the text itself (for the -D scan); read once a run"""
    if path not in _sha:
        b = open(path, "rb").read().replace(b"\r\n", b"\n")
        _sha[path] = (hashlib.sha256(b).hexdigest(), b)
    return _sha[path]


def deps_of(dfile, root):
    """the in-tree files a depfile lists, relative to the source root (system and toolkit headers are covered by the compiler version)"""
    try:
        text = open(dfile, encoding="utf-8", errors="replace").read().replace("\\\n", " ")
    except OSError:
        return None
    r, out = os.path.normcase(os.path.abspath(root)), set()
    for d in text.split(": ", 1)[-1].split():   # "target: deps" (": " also with a Windows drive letter in the target)
        p = os.path.normcase(os.path.abspath(d))
        if p.startswith(r + os.sep):
            out.add(os.path.relpath(os.path.abspath(d), root).replace("\\", "/"))
    return sorted(out)


def file_key(cmd, deps, root, version):
    """the key of one kernel file: what its device code is made of (see the top of this file); None when a listed file is gone"""
    texts, parts = [], []
    for rel in deps:
        try:
            h, b = content_sha(os.path.join(root, rel))
        except OSError:
            return None
        parts.append(f"{rel} {h}"); texts.append(b)
    flags = []
    for t in cmd:
        if "/" in t or "\\" in t or t.startswith(("-I", "-isystem", "--options-file")):
            continue   # paths: other trees and machines build the same code (a Makefile tree names its include paths' file, a Ninja tree lists them)
        m = re.match(r"-D([A-Za-z_][A-Za-z0-9_]*)", t)
        if m and not any(m.group(1).encode() in b for b in texts):
            continue   # a macro none of the included files names cannot change the code
        flags.append(t)
    return hashlib.sha256("\n".join([version] + flags + parts).encode()).hexdigest()[:32]


def read_keys(top):
    keys, deps = {}, {}
    try:
        for line in open(os.path.join(top, "kernels.keys"), encoding="utf-8"):
            w = line.split()
            if len(w) >= 3 and w[0] == "key":
                keys[w[1]] = w[2]
            elif len(w) >= 2 and w[0] == "dep":
                deps[w[1]] = w[2:]
    except OSError:
        pass
    return keys, deps


def write_keys(top, keys, deps):
    with open(os.path.join(top, "kernels.keys.part"), "w", newline="\n") as f:
        f.write("".join(f"dep {s} {' '.join(d)}\n" for s, d in sorted(deps.items())) + "".join(f"key {k} {v}\n" for k, v in sorted(keys.items())))
    os.replace(os.path.join(top, "kernels.keys.part"), os.path.join(top, "kernels.keys"))


def compiler_version(exe):
    r = subprocess.run([exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return " ".join(r.stdout.split())


def nv_command(cmd, arch, out, unpacked=False):
    """an nvcc compile of the tree made into the device code of one architecture: no host object, the tree's arch list and output replaced"""
    t, o, i = split(cmd), [], 0
    while i < len(t):
        x = t[i]
        if x in ("-c", "-MD", "ccache", "sccache") or x.startswith(("--generate-code=", "-gencode=", "-arch=")):
            i += 1
            continue
        if x.startswith(("-Xcompiler=-include,", "-Xcompiler=/FI")) and x.endswith("kf-host-archs.h") or x.startswith("-DGGML_KF_HDR="):   # the module's architecture list (GGML_SHARED_KERNELS): no change to a kernel file's code, its names match through the name form
            i += 1
            continue
        if x in ("-o", "-gencode", "--generate-code", "-arch", "-Xcicc", "-MF", "-MT"):
            i += 2
            continue
        o.append(x)
        i += 1
    cc = arch[:-3] if arch.endswith("ptx") else arch   # 61ptx: PTX for tests of an old card's code on a newer one (GGML_KF_SIM_CC, kfile-fork.cpp)
    return o + (["--no-compress"] if unpacked else []) + ["--fatbin", f"-gencode=arch=compute_{cc},code={'compute' if cc != arch else 'sm'}_{cc}", "-MD", "-MF", q(out + ".d"), "-o", q(out)]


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


def gpu_kernels(build, out, kind, archs, jobs, reuse_dirs=(), unpacked=False):
    cc = json.load(open(os.path.join(build, "compile_commands.json")))
    ents = [e for e in cc if e["file"].endswith(".cu") and re.search(r"[\\/]ggml-cuda[\\/]", e["file"])]
    stamp = stamp_of(build, kind)
    if not ents or not stamp:
        sys.exit(f"{build}: no ggml-cuda sources in compile_commands.json or no kf-stamp.txt (configure with CMAKE_EXPORT_COMPILE_COMMANDS=ON)")
    if not archs:
        if kind == "nv":
            archs = [re.match(r"\d+[af]?", a).group(0) for a in re.split(r"[;,]", cache(build, "GGML_KF_ARCHS_nv") or cache(build, "CMAKE_CUDA_ARCHITECTURES")) if re.match(r"\d", a)]   # GGML_SHARED_KERNELS: the module itself is compute_75 only
        else:
            archs = [a for a in re.split(r"[;,]", cache(build, "GPU_TARGETS") or cache(build, "CMAKE_HIP_ARCHITECTURES")) if a]
    if not archs:
        sys.exit(f"{build}: no architectures in CMakeCache.txt; give --archs")
    top = os.path.join(out, "kernels", kind)
    root = cache(build, "CMAKE_HOME_DIRECTORY") or os.path.dirname(os.path.abspath(build))
    os.makedirs(top, exist_ok=True)
    keys, deps = read_keys(top)
    missing = [r for r in reuse_dirs if not os.path.isdir(os.path.join(r, "kernels", kind))]
    if missing:   # a reuse folder that cannot be read would compile every file in silence (a build container without the folder mounted: 90 min, 2026-12-17)
        sys.exit(f"{kind}: --reuse folder without kernels/{kind}: {', '.join(missing)}")
    reuse = [(os.path.join(r, "kernels", kind),) + read_keys(os.path.join(r, "kernels", kind)) for r in reuse_dirs]
    version = compiler_version(split(ents[0]["command"])[0].strip('"'))
    jobs_list, folders, linked, kept = [], [], 0, 0
    for a in archs:
        fn = f"sm{a}" if kind == "nv" else a
        d = os.path.join(top, fn)
        os.makedirs(d, exist_ok=True)
        folders.append(d)
        for e in ents:
            src = os.path.basename(e["file"])[:-3]
            name = src + (".fatbin" if kind == "nv" else ".hsaco")
            o = os.path.join(d, name)
            c = nv_command(e["command"], a, o + ".part", unpacked) if kind == "nv" else amd_command(e["command"], a, o + ".part")
            dl = deps.get(src) or deps_of(o + ".d", root) or next((rd[src] for _, _, rd in reuse if src in rd), None)   # a new folder: the reused one's list
            k = file_key(c, dl, root, version) if dl else None
            if k and os.path.exists(o) and keys.get(f"{fn}/{name}") == k:
                keys[f"{fn}/{name}"] = k; deps[src] = dl; kept += 1
                continue
            hit = next((os.path.join(rt, fn, name) for rt, rk, _ in reuse if k and rk.get(f"{fn}/{name}") == k and os.path.exists(os.path.join(rt, fn, name))), None)
            if hit:
                if os.path.exists(o):
                    os.unlink(o)
                try:
                    os.link(hit, o)
                except OSError:
                    shutil.copyfile(hit, o)   # another file system
                keys[f"{fn}/{name}"] = k; deps[src] = dl; linked += 1
                continue
            jobs_list.append((e["directory"], c, o, src, f"{fn}/{name}"))
    if linked:
        print(f"{kind}: {linked} kernel files of equal key linked from {', '.join(reuse_dirs)}", flush=True)
    print(f"{kind}: {len(jobs_list)} kernel files to compile, {kept} kept ({len(ents)} sources x {len(archs)} architectures)", flush=True)

    def run(j):
        cwd, c, o, src, kk = j
        r = subprocess.run(join(c) if WIN else c, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)   # Python 3.6: the release images
        if r.returncode:
            return f"{o}: {(r.stderr or r.stdout).strip()[-600:]}"
        if os.path.exists(o + ".part.d"):
            os.replace(o + ".part.d", o + ".d")
        os.replace(o + ".part", o)
        dl = deps_of(o + ".d", root)
        k = file_key(c, dl, root, version) if dl else None
        if k:   # the key of what was compiled (a file without a depfile gets none: compiled again next time)
            keys[kk] = k; deps[src] = dl
        return ""

    bad = []
    with ThreadPoolExecutor(jobs) as p:
        for k, f in enumerate(as_completed([p.submit(run, j) for j in jobs_list])):   # in the order they end: in list order one slow file holds the count and the keys of all finished ones back
            err = f.result()
            if err:
                bad.append(err)
                print("FAILED", err, flush=True)
            if (k + 1) % 10 == 0:
                print(f"{kind}: {k + 1}/{len(jobs_list)}", flush=True)
                write_keys(top, dict(keys), dict(deps))   # a run stopped later keeps these files (2026-12-22: a stopped sm70 run recorded none, every next one compiled all 289 again)
    write_keys(top, keys, deps)
    if bad:
        sys.exit(f"{kind}: {len(bad)} files failed; they are compiled again on the next run")
    for d in folders:   # the loader takes no folder of another release (a new release unzipped over an old one leaves the old one's)
        with open(os.path.join(d, "rev"), "w", newline="\n") as f:
            f.write(stamp + "\n")
    if all(a.endswith("ptx") for a in archs):   # no machine code, no names to index: the card's own folder has them
        return
    if not jobs_list and not linked and idx_rev(top) == stamp:
        print(f"{top}: nothing changed, kernels.idx kept (stamp {stamp})", flush=True)
        return
    # the index covers every architecture folder there (runs of other toolkits, e.g. sm70 with CUDA 12, add their own), this run's first one as the reference
    folders = folders[:1] + sorted(f for f in glob.glob(os.path.join(top, "*")) if os.path.isdir(f) and not os.path.samefile(f, folders[0]))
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
        sys.exit(f"{src}: no shaders (build the tree with GGML_SHARED_KERNELS=ON first)")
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
    ap.add_argument("--reuse", nargs="*", default=[], help="other output folders: their files of equal key are hard-linked, not compiled")
    ap.add_argument("--unpacked", action="store_true", help="CUDA: each file's machine code as it is, not packed by nvcc (about 8 times the size; a release packs all cards' files together, HIP's are never packed)")
    a = ap.parse_args()
    b = os.path.abspath(a.build)
    did = False
    if cache(b, "GGML_CUDA") == "ON":
        gpu_kernels(b, a.out, "nv", a.archs, a.jobs, a.reuse, a.unpacked); did = True
    if cache(b, "GGML_HIP") == "ON":
        gpu_kernels(b, a.out, "amd", a.archs, a.jobs, a.reuse); did = True
    if cache(b, "GGML_VULKAN") == "ON" and cache(b, "GGML_SHARED_KERNELS") == "ON":
        vk_kernels(b, a.out); did = True
    if not did:
        sys.exit(f"{b}: neither GGML_CUDA, GGML_HIP nor GGML_SHARED_KERNELS is ON in CMakeCache.txt")


if __name__ == "__main__":
    main()
