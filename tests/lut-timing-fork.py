#!/usr/bin/env python3
# lut-timing-fork.py BIN ROUNDS CORES "TYPE:variant ..." [M NB]: the one-kernel mode of test-lut-matvec-fork for many variants at once, one pinned
# core each ("@" marks a reference that runs in every batch); every round the variants move one core on, so that no variant keeps a good or a bad core. Prints median and p10-p90 us per variant.
import subprocess, sys
def pinned(core, cmd):
    if sys.platform != "win32": return subprocess.Popen(["taskset", "-c", str(core)] + cmd, stdout=subprocess.PIPE, text=True)
    import ctypes   # no taskset on Windows: the affinity is set on the started process (its timed loop starts after the fill and repack)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(p._handle)), ctypes.c_size_t(1 << core)), f"cannot pin to CPU {core}"
    return p
bn, rounds, cores, vs = sys.argv[1], int(sys.argv[2]), [int(c) for c in sys.argv[3].split(",")], sys.argv[4].split()
M, NB = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else ("640", "10")
refs = [v[1:] for v in vs if v[0] == "@"]   # "@TYPE:variant": a reference, timed in every batch of len(CORES) processes
vs = [v for v in vs if v[0] != "@"]
per = len(cores) - len(refs)
t = {v: [] for v in refs + vs}
for r in range(rounds):
    for c0 in range(0, len(vs), per):
        chunk = refs + vs[c0:c0 + per]
        ps = [(v, pinned(cores[(i + r) % len(cores)], [bn, "one", v.split(":")[0], M, NB, v.split(":")[1], "1"])) for i, v in enumerate(chunk)]
        for v, p in ps:
            o = p.communicate()[0].split()
            if p.returncode != 0 or "ERR" in o: print("FAILED", v, o, flush=True)
            else: t[v].append(float(o[0]))
for v in refs + vs:
    x = sorted(t[v])
    if x: print(f"{v:22s} median {x[len(x) // 2]:7.2f} us  p10 {x[int(0.1 * (len(x) - 1))]:7.2f}  p90 {x[round(0.9 * (len(x) - 1))]:7.2f}  n {len(x)}")
