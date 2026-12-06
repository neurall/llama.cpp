#!/usr/bin/env python3
# Holds a card's VRAM so that only KEEP GiB stay free (the Strata stand-in's 8 GB rows: Strata has no VRAM cap for most models, our rows use --moe sim-vram).
# usage: vram-hold.py KEEP_GIB   (the card: CUDA_VISIBLE_DEVICES' first). Prints "held X GiB, free Y GiB" once, then sleeps until killed.
import ctypes, sys, time
keep = float(sys.argv[1]) * (1 << 30)
cu = ctypes.CDLL("libcuda.so.1")
assert cu.cuInit(0) == 0
dev = ctypes.c_int(); assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p(); assert cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0 and cu.cuCtxSetCurrent(ctx) == 0
free, total = ctypes.c_size_t(), ctypes.c_size_t()
cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
want = max(0, free.value - int(keep))
held, step, ptrs = 0, 256 << 20, []
while held + step <= want:   # in 256 MiB pieces: one huge piece can fail where the pieces fit
    p = ctypes.c_uint64()
    if cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(step)) != 0: break
    ptrs.append(p); held += step
cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
print(f"vram-hold: held {held / (1 << 30):.2f} GiB, free {free.value / (1 << 30):.2f} GiB of {total.value / (1 << 30):.2f}", flush=True)
import os
ppid = os.getppid()
while os.getppid() == ppid: time.sleep(2)   # the stand-in is gone (even by SIGKILL): the memory goes back with this process
