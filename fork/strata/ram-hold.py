#!/usr/bin/env python3
# Holds RAM so that only KEEP GiB stay available (MemAvailable): the Strata stand-in's W10-sized rows, as our rows' --moe sim-ram. Locked (mlock), so the
# kernel cannot swap it out or hand it back. usage: ram-hold.py KEEP_GIB; prints "held X GiB, available Y GiB" once, then sleeps until killed.
import ctypes, mmap, sys, time
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) * 1024
keep = float(sys.argv[1]) * (1 << 30)
libc = ctypes.CDLL("libc.so.6", use_errno=True)
held, step, maps = 0, 1 << 30, []
while avail() - step > keep:   # 1 GiB pieces, each locked before the next is asked
    m = mmap.mmap(-1, step, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
    if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(step)) != 0: break
    maps.append(m); held += step
print(f"ram-hold: held {held / (1 << 30):.1f} GiB, available {avail() / (1 << 30):.1f} GiB", flush=True)
import os
ppid = os.getppid()
while os.getppid() == ppid: time.sleep(2)   # the stand-in is gone (even by SIGKILL): the memory goes back with this process
