# tools/evkern-slots.h: CUPTI buffers from .bss slots (INV pool-owner, traced DeepSeek cells 2026-12-13): get / return / exhaust / not-a-slot, host only
import os, shutil, subprocess, tempfile, pytest

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
SRC = r'''
#include "evkern-slots.h"
#include <cassert>
#include <cstdio>
static slot_pool<3, 4096> P;
int main() {
    uint8_t * a = P.get(), * b = P.get(), * c = P.get();
    assert(a && b && c && a != b && b != c && a != c);
    assert(!P.get());                  // exhausted: the caller mallocs
    uint8_t x[16];
    assert(!P.put(x));                 // not a slot: the caller frees it
    assert(P.put(b + 100));            // any pointer inside a slot returns it
    assert(P.get() == b);              // the returned slot is handed out again
    assert(P.put(a) && P.put(b) && P.put(c));
    puts("ok");
}
'''


@pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
def test_slot_pool():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "t.cpp"), "w").write(SRC)
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", TOOLS, "-o", os.path.join(d, "t"), os.path.join(d, "t.cpp")], check=True)
        assert subprocess.run([os.path.join(d, "t")], capture_output=True, text=True, check=True).stdout.strip() == "ok"
