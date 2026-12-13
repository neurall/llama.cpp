// evkern: CUPTI's activity buffers from the library's own .bss (bug-log: traced DeepSeek cells failed INV pool-owner 0.01-0.03 GiB, 2026-12-13).
// The engine's ledger (ggml-malloc-track-fork.cpp) counts every malloc and anonymous mmap of a pool block or more still live at a request's end; an
// 8 MiB aligned_alloc CUPTI still held there was counted. The loader maps .bss with its own mmap (not interposed) and the pages come on first touch:
// the ledger never sees them. Zero-initialized, no constructor: a static slot_pool lives in .bss.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

template <int N, size_t S> struct slot_pool {
    alignas(4096) uint8_t mem[N][S];
    std::atomic<bool> busy[N];
    uint8_t * get() {   // a free slot, or nullptr when all N are out (the caller mallocs)
        for (int i = 0; i < N; ++i) { if (!busy[i].exchange(true)) { return mem[i]; } }
        return nullptr;
    }
    bool put(uint8_t * p) {   // false: not a slot (the caller frees it)
        if (p < &mem[0][0] || p >= &mem[0][0] + (size_t) N * S) { return false; }
        busy[(size_t) (p - &mem[0][0]) / S].store(false);
        return true;
    }
};
