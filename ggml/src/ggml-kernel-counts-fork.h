// fork: the text of per-type, per-path kernel counters (which kernel computed how much), shared by the backends and the bell pool. A backend hands
// it out as "ggml_backend_kernel_counts_fork" (get_proc_address): size_t (char * buf, size_t len, int slot), the counts since the slot's last call
// (slot 0: the decode window, slot 1: the request's decode stats); buf nullptr only moves the slot's base.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>

// cur, base: GGML_TYPE_COUNT * np totals. Writes the differences that are not zero as "iq1_s: MMVQ 1200, few-row MMQ 30; q4_K: MMQ 4" and sets
// base = cur. Returns the text's length (0: nothing counted since the last call, or no buffer).
static inline size_t ggml_kernel_counts_text(const uint64_t * cur, uint64_t * base, int np, const char * const * names, char * buf, size_t len) {
    size_t o = 0;
    if (buf && len) { buf[0] = 0; }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        bool first = true;
        for (int p = 0; p < np; ++p) {
            const uint64_t d = cur[t * np + p] - base[t * np + p];
            base[t * np + p] = cur[t * np + p];
            if (d == 0 || !buf || o + 1 >= len) { continue; }
            const int w = first ? snprintf(buf + o, len - o, "%s%s: %s %llu", o ? "; " : "", ggml_type_name((ggml_type) t), names[p], (unsigned long long) d)
                                : snprintf(buf + o, len - o, ", %s %llu", names[p], (unsigned long long) d);
            first = false;
            o = w < 0 ? o : o + (size_t) w < len ? o + (size_t) w : len - 1;
        }
    }
    return o;
}
