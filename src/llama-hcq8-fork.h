#pragma once

#include <cstdint>
#include <cstring>

static inline bool llama_hcq8_name_fork(const char * name) {
    const char * hc[] = { "hc_attn_up.weight", "hc_attn_down.weight", "hc_ffn_up.weight", "hc_ffn_down.weight", "output_hc_up.weight", "output_hc_down.weight" };
    const size_t n = strlen(name);
    for (const char * s : hc) {
        const size_t m = strlen(s);
        if (n >= m && strcmp(name + n - m, s) == 0 && (n == m || name[n - m - 1] == '.')) { return true; }
    }
    return false;
}

// convert this tensor? bf16: its type is BF16; ne0: its row length (Q8_0 blocks of 32); host: its buffer is host memory
static inline bool llama_hcq8_wanted_fork(bool on, const char * name, bool bf16, int64_t ne0, bool host) {
    return on && bf16 && !host && ne0 % 32 == 0 && llama_hcq8_name_fork(name);
}
