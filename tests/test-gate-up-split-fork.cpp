// fork: the de-interleave of a fused gate_up expert tensor (src/llama-gate-up-split-fork.h): every expert's gate rows first, then every expert's up rows,
// each half at a per-expert stride of one half. A view at offset 0 must read gate rows, a view behind all gates must read up rows, for every expert.
#include "../src/llama-gate-up-split-fork.h"

#include <cstdio>
#include <vector>

int main() {
    int bad = 0;
    for (int64_t E : { 1, 3, 128 }) {
        for (size_t half : { (size_t) 1, (size_t) 5, (size_t) 4096 }) {
            std::vector<uint8_t> t(2 * half * (size_t) E);
            auto gate_b = [&](int64_t e, size_t i) { return (uint8_t) (7 * e + 3 * i); };
            auto up_b   = [&](int64_t e, size_t i) { return (uint8_t) (11 * e + 5 * i + 101); };
            for (int64_t e = 0; e < E; ++e) {
                for (size_t i = 0; i < half; ++i) {
                    t[(size_t) e * 2 * half + i]        = gate_b(e, i);
                    t[(size_t) e * 2 * half + half + i] = up_b(e, i);
                }
            }
            const std::vector<uint8_t> src = t;
            gate_up_deinterleave_fork(t.data(), src.data(), E, half);
            for (int64_t e = 0; e < E; ++e) {
                for (size_t i = 0; i < half; ++i) {
                    bad += t[(size_t) e * half + i] != gate_b(e, i);
                    bad += t[(size_t) (E + e) * half + i] != up_b(e, i);
                }
            }
        }
    }
    printf("test-gate-up-split-fork: %d bad\n", bad);
    return bad == 0 ? 0 : 1;
}
