// fork: why the expert cache leaves a layer out, and the WARN line when it is left with none (src/llama-cacheskip-fork.h)
#include "../src/llama-cacheskip-fork.h"

#undef NDEBUG   // the checks run in release builds too
#include <cassert>
#include <cstdio>

int main() {
    //                              up     gate   down   g_up   router loaded on_cpu r_dev  quant  split
    assert(llama_cache_skip_of_fork(true,  true,  true,  false, true,  true,  true,  true,  true,  false) == CSKIP_NONE);
    // Inkling 2: a fused gate_up layer is cached, as its gate and up halves split in place (the old rule left it out: CSKIP_FUSED_GATE_UP)
    assert(llama_cache_skip_of_fork(false, false, true,  true,  true,  true,  true,  true,  true,  true)  == CSKIP_NONE);
    // the same layer file-mapped or repacked for the CPU: it cannot be split in place
    assert(llama_cache_skip_of_fork(false, false, true,  true,  true,  true,  true,  true,  true,  false) == CSKIP_FUSED_GATE_UP);
    // fused experts already on a GPU: nothing to cache, no split (and no WARN about one)
    assert(llama_cache_skip_of_fork(false, false, true,  true,  true,  true,  false, true,  true,  false) == CSKIP_ON_DEVICE);
    assert(llama_cache_skip_of_fork(false, false, false, false, false, false, false, false, false, false) == CSKIP_NO_MOE);         // dense layer
    assert(llama_cache_skip_of_fork(true,  false, true,  false, true,  true,  true,  true,  true,  true)  == CSKIP_NO_MOE);          // up and down, no gate
    assert(llama_cache_skip_of_fork(true,  true,  true,  false, true,  true,  false, true,  true,  false) == CSKIP_ON_DEVICE);
    assert(llama_cache_skip_of_fork(true,  true,  true,  false, true,  true,  true,  false, true,  false) == CSKIP_ROUTER_HOST);
    assert(llama_cache_skip_of_fork(true,  true,  true,  false, true,  true,  true,  true,  false, false) == CSKIP_NOT_QUANT);

    // Inkling 2 Mini file-mapped: 24 fused layers it cannot split, nothing cacheable -> a WARN line naming the reason (the old code: an INFO line)
    int ink[CSKIP_N] = {}; ink[CSKIP_FUSED_GATE_UP] = 24;
    const std::string s = llama_cache_off_line_fork(ink);
    assert(s.find("OFF") != std::string::npos && s.find("24 with fused gate_up") != std::string::npos && s.find("cannot split in place") != std::string::npos);
    // a model that fits: every layer's experts on the GPU -> nothing to say
    int fit[CSKIP_N] = {}; fit[CSKIP_ON_DEVICE] = 40; fit[CSKIP_NO_MOE] = 1;
    assert(llama_cache_off_line_fork(fit).empty());
    // one cacheable layer (Hy4: MTP layer BF16, the rest cached) -> the cache runs, no OFF line
    int hy4[CSKIP_N] = {}; hy4[CSKIP_NONE] = 42; hy4[CSKIP_NOT_QUANT] = 1;
    assert(llama_cache_off_line_fork(hy4).empty());
    printf("%s\ntest-cacheskip-fork: ok\n", s.c_str());
    return 0;
}
