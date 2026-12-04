#pragma once
// test: tests/test-cacheskip-fork.cpp (no GPU)
// fork: why the expert cache leaves a layer out (llama_moe_cache_init_fork), and the line it logs when that leaves it no layer at all. The cache going
// off was an INFO line nobody saw: Inkling 2 (fused ffn_gate_up_exps) ran its 8 GB prompts on the CPU with the cache "on" (2026-11-28).

#include <cstdio>
#include <string>

enum llama_cache_skip_fork {
    CSKIP_NONE = 0,       // cacheable
    CSKIP_NO_MOE,         // no routed experts in this layer (dense, or no router)
    CSKIP_FUSED_GATE_UP,  // gate and up in one tensor (ffn_gate_up_exps) that cannot be split in place: the cache holds a fused layer as its gate and up halves
    CSKIP_NOT_LOADED,     // dry run: no weights
    CSKIP_ON_DEVICE,      // experts already on a GPU: nothing to cache
    CSKIP_ROUTER_HOST,    // the router lives on the host: no device home for the cache
    CSKIP_NOT_QUANT,      // unquantized experts (cannot share the dummy slot)
    CSKIP_N,
};

// split: a fused gate_up tensor (gate_up without up and gate) can be split in place into gate and up halves (llama-moecache-fork.cpp gate_up_can_split);
// read only for a fused layer. A fused layer is cacheable since the cache splits it at its start (Inkling 2, 2026-11-26).
// n_slices: the layer's expert tensors (any count, any roles: Ergo has up and down only); fused: its one tensor is a fused gate_up the cache splits
static inline llama_cache_skip_fork llama_cache_skip_of_fork(int n_slices, bool fused, bool router, bool loaded, bool on_cpu,
                                                             bool router_dev, bool quant, bool split) {
    if (!router || n_slices < 1) { return CSKIP_NO_MOE; }
    if (!loaded)       { return CSKIP_NOT_LOADED; }
    if (!on_cpu)       { return CSKIP_ON_DEVICE; }
    if (!router_dev)   { return CSKIP_ROUTER_HOST; }
    if (!quant)        { return CSKIP_NOT_QUANT; }
    if (fused && !split) { return CSKIP_FUSED_GATE_UP; }
    return CSKIP_NONE;
}

// The WARN line when the cache was asked for and no layer can use it, or "" when that is expected (no layer has host experts: all on the GPU, or a
// dense model). n[k] = layers per reason.
static inline std::string llama_cache_off_line_fork(const int n[CSKIP_N]) {
    static const char * const what[CSKIP_N] = { "", "", "fused gate_up experts (ffn_gate_up_exps) the cache cannot split (repacked for the CPU)",
                                                "no weights loaded", "experts already on a GPU", "the router on the host", "unquantized experts" };
    const int bad = n[CSKIP_FUSED_GATE_UP] + n[CSKIP_ROUTER_HOST] + n[CSKIP_NOT_QUANT];
    if (n[CSKIP_NONE] > 0 || bad == 0) { return ""; }
    std::string s = "moe-cache: OFF, no expert layer can be cached:";
    for (int k = CSKIP_FUSED_GATE_UP; k < CSKIP_N; ++k) {
        if (n[k] > 0) { char b[160]; snprintf(b, sizeof b, " %d with %s;", n[k], what[k]); s += b; }
    }
    s += " the experts stay in RAM: decode reads them there, prompts use op offload or the CPU (--no-op-offload)";
    return s;
}
