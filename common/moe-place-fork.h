#pragma once
// fork: the MoE placement (common.cpp, common_moe_cache_auto_impl): the expert cache with its VRAM pool, or the stock placement. test: tests/test-estimate-fork.cpp "moe place"
//
// Owner 2026-11-26 ("static ctx is nonsense"): the pool and the expert cache run always, also when the model fits the VRAM: the context grows in the pool,
// the prompt and decode share the VRAM, a draft's weights sit in the pool. Until then a model that fit the free VRAM (plus 1 GiB a card) or stayed within
// 1.25x of it ran stock with a static context (release b16903: Inkling 2 Mini and Qwen3.6 "fits VRAM (stock)", the draft's weights outside the pool).
// Stock stays only where the cache cannot run: no GPU, GPU memory shared with RAM (the cache would copy RAM to RAM), --moe off, a model with no layer the
// cache holds (merged ffn_gate_up_exps: Inkling 2, every expert would run from RAM on the CPU), and no room for the cache after the non-expert weights,
// the KV and the compute buffers. --moe on forces the cache past the last two VRAM checks, never onto a model it cannot hold.

#include <cstdio>
#include <string>

struct moe_place { bool cache; std::string why; };

// mode: --moe mode= ("stock" = --moe off, "cache" = --moe on, else automatic); cacheable: some layer has the separate gate, up and down expert tensors;
// cache_need: bytes the cache needs before its first slot (non-expert weights, KV, compute buffers); vram_free: free VRAM over the GPUs in use
static inline moe_place moe_place_pick(int n_gpu, bool shared_ram, const std::string & mode, bool cacheable, double cache_need, double vram_free) {
    const double GiB = 1073741824.0;
    char b[200];
    if (n_gpu == 0)         { return { false, "no GPU" }; }
    if (mode == "stock")    { return { false, "set by hand: --moe off" }; }
    if (!cacheable)         { return { false, "no layer has the separate gate, up and down expert tensors the expert cache holds (merged gate_up)" }; }
    if (mode == "cache")    { return { true,  "set by hand: --moe on" }; }
    if (shared_ram)         { return { false, "GPU memory not faster than RAM: the cache would copy RAM to RAM" }; }
    if (cache_need > vram_free) {
        snprintf(b, sizeof b, "the cache cannot fit: %.1f GiB needed for non-expert weights, KV and compute buffers > free VRAM %.1f GiB", cache_need / GiB, vram_free / GiB);
        return { false, b };
    }
    snprintf(b, sizeof b, "the pool always: %.1f GiB for non-expert weights, KV and compute buffers, the experts in the rest of the free VRAM %.1f GiB", cache_need / GiB, vram_free / GiB);
    return { true, b };
}
