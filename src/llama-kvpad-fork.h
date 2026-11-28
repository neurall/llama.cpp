// How many cells a decode graph reads. Pure functions, tested by tests/test-kvpad-fork.cpp.
//
// A graph reads the cache's cells rounded up to 256 (llama_kv_cache::get_n_kv), so that it can be reused: in decode the count steps once per 256 tokens, and
// each step builds the whole graph again and captures its CUDA graphs again. Qwen3.8-Flash-Next on one RTX 3090 (2026-11-19, perf of the decode thread):
// 62 ms a step with the card idle (kernel launches under capture 18, the scheduler's tables 11, capture host code 16, build + split + allocation 9) against
// 12.9 ms a token: 2% of the decode time. A one-token pass therefore rounds up further, over rows the KV zone already backs and keeps zero.
#pragma once
#include <algorithm>
#include <cstdint>

// The pad of a one-token pass from what a rebuild costs against a token (both measured by the context, microseconds): one rebuild per pad tokens may take half
// a percent of the decode time. 256 (the rule for every other pass) until both are known. Never past 2048: the cells past the ones in use are read and masked,
// by attention that reads every cell at a cost per cell (the measured models: under 0.4 us a cell for a token, a few percent of what the rebuilds cost).
static inline uint32_t llama_kv_decode_pad_fork(double rebuild_us, double token_us) {
    if (!(rebuild_us > 0.0) || !(token_us > 0.0)) { return 256; }
    const double need = rebuild_us / (0.005 * token_us);
    uint32_t p = 256;
    while (p < 2048 && (double) p < need) { p *= 2; }
    return p;
}

// The pad a context goes on with after a measurement. It starts at 1024 (the measured models: a rebuild costs 50 to 100 ms, a token 13 to 55 ms, a
// padded cell under 0.4 us) and only gives the wider reads up when rebuilds turned out cheap (CPU decode: no capture, slow tokens): a quarter of the
// current pad or less. Every other change would build the graph once more for a gain inside the noise.
static inline uint32_t llama_kv_decode_pad_next_fork(uint32_t cur, double rebuild_us, double token_us) {
    const uint32_t m = llama_kv_decode_pad_fork(rebuild_us, token_us);
    return (uint64_t) m * 4 <= cur ? m : cur;
}

// The cells a one-token pass reads. `base`: the count of every other pass (the cells in use rounded up to 256, at most the cache's size). `backed`: the cells
// whose rows are the cache's and finite on every card (the zone's horizon; everything for a cache laid out whole). Never below `base`: when the zone backs
// fewer, the pass that needs them grows it as before.
static inline uint32_t llama_kv_n_kv_decode_fork(uint32_t base, uint32_t size, uint32_t pad, uint64_t backed) {
    if (pad <= 256) { return base; }
    const uint64_t wide = ((uint64_t) base + pad - 1) / pad * pad;
    const uint64_t cap  = backed / 256 * 256;
    return (uint32_t) std::min<uint64_t>(size, std::max<uint64_t>(base, std::min(wide, cap)));
}

// The first cell of a one-token pass's mask (llama_kv_cache::kq_mask_k0: the cells before it are visible to the token). `k0_first`: the multiple of 256 at or
// before the token's cell, the start of every other pass. The mask keeps one start and one width (the pad) for as long as the graph keeps its cells: a start
// that follows the token would move every 256 tokens and the graph would be built again for it.
static inline uint32_t llama_kv_decode_k0_fork(uint32_t k0_first, uint32_t n_kv, uint32_t pad) {
    if (pad <= 256) { return k0_first; }
    return std::min(k0_first, n_kv > pad ? n_kv - pad : 0u);
}

// Whether a pass's mask may start at k0 (llama_kv_cache::kq_mask_k0) in a model that adds a relative position bias to the scores (Inkling 2). The cells before
// k0 are visible to every token of the pass but not bias-free: each gets the bias of its distance, and the pad bin's -sink past the extent. The fork's
// attention folds the bias into a per-head mask built over the attention mask's columns, so a mask from k0 drops it for those cells (Inkling 2 Mini, experts
// in the pool on a 7 GB card, one token a pass: PPL 1.615 / 1.609 against 1.586, 2026-11-27). Flash attention with the indexed bias adds it for every key.
static inline bool llama_kq_mask_trim_ok_fork(bool rel_bias, bool fa_indexed_bias) {
    return !rel_bias || fa_indexed_bias;
}

// Bytes per pass token per cell of the per-head bias mask Inkling 2's graph builds on the card (ggml_rel_bias_mask: [n_kv, n_tokens, n_head], f16 under flash
// attention, else f32): it grows with the cells whenever the mask is not trimmed (llama_kq_mask_trim_ok_fork) and the bias is not flash attention's indexed bias.
// The lend estimate must count it (Inkling 2 Mini, 7 GB simulated, 2731 tokens: 2928 MiB at 8192 cells, 4226 MiB at 16384).
static inline double llama_rel_mask_bpc_fork(bool rel_bias, bool fa_indexed_bias, bool flash_attn, uint32_t n_head) {
    return rel_bias && !fa_indexed_bias ? (double) n_head * (flash_attn ? 2.0 : 4.0) : 0.0;
}
