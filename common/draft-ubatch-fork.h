#pragma once
// fork: the ubatch of a draft model's context. Its compute buffer grows with ubatch x its vocab (logits, markov rows): with the target's ubatch
// (4096 on Inkling 2 Mini, vocab 197k) it asked 6.3 GiB for a 0.5 GB draft. The largest power of two <= the target's ubatch whose vocab-wide rows
// (8 bytes a vocab entry a token) stay within the draft's own weight size, at least 64 (a draft block batch); a draft with a prompt ring
// (DSV4: ring = its window + a draft block) never takes more than the ring in one call. Never above the target's ubatch.
// The runtime (common_speculative_init_result) and fit's measure of the draft (common_fit_apply) both use it: fit measured the draft at the
// target's ubatch, counted 6.3 GiB it never takes and left the context at its 4096 minimum (Inkling 2 + DSpark, 2026-11-25).
// test: tests/test-draft-ubatch-fork.cpp

#include "llama.h"
#include "llama-fork.h"   // llama_moe_get_opt

#include <algorithm>

#include <cstdint>
#include <cstdlib>

// the rule over a row's bytes: the largest power of two whose rows stay within the draft's weight size (per_tok 0: the target's ubatch)
static inline uint32_t draft_ubatch_rows_fork(uint64_t per_tok, uint64_t draft_bytes, uint32_t n_ubatch_tgt, uint32_t ring /* 0: no prompt ring */) {
    const uint64_t want    = per_tok ? draft_bytes / per_tok : n_ubatch_tgt;
    uint32_t ub = 64;
    while (ub * 2 <= n_ubatch_tgt && ub * 2 <= want) { ub *= 2; }
    if (ring > 0) {
        while (ub > 64 && ub / 2 >= ring) { ub /= 2; }
    }
    return ub < n_ubatch_tgt ? ub : n_ubatch_tgt;
}

static inline uint32_t draft_ubatch_fork(uint64_t n_vocab, uint64_t draft_bytes, uint32_t n_ubatch_tgt, uint32_t ring /* 0: no prompt ring */) {
    return draft_ubatch_rows_fork(n_vocab * 8, draft_bytes, n_ubatch_tgt, ring);
}

// a DFlash/DSpark draft's prompt catch-up row makes no logits (only its block of a few rows does): measured 18.6 MiB of graph for 128 catch-up rows of
// the Inkling 2 Mini DSpark draft (width 2304), 16 floats of the draft's width a row. Sized by vocab-wide rows its calls were 128 rows: 128 calls, 0.9 s
// after a 16k prompt (user 2026-12-14: "make catch-up calls bigger by default")
static inline uint64_t draft_catchup_row_bytes_fork(uint64_t n_embd_draft) { return n_embd_draft * sizeof(float) * 16; }

// the rule for a loaded (or dry-loaded, no_alloc) draft model
// catch_up_rows: the runtime context of a DFlash-family draft without the prompt ring, whose big calls are catch-up rows (fit keeps the vocab rule)
static inline uint32_t common_speculative_draft_ubatch(const llama_model * model_dft, uint32_t n_ubatch_tgt, bool catch_up_rows = false) {
    // a DSV4 draft with the prompt ring never takes more than its window (n_swa rows injected) plus a draft block in one call:
    // ubatch 4096 reserved 15.5 GiB outside the block pool on DeepSeek 4.1 (1 MiB of vocab rows a token)
    char hc[32];
    const bool ring = llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", hc, sizeof(hc)) >= 0 && std::atoi(hc) > 0;
    // --moe draft-ubatch=N: the test arm for the prompt catch-up's call size (its rows make no logits: 128 calls of 128 rows took 0.9 s on a 16k prompt)
    if (const char * o = llama_moe_get_opt("draft-ubatch"); o && std::atoi(o) > 0) {
        return std::min<uint32_t>((uint32_t) std::atoi(o), n_ubatch_tgt);
    }
    char bs[32];
    if (catch_up_rows && !ring && llama_model_meta_val_str(model_dft, "dflash.block_size", bs, sizeof(bs)) >= 0) {
        return draft_ubatch_rows_fork(draft_catchup_row_bytes_fork((uint64_t) llama_model_n_embd(model_dft)), llama_model_size(model_dft), n_ubatch_tgt, 0);
    }
    return draft_ubatch_fork(llama_vocab_n_tokens(llama_model_get_vocab(model_dft)), llama_model_size(model_dft), n_ubatch_tgt,
                             ring ? (uint32_t) llama_model_n_swa(model_dft) + 64 : 0);
}
