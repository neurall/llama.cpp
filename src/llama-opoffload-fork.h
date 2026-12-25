#pragma once
// fork: op offload off for a context whose graph's fixed part does not fit (llama_context::sched_reserve). Op offload copies the host expert weights into the
// compute buffer, a part that does not shrink with the micro-batch: two measures (n_tokens and n_tokens / 2) give that fixed part and the per-token slope. When
// fixed + the margins + a 512-token pass do not fit the card's free VRAM, the context runs without op offload, and its pass then takes at most half of what the
// margins leave (the KV gets the other half). RTX 4060 8 GB, Inkling 2 Mini 12k (W10, 2026-11-26): graph 10147 MiB at 8192 tokens, 8356 at 4096 = 6566 MiB fixed,
// free 5950 < 8737 MiB: HTTP 500 before; without op offload at 8192 tokens the KV got 10240 cells and the 18642-token prompt did not fit.
// test: tests/test-opoffload-fork.cpp

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct opoff_plan_fork {
    bool     off     = false;   // run this context without op offload
    uint32_t ubatch  = 0;       // the micro-batch without op offload (0: keep the configured one)
    double   fixed   = 0.0;     // bytes of the graph that do not grow with tokens
    double   per_tok = 0.0;     // bytes a token
    double   need    = 0.0;     // what a 512-token pass with op offload needs beside the margins
    double   left    = 0.0;     // bytes left beside the margins (and the KV's fixed part)
    uint32_t ubatch_on = 0;     // op offload kept: the largest pass beside its copies and the KV of n_tokens cells
};

// the op offload fit check also runs for passes of 128 to 512 tokens on a GPU run: common.cpp retries a failed context at smaller micro-batches, and a check
// that stopped above 512 let the 512-token try through to a context whose every request failed with "Compute error" (Inkling 2 Mini, 8 GB 4060, 2026-11-27)
static inline bool opoff_check_due_fork(bool op_offload, int n_gpu_layers, uint32_t n_tokens) {
    return n_tokens > 512 || (op_offload && n_gpu_layers > 0 && n_tokens >= 128);
}

// Where a layer's attention runs: on the card that holds its K and V, when that card runs the op (llama-graph.cpp, build_attn_mha). Left to the scheduler, a node
// without weights takes its neighbours' backend: in a layer whose weights wait in RAM those are CPU matmuls, so the attention ran on the CPU and every answer
// token copied the layer's whole KV down from the card (GLM 5.3 Flash at 3.5k cells: 70 MB, 71 of 232 ms a token; ERNIE 5.5: 68 ms; DeepSeek V4 Flash: 27 ms;
// rows 56361-56372, 2026-12-25). On the card it takes one query up and one result down. other_card_part: a part --moe attn-split computes on another card on purpose
static inline bool attn_on_kv_card_fork(bool opt_on, bool kv_on_card, bool card_runs_op, bool other_card_part) {
    return opt_on && kv_on_card && card_runs_op && !other_card_part;
}

// The device that holds the stored rows an attention's K is made of: t through its views, and through the concats a model with several caches builds its K from
// (DeepSeek V4: the window's rows joined with the compressed ones). dev_of(a tensor with a buffer): where its bytes are, nullptr for host memory. nullptr: host
// memory, two devices, or a K computed another way. made: the concats on the way, they run where the rows are (left on the CPU they would copy every cache down
// and the joined K up again). Until 2026-12-25 04:35 only views were followed: DeepSeek V4 Flash kept its 21 attentions on the CPU (row 56396: 6.81 o/s against
// the release's 6.88, "sched time" 920 splits in both)
template <typename F> static inline void * attn_rows_dev_fork(ggml_tensor * t, F && dev_of, std::vector<ggml_tensor *> & made) {
    while (t->view_src) { t = t->view_src; }
    if (t->buffer) { return dev_of(t); }
    if (t->op != GGML_OP_CONCAT || !t->src[0] || !t->src[1]) { return nullptr; }
    made.push_back(t);
    void * d0 = attn_rows_dev_fork(t->src[0], dev_of, made);
    return d0 && d0 == attn_rows_dev_fork(t->src[1], dev_of, made) ? d0 : nullptr;
}

// the micro-batch cut from free VRAM: room = free - margins; graph_tok = graph bytes a token. kv_half (op offload off): the graph takes at most half of the
// room and the KV the other half, as the op offload off plan does; otherwise the pass takes all of it with one KV cell a token. With --no-op-offload on an
// 8 GB 4060 the full cut gave the KV 4608 cells and a 12k prompt failed with "Context size has been exceeded" (Inkling 2 Mini, 2026-11-27)
// op offload's copies do not fit: stop the run (true) or turn op offload off and go on (false). A GPU run without the expert cache stops (its
// prompt experts would all run on the CPU); with the cache placed the cache streams them to the card; -ngl 0 asked for the CPU (2026-11-28)
static inline bool opoff_oom_exits_fork(int n_gpu_layers, bool moe_cache) {
    return n_gpu_layers > 0 && !moe_cache;
}

static inline uint32_t ub_cut_fork(size_t free_b, size_t margin, double graph_tok, size_t kv_row, uint32_t n_tokens, bool kv_half) {
    if (free_b <= margin || graph_tok <= 0) { return 0; }
    const double room = (double) (free_b - margin);
    const double u = kv_half ? room / 2 / graph_tok : room / (graph_tok + kv_row);
    return (uint32_t) std::min<double>(n_tokens, u) / 32 * 32;
}

// lt / lt2: the graph's bytes on the card at n_tokens and n_tokens / 2; margin: the card's VRAM margin; kv_margin, kv_fixed, kv_row: the KV arena's margin,
// fixed part and bytes a cell (llama_moe_cache_kv_arena_shape_fork)
static inline opoff_plan_fork opoff_plan_fork_calc(size_t lt, size_t lt2, uint32_t n_tokens, size_t free_b, size_t margin, size_t kv_margin, size_t kv_fixed, size_t kv_row) {
    opoff_plan_fork p;
    if (lt == 0 || lt2 >= lt || n_tokens < 2) { return p; }
    p.per_tok = (double) (lt - lt2) / (n_tokens - n_tokens / 2);
    p.fixed   = std::max(0.0, (double) lt - p.per_tok * n_tokens);
    const uint32_t n_min = std::min<uint32_t>(512, n_tokens);   // a pass smaller than 512 tokens asks for its own size
    // beside the copies: a pass of n_min tokens and the KV of a prompt as long as the configured micro-batch (the 12 GB check passed with 616 MiB left for
    // both: the cut then gave the pass all of it and the KV 0 MiB, every request "Compute error", Inkling 2 Mini, 2026-11-28)
    p.need    = p.fixed + std::max(margin, kv_margin) + kv_fixed + n_min * p.per_tok + (double) n_tokens * kv_row;
    p.left    = (double) free_b - (std::max(margin, kv_margin) + kv_fixed);
    if ((double) free_b >= p.need) {
        // op offload stays: the pass beside the copies and that KV (the cut through the origin left the fixed part out)
        const double u = (p.left - p.fixed - (double) n_tokens * kv_row) / p.per_tok;
        p.ubatch_on = (uint32_t) std::min<double>(n_tokens, u) / 32 * 32;
        return p;
    }
    p.off  = true;
    const uint32_t u_off = p.left > 0 ? (uint32_t) std::min<double>(n_tokens, p.left / 2 / p.per_tok) / 32 * 32 : 512;
    if (u_off < n_tokens) { p.ubatch = std::max<uint32_t>(512, u_off); }
    return p;
}

// A run without the expert cache has no pool to size its first micro-batch: the compute buffer of the configured micro-batch must fit the card's free VRAM itself.
// lt / lt2: the graph's bytes on the card at n_tokens and at n_tokens / 2 (measure-only reserves): a fixed part and a part per token. Returns the largest micro-batch
// (32-token steps, at least 128) whose graph fits free_b less the margin, n_tokens when the configured one fits, 0 when not even 128 tokens fit.
// (Inkling 2 Mini, --moe-expert-cache 0 on a 7154 MiB simulated card: 13218152448 bytes at 8192 tokens against 3964 MiB free: "failed to create context", 2026-11-28)
static inline uint32_t ub_fit_nocache_fork(size_t lt, size_t lt2, uint32_t n_tokens, size_t free_b, size_t margin) {
    if (lt <= free_b - std::min(free_b, margin)) { return n_tokens; }
    const double room = free_b > margin ? (double) (free_b - margin) : 0.0;
    const double per_tok = lt2 < lt && n_tokens >= 2 ? (double) (lt - lt2) / (n_tokens - n_tokens / 2) : (double) lt / std::max<uint32_t>(1, n_tokens);
    const double fixed = std::max(0.0, (double) lt - per_tok * n_tokens);
    if (per_tok <= 0.0 || room <= fixed) { return 0; }
    const uint32_t u = (uint32_t) std::min<double>(n_tokens, (room - fixed) / per_tok) / 32 * 32;
    return u >= 128 ? u : 0;
}

// The pools' fit (llama_context::sched_reserve, fit_ub) sizes a pass with measure-only probes against each card's room; the real reserve then checks the
// graph it built against the pool (llama_moe_cache_alias_fit_fork). When the real one refuses a size the probe passed, the probe missed short_b (the real
// reserve's shortfall over the pool) plus the slack it saw (room0 - s0 at that size). gap: what the fit adds to that card's probes from then on, so both rules
// refuse the same size and the next fit is the last. 0 when the card fit for real. A size the probe refused as well (s0 > room0): only what the real need is
// above the probe's. The whole shortfall of 4096 tokens (2047 MiB) added to every size refused 512 tokens too (302 MiB in 1900): the graphs went outside the
// pool and the start failed (Glimmer 30B + draft, 8 GB laptop card, 2026-12-23).
static inline size_t ub_fit_gap_fork(size_t s0, size_t room0, size_t short_b) {
    return short_b && short_b + room0 > s0 ? short_b + room0 - s0 : 0;
}

// do token pieces (--moe cs-pieces) let a larger pass fit? plain, pieces: each card's need at hi tokens without and with them (by the line through the origin on the
// tightest card, at least one 32-token step more). GLM 5.3 on 2 x 8 GB, 2026-12-23: 3936 tokens needed 1981 MiB on the tight card either way, and the pieces, on because the plain
// pass did not fit, made its experts' work 4.1 s of 19.4 s slower (four calls of 794 columns instead of one of 3178)
static inline bool ub_pieces_help_fork(uint32_t hi, const size_t * plain, const size_t * pieces, const size_t * gap, const size_t * room, size_t n) {
    double a = 0, b = 0;
    for (size_t k = 0; k < n; ++k) {
        const double r = (double) std::max<size_t>(1, room[k]);
        a = std::max(a, (double) (plain[k]  + gap[k]) / r);
        b = std::max(b, (double) (pieces[k] + gap[k]) / r);
    }
    return a > 0 && b > 0 && hi / b >= hi / a + 32;
}

// the first size above hi the fit tries after the free-VRAM cut (which runs before the pools exist and can sit below what they hold): hi scaled by the
// tightest card's room / (graph + scratch + gap) at hi, at most asked, on 32 tokens; 0 when that is not 32 tokens above hi. asked 0: no free-VRAM cut to
// back up from (and after a real reserve refused a size: the fit then only steps down, merge_rel Qwen3.8 14k on 2 x 8 GB, 2026-12-11: the back-up
// returned the refused 8032 tokens again, 1660 reserves in 20 min, no request served)
static inline uint32_t ub_up_fork(uint32_t hi, uint32_t asked, const size_t * s, const size_t * gap, const size_t * room, size_t n) {
    if (asked <= hi || hi == 0) { return 0; }
    double scale = (double) asked / (double) hi;
    for (size_t k = 0; k < n; ++k) {
        const double need = (double) s[k] + (double) gap[k];
        if (need > 0) { scale = std::min(scale, (double) room[k] / need); }
    }
    const uint32_t up = (uint32_t) ((double) hi * scale) / 32 * 32;
    return up >= hi + 32 ? up : 0;
}
