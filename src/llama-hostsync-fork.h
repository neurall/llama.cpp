#pragma once
// fork: the host waits (GPU -> CPU syncs) a prompt call's planned path takes, against a budget of one a pass. Pure; the planner logs its WARN line
// (llama_moe_cache_pp_decide_fork) and tests/test-bugreplay-fork.cpp replays the logged case.
//
// A cached MoE layer of the chains meets the host once a pass: the prompt chain's upload op runs on the CPU behind the router, the decode chain's CPU side
// computes the misses (llama-graph.cpp build_moe_ffn: mc_cpu_backend), the predictions' host waits for the rankings and reads the ids back for the late fix
// (ggml-backend.cpp, predicted staging). The host waits there for the router's top-k (copy_input, site 2). The stream into the blocks, the mix and layer
// parallel have no CPU split and no host step per layer (cstream: cpu_backend = nullptr). The dense split is the split planner's (not counted here).
// Qwen3.6 12k, 2 x 3090, pipe_first_wait (2026-11-26, GGML_PF_STATS=2, pipe_first_wait-fpw-12k-pipe.server.log): call 2 of 6828 tokens drew the prompt chain
// with every expert of its 40 layers in the pool ("over 0 experts off the card"): 78 waits over 1 ms (ffn_moe_topk-0..38, 2 passes), 3.25 s; under the
// micro-batch pipeline they ran the cards in lockstep. With every expert on its card the layer's host step uploads nothing: one wait a pass at most (the
// output rows' read), not one a layer. Below PP_MIN_BATCH tokens the chains are the rule (pp_path_rules) and nothing is flagged.
#include "llama-estimate-fork.h"   // PP_* paths, PP_MIN_BATCH

#include <cstdio>
#include <string>

static inline bool pp_path_host_step(int path) { return path == PP_CHAIN || path == PP_DEC || (path >= PP_K && path < PP_K + PP_KN); }

// path: the call's pick; layers: the cached MoE layers a pass runs; passes: the call's passes; pass_tokens: the pass's tokens; off_card: experts no card holds
// (the planner's miss list). flag: a prompt pass with nothing to upload that would wait for the host once a layer.
struct pp_sync_plan { int per_pass = 0, syncs = 0, budget = 0; bool flag = false; std::string why; };
static inline pp_sync_plan pp_host_syncs(int path, int layers, int passes, double pass_tokens, size_t off_card) {
    pp_sync_plan s;
    s.per_pass = pp_path_host_step(path) ? layers : 0;
    s.syncs    = s.per_pass * passes;
    s.budget   = passes;
    s.flag     = pass_tokens >= PP_MIN_BATCH && off_card == 0 && s.per_pass > 1;
    if (s.flag) {
        char b[320];
        snprintf(b, sizeof b, "host syncs: %d passes of %.0f tokens plan %d GPU->CPU waits (%d a pass, one a cached layer) with every expert on its card: "
                 "budget %d (one a pass); the per-layer host step uploads nothing here", passes, pass_tokens, s.syncs, s.per_pass, s.budget);
        s.why = b;
    }
    return s;
}
