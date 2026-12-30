#pragma once
// fork: the scheduler's card stamps class each split as expert (moe) or dense time by its first node (ggml-backend.cpp); the dense split's token shares come from the
// dense time per token, so an expert card's work over all tokens must not read as dense. Header-only: tests/test-pass-fork.cpp checks it without a GPU.
#include "ggml.h"
#include "ggml-op-slots-fork.h"
#include <cstring>

// the first node of a staging=0 stream part (its hook waits for the ring's copies)
static inline bool ggml_sched_cs_split_name(const char * name) { return strncmp(name, "ffn_moe_cs_slots-", 17) == 0; }

// expert time: an expert matmul first in a stream pass or over an expert range, a stream part's start, or a stream part's reduce over all tokens (ffn_moe_cs_rel:
// staged keeps that reduce in the matmuls' split; Qwen3.8 IQ4_XS 12k staging=0 read it as dense: the expert card 324 us/token against staged's 270, the
// helper took 51% of the tokens instead of 47%, and the expert card waited 1437 ms of the next pass against 944)
static inline bool ggml_sched_split_moe(bool mul_mat_id, bool cs_pass, bool expert_range, const char * name) {
    return (mul_mat_id && (cs_pass || expert_range)) || ggml_sched_cs_split_name(name) || strncmp(name, "ffn_moe_cs_rel-", 15) == 0;
}
// the same for a split with these nodes. An expert matmul anywhere in it counts, not only as the first node: decided by the first node alone, every new order of the work put another
// node in front (a copy of the hidden state, a reduce, another card's rows) and the experts behind it read as dense; the card looked slow and lost its tokens (1 % on MiMo V2.6)
static inline bool ggml_sched_split_moe_nodes(struct ggml_tensor * const * nodes, int n, bool cs_pass, const char * head_name) {
    bool mm = false, range = false;
    for (int k = 0; k < n; k++) {
        if (nodes[k]->op != GGML_OP_MUL_MAT_ID) { continue; }
        mm = true;
        range = range || ggml_fork_mmid_range_hi(nodes[k]) > ggml_fork_mmid_range_lo(nodes[k]);
    }
    return ggml_sched_split_moe(mm, cs_pass, range, head_name);
}

// fork (bug-log 65): which graphs a card's first blocking input write of this graph waits for. The copy index's last user (n_copies back) always; after a re-plan
// without a drain also the graph just before (another copy index): the new plan may lay this graph's inputs over its memory, and a blocking copy (a tensor the
// CPU computed: the token and per-layer embeddings) is written at once on CUDA's per-thread stream, outside the card's stream order. Pure: tests/test-pass-fork.cpp.
static inline int ggml_backend_sched_first_wait_copies_fork(int n_copies, int cur_copy, int prev_copy, bool replan_nosync, int out[2]) {
    if (n_copies <= 1) { return 0; }
    int n = 0;
    out[n++] = cur_copy;
    if (replan_nosync && prev_copy != cur_copy && prev_copy >= 0 && prev_copy < n_copies) { out[n++] = prev_copy; }
    return n;
}

