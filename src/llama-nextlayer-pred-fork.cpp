// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 The llama.cpp-fork authors. Licensed under the Apache License, Version 2.0, see fork/LICENSE.
#include "llama-nextlayer-pred-fork.h"

#include "llama-graph.h"
#include "llama-moecache-fork.h"

#include <algorithm>

bool llama_moe_cache_pp_pred_want_fork(int64_t n_tokens);   // llama-moecache-fork.cpp: the prompt chain's fetch list: the next layers' router logits come to the host in this pass

ggml_tensor * llama_nextlayer_pred_build_fork(const llm_graph_context & g, const llama_moe_cache_layer_fork * mcache, ggml_tensor * mc_inp, ggml_tensor * probs_in,
                                              ggml_backend_t cpu_backend, bool mc_pp, bool mc_mix_b, int64_t n_tokens, int64_t n_embd, int il) {
    ggml_context *       ctx0  = g.ctx0;
    ggml_cgraph *        gf    = g.gf;
    ggml_backend_sched_t sched = g.sched;
    auto & moe_pred_srcs = g.moe_pred_srcs;
    auto & moe_pred_todo = g.moe_pred_todo;
    const auto cb = [&g](ggml_tensor * t, const char * name, int l) { g.cb(t, name, l); };
    ggml_tensor * mc_pred = nullptr;
    ggml_tensor * pw = mcache->pred_all ? mcache->pred_all : mcache->pred_w;
    if (pw && pw->buffer && mcache->pred_on && (!mc_pp || (cpu_backend && llama_moe_cache_pp_pred_want_fork(n_tokens))) && !mc_mix_b) {
        // the next layers' router logits from this layer's input (learned predictors, else the next
        // router), on their GPU in the split before the CPU copy; handed to the CPU gate op as src[4]
        // ([n_expert*ahead, n_tokens]), where the cache's observer reads them
        ggml_backend_dev_t wdev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(pw->buffer));
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            // the predictor reads what the routers read: the expert input, or the router's own input where the experts run in a latent space (Kimi K3.1)
            ggml_tensor * x_in = pw->ne[0] == n_embd ? mc_inp
                               : probs_in && probs_in->op == GGML_OP_MUL_MAT && probs_in->src[1]->ne[0] == pw->ne[0] ? probs_in->src[1] : nullptr;
            if (x_in && wdev && ggml_backend_get_device(b) == wdev && b != cpu_backend) {
                ggml_tensor * x2 = ggml_reshape_2d(ctx0, x_in, pw->ne[0], n_tokens);
                // all lookaheads in one matmul ([n_expert * K, n_tokens], the stacked layout the cache reads)
                mc_pred = ggml_mul_mat(ctx0, mcache->pred_q ? mcache->pred_q : pw, x2);
                ggml_backend_sched_set_tensor_backend(sched, mc_pred, b);
                // train on decode and small batches only: a big prefill batch would sum too many steps
                if (mcache->pred_all && mcache->pred_mu && n_tokens <= 8 && !mc_pp && llama_moe_cache_pred_train_now_fork()) {
                    moe_pred_srcs[il] = { mcache->pred_all, mcache->pred_q, x2, mc_pred, mcache->pred_mu, b, mcache->pred_ahead, {} };
                    for (int k = 0; k < mcache->pred_ahead; ++k) {
                        moe_pred_todo[il + 1 + k].push_back(il);
                    }
                }
                cb(mc_pred, "ffn_moe_pred", il);
                if (cpu_backend) {
                    // copied with the CPU chain's inputs, so the gate op doesn't wait for the GPU chain
                    mc_pred = ggml_cont(ctx0, mc_pred);
                    ggml_backend_sched_set_tensor_backend(sched, mc_pred, cpu_backend);
                    cb(mc_pred, "ffn_moe_pred_cpu", il);
                }
                ggml_build_forward_expand(gf, mc_pred);
                break;
            }
        }
    }
    return mc_pred;
}

void llama_nextlayer_pred_train_fork(const llm_graph_context & g, ggml_tensor * logits, int il) {
    ggml_context *       ctx0  = g.ctx0;
    ggml_cgraph *        gf    = g.gf;
    ggml_backend_sched_t sched = g.sched;
    auto & moe_pred_srcs = g.moe_pred_srcs;
    auto & moe_pred_todo = g.moe_pred_todo;
    // MoE expert cache: train the predictors that targeted this layer (NLMS on the router logits):
    // w += mu/|x|^2 * x (x) (logits - pred), on the predictor's GPU, no host work
    auto it = moe_pred_todo.find(il);
    if (it != moe_pred_todo.end()) {
        for (int src : it->second) {
            auto & e = moe_pred_srcs[src];
            if (logits->ne[1] != e.pred->ne[1] || logits->ne[0] * e.K != e.pred->ne[0]) {
                e.K = -1;   // rows don't match (output-only last layer): no update for this source
                continue;
            }
            e.real.push_back(logits);
            if ((int) e.real.size() != e.K) {
                continue;
            }
            // all targets seen: one stacked update, w += mu/|x|^2 * x (x) (logits - pred)
            std::vector<ggml_tensor *> nodes;
            ggml_tensor * real = e.real[0];
            for (size_t i = 1; i < e.real.size(); ++i) {
                real = ggml_concat(ctx0, real, e.real[i], 0);                        // [n_expert * K, n_tokens]
                nodes.push_back(real);
            }
            ggml_tensor * err = ggml_sub(ctx0, real, e.pred);
            ggml_tensor * nrm = ggml_sum_rows(ctx0, ggml_sqr(ctx0, e.x));            // [1, n_tokens]
            ggml_tensor * g   = ggml_mul(ctx0, ggml_div(ctx0, err, nrm), e.mu);
            ggml_tensor * dw  = ggml_out_prod(ctx0, e.x, g);                         // [n_embd, n_expert * K]
            ggml_tensor * sum = ggml_add(ctx0, e.w, dw);
            ggml_tensor * upd = ggml_cpy(ctx0, sum, e.w);
            for (ggml_tensor * t : { err, nrm, nrm->src[0], g, g->src[0], dw, sum, upd }) {
                nodes.push_back(t);
            }
            ggml_tensor * requant = nullptr;
            if (e.q) {
                // refresh the Q8_0 prediction copy from the updated weights
                ggml_tensor * f32 = ggml_cast(ctx0, sum, GGML_TYPE_F32);
                requant = ggml_cpy(ctx0, f32, e.q);
                nodes.push_back(f32);
                nodes.push_back(requant);
            }
            for (ggml_tensor * t : nodes) {
                ggml_backend_sched_set_tensor_backend(sched, t, e.backend);
            }
            ggml_build_forward_expand(gf, upd);
            if (requant) {
                ggml_build_forward_expand(gf, requant);
            }
        }
        moe_pred_todo.erase(it);
    }
}

// Q8_0 prediction copy <- fp16 master (at start and after loading saved weights; the graph re-quantizes after updates)
void pred_requant(llama_moe_cache_layer_fork & pub) {
    if (!pub.pred_q || !pub.pred_all) {
        return;
    }
    const int64_t n_per_row = pub.pred_all->ne[0], nrows = pub.pred_all->ne[1];
    std::vector<ggml_fp16_t> h(n_per_row * nrows);
    ggml_backend_tensor_get(pub.pred_all, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
    std::vector<float> f(h.size());
    ggml_fp16_to_fp32_row(h.data(), f.data(), (int64_t) f.size());
    std::vector<uint8_t> q(ggml_nbytes(pub.pred_q));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, nrows, n_per_row, nullptr);
    ggml_backend_tensor_set(pub.pred_q, q.data(), 0, q.size());
}
