// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 The llama.cpp-fork authors. Licensed under the Apache License, Version 2.0, see fork/LICENSE.
#pragma once
// fork: the MoE expert cache's next-layer router predictor. At a MoE layer it predicts the next layers' router logits from this layer's input (stacked
// learned predictors, else the next router), hands them to the cache, which fetches the experts they pick, and trains the predictors in the graph by NLMS
// once the target layers' real router logits exist. The cache owns the weights (llama_moe_cache_layer_fork::pred_all, pred_q, pred_mu; llama-moecache-fork.cpp).

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <vector>

struct llm_graph_context;
struct llama_moe_cache_layer_fork;

// MoE expert cache router predictor: predictions made at an earlier layer, keyed by target layer;
// trained (in the graph) once the target layer's router logits exist
struct moe_pred_src {
    ggml_tensor *  w;                 // stacked [n_embd, n_expert * K]
    ggml_tensor *  q;                 // its Q8_0 prediction copy (nullptr: predict from w)
    ggml_tensor *  x;                 // the source layer's MoE input [n_embd, n_tokens]
    ggml_tensor *  pred;              // stacked prediction [n_expert * K, n_tokens]
    ggml_tensor *  mu;
    ggml_backend_t backend;
    int            K;
    std::vector<ggml_tensor *> real;  // the target layers' router logits, collected in order
};

// the per-graph state: source layer -> its predictions, target layer -> the source layers that predicted it (members of llm_graph_context)
using llama_nextlayer_pred_srcs_fork = std::map<int, moe_pred_src>;
using llama_nextlayer_pred_todo_fork = std::map<int, std::vector<int>>;

// the predictions of the next layers' router logits from layer il's MoE input mc_inp (or the router's own input in probs_in), registered for training
// on decode and small batches; nullptr when this layer does not predict. mc_mix: the prompt mix runs this layer.
ggml_tensor * llama_nextlayer_pred_build_fork(const llm_graph_context & g, const llama_moe_cache_layer_fork * mcache, ggml_tensor * mc_inp, ggml_tensor * probs_in,
                                              ggml_backend_t cpu_backend, bool mc_pp, bool mc_mix, int64_t n_tokens, int64_t n_embd, int il);

// layer il's router logits exist: the update nodes of the predictors that targeted this layer
void llama_nextlayer_pred_train_fork(const llm_graph_context & g, ggml_tensor * logits, int il);

// Q8_0 prediction copy <- fp16 master (llama-moecache-fork.cpp at start and after loading saved weights)
void pred_requant(llama_moe_cache_layer_fork & pub);
