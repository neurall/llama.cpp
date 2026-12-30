#include "models.h"
#include "../llama-dsplit-fork.h"
#include "lm-half-fork.h"

#include <algorithm>
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as ergo.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);   // llama-dsplit-fork.cpp
ggml_tensor * llama_ds_k_on_card_fork(ggml_context * ctx, ggml_tensor * k, ggml_backend_dev_t dev);   // llama-graph.cpp

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)

// fork (layer-major): the carried rows of checkpoint k; the store keeps the name pointer, so the names live for the process
static const char * kimi_k31_ckpt_name(int k) {
    static const char * const names[] = { "k31_ckpt0", "k31_ckpt1", "k31_ckpt2", "k31_ckpt3", "k31_ckpt4", "k31_ckpt5", "k31_ckpt6", "k31_ckpt7",
                                          "k31_ckpt8", "k31_ckpt9", "k31_ckpt10", "k31_ckpt11", "k31_ckpt12", "k31_ckpt13", "k31_ckpt14", "k31_ckpt15" };
    GGML_ASSERT(k >= 0 && k < (int) (sizeof(names) / sizeof(names[0])) && "layer-major: more residual checkpoints than names");
    return names[k];
}

//
// Kimi-K3.1 text model: Kimi-K3 with DSA (indexer + top-k) on the full-attention layers.
// KDA layers, cross-layer residuals, latent MoE, situ and the MLA shapes are unchanged.
//   1. full-attention layers run a lightning indexer over the cached latent, keep the
//      top-k cells and attend only to those (the "Gated DSA" of the model card)
//   2. the indexer keeps its own per-token key cache, one cell per attention cell
//

void llama_model_kimi_k31::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q, false);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
    ml.get_key(LLM_KV_KDA_HEAD_DIM,                hparams.n_embd_head_kda);
    ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,        hparams.kda_gate_lower_bound, false);

    // the MLA cache holds the compressed latent
    // set it here too, as older GGUFs have no value_length key
    hparams.n_embd_head_v_full = hparams.n_lora_kv;

    // n_head_kv == 0 marks a KDA (recurrent) layer, as in kimi-linear
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
    }

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,        hparams.n_expert_shared);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,  hparams.n_layer_dense_lead, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,       hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,        hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hparams.expert_gating_func);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,       hparams.n_expert_latent, false);

    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,          hparams.attn_res_block_size);
    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,         hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,  hparams.situ_linear_beta);

    // DSA indexer, present on the dense-attention layers only
    hparams.f_norm_eps = 1e-5f; // eps of the indexer key LayerNorm
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,     hparams.f_norm_eps, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    // every DSA layer scores its own selection unless the GGUF says otherwise
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 1);
    ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);

    if (hparams.indexer_top_k > 0) {
        GGML_ASSERT(hparams.indexer_n_head > 0 && hparams.indexer_head_size > 0);
        GGML_ASSERT(hparams.n_lora_q > 0 && "the indexer queries come from the MLA q latent");
    }

    switch (hparams.n_layer()) {
        case 93: type = LLM_TYPE_2_8T_A50B; break; // Kimi-K3.1-Pro
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_kimi_k31::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_latent = hparams.n_expert_latent > 0 ? hparams.n_expert_latent : n_embd;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    if (hparams.attn_res_block_size > 0) {
        output_res_score = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_SCORE, "weight"), {n_embd}, 0);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

        if (hparams.attn_res_block_size > 0) {
            layer.attn_res_score = create_tensor(tn(LLM_TENSOR_ATTN_RES_SCORE, "weight", i), {n_embd}, 0);
            layer.ffn_res_score  = create_tensor(tn(LLM_TENSOR_FFN_RES_SCORE,  "weight", i), {n_embd}, 0);
        }

        const int64_t head_dim = hparams.n_embd_head_kda;
        const int64_t d_conv   = hparams.ssm_d_conv;
        const int64_t d_inner  = head_dim * n_head;

        if (hparams.is_recr(i)) {
            // conv1d may be stored 4D [d_conv, 1, d_inner, 1] or 3D (quantization drops the trailing 1)
            auto conv = [&](llm_tensor tid) {
                ggml_tensor * t = create_tensor(tn(tid, "weight", i), {d_conv, 1, d_inner, 1}, TENSOR_NOT_REQUIRED);
                return t ? t : create_tensor(tn(tid, "weight", i), {d_conv, 1, d_inner}, 0);
            };
            layer.ssm_q_conv = conv(LLM_TENSOR_SSM_CONV1D_Q);
            layer.ssm_k_conv = conv(LLM_TENSOR_SSM_CONV1D_K);
            layer.ssm_v_conv = conv(LLM_TENSOR_SSM_CONV1D_V);

            create_tensor_qkv(layer, i, n_embd, d_inner, d_inner, d_inner, 0);

            layer.ssm_f_a  = create_tensor(tn(LLM_TENSOR_SSM_F_A,  "weight", i), {n_embd, head_dim}, 0);
            layer.ssm_f_b  = create_tensor(tn(LLM_TENSOR_SSM_F_B,  "weight", i), {head_dim, d_inner}, 0);
            layer.ssm_beta = create_tensor(tn(LLM_TENSOR_SSM_BETA, "weight", i), {n_embd, n_head}, 0);

            // K3's A_log is a plain 1-D [n_head] tensor (kimi-linear's is padded)
            layer.ssm_a = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i), {n_head}, 0);
            layer.ssm_dt_b = create_tensor(tn(LLM_TENSOR_SSM_DT, "bias", i), {d_inner}, 0);

            // K3 uses a single full-rank gate instead of kimi-linear's g_a/g_b pair
            layer.ssm_g      = create_tensor(tn(LLM_TENSOR_SSM_G,    "weight", i), {n_embd, d_inner}, 0);
            layer.ssm_o_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", i), {head_dim}, 0);
            layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {d_inner, n_embd}, 0);
        } else {
            const int64_t q_lora_rank      = hparams.n_lora_q;
            const int64_t kv_lora_rank     = hparams.n_lora_kv;
            const int64_t n_embd_head_k    = hparams.n_embd_head_k_mla();
            const int64_t n_embd_head_v    = hparams.n_embd_head_v_mla();
            const int64_t qk_rope_head_dim = hparams.n_rot();
            const int64_t qk_nope_head_dim = n_embd_head_k - qk_rope_head_dim;

            layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, TENSOR_NOT_REQUIRED);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, 0);

            if (layer.attn_q_a_norm) {
                layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", i), {n_embd, q_lora_rank}, 0);
                layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", i), {q_lora_rank, n_head * n_embd_head_k}, 0);
            } else {
                layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_head * n_embd_head_k}, 0);
            }

            layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), {n_embd, kv_lora_rank + qk_rope_head_dim}, 0);
            layer.wkv_b     = create_tensor(tn(LLM_TENSOR_ATTN_KV_B, "weight", i),
                                            {kv_lora_rank, n_head * (qk_nope_head_dim + n_embd_head_v)},
                                            TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wkv_b) {
                layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", i), {qk_nope_head_dim, kv_lora_rank, n_head}, 0);
                layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", i), {kv_lora_rank, n_embd_head_v, n_head}, 0);
            }

            // K3: sigmoid output gate applied to the attention output before o_proj
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_head * n_embd_head_v}, TENSOR_NOT_REQUIRED);

            // DSA lightning indexer, present on the layers the GGUF marks as indexer layers
            if (hparams.indexer_top_k > 0 && hparams.is_indexer_full(i)) {
                const int64_t n_idx_head = hparams.indexer_n_head;
                const int64_t n_idx_dim  = hparams.indexer_head_size;

                layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, n_idx_head * n_idx_dim}, 0);
                layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, n_idx_dim}, 0);
                layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {n_idx_dim}, 0);
                layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {n_idx_dim}, 0);
                layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, n_idx_head}, 0);
            }

            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * n_embd_head_v, n_embd}, 0);
        }

        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        } else {
            const int64_t n_ff_exp = hparams.n_ff_exp();

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);

            // routed experts live in the latent space
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd_latent, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd_latent, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd_latent, n_ff_exp, n_expert}, 0);

            if (hparams.n_expert_latent > 0) {
                layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, n_embd_latent}, 0);
                layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {n_embd_latent, n_embd}, 0);
                layer.ffn_routed_norm = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM, "weight", i), {n_embd_latent}, TENSOR_NOT_REQUIRED);
            }

            // shared experts stay at n_embd, width = moe_intermediate_size * n_expert_shared
            const int64_t n_ff_shexp = n_ff_exp * (hparams.n_expert_shared > 0 ? hparams.n_expert_shared : 1);
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, TENSOR_NOT_REQUIRED);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, TENSOR_NOT_REQUIRED);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, TENSOR_NOT_REQUIRED);
        }
    }
}

llama_model::memory_layers llama_model_kimi_k31::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    // DSA layers keep a K-only MLA cache plus a per-token indexer key cache,
    // the KDA layers stay recurrent
    memory_layers res = get_memory_layers_trunk();

    res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il); };
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_kimi_k31::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)
// linear_beta <= 0 disables the transform on the up branch
static ggml_tensor * kimi_k31_situ(ggml_context * ctx0, ggml_tensor * gate, ggml_tensor * up,
                                  float beta, float linear_beta) {
    ggml_tensor * a = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, gate, 1.0f/beta)), beta);
    a = ggml_mul(ctx0, a, ggml_sigmoid(ctx0, gate));

    if (linear_beta > 0.0f) {
        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/linear_beta)), linear_beta);
    }
    return ggml_mul(ctx0, a, up);
}

//
// cross-layer residual attention
//

// layout is [n_embd, n_ckpt, n_tokens]: rms_norm reduces over ne0, dsv4_hc_pre over ne1
// append the new checkpoint, do not re-fold the whole chain
void llama_model_kimi_k31::graph::res_push(ggml_tensor * cur, int64_t n_embd, int64_t n_tokens) {
    ggml_tensor * ckpt = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    resi_stack = resi_stack ? ggml_concat(ctx0, resi_stack, ckpt, 1) : ckpt;
}

ggml_tensor * llama_model_kimi_k31::graph::res_mix(ggml_tensor * cur, ggml_tensor * score_w,
                                                  int64_t n_tokens, int il) {
    if (!resi_stack) {
        return cur; // layer 0: nothing banked yet
    }

    const int   n_ckpt = (int) resi_stack->ne[1];
    const float eps    = hparams.f_norm_rms_eps;

    ggml_tensor * src = resi_stack;   // [n_embd, n_ckpt, n_tokens]

    // one rms_norm scores all checkpoints at once
    // note: the scores use the normalized values, but the sum below uses the raw ones
    ggml_tensor * sc_src = ggml_rms_norm(ctx0, src, eps);
    sc_src = ggml_mul(ctx0, sc_src, score_w);
    sc_src = ggml_sum_rows(ctx0, sc_src);                          // [1, n_ckpt, n_tokens]
    sc_src = ggml_reshape_2d(ctx0, sc_src, n_ckpt, n_tokens);

    // the current residual stream is scored apart, so the stack stays append-only
    ggml_tensor * sc_cur = ggml_rms_norm(ctx0, cur, eps);
    sc_cur = ggml_mul(ctx0, sc_cur, score_w);
    sc_cur = ggml_sum_rows(ctx0, sc_cur);                          // [1, n_tokens]

    ggml_tensor * scores = ggml_concat(ctx0, sc_src, sc_cur, 0);   // [n_ckpt+1, n_tokens]
    ggml_tensor * probs  = ggml_soft_max(ctx0, scores);            // over ne0 = n_ckpt+1
    cb(probs, "res_probs", il);

    // split the sum: hc_pre handles the stack, a broadcast-multiply the current stream
    ggml_tensor * p_src = ggml_cont(ctx0, ggml_view_2d(ctx0, probs, n_ckpt, n_tokens, probs->nb[1], 0));
    ggml_tensor * p_cur = ggml_cont(ctx0, ggml_view_2d(ctx0, probs, 1, n_tokens, probs->nb[1],
                                                       probs->nb[0] * n_ckpt));

    ggml_tensor * out = ggml_dsv4_hc_pre(ctx0, src, p_src);
    out = ggml_add(ctx0, out, ggml_mul(ctx0, cur, p_cur));

    return out;
}

bool llama_lm_split_fork();   // fork: --moe lm-split (llama-graph.cpp)

llama_model_kimi_k31::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {

    ggml_tensor * cur;
    ggml_tensor * inpL;

    const uint32_t res_bs        = hparams.attn_res_block_size;
    const bool     use_attn_res  = res_bs > 0;
    const int64_t  n_embd_latent = hparams.n_expert_latent > 0 ? hparams.n_expert_latent : n_embd;

    // the FFN of layer il on its normed input
    auto build_layer_ffn = [&](ggml_tensor * x, int il) {
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            ggml_tensor * g = build_lora_mm(model.layers[il].ffn_gate, x);
            ggml_tensor * u = build_lora_mm(model.layers[il].ffn_up,   x);
            x = kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta);
            x = build_lora_mm(model.layers[il].ffn_down, x);
            cb(x, "ffn_out", il);
            return x;
        }
        return build_latent_moe(x, model.layers[il], n_embd_latent, il);
    };

    // fork (layer-major prompt, lm-half-fork.h): the layers [lm_lo, lm_hi) of a group; with --moe lm-experts each layer in two halves, its attention (lm_phase 1,
    // chunk by chunk with the memory) and its FFN (lm_phase 2, over a super-chunk, no memory); the head alone last (lm_lo == lm_hi == n_layer).
    // The state rows between the graphs are 2 x n_embd a token: the residual stream and the FFN's input (its checkpoint mix and norm). The mix reads the
    // residual checkpoints, so the attention half computes it and the FFN half needs none. The checkpoints (a layer's raw input every attn_res.block_size
    // layers) are carried rows (llama-lmcarry-fork.h), one name each: written once by the group that banks them, read by every later attention and the head.
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int  lm_phase = llama_lm_phase_fork();
    const bool lm_win   = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split: the FFN half over the cards by token range (dense-lead FFN, router, latent down / up, routed norm, shared expert per
        // range with its copies); the routed experts for all tokens on the layer's home card, where the walk holds the layer
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * h = lm_rows_input_fork(*this, 2 * n_embd);
            const size_t NR = ds_r.size();
            size_t xr = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { xr = r; } }
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            std::vector<ggml_tensor *> pr(NR), fr(NR), lg(NR), rin(NR), c(NR), y(NR);
            const bool dense = (uint32_t) il < hparams.n_layer_dense_lead;
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * rows = ggml_cont(ctx0, ds_rows(h, r));
                const int64_t n = rows->ne[1];
                pr[r] = ggml_cont(ctx0, ggml_view_2d(ctx0, rows, n_embd, n, rows->nb[1], 0));
                fr[r] = ggml_cont(ctx0, ggml_view_2d(ctx0, rows, n_embd, n, rows->nb[1], n_embd * ggml_element_size(rows)));
                if (dense) {
                    ggml_tensor * g = build_lora_mm(L[r].ffn_gate, fr[r]);
                    ggml_tensor * u = build_lora_mm(L[r].ffn_up,   fr[r]);
                    c[r] = build_lora_mm(L[r].ffn_down, kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta));
                } else {
                    rin[r] = L[r].ffn_routed_down ? ggml_mul_mat(ctx0, L[r].ffn_routed_down, fr[r]) : fr[r];
                    lg[r]  = ggml_mul_mat(ctx0, L[r].ffn_gate_inp, fr[r]);
                }
                ds_pin(ds_r[r].b);
            }
            if (!dense) {
                ds_skip();
                ggml_tensor * logits = lg[0], * call = rin[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, rin[r], 1); }
                ds_pin(ds_r[xr].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, rin[r], nullptr }); }
                const auto & ml = model.layers[il];
                build_moe_ffn(call, nullptr, ml.ffn_up_exps, ml.ffn_gate_exps, ml.ffn_down_exps, llama_dsplit_mirror_fork(model, ml.ffn_exp_probs_b, ds_r[xr].dev),
                        hparams.n_expert, hparams.n_expert_used(), LLM_FFN_SITU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
                std::vector<ggml_tensor *> mo(NR);
                for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * m = mo[r];
                    if (L[r].ffn_routed_norm) { m = build_norm(m, L[r].ffn_routed_norm, NULL, LLM_NORM_RMS, il); }
                    if (L[r].ffn_routed_up)   { m = ggml_mul_mat(ctx0, L[r].ffn_routed_up, m); }
                    if (L[r].ffn_gate_shexp) {
                        ggml_tensor * g = ggml_mul_mat(ctx0, L[r].ffn_gate_shexp, fr[r]);
                        ggml_tensor * u = ggml_mul_mat(ctx0, L[r].ffn_up_shexp,   fr[r]);
                        m = ggml_add(ctx0, m, ggml_mul_mat(ctx0, L[r].ffn_down_shexp, kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta)));
                    }
                    c[r] = m;
                    ds_pin(ds_r[r].b);
                }
            }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                y[r] = ggml_concat(ctx0, build_cvec(ggml_add(ctx0, pr[r], c[r]), il), fr[r], 0);
                ds_pin(ds_r[r].b);
            }
            ggml_tensor * out = ds_join(y, 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, 2 * n_embd, [&](ggml_tensor * x, int64_t nt) {
            ggml_tensor * p = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[1], 0);
            ggml_tensor * f = ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, nt, x->nb[1], n_embd * ggml_element_size(x)));
            ggml_tensor * c = build_layer_ffn(f, il);
            ggml_tensor * s = build_cvec(ggml_add(ctx0, p, c), il);
            cb(s, "l_out", il);
            return ggml_concat(ctx0, s, f, 0);   // the FFN input stays: the next layer's attention reads only the stream
        });
        return;
    }
    const bool lm_more = lm_win && (lm_hi < n_layer || lm_phase == 1);   // a group after this one: the state rows and the banked checkpoints go out
    const size_t lm_ck_b = (size_t) n_embd * sizeof(float);

    if (lm_lo > 0) {   // a later group: the stream from the state rows; the FFN input half of them is the previous FFN half's, not read here
        ggml_tensor * h = lm_rows_input_fork(*this, 2 * n_embd);
        inpL = ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_embd, n_tokens, h->nb[1], 0));
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
    cb(inpL, "inp_embd", -1);

    // fork (layer-major): the checkpoints the layers before the group banked
    for (int k = 0; lm_win && k < lm_ckpt_before_fork(lm_lo, (int) res_bs); ++k) {
        res_push(lm_carry_input_fork(*this, kimi_k31_ckpt_name(k), lm_ck_b, GGML_TYPE_F32, n_embd), n_embd, n_tokens);
    }

    // K3.1 MLA is nope-only, so there is no position input

    // fork (layer-major): a window builds the memory inputs of the layer kinds it has and keeps every part of a built input allocated (set_input fills them
    // all: an unread one has no buffer and asserts); the head alone builds none
    bool lm_kda = !lm_win, lm_dsa = !lm_win;
    for (int il = lm_lo; lm_win && il < lm_hi; ++il) { (hparams.is_recr(il) ? lm_kda : lm_dsa) = true; }
    auto * inp_k    = lm_kda || lm_dsa ? build_inp_mem_hybrid_k() : nullptr;
    auto * inp_rs   = inp_k ? inp_k->get_recr() : nullptr;
    auto * inp_attn = inp_k ? inp_k->get_attn() : nullptr;
    if (inp_k && !lm_kda) {
        ggml_build_forward_expand(gf, inp_rs->s_copy);
        if (inp_rs->has_rep) { ggml_build_forward_expand(gf, inp_rs->rep_n); ggml_build_forward_expand(gf, inp_rs->rep_cols); }
    }
    if (inp_k && !lm_dsa) { ggml_build_forward_expand(gf, inp_attn->get_k_idxs()); }

    // the indexer cache sits next to the attention cache and shares its cells
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(mctx);
    const auto * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx && inp_attn) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp_attn->mctx->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;   // an unused input asserts in set_input

    const int64_t n_head_kda = hparams.n_head();
    const int64_t head_dim   = hparams.n_embd_head_kda;
    const int64_t d_conv     = hparams.ssm_d_conv;
    const int64_t d_inner    = n_head_kda * head_dim;
    const int64_t n_seqs     = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t kv_lora_rank        = hparams.n_lora_kv;
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    const float   kq_scale_mla        = 1.0f / sqrtf((float) n_embd_head_k_mla);

    ggml_tensor * prev_sel = nullptr;
    ggml_tensor * lm_ffn_in = nullptr;   // fork (layer-major): an attention half's FFN input

    // ---- fork: dense split (token ranges, one per card; the shared kit in llama-graph.cpp, as glm5-next.cpp) -----------------------------------------------
    // Every card computes its token range of every layer with its own copies of the dense weights (llama_dsplit_layer_fork): the checkpoint mixes and norms,
    // the KDA layers (projections, conv and scan per range; the conv window and the recurrent state go from range to range, the last range writes both to the
    // memory, so the scan is sequential over the ranges), the DSA layers (indexer and MLA; every range's rows go into the caches first), the dense-lead FFN,
    // router, latent down / up, routed norm and shared expert. The routed experts in range mode (build_moe_ffn with
    // moe_ranges). The residual checkpoints are banked per range. Not inside a layer-major window and not in a pass short enough to be rolled back (n_rs_seq).
    bool ds_done = false;
    if (!lm_win && n_seqs == 1 && (cparams.n_rs_seq == 0 || (cparams.rs_replay && (int64_t) ubatch.n_seq_tokens > (int64_t) cparams.n_rs_seq + 1)) && ds_plan(4 * d_conv)) {
        ds_done = true;
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        std::vector<ggml_tensor *> sel_r(NR);   // each range's DSA mask, kept for the layers that share it
        std::vector<ggml_tensor *> x(NR), cr(NR), ps(NR), stk(NR, nullptr);
        std::vector<int64_t> nr(NR);
        ds_skip();
        for (size_t r = 0; r < NR; ++r) {
            nr[r] = ds_r[r].t1 - ds_r[r].t0;
            x[r]  = ggml_cont(ctx0, ds_rows(inpL, r));
            ds_pin(ds_r[r].b);
        }
        for (int il = 0; il < n_layer; ++il) {
            if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {   // a draft reads this layer's input (as qwen35moe.cpp)
                res->t_layer_inp[il] = ds_join(x, 1, ds_backend(model.dev_layer(il)));
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }
            const auto & layer = model.layers[il];
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, layer, ds_r[r].dev)); }
            const bool bank = use_attn_res && (uint32_t) il % res_bs == 0;

            // the checkpoint mix of the stream, then the RAW layer input banked (as the one-card path: mix first, bank after)
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                resi_stack = stk[r];
                ggml_tensor * c = use_attn_res ? res_mix(x[r], L[r].attn_res_score, nr[r], il) : x[r];
                if (bank) { res_push(x[r], n_embd, nr[r]); }
                stk[r] = resi_stack;
                cr[r] = build_norm(c, L[r].attn_norm, NULL, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }

            if (hparams.is_recr(il)) {
                const auto * mctx_cur = inp_rs->mctx;
                const auto   kv_head  = mctx_cur->get_head();
                ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
                ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);
                ds_skip();
                ggml_tensor * conv_state_all = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);
                ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
                state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head_kda, n_seqs);
                // replay layout: the pending inputs the rollback kept, for the first range (as qwen35moe.cpp); nothing pending: not read, the fast kernel
                const bool rep0 = cparams.rs_replay && !inp_rs->rs_plain;
                ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr;
                if (rep0) {
                    const int64_t n_pend = (int64_t) cparams.n_rs_seq + 1;
                    const auto pend = [&](ggml_tensor * rows, int64_t a, int64_t n) {
                        return ggml_reshape_4d(ctx0, build_rs(inp_rs, rows, rows->ne[0], n_seqs, nullptr, true), a, n_head_kda, n, n_seqs);
                    };
                    pk  = pend(mctx_cur->get_spk_l(il),  head_dim, n_pend);
                    pv  = pend(mctx_cur->get_spv_l(il),  head_dim, n_pend);
                    pgb = pend(mctx_cur->get_spgb_l(il), head_dim, 2 * n_pend);
                }
                ds_skip();   // the memory reads run where the memory is
                const int64_t conv_state_size = (d_conv - 1) * d_inner;
                const int64_t n_embd_r_total  = 3 * conv_state_size;
                const int64_t n_hist          = d_conv - 1 + (int64_t) cparams.n_rs_seq + 1;   // columns of a history in the replay layout
                const size_t  es_s = ggml_element_size(conv_state_all);
                const size_t  es_m = ggml_element_size(conv_states_all);
                const float   eps_norm = hparams.f_norm_rms_eps;
                ggml_tensor * tail[3] = { nullptr, nullptr, nullptr };
                for (size_t r = 0; r < NR; ++r) {
                    const int64_t n    = nr[r];
                    const bool    last = r + 1 == NR;
                    const llama_layer & Lr = L[r];
                    ggml_tensor * qkv[3];
                    ggml_tensor * conv_store[3] = { nullptr, nullptr, nullptr };
                    for (int q = 0; q < 3; ++q) {
                        ggml_tensor * W  = q == 0 ? Lr.wq : q == 1 ? Lr.wk : Lr.wv;
                        ggml_tensor * Cw = q == 0 ? Lr.ssm_q_conv : q == 1 ? Lr.ssm_k_conv : Lr.ssm_v_conv;
                        ggml_tensor * prev = tail[q] ? tail[q] : cparams.rs_replay ?   // replay layout: [channels, window | pending] per projection, the window behind the kept pending tokens
                                ggml_cont(ctx0, ggml_transpose(ctx0, ggml_get_rows(ctx0, ggml_view_3d(ctx0, conv_state_all, d_inner, n_hist, n_seqs,
                                    d_inner * es_s, conv_state_all->nb[1], q * n_hist * d_inner * es_s), inp_rs->rep_cols_r))) :
                                ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
                                (d_conv - 1) * es_s, n_embd_r_total * es_s, q * conv_state_size * es_s);
                        ggml_tensor * x3 = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, W, cr[r]), d_inner, n, n_seqs);
                        ggml_tensor * cx = ggml_concat(ctx0, prev, ggml_transpose(ctx0, x3), 0);
                        // the last d_conv-1 tokens: the next range's conv window, or (last range) the conv state written to the memory
                        ggml_tensor * win = llama_ds_conv_tail_fork(ctx0, x3, cx, d_conv - 1);
                        if (last) {
                            conv_store[q] = cparams.rs_replay ?
                                ggml_cpy(ctx0, ggml_transpose(ctx0, win), ggml_view_3d(ctx0, conv_states_all, d_inner, d_conv - 1, n_seqs,
                                    d_inner * es_m, conv_states_all->nb[1], kv_head * conv_states_all->nb[1] + q * n_hist * d_inner * es_m)) :
                                ggml_cpy(ctx0, win, ggml_view_3d(ctx0, conv_states_all, d_conv - 1, d_inner, n_seqs,
                                    (d_conv - 1) * es_m, n_embd_r_total * es_m, (kv_head * n_embd_r_total + q * conv_state_size) * es_m));
                            if (!llama_ds_conv_apart_fork()) { ggml_build_forward_expand(gf, conv_store[q]); conv_store[q] = nullptr; }
                        } else {
                            tail[q] = win;
                        }
                        ggml_tensor * X = ggml_ssm_conv(ctx0, cx, ggml_reshape_2d(ctx0, Cw, d_conv, d_inner));
                        X = ggml_silu(ctx0, X);
                        qkv[q] = ggml_reshape_4d(ctx0, X, head_dim, n_head_kda, n, n_seqs);
                    }
                    ggml_tensor * g1 = ggml_add(ctx0, ggml_mul_mat(ctx0, Lr.ssm_f_b, ggml_mul_mat(ctx0, Lr.ssm_f_a, cr[r])), Lr.ssm_dt_b);
                    ggml_tensor * A  = ggml_reshape_3d(ctx0, Lr.ssm_a, 1, n_head_kda, 1);
                    if (hparams.kda_gate_lower_bound > -INFINITY) {
                        g1 = ggml_mul(ctx0, ggml_reshape_3d(ctx0, g1, head_dim, n_head_kda, n), A);
                        g1 = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_scale(ctx0, g1, -1.0f)), hparams.kda_gate_lower_bound);
                    } else {
                        g1 = ggml_mul(ctx0, ggml_reshape_3d(ctx0, ggml_softplus(ctx0, g1), head_dim, n_head_kda, n), A);
                    }
                    g1 = ggml_reshape_4d(ctx0, g1, head_dim, n_head_kda, n, n_seqs);
                    ggml_tensor * beta = ggml_sigmoid(ctx0, ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, Lr.ssm_beta, cr[r]), 1, n_head_kda, n, n_seqs));
                    ggml_tensor * Qc = build_gdn_l2_norm(ctx0, qkv[0], eps_norm);
                    ggml_tensor * Kc = build_gdn_l2_norm(ctx0, qkv[1], eps_norm);
                    std::pair<ggml_tensor *, ggml_tensor *> os;
                    if (!(rep0 && r == 0)) {
                        os = build_delta_net(Qc, Kc, qkv[2], g1, beta, state);
                    } else {   // the kept tokens first, as the one-card op does (keep off: all tokens commit)
                        ggml_tensor * res = ggml_gated_delta_net_ext(ctx0, Qc, Kc, qkv[2], g1, beta, state, pk, pv, pgb, inp_rs->rep_n, false);
                        const size_t rh = ggml_row_size(res->type, head_dim), rt = rh * n_head_kda * n;
                        os.first  = ggml_view_4d(ctx0, res, head_dim, n_head_kda, n, n_seqs, rh, rh * n_head_kda, rt, 0);
                        os.second = ggml_view_4d(ctx0, res, head_dim, head_dim, n_head_kda, n_seqs, rh, rh * head_dim, rh * head_dim * n_head_kda, rt * n_seqs);
                    }
                    ggml_tensor * output    = ggml_cont(ctx0, os.first);
                    ggml_tensor * new_state = ggml_cont(ctx0, os.second);
                    if (last) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs,
                                ssm_states_all->nb[1], kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
                        for (ggml_tensor * s : conv_store) { if (s) { ggml_build_forward_expand(gf, s); } }   // behind the first range's read of the windows they overwrite
                    } else {
                        state = new_state;   // the next range continues from here
                    }
                    // K3: one full-rank output gate
                    ggml_tensor * g2     = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, Lr.ssm_g, cr[r]), head_dim, n_head_kda, n);
                    ggml_tensor * normed = build_norm(ggml_reshape_3d(ctx0, output, head_dim, n_head_kda, n), Lr.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
                    ggml_tensor * gated  = ggml_cont_2d(ctx0, ggml_mul(ctx0, normed, ggml_sigmoid(ctx0, g2)), d_inner, n);
                    cr[r] = ggml_mul_mat(ctx0, Lr.wo, gated);
                    ds_pin(ds_r[r].b);
                }
            } else {
                // DSA (indexer + MLA), as build_dsa_layer: per range the projections; every range's rows into the caches; per range the picks and the attention
                const auto *  mla    = inp_attn->mctx;
                const bool    picks  = hparams.is_indexer_full(il) && layer.indexer_attn_q_b;
                const int64_t n_ih   = hparams.indexer_n_head;
                const int64_t n_id   = hparams.indexer_head_size;
                ggml_tensor * mask   = inp_attn->self_attn_mask.raw;
                ggml_tensor * k_rot  = nullptr;
                std::vector<ggml_tensor *> q(NR), k(NR), iq(NR), ik(NR), iw(NR), att(NR);
                std::vector<ggml_backend_dev_t> cards;
                for (const auto & rr : ds_r) { cards.push_back(rr.dev); }
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * qr = build_norm(build_lora_mm(L[r].wq_a, cr[r]), L[r].attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
                    ggml_tensor * qa = build_lora_mm(L[r].wq_b, qr);
                    const size_t row = ggml_row_size(qa->type, n_embd_head_k_mla);
                    ggml_tensor * q_nope = ggml_view_3d(ctx0, qa, n_embd_head_qk_nope, n_head, nr[r], row, row * n_head, 0);
                    ggml_tensor * q_pe   = ggml_view_3d(ctx0, qa, n_embd_head_qk_rope, n_head, nr[r], row, row * n_head, ggml_row_size(qa->type, n_embd_head_qk_nope));
                    ggml_tensor * kv = build_lora_mm(L[r].wkv_a_mqa, cr[r]);
                    const size_t row_kv = ggml_row_size(kv->type, kv_lora_rank + n_embd_head_qk_rope);
                    ggml_tensor * kc   = build_norm(ggml_view_2d(ctx0, kv, kv_lora_rank, nr[r], row_kv, 0), L[r].attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
                    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv, n_embd_head_qk_rope, 1, nr[r], row_kv, row_kv, ggml_row_size(kv->type, kv_lora_rank));
                    q_nope = ggml_permute(ctx0, build_lora_mm(L[r].wk_b, ggml_permute(ctx0, q_nope, 0, 2, 1, 3)), 0, 2, 1, 3);
                    q[r] = ggml_concat(ctx0, q_nope, q_pe, 0);   // no RoPE
                    k[r] = ggml_concat(ctx0, ggml_reshape_3d(ctx0, kc, kv_lora_rank, 1, nr[r]), k_pe, 0);
                    if (picks) {
                        iq[r] = ggml_reshape_3d(ctx0, build_lora_mm(L[r].indexer_attn_q_b, qr), n_id, n_ih, nr[r]);
                        ik[r] = build_norm(build_lora_mm(L[r].indexer_attn_k, cr[r]), L[r].indexer_k_norm, L[r].indexer_k_norm_b, LLM_NORM, il);
                        ik[r] = ggml_reshape_3d(ctx0, ik[r], n_id, 1, nr[r]);
                        build_attn_k_rotate(mctx_idx, &iq[r], &ik[r], il);
                        iw[r] = ggml_scale(ctx0, build_lora_mm(L[r].indexer_proj, cr[r]), 1.0f / sqrtf(float(n_id * n_ih)));
                    }
                    k_rot = build_attn_k_rotate(mla, &q[r], &k[r], il);
                    ds_pin(ds_r[r].b);
                    for (ggml_tensor * t : { q[r], k[r], iq[r], ik[r], iw[r] }) { if (t) { ggml_build_forward_expand(gf, t); } }
                }
                ds_skip();
                for (size_t r = 0; r < NR; ++r) {
                    if (picks) { ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik[r], ds_rows(inp_attn->get_k_idxs(), r), il)); }
                    ggml_build_forward_expand(gf, mla->cpy_k(ctx0, k[r], ds_rows(inp_attn->get_k_idxs(), r), il));
                }
                ds_skip();
                const int64_t n_sel = std::min<int64_t>(mla->get_n_kv(), hparams.indexer_top_k);
                for (size_t r : llama_dsplit_attn_order_fork(cards, mla->get_k(ctx0, il))) {   // the range on the cache's own card last (see there)
                    ds_skip();
                    if (picks) {
                        ggml_tensor * m16 = ds_rows(mask, r);
                        if (m16->type != GGML_TYPE_F16) { m16 = ggml_cast(ctx0, m16, GGML_TYPE_F16); }
                        ggml_tensor * score = ggml_lightning_indexer(ctx0, iq[r], llama_ds_k_on_card_fork(ctx0, mctx_idx->get_k(ctx0, il), ds_r[r].dev), iw[r], m16);
                        ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, (int) std::min<int64_t>(score->ne[0], hparams.indexer_top_k)));
                        sel_r[r] = build_top_k_mask(ds_rows(mask, r), top_k, il);
                    }
                    GGML_ASSERT(sel_r[r] != nullptr && "shared indexer layer must follow a full indexer layer");
                    att[r] = build_attn_k_out(llama_ds_k_on_card_fork(ctx0, mla->get_k(ctx0, il), ds_r[r].dev), q[r], k_rot, sel_r[r], nullptr, nullptr, nullptr,
                            L[r].wv_b, kv_lora_rank, n_sel, kq_scale_mla, il);
                    if (L[r].wqkv_gate) { att[r] = ggml_mul(ctx0, att[r], ggml_sigmoid(ctx0, build_lora_mm(L[r].wqkv_gate, cr[r]))); }
                    att[r] = build_lora_mm(L[r].wo, att[r]);
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, att[r]);
                }
                cr = att;
            }

            // the stream after the attention (a banked layer restarts it from the attention output alone), the FFN's checkpoint mix and norm
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ps[r] = bank ? cr[r] : ggml_add(ctx0, x[r], cr[r]);
                resi_stack = stk[r];
                ggml_tensor * c = use_attn_res ? res_mix(ps[r], L[r].ffn_res_score, nr[r], il) : ps[r];
                cr[r] = build_norm(c, L[r].ffn_norm, NULL, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }

            if ((uint32_t) il < hparams.n_layer_dense_lead) {
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * g = build_lora_mm(L[r].ffn_gate, cr[r]);
                    ggml_tensor * u = build_lora_mm(L[r].ffn_up,   cr[r]);
                    cr[r] = build_lora_mm(L[r].ffn_down, kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta));
                    ds_pin(ds_r[r].b);
                }
            } else {
                // as build_latent_moe: the router scores the full-width input, the experts take the latent one; logits per range on its card, the selection
                // and the expert chains on the expert card's range for all tokens
                std::vector<ggml_tensor *> lg(NR), rin(NR);
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    rin[r] = L[r].ffn_routed_down ? ggml_mul_mat(ctx0, L[r].ffn_routed_down, cr[r]) : cr[r];
                    lg[r]  = ggml_mul_mat(ctx0, L[r].ffn_gate_inp, cr[r]);
                    ds_pin(ds_r[r].b);
                }
                ds_skip();
                ggml_tensor * logits = lg[0], * call = rin[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, rin[r], 1); }
                ds_pin(ds_r[xr].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, rin[r], nullptr }); }
                build_moe_ffn(call, nullptr, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                        llama_dsplit_mirror_fork(model, layer.ffn_exp_probs_b, ds_r[xr].dev),
                        hparams.n_expert, hparams.n_expert_used(), LLM_FFN_SITU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
                std::vector<ggml_tensor *> mo(NR);
                for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                moe_ranges.clear();
                ds_skip();   // the router's selection follows its input; the expert chains are pinned inside
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * m = mo[r];
                    if (L[r].ffn_routed_norm) { m = build_norm(m, L[r].ffn_routed_norm, NULL, LLM_NORM_RMS, il); }
                    if (L[r].ffn_routed_up)   { m = ggml_mul_mat(ctx0, L[r].ffn_routed_up, m); }
                    if (L[r].ffn_gate_shexp) {
                        ggml_tensor * g = ggml_mul_mat(ctx0, L[r].ffn_gate_shexp, cr[r]);
                        ggml_tensor * u = ggml_mul_mat(ctx0, L[r].ffn_up_shexp,   cr[r]);
                        m = ggml_add(ctx0, m, ggml_mul_mat(ctx0, L[r].ffn_down_shexp, kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta)));
                    }
                    cr[r] = m;
                    ds_pin(ds_r[r].b);
                }
            }

            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                x[r] = build_cvec(ggml_add(ctx0, ps[r], cr[r]), il);
                ds_pin(ds_r[r].b);
                ggml_build_forward_expand(gf, x[r]);
            }
        }
        // the ranges back together for the head, on the output card: the stream and the banked checkpoints (the final mix reads them)
        ggml_backend_t bo = ds_backend(model.dev_output());
        inpL = ds_join(x, 1, bo);
        resi_stack = stk[0] ? ds_join(stk, 2, bo) : nullptr;
    }

    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        const auto & layer = model.layers[il];
        res->t_layer_inp[il] = inpL;   // a draft's target features: the raw stream entering the layer, before the checkpoint mix

        // the residual stream, banked on checkpoint layers and then restarted
        // from the attention output alone
        ggml_tensor * prefix_sum = inpL;

        cur = use_attn_res ? res_mix(prefix_sum, layer.attn_res_score, n_tokens, il)
                           : prefix_sum;

        bool banked = false;
        if (use_attn_res && (uint32_t) il % res_bs == 0) {
            res_push(prefix_sum, n_embd, n_tokens);  // banks the RAW layer input, not `cur`
            banked = true;
            if (lm_more) {   // fork (layer-major): the later groups read it as carried rows
                lm_carry_output_fork(*this, kimi_k31_ckpt_name((int) (il / res_bs)), lm_ck_b, prefix_sum);
            }
        }

        cur = build_norm(cur, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_kda_layer(cur, layer, inp_rs, d_conv, head_dim, n_head_kda,
                                  d_inner, n_seq_tokens, n_seqs, il);
        } else {
            dsa_out dsa = build_dsa_layer(cur, layer, mctx_idx, inp_attn, prev_sel,
                                          n_embd_head_k_mla, kv_lora_rank,
                                          n_embd_head_qk_rope, n_embd_head_qk_nope, kq_scale_mla, il);
            cur      = dsa.out;
            prev_sel = dsa.sel;
        }

        prefix_sum = banked ? cur : ggml_add(ctx0, prefix_sum, cur);
        cb(prefix_sum, "prefix_sum_attn", il);

        cur = use_attn_res ? res_mix(prefix_sum, layer.ffn_res_score, n_tokens, il)
                           : prefix_sum;

        cur = build_norm(cur, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk
            inpL      = prefix_sum;
            lm_ffn_in = cur;
            continue;
        }

        cur = build_layer_ffn(cur, il);

        prefix_sum = ggml_add(ctx0, prefix_sum, cur);
        prefix_sum = build_cvec(prefix_sum, il);
        cb(prefix_sum, "l_out", il);

        inpL = prefix_sum;
    }

    if (lm_more) {   // fork (layer-major): a group before the head: [stream, FFN input] rows out, no head (a whole-layer group has no FFN input: the stream twice)
        ggml_tensor * st = ggml_concat(ctx0, inpL, lm_ffn_in ? lm_ffn_in : inpL, 0);
        ggml_set_output(st);
        cb(st, "lm_state_out", -1);
        res->t_embd = st;
        ggml_build_forward_expand(gf, st);
        return;
    }

    cur = inpL;

    // fork (layer-major): the head group narrows to the output tokens first, as the final mix is per token: the mix of a whole chunk over 8 checkpoints
    // would be about 1 GiB of temporaries at 4k tokens
    if (lm_win && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        if (resi_stack) {
            const int64_t n_ck = resi_stack->ne[1];
            ggml_tensor * rs2 = ggml_reshape_2d(ctx0, resi_stack, n_embd * n_ck, n_tokens);
            resi_stack = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, rs2, inp_out_ids), n_embd, n_ck, cur->ne[1]);
        }
        inp_out_ids = nullptr;
    }

    // final mix, then narrow to the output tokens
    if (use_attn_res) {
        cur = res_mix(cur, model.output_res_score, cur->ne[1], -1);
    }
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

//
// KDA layer
//

// causal conv1d over one of Q/K/V. `qkv` selects which third of the conv state to use
ggml_tensor * llama_model_kimi_k31::graph::build_kda_conv1d(
        llm_graph_input_rs * inp_rs, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
        int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w,
        int64_t d_conv, int64_t head_dim, int64_t n_head_kda, int64_t n_seq_tokens, int64_t n_seqs, int il) {
    const int64_t d_inner         = head_dim * n_head_kda;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    ggml_tensor * x_proj = build_lora_mm(proj_w, x);
    ggml_tensor * x_3d   = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp_rs, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_state_all, qkv);
    } else {
        ggml_tensor * conv_state_x = ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * ggml_element_size(conv_state_all),
            n_embd_r_total * ggml_element_size(conv_state_all),
            qkv * conv_state_size * ggml_element_size(conv_state_all));

        conv_x = ggml_concat(ctx0, conv_state_x, ggml_transpose(ctx0, x_3d), 0);

        build_conv_state_store(inp_rs, conv_states_all, conv_x, d_conv - 1,
            ggml_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * Xcur = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    Xcur = ggml_reshape_2d(ctx0, Xcur, d_inner, n_tokens);
    Xcur = ggml_silu(ctx0, Xcur);

    return ggml_reshape_4d(ctx0, Xcur, head_dim, n_head_kda, n_seq_tokens, n_seqs);
}

ggml_tensor * llama_model_kimi_k31::graph::build_kda_layer(
        ggml_tensor * cur, const llama_layer & layer, llm_graph_input_rs * inp_rs,
        int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
        int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il) {

    const auto * mctx_cur = inp_rs->mctx;

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * conv_state_all  = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);

    ggml_tensor * Qcur = build_kda_conv1d(inp_rs, conv_states_all, conv_state_all, 0, cur, layer.wq, layer.ssm_q_conv, d_conv, head_dim, n_head_kda, n_seq_tokens, n_seqs, il);
    ggml_tensor * Kcur = build_kda_conv1d(inp_rs, conv_states_all, conv_state_all, 1, cur, layer.wk, layer.ssm_k_conv, d_conv, head_dim, n_head_kda, n_seq_tokens, n_seqs, il);
    ggml_tensor * Vcur = build_kda_conv1d(inp_rs, conv_states_all, conv_state_all, 2, cur, layer.wv, layer.ssm_v_conv, d_conv, head_dim, n_head_kda, n_seq_tokens, n_seqs, il);
    cb(Qcur, "kda_q_conv", il);
    cb(Kcur, "kda_k_conv", il);
    cb(Vcur, "kda_v_conv", il);

    // gate_lower_bound is not a clamp - when set, it swaps the decay gate activation:
    //   unset (kimi-linear):  g = -exp(A_log) * softplus(f_b(f_a(x)) + dt_bias)
    //   set   (K3, -5.0):     g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))
    // ssm_a holds -exp(A_log) (folded at conversion time), so exp(A_log) == -ssm_a
    ggml_tensor * f_a = build_lora_mm(layer.ssm_f_a, cur);
    ggml_tensor * g1  = build_lora_mm(layer.ssm_f_b, f_a);
    g1 = ggml_add(ctx0, g1, layer.ssm_dt_b);

    ggml_tensor * A = ggml_reshape_3d(ctx0, layer.ssm_a, 1, n_head_kda, 1);

    if (hparams.kda_gate_lower_bound > -INFINITY) {
        g1 = ggml_reshape_3d(ctx0, g1, head_dim, n_head_kda, n_tokens);
        g1 = ggml_mul(ctx0, g1, A);                                    // -exp(A_log) * (...)
        g1 = ggml_sigmoid(ctx0, ggml_scale(ctx0, g1, -1.0f));
        g1 = ggml_scale(ctx0, g1, hparams.kda_gate_lower_bound);
    } else {
        g1 = ggml_softplus(ctx0, g1);
        g1 = ggml_reshape_3d(ctx0, g1, head_dim, n_head_kda, n_tokens);
        g1 = ggml_mul(ctx0, g1, A);
    }
    cb(g1, "kda_g1", il);

    g1 = ggml_reshape_4d(ctx0, g1, head_dim, n_head_kda, n_seq_tokens, n_seqs);

    ggml_tensor * beta = build_lora_mm(layer.ssm_beta, cur);
    beta = ggml_reshape_4d(ctx0, beta, 1, n_head_kda, n_seq_tokens, n_seqs);
    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "kda_beta", il);

    ggml_tensor * cur_3d = ggml_reshape_3d(ctx0, cur, cur->ne[0], n_seq_tokens, n_seqs);

    ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head_kda, n_seqs);

    const float eps_norm = hparams.f_norm_rms_eps;
    Qcur = build_gdn_l2_norm(ctx0, Qcur, eps_norm);
    Kcur = build_gdn_l2_norm(ctx0, Kcur, eps_norm);

    ggml_tensor * output = build_recurrent_attn(inp_rs, ssm_states_all, Qcur, Kcur, Vcur, g1, beta, state, il);
    output = ggml_cont(ctx0, output);
    cb(output, "kda_scan_out", il);

    // K3: single full-rank gate (kimi-linear factors this as g_b(g_a(x)))
    ggml_tensor * cur_2d = ggml_reshape_2d(ctx0, cur_3d, cur_3d->ne[0], n_seq_tokens * n_seqs);
    ggml_tensor * g2     = build_lora_mm(layer.ssm_g, cur_2d);
    g2 = ggml_reshape_3d(ctx0, g2, head_dim, n_head_kda, n_seq_tokens * n_seqs);

    ggml_tensor * o      = ggml_reshape_3d(ctx0, output, head_dim, n_head_kda, n_seq_tokens * n_seqs);
    ggml_tensor * normed = build_norm(o, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
    cb(g2, "kda_g2", il);
    cb(normed, "kda_normed", il);
    ggml_tensor * gated  = ggml_mul(ctx0, normed, ggml_sigmoid(ctx0, g2));

    gated = ggml_cont_2d(ctx0, gated, d_inner, n_tokens);
    cur   = build_lora_mm(layer.wo, gated);
    cb(cur, "kda_out", il);

    return cur;
}

//
// Gated DSA layer: nope MLA over the top-k cells picked by the lightning indexer
//

llama_model_kimi_k31::graph::dsa_out
llama_model_kimi_k31::graph::build_dsa_layer(
        ggml_tensor * cur, const llama_layer & layer,
        const llama_kv_cache_context * mctx_idx, llm_graph_input_attn_k * inp_attn,
        ggml_tensor * prev_sel,
        int64_t n_embd_head_k_mla, int64_t kv_lora_rank,
        int64_t n_embd_head_qk_rope, int64_t n_embd_head_qk_nope, float kq_scale, int il) {

    const auto * mctx_mla = inp_attn->mctx;

    const int64_t n_idx_head = hparams.indexer_n_head;
    const int64_t n_idx_dim  = hparams.indexer_head_size;

    ggml_tensor * inp_gate = cur; // the output gate reads the *normed* layer input

    // --- MLA query; the indexer reads the same q latent ---
    GGML_ASSERT(layer.wq_a && layer.wq_b && "K3.1 MLA is served from the q latent");

    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * Qcur = build_lora_mm(layer.wq_b, qr);

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);

    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    // no RoPE: mla_use_nope is asserted at conversion time
    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

    // the cache holds the compressed latent, so the MLA is served absorbed
    GGML_ASSERT(layer.wk_b && layer.wv_b);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, Qcur, n_embd_head_qk_nope, n_head, n_tokens,
        ggml_row_size(Qcur->type, n_embd_head_k_mla),
        ggml_row_size(Qcur->type, n_embd_head_k_mla) * n_head, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, Qcur, n_embd_head_qk_rope, n_head, n_tokens,
        ggml_row_size(Qcur->type, n_embd_head_k_mla),
        ggml_row_size(Qcur->type, n_embd_head_k_mla) * n_head,
        ggml_row_size(Qcur->type, n_embd_head_qk_nope));

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    ggml_tensor * Q = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
    ggml_tensor * kv_cmpr_3d = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * K = ggml_concat(ctx0, kv_cmpr_3d, k_pe, 0);

    // --- DSA: keep only the top-k cells of this layer ---
    ggml_tensor * sel = prev_sel;
    if (hparams.is_indexer_full(il) && layer.indexer_attn_q_b) {
        GGML_ASSERT(mctx_idx != nullptr);

        ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, qr);
        iq = ggml_reshape_3d(ctx0, iq, n_idx_dim, n_idx_head, n_tokens);

        ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);
        ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);
        ik = ggml_reshape_3d(ctx0, ik, n_idx_dim, 1, n_tokens);
        cb(ik, "indexer_k", il);

        // fork: a quantized indexer cache stores rotated rows: q and the new keys in its space (both were plain, rotation trace)
        build_attn_k_rotate(mctx_idx, &iq, &ik, il);

        // the indexer keys go to the cells of the matching attention layer
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp_attn->get_k_idxs(), il));

        ggml_tensor * iw = build_lora_mm(layer.indexer_proj, cur);
        // pre-scale so the huge score tensor is not scaled afterwards
        iw = ggml_scale(ctx0, iw, 1.0f / sqrtf(float(n_idx_dim * n_idx_head)));

        ik = mctx_idx->get_k(ctx0, il);

        // split the ubatch into its streams, k carries one row per stream
        const int64_t n_stream = ik->ne[3];
        iq = ggml_view_4d(ctx0, iq, n_idx_dim, n_idx_head, n_tokens/n_stream, n_stream,
                iq->nb[1], iq->nb[2], iq->nb[3]/n_stream, 0);
        iw = ggml_view_4d(ctx0, iw, n_idx_head, n_tokens/n_stream, 1, n_stream,
                iw->nb[1], iw->nb[2]/n_stream, iw->nb[2]/n_stream, 0);

        ggml_tensor * kq_mask_lid = inp_attn->self_attn_mask.raw;
        if (kq_mask_lid->type != GGML_TYPE_F16) {
            kq_mask_lid = ggml_cast(ctx0, kq_mask_lid, GGML_TYPE_F16);
        }

        ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, ik, iw, kq_mask_lid);
        cb(score, "indexer_score", il);

        const int64_t n_top_k = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);
        ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
        cb(top_k, "indexer_top_k", il);

        sel = build_top_k_mask(inp_attn->self_attn_mask.raw, top_k, il);
        cb(sel, "kq_mask_dsa", il);
    } else {
        GGML_ASSERT(sel != nullptr && "shared indexer layer must follow a full indexer layer");
    }

    ggml_tensor * k_rot = build_attn_k_rotate(mctx_mla, &Q, &K, il);   // fork: a rotated (quantized) MLA cache: q and the written rows in its space
    ggml_build_forward_expand(gf, Q);
    ggml_build_forward_expand(gf, K);
    ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, K, inp_attn->get_k_idxs(), il));

    ggml_tensor * k = mctx_mla->get_k(ctx0, il);

    // the selection is applied as an additive mask, so attention only gets cheaper when the backend
    // can skip masked columns: cuda flash attention gathers the visible cells when n_kv_max > 0 and
    // the cache holds at least 4096 cells. on the dense fallbacks the mask keeps the result correct
    // but the kq and kqv products still run over the whole cache, and the indexer is pure overhead
    const int64_t n_sel = std::min<int64_t>(mctx_mla->get_n_kv(), hparams.indexer_top_k);
    ggml_tensor * out = build_attn_k_out(k, Q, k_rot, sel, nullptr, nullptr, nullptr, layer.wv_b, kv_lora_rank, n_sel, kq_scale, il);

    // K3.1: attn_output *= sigmoid(g_proj(x)), then o_proj
    if (layer.wqkv_gate) {
        ggml_tensor * g = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inp_gate));
        out = ggml_mul(ctx0, out, g);
        cb(out, "mla_gated", il);
    }

    out = build_lora_mm(layer.wo, out);
    cb(out, "mla_out", il);

    return { out, sel };
}

//
// latent MoE: down-project, run the routed experts in the latent space, norm, up-project;
// shared experts stay at n_embd and read the un-projected input.
//

ggml_tensor * llama_model_kimi_k31::graph::build_latent_moe(
        ggml_tensor * cur, const llama_layer & layer, int64_t n_embd_latent, int il) {

    ggml_tensor * identity = cur;

    ggml_tensor * routed_in = layer.ffn_routed_down
        ? build_lora_mm(layer.ffn_routed_down, cur)
        : cur;

    // the router scores the full-width input while the experts take the latent one,
    // so the logits are computed here and passed to build_moe_ffn
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, identity);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * moe_out = build_moe_ffn(routed_in,
        nullptr, // gate_inp unused: the logits above are passed instead
        layer.ffn_up_exps,
        layer.ffn_gate_exps,
        layer.ffn_down_exps,
        layer.ffn_exp_probs_b,
        hparams.n_expert,
        hparams.n_expert_used(),
        LLM_FFN_SITU, hparams.expert_weights_norm,
        hparams.expert_weights_scale,
        (llama_expert_gating_func_type) hparams.expert_gating_func,
        il,
        logits);
    cb(moe_out, "ffn_moe_out", il);

    if (layer.ffn_routed_norm) {
        moe_out = build_norm(moe_out, layer.ffn_routed_norm, NULL, LLM_NORM_RMS, il);
    }
    if (layer.ffn_routed_up) {
        moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
    }
    GGML_UNUSED(n_embd_latent);

    if (layer.ffn_gate_shexp) {
        ggml_tensor * g = build_lora_mm(layer.ffn_gate_shexp, identity);
        ggml_tensor * u = build_lora_mm(layer.ffn_up_shexp,   identity);
        ggml_tensor * sh = kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta);
        sh = build_lora_mm(layer.ffn_down_shexp, sh);
        cb(sh, "ffn_shexp", il);
        moe_out = ggml_add(ctx0, moe_out, sh);
    }

    cb(moe_out, "ffn_out", il);
    return moe_out;
}
