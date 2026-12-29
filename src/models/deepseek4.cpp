#include "llama-hparams.h"
#include "models.h"
#include "lm-half-fork.h"   // fork: layer-major state rows
void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
int  llama_lm_phase_fork();   // fork: which half of the window's layer (llama-graph.cpp)
bool llama_lm_split_fork();   // fork: --moe lm-split (llama-graph.cpp)
#include <unordered_map>
extern std::unordered_map<const ggml_tensor *, ggml_tensor *> g_head_mix_v_fork;   // fork: src/models/ernie5-5.cpp
#include "../llama-dsplit-fork.h"
int64_t      llama_dsplit_att_block_layer_fork(const llama_model & model, int il);   // llama-dsplit-fork.cpp: queries per block of a window layer that attends in blocks (0: none)
bool         llama_window_blocks_fork();             // there too: --moe window-blocks
bool         llama_attn_ranges_fork();               // there too: --moe attn-ranges
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);
ggml_tensor * llama_kv_runs_view_fork(ggml_context * ctx, ggml_tensor * x, int dim, const llama_kv_runs_fork & c);   // llama-graph.cpp
ggml_tensor * llama_kv_runs_copy_fork(ggml_context * ctx, ggml_tensor * x, llama_kv_runs_fork held);                  // there too
void         llama_kv_block_note_fork(int64_t read, int64_t of);   // there too

#include <algorithm>

#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsv4.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

// fork (llama-graph.cpp), declared here so that no shared header changes: the index in ds_r of the expert card's range (where it sits in token order
// is ds_plan's choice: the first)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);

void llama_model_deepseek4::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_layer_nextn > 0) {
        const uint32_t n_layer_main = hparams.n_layer_all - hparams.n_layer_nextn;
        const std::string mtp_probe = "blk." + std::to_string(n_layer_main) + ".nextn.eh_proj.weight";
        if (ml.get_weight(mtp_probe.c_str()) == nullptr) {
            hparams.n_layer_nextn = 0;
        }
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,     hparams.swiglu_clamp_exp,   hparams.n_layer_all);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,   hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,    hparams.dsv4_compress_rope_base);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HASH_LAYER_COUNT,                     hparams.dsv4_hash_layer_count);

    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    uint32_t n_compress_ratios = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_COMPRESS_RATIOS, n_compress_ratios);
    if (n_compress_ratios < hparams.n_layer_all) {
        throw std::runtime_error("DeepSeek-V4 compress_ratios is shorter than block_count");
    }
    GGML_ASSERT(n_compress_ratios <= LLAMA_MAX_LAYERS);
    ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios);

    ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func);
    if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        throw std::runtime_error("DeepSeek-V4 loader currently expects sqrtsoftplus MoE scoring");
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    // tokens of an image span attend bidirectionally to the whole span, the window only applies to older tokens
    // ref: get_window_topk_idxs_visible in the reference impl
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_FULL;
    for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }

    switch (hparams.n_layer()) {
        case 43: type = LLM_TYPE_UNKNOWN; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_deepseek4::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t o_groups    = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult     = hparams.dsv4_hc_mult;
    const int64_t hc_dim      = hc_mult * n_embd;
    const int64_t hc_mix_dim  = (2 + hc_mult) * hc_mult;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN, "weight"),    {hc_dim, hc_mult}, 0);
    hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE, "weight"),  {hc_mult}, 0);
    hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);

    for (int i = 0; i < n_layer_all; ++i) {
        auto & layer = layers[i];
        const int flags = i < n_layer ? trunk_flags : mtp_flags;

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, flags);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, flags);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, flags);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, flags);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, flags);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, flags);
        // for wo_a, the shape in the file is (n_head * n_embd_head / o_groups, o_lora_rank*o_groups)
        // so we reshape here, to avoid reshaping the tensor in the graph
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, flags | TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, flags);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, flags);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, flags);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, flags);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, flags);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, flags);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, flags);

        const int64_t ratio = hparams.dsv4_compress_ratios[i];
        if (ratio != 0) {
            const int64_t coff = ratio == 4 ? 2 : 1;

            layer.attn_comp_wkv   = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,   "weight", i), {n_embd, coff * n_embd_head}, flags);
            layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, coff * n_embd_head}, flags);
            layer.attn_comp_ape   = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_APE,   "weight", i), {coff * n_embd_head, ratio}, flags);
            layer.attn_comp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM,  "weight", i), {n_embd_head}, flags);

            if (ratio == 4) {
                const int64_t n_embd_indexer = hparams.indexer_head_size;

                layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, flags);
                layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, hparams.indexer_n_head * n_embd_indexer}, flags);

                layer.indexer_comp_wkv   = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_WKV,   "weight", i), {n_embd, 2 * n_embd_indexer}, flags);
                layer.indexer_comp_wgate = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_WGATE, "weight", i), {n_embd, 2 * n_embd_indexer}, flags);
                layer.indexer_comp_ape   = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_APE,   "weight", i), {2 * n_embd_indexer, ratio}, flags);
                layer.indexer_comp_norm  = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_NORM,  "weight", i), {n_embd_indexer}, flags);
            } else if (ratio != 128) {
                throw std::runtime_error("DeepSeek-V4 loader only supports compression ratios 0, 4, and 128");
            }
        }

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, flags);
        if ((uint32_t) i < hparams.dsv4_hash_layer_count) {
            layer.ffn_gate_tid2eid = create_tensor(tn(LLM_TENSOR_FFN_GATE_TID2EID, "weight", i), {n_expert_used, n_vocab}, flags);
        } else {
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, flags);
        }
        // vision variant only: routing bias for image tokens
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, flags | TENSOR_NOT_REQUIRED);
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, flags);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, flags);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, flags);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, flags);

        if (i >= n_layer) {
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, flags);
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd},             flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd},             flags);
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", i), {n_embd, n_vocab},    TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), {n_embd, n_vocab},    TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd},             TENSOR_NOT_REQUIRED | flags);
            // the MTP block's own mHC head; a file without it uses the main model's
            layer.nextn.hc_head_fn       = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_FN,       "weight", i), {hc_dim, hc_mult},    TENSOR_NOT_REQUIRED | flags);
            layer.nextn.hc_head_base     = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_BASE,     "weight", i), {hc_mult},            TENSOR_NOT_REQUIRED | flags);
            layer.nextn.hc_head_scale    = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_SCALE,    "weight", i), {1},                  TENSOR_NOT_REQUIRED | flags);
        }
    }
}

uint32_t llama_dsplit_max_pass_fork(const llama_model * model, uint32_t n_ubatch);   // src/llama-model.cpp (no header edit)
llama_memory_i * llama_model_deepseek4::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        const llama_memory_i::layer_filter_cb filter_mtp = [&](int32_t il) {
            return il >= (int32_t) hparams.n_layer();
        };

        return new llama_kv_cache_iswa(
                *this,
                params.no_alloc,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                params.swa_full,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                llama_dsplit_max_pass_fork(this, cparams.n_ubatch),   // sliding-window cells: the largest dense-split pass, not one card's micro-batch
                nullptr,
                filter_mtp,
                nullptr,
                nullptr);
    }

    return new llama_kv_cache_dsv4(
            *this,
            params.no_alloc,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            cparams.offload_kqv,
            params.swa_full,
            cparams.kv_unified,
            cparams.n_ctx_seq,
            cparams.n_seq_max,
            llama_dsplit_max_pass_fork(this, cparams.n_ubatch),   // sliding-window cells: the largest dense-split pass, not one card's micro-batch
            cparams.n_rs_seq,
            nullptr,
            nullptr);
}

std::unique_ptr<llm_graph_context> llama_model_deepseek4::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

static size_t dsv4_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

static ggml_tensor * dsv4_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, dsv4_elem_offset(t, i0));
}

static ggml_tensor * dsv4_view_2d(
        ggml_context * ctx,
        ggml_tensor  * t,
        int64_t        ne0,
        int64_t        ne1,
        int64_t        i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], dsv4_elem_offset(t, i0));
}

static ggml_tensor * dsv4_append_zero_row(ggml_context * ctx, ggml_tensor * t, bool neg_inf) {
    ggml_tensor * row = ggml_view_1d(ctx, t, t->ne[0], 0);
    row = ggml_fill(ctx, row, neg_inf ? -INFINITY : 0.0f);
    row = ggml_reshape_2d(ctx, row, t->ne[0], 1);

    return ggml_concat(ctx, t, row, 1);
}

struct dsv4_state_tensors {
    ggml_tensor * kv;
    ggml_tensor * score;
};

static dsv4_state_tensors dsv4_build_state_restore(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        int32_t il) {
    dsv4_state_tensors restored = {
        state->get_kv_all(ctx, il),
        state->get_score_all(ctx, il),
    };

    if (inp.state_restore_src_idxs == nullptr || inp.state_restore_dst_idxs == nullptr) {
        return restored;
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, restored.kv, inp.state_restore_src_idxs);
    restored.kv = state->cpy_kv(ctx, kv_rows, inp.state_restore_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, restored.score, inp.state_restore_src_idxs);
    restored.score = state->cpy_score(ctx, score_rows, inp.state_restore_dst_idxs, il);

    return restored;
}

static dsv4_state_tensors dsv4_build_state_snapshot(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        ggml_tensor * source_kv,
        ggml_tensor * source_score,
        int32_t il) {
    if (inp.state_snapshot_src_idxs == nullptr || inp.state_snapshot_dst_idxs == nullptr ||
            source_kv == nullptr || source_score == nullptr) {
        return {};
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, source_kv, inp.state_snapshot_src_idxs);
    ggml_tensor * kv = state->cpy_kv(ctx, kv_rows, inp.state_snapshot_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, source_score, inp.state_snapshot_src_idxs);
    ggml_tensor * score = state->cpy_score(ctx, score_rows, inp.state_snapshot_dst_idxs, il);

    return { kv, score };
}

static constexpr int64_t DSV4_CSA_RATIO  = 4;
static constexpr int64_t DSV4_HCA_RATIO  = 128;

ggml_tensor * llama_model_deepseek4::graph::build_hc_mean(ggml_tensor * x) const {
    const int64_t hc = x->ne[1];

    ggml_tensor * acc = ggml_view_2d(ctx0, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx0, acc, ggml_view_2d(ctx0, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx0, acc, 1.0f/hc);
}

ggml_tensor * llama_model_deepseek4::graph::build_head_mix(
        ggml_tensor * x,
        ggml_tensor * mix,
        int il,
        ggml_backend_dev_t dev) const {
    // x: [n_embd_head, n_head, n_tokens], out[:, h] = sum_g mix[h, g] * x[:, g]
    const int64_t n_embd_head = x->ne[0];
    const int64_t n_head_x    = x->ne[1];
    const int64_t nt          = x->ne[2];

    ggml_tensor * xt = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)); // [n_head, n_embd_head, n_tokens]
    xt = ggml_reshape_2d(ctx0, xt, n_head_x, n_embd_head*nt);
    const auto vf = g_head_mix_v_fork.find(mix);
    ggml_tensor * mix_v = vf != g_head_mix_v_fork.end() ? vf->second : nullptr;
    if (dev) {
        mix = llama_dsplit_mirror_fork(model, mix, dev);
        mix_v = llama_dsplit_mirror_fork(model, mix_v, dev);
    }
    if (mix_v) {
        // fork: the mix kept as its factors (src/llama-gguf-compat-fork.h): mix = I + V U^T, so out = x + V (U^T x); U, V: [rank, n_head]
        GGML_ASSERT(mix->ne[1] == n_head_x && mix_v->ne[0] == mix->ne[0] && mix_v->ne[1] == n_head_x);
        ggml_tensor * z = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, mix)), xt);   // [rank, n_embd_head*nt]
        xt = ggml_add(ctx0, xt, ggml_mul_mat(ctx0, mix_v, z));
    } else {
        GGML_ASSERT(mix->ne[0] == n_head_x && mix->ne[1] == n_head_x);
        xt = ggml_mul_mat(ctx0, mix, xt);
    }
    xt = ggml_reshape_3d(ctx0, xt, n_head_x, n_embd_head, nt);
    xt = ggml_cont(ctx0, ggml_permute(ctx0, xt, 1, 0, 2, 3));
    cb(xt, "attn_head_mix", il);

    return xt;
}

static ggml_tensor * dsv4_hc_affine(
        ggml_context * ctx,
        ggml_tensor  * x,
        ggml_tensor  * scale,
        ggml_tensor  * base) {
    x = ggml_mul(ctx, x, scale);
    x = ggml_add(ctx, x, base);
    return x;
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * weights,
        int           il) const {
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hparams.dsv4_hc_mult);

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        ggml_tensor * result = ggml_dsv4_hc_pre(ctx0, x, weights);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, result, il});
        return result;
    }

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih*x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, weights, 1, nt, weights->nb[1], ih*weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }

    return result;
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_sinkhorn(
        ggml_tensor * comb,
        int           il) const {
    GGML_UNUSED(il);

    // comb is [dst_hc, src_hc, n_tokens]. Sinkhorn follows the reference:
    // row softmax over dst, one column normalization, then repeated row/column normalization.
    comb = ggml_soft_max(ctx0, comb);

    ggml_tensor * eps = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    eps = ggml_fill(ctx0, eps, hparams.dsv4_hc_eps);

    comb = ggml_add(ctx0, comb, eps);

    auto norm_cols = [&]() {
        ggml_tensor * comb_src_dst = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));
        ggml_tensor * col_sum = ggml_sum_rows(ctx0, comb_src_dst);
        col_sum = ggml_add(ctx0, col_sum, eps);
        col_sum = ggml_permute(ctx0, col_sum, 1, 0, 2, 3);
        comb = ggml_div(ctx0, comb, col_sum);
    };

    auto norm_rows = [&]() {
        ggml_tensor * row_sum = ggml_sum_rows(ctx0, comb);
        row_sum = ggml_add(ctx0, row_sum, eps);
        comb = ggml_div(ctx0, comb, row_sum);
    };

    norm_cols();
    for (uint32_t i = 1; i < hparams.dsv4_hc_sinkhorn_iters; ++i) {
        norm_rows();
        norm_cols();
    }

    return comb;
}

llama_model_deepseek4::graph::hc_pre
llama_model_deepseek4::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    hc_mixes mixes = build_hc_mixes(x, hc_fn, hc_scale, hc_base, il);
    return { build_hc_pre(x, mixes.pre, il), mixes.post, mixes.comb };
}

llama_model_deepseek4::graph::hc_mixes
llama_model_deepseek4::graph::build_hc_mixes(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc         = hparams.dsv4_hc_mult;
    const int64_t hc_dim     = hc*n_embd;
    const int64_t hc_mix_dim = (2 + hc)*hc;
    const int64_t nt         = x->ne[2];

    GGML_ASSERT(hc == 4);
    GGML_ASSERT(hc_fn->ne[1] == hc_mix_dim);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    return build_hc_split_mixes(mixes, hc_scale, hc_base, il);
}

llama_model_deepseek4::graph::hc_mixes
llama_model_deepseek4::graph::build_hc_split_mixes(
        ggml_tensor * mixes,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = mixes->ne[1];

    ggml_tensor * scale_pre  = dsv4_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = dsv4_view_1d(ctx0, hc_scale, 1, 1);

    ggml_tensor * base_pre  = dsv4_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post = dsv4_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = dsv4_view_2d(ctx0, mixes, hc, nt, 0);
    pre = dsv4_hc_affine(ctx0, pre, scale_pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    ggml_tensor * post = dsv4_view_2d(ctx0, mixes, hc, nt, hc);
    post = dsv4_hc_affine(ctx0, post, scale_post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale(ctx0, post, 2.0f);
    cb(post, "hc_post", il);

    ggml_tensor * comb = nullptr;
    if (cparams.fused_dsv4_hc_comb) {
        comb = ggml_dsv4_hc_comb(ctx0, mixes, hc_scale, hc_base, hparams.dsv4_hc_eps,
                (int32_t) hparams.dsv4_hc_sinkhorn_iters);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_COMB, comb, il});
    } else {
        ggml_tensor * scale_comb = dsv4_view_1d(ctx0, hc_scale, 1, 2);
        ggml_tensor * base_comb  = dsv4_view_1d(ctx0, hc_base, hc*hc, 2*hc);

        comb = dsv4_view_2d(ctx0, mixes, hc*hc, nt, 2*hc);
        comb = dsv4_hc_affine(ctx0, comb, scale_comb, base_comb);
        comb = ggml_reshape_3d(ctx0, comb, hc, hc, nt);
        comb = build_hc_sinkhorn(comb, il);
    }
    cb(comb, "hc_comb", il);

    return { pre, post, comb };
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        ggml_tensor * comb,
        int il) const {
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hparams.dsv4_hc_mult);

    if (cparams.fused_dsv4_hc_post) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, comb);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, result, il});
        return result;
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];

    ggml_tensor * out = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * post_dst = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], dst*post->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, x, post_dst);

        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * res_src = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], src*residual->nb[1]);
            ggml_tensor * comb_src_dst = ggml_view_2d(ctx0, comb, 1, nt, comb->nb[2],
                    dst*comb->nb[0] + src*comb->nb[1]);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, res_src, comb_src_dst));
        }

        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc*n_embd;
    const int64_t nt     = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = dsv4_hc_affine(ctx0, mixes, hc_scale, hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return build_hc_pre(x, pre, -1);
}

ggml_tensor * llama_model_deepseek4::graph::build_hca_compressed_kv_from_state(
        ggml_tensor * kv_state,
        ggml_tensor * score_state,
        ggml_tensor * state_read_idxs,
        ggml_tensor * comp_pos,
        ggml_tensor * norm,
        int64_t n_embd_head,
        const char * name,
        int il) const {
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_blocks         = comp_pos ? comp_pos->ne[0] : 0;

    GGML_ASSERT(n_blocks > 0);
    GGML_ASSERT(state_read_idxs);
    GGML_ASSERT(state_read_idxs->ne[0] == DSV4_HCA_RATIO*n_blocks);
    GGML_ASSERT(n_embd_head >= n_embd_head_rope);

    ggml_tensor * kv = ggml_get_rows(ctx0, kv_state, state_read_idxs);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, DSV4_HCA_RATIO, n_blocks);
    cb(kv, name, il);

    ggml_tensor * score = ggml_get_rows(ctx0, score_state, state_read_idxs);
    score = ggml_reshape_3d(ctx0, score, n_embd_head, DSV4_HCA_RATIO, n_blocks);
    cb(score, name, il);

    ggml_tensor * values = ggml_cont(ctx0, ggml_permute(ctx0, kv, 1, 0, 2, 3));
    ggml_tensor * scores = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));

    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * comp = ggml_mul(ctx0, values, weights);
    comp = ggml_sum_rows(ctx0, comp);
    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
    cb(comp, name, il);

    comp = build_norm(comp, norm, nullptr, LLM_NORM_RMS, il);
    cb(comp, name, il);

    comp = ggml_rope_ext(ctx0, comp, comp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    comp = ggml_rope_set_offset(comp, n_embd_head_nope);
    cb(comp, name, il);

    return comp;
}

ggml_tensor * llama_model_deepseek4::graph::build_overlap_compressed_kv_from_state(
        ggml_tensor * kv_state,
        ggml_tensor * score_state,
        ggml_tensor * state_read_idxs,
        ggml_tensor * comp_pos,
        ggml_tensor * norm,
        int64_t ratio,
        int64_t n_embd_head,
        const char * name,
        int il) const {
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_blocks         = comp_pos ? comp_pos->ne[0] : 0;

    GGML_ASSERT(n_blocks > 0);
    GGML_ASSERT(state_read_idxs);
    GGML_ASSERT(state_read_idxs->ne[0] == 2*ratio*n_blocks);
    GGML_ASSERT(kv_state->ne[0] == 2*n_embd_head);
    GGML_ASSERT(score_state->ne[0] == 2*n_embd_head);
    GGML_ASSERT(n_embd_head >= n_embd_head_rope);

    kv_state    = dsv4_append_zero_row(ctx0, kv_state,    false);
    score_state = dsv4_append_zero_row(ctx0, score_state, true);

    const int64_t n_read = ratio*n_blocks;

    ggml_tensor * kv_rows = ggml_get_rows(ctx0, kv_state, state_read_idxs);
    ggml_tensor * score_rows = ggml_get_rows(ctx0, score_state, state_read_idxs);

    ggml_tensor * kv_prev = ggml_cont(ctx0,
            ggml_view_2d(ctx0, kv_rows, n_embd_head, n_read, kv_rows->nb[1], 0));
    kv_prev = ggml_reshape_3d(ctx0, kv_prev, n_embd_head, ratio, n_blocks);
    cb(kv_prev, name, il);

    ggml_tensor * score_prev = ggml_cont(ctx0,
            ggml_view_2d(ctx0, score_rows, n_embd_head, n_read, score_rows->nb[1], 0));
    score_prev = ggml_reshape_3d(ctx0, score_prev, n_embd_head, ratio, n_blocks);
    cb(score_prev, name, il);

    ggml_tensor * kv_cur = ggml_cont(ctx0,
            ggml_view_2d(ctx0, kv_rows, n_embd_head, n_read, kv_rows->nb[1],
                n_read*kv_rows->nb[1] + ggml_row_size(kv_rows->type, n_embd_head)));
    kv_cur = ggml_reshape_3d(ctx0, kv_cur, n_embd_head, ratio, n_blocks);

    ggml_tensor * score_cur = ggml_cont(ctx0,
            ggml_view_2d(ctx0, score_rows, n_embd_head, n_read, score_rows->nb[1],
                n_read*score_rows->nb[1] + ggml_row_size(score_rows->type, n_embd_head)));
    score_cur = ggml_reshape_3d(ctx0, score_cur, n_embd_head, ratio, n_blocks);

    ggml_tensor * values = ggml_concat(ctx0, kv_prev, kv_cur, 1);
    ggml_tensor * scores = ggml_concat(ctx0, score_prev, score_cur, 1);

    values = ggml_cont(ctx0, ggml_permute(ctx0, values, 1, 0, 2, 3));
    scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 1, 0, 2, 3));

    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * comp = ggml_mul(ctx0, values, weights);
    comp = ggml_sum_rows(ctx0, comp);
    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
    cb(comp, name, il);

    comp = build_norm(comp, norm, nullptr, LLM_NORM_RMS, il);
    cb(comp, name, il);

    comp = ggml_rope_ext(ctx0, comp, comp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    comp = ggml_rope_set_offset(comp, n_embd_head_nope);
    cb(comp, name, il);

    return comp;
}

ggml_tensor * llama_model_deepseek4::graph::build_lid_top_k(
        llm_graph_input_dsv4 * inp_dsv4,
        const att_queries & aq,
        int il) const {
    const auto & layer = *aq.layer;
    const auto & inp_lid = inp_dsv4->get_lid();
    ggml_tensor * qr      = aq.qr;
    ggml_tensor * cur     = aq.cur;
    ggml_tensor * inp_pos = aq.pos;
    const int64_t n_embd_indexer_head      = hparams.indexer_head_size;
    const int64_t n_embd_indexer_head_rope = hparams.n_rot();
    const int64_t n_embd_indexer_head_nope = n_embd_indexer_head - n_embd_indexer_head_rope;
    const int64_t n_indexer_head           = hparams.indexer_n_head;
    const int64_t nt                       = cur->ne[1];

    GGML_ASSERT(inp_lid.kq_mask);
    GGML_ASSERT(inp_lid.k_rot[il]);
    GGML_ASSERT(n_embd_indexer_head >= n_embd_indexer_head_rope);
    ggml_tensor * lid_mask = aq.r >= 0 ? ds_rows(inp_lid.kq_mask, aq.r) : inp_lid.kq_mask;

    ggml_tensor * indexer_q = build_lora_mm(layer.indexer_attn_q_b, qr);
    indexer_q = ggml_reshape_3d(ctx0, indexer_q, n_embd_indexer_head, n_indexer_head, nt);
    cb(indexer_q, "lid_q", il);

    indexer_q = ggml_rope_ext(ctx0, indexer_q, inp_pos, nullptr, n_embd_indexer_head_rope,
            rope_type, n_ctx_orig, hparams.dsv4_compress_rope_base, freq_scale,
            ext_factor, dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    indexer_q = ggml_rope_set_offset(indexer_q, n_embd_indexer_head_nope);
    cb(indexer_q, "lid_q_rope", il);

    indexer_q = llama_mul_mat_hadamard(ctx0, indexer_q, inp_lid.k_rot[il]);
    cb(indexer_q, "lid_q_rot", il);

    ggml_tensor * indexer_weights = build_lora_mm(layer.indexer_proj, cur);
    indexer_weights = ggml_scale(ctx0, indexer_weights, 1.0f/sqrtf(float(n_embd_indexer_head*n_indexer_head)));
    cb(indexer_weights, "lid_weights", il);

    ggml_tensor * indexer_k = inp_dsv4->mctx->get_lid()->get_k(ctx0, il);
    const int64_t n_lid = lid_mask->ne[0];
    GGML_ASSERT(n_lid > 0);
    GGML_ASSERT(n_lid <= indexer_k->ne[2]);

    indexer_k = ggml_view_4d(ctx0, indexer_k,
            indexer_k->ne[0], indexer_k->ne[1], n_lid, indexer_k->ne[3],
            indexer_k->nb[1], indexer_k->nb[2], indexer_k->nb[3], 0);
    cb(indexer_k, "lid_k", il);

    const int64_t n_stream = indexer_k->ne[3];
    indexer_q = ggml_view_4d(ctx0, indexer_q,
            indexer_q->ne[0], indexer_q->ne[1], indexer_q->ne[2]/n_stream, n_stream,
            indexer_q->nb[1], indexer_q->nb[2], indexer_q->nb[3]/n_stream, 0);
    indexer_weights = ggml_view_4d(ctx0, indexer_weights,
            indexer_weights->ne[0], indexer_weights->ne[1]/n_stream, indexer_weights->ne[2], n_stream,
            indexer_weights->nb[1], indexer_weights->nb[2]/n_stream, indexer_weights->nb[3]/n_stream, 0);

    ggml_tensor * indexer_score = ggml_lightning_indexer(ctx0, indexer_q, indexer_k, indexer_weights, lid_mask);
    cb(indexer_score, "lid_score_masked", il);

    const uint32_t n_top_k = indexer_score->ne[0] < hparams.indexer_top_k ? indexer_score->ne[0] : hparams.indexer_top_k;
    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, indexer_score, n_top_k));
    cb(top_k, "lid_top_k", il);

    return top_k;
}

ggml_tensor * llama_model_deepseek4::graph::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
        const char * name,
        int il) const {
    GGML_ASSERT(kq_mask);
    GGML_ASSERT(top_k);

    if (cparams.fused_top_k_mask) {
        ggml_tensor * kq_mask_top_k = build_fused_top_k_mask(kq_mask, top_k, il);
        cb(kq_mask_top_k, name, il);

        return kq_mask_top_k;
    }

    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3],
            kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k,
            kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3],
            kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);
    cb(kq_mask_top_k, name, il);

    return kq_mask_top_k;
}

// the first n rows of a compressed cache's K [n_embd_head, 1, rows, streams]
static ggml_tensor * dsv4_first_rows(ggml_context * ctx, ggml_tensor * k, int64_t n) {
    GGML_ASSERT(n > 0 && n <= k->ne[2]);
    return ggml_view_4d(ctx, k, k->ne[0], k->ne[1], n, k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);
}

ggml_tensor * llama_model_deepseek4::graph::build_csa_lid_attention(
        llm_graph_input_dsv4 * inp_dsv4,
        llm_graph_input_dsv4_raw * inp_attn,
        const att_queries & aq,
        ggml_tensor * kv,
        float kq_scale,
        int il) const {
    const auto & inp_csa = inp_dsv4->get_csa();
    GGML_ASSERT(inp_csa.kq_mask);

    ggml_tensor * top_k = build_lid_top_k(inp_dsv4, aq, il);

    const int64_t n_csa = inp_csa.kq_mask->ne[0];
    ggml_tensor * csa_k = dsv4_first_rows(ctx0, inp_dsv4->mctx->get_csa()->get_k(ctx0, il), n_csa);
    cb(csa_k, "csa_comp_k", il);

    ggml_tensor * csa_mask = build_top_k_mask(aq.r >= 0 ? ds_rows(inp_csa.kq_mask, aq.r) : inp_csa.kq_mask, top_k, "csa_top_k_mask", il);

    const int64_t n_kv_max = std::min<int64_t>(inp_attn->self_attn_mask.raw->ne[0], hparams.n_swa) + top_k->ne[0];
    return build_window_attention(inp_attn, aq, kv, csa_k, csa_mask, aq.layer->attn_sinks, n_kv_max, kq_scale, il);
}

void llama_model_deepseek4::graph::build_window_write(llm_graph_input_dsv4_raw * inp_attn, ggml_tensor * kv, int il) const {
    if (ggml_tensor * k_rot = inp_attn->self_k_rot[il]) {   // a quantized K cache stores its rows rotated
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }
    ggml_build_forward_expand(gf, kv);
    ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));
}

// fork: the queries of a long pass attend in blocks, each over the cells its window can reach (llama_kv_block_runs_fork) and all compressed rows; the cells cut
// are masked for every query of the block, so the scores are unchanged. Whole, every query read every cell the pass wrote: ERNIE 5.5 Flash, a prompt of 12560
// tokens in one pass, 37 layers with a window of 128: 11.0 s of attention and dense layers on one RTX 3090 and 30.1 s on a second one at 100 W, against
// 3.7 and 8.9 s for half as many tokens (2026-12-25). A block makes its own q and output, so a pass holds one block of them and not [n_embd_head * n_head]
// floats a token (2 GiB each at 16384 tokens). --moe window-blocks=0: whole, as before
ggml_tensor * llama_model_deepseek4::graph::build_window_attention(
        llm_graph_input_dsv4_raw * inp_attn,
        const att_queries & aq,
        ggml_tensor * kv,
        ggml_tensor * comp_k,
        ggml_tensor * comp_mask,
        ggml_tensor * sinks,
        int64_t n_kv_max,
        float kq_scale,
        int il) const {
    GGML_ASSERT(hparams.is_swa(il));

    ggml_tensor * raw_mask = aq.r >= 0 ? ds_rows(inp_attn->self_attn_mask.raw, aq.r) : inp_attn->self_attn_mask.raw;
    const int64_t n_kv     = raw_mask->ne[0];
    const int64_t b        = aq.cut && cparams.flash_attn && raw_mask->ne[3] == 1 && llama_window_blocks_fork() ? llama_dsplit_att_block_layer_fork(model, il) : 0;
    const bool    blocks   = b > 0 && aq.nt >= 2*b;

    ggml_tensor * k_rot = inp_attn->self_k_rot[il];   // a quantized K cache stores its rows rotated
    const auto rotated  = [&](ggml_tensor * x) { return k_rot ? llama_mul_mat_hadamard(ctx0, x, k_rot) : x; };

    ggml_tensor * q_all = nullptr;
    if (!blocks) {
        q_all = rotated(aq.make(0, aq.nt));
        ggml_build_forward_expand(gf, q_all);
    }
    if (kv) {
        build_window_write(inp_attn, kv, il);
    }

    ggml_tensor * raw_k = inp_attn->mctx->get_k(ctx0, il);
    cb(raw_k, "raw_k", il);

    // the cells the tokens [t0, t0 + nt) of these queries can see; without a run all of them: the graph of a reserve, whose memory a real pass must not exceed
    const auto cells_of = [&](int64_t t0, int64_t nt) {
        const llama_kv_runs_fork all = { 0, n_kv, 0, 0 };
        const llama_kv_runs_fork c   = inp_attn->blk_run.h < 0 ? all :
            llama_kv_block_runs_fork(inp_attn->blk_run, (aq.r >= 0 ? ds_r[aq.r].t0 : 0) + t0, nt, n_kv, hparams.n_swa, llama_kv_cache::n_pad_cells);
        inp_attn->blk_used = inp_attn->blk_used || c.size() < n_kv;
        return c;
    };
    // a range on another card than the cache's reads the cells it needs through one copy; blocks that each view the cache would copy their cells one by one
    llama_kv_runs_fork held = { 0, n_kv, 0, 0 };
    if (aq.r >= 0) {
        const bool here = ds_here(raw_k, aq.r);
        if (!blocks || !here) {
            held  = cells_of(0, aq.nt);
            raw_k = blocks ? llama_kv_runs_copy_fork(ctx0, raw_k, held) : llama_kv_runs_view_fork(ctx0, raw_k, 2, held);
        }
    }

    const auto attend = [&](ggml_tensor * q, ggml_tensor * k, ggml_tensor * mask, ggml_tensor * c_mask, int64_t t0, int64_t nt) {
        if (comp_k) {
            k    = ggml_concat(ctx0, k, comp_k, 2);
            mask = ggml_concat(ctx0, mask, c_mask, 0);
        } else if (!ggml_is_contiguous(mask)) {
            mask = ggml_cont(ctx0, mask);   // the op takes a contiguous mask
        }
        ggml_tensor * out = rotated(build_attn_mha(q, k, k, mask, nullptr, nullptr, nullptr, sinks, nullptr, n_kv_max, kq_scale, il));
        cb(out, "attn_window", il);
        return aq.finish(out, t0, nt);
    };
    if (!blocks) {
        // one copy of the range's rows of the mask on its card, their columns are a view of that (as below)
        return attend(q_all, raw_k, held.size() < n_kv ? llama_kv_runs_view_fork(ctx0, ggml_cont(ctx0, raw_mask), 0, held) : raw_mask, comp_mask, 0, aq.nt);
    }

    // one copy of each mask on the card, the blocks view it: a view of a graph input is a split input of its own
    ggml_tensor * m_all = ggml_cont(ctx0, raw_mask);
    ggml_tensor * c_all = comp_mask ? ggml_cont(ctx0, comp_mask) : nullptr;
    ggml_tensor * res   = nullptr;
    for (int64_t t0 = 0; t0 < aq.nt; t0 += b) {
        const int64_t nt = std::min(b, aq.nt - t0);
        const llama_kv_runs_fork c = cells_of(t0, nt);
        if (t0 + nt == aq.nt) { llama_kv_block_note_fork(c.size(), n_kv); }
        const auto rows = [&](ggml_tensor * m) { return ggml_view_2d(ctx0, m, m->ne[0], nt, m->nb[1], t0*m->nb[1]); };
        ggml_tensor * out = attend(rotated(aq.make(t0, nt)), llama_kv_runs_view_fork(ctx0, raw_k, 2, llama_kv_runs_in_fork(held, c)),
                llama_kv_runs_view_fork(ctx0, rows(m_all), 0, c), c_all ? rows(c_all) : nullptr, t0, nt);
        // each block's rows written into one tensor: joined with concats the growing output was copied again at every level
        res = res ? ggml_set_2d_inplace(ctx0, res, out, res->nb[1], t0*res->nb[1]) : ggml_pad(ctx0, out, 0, aq.nt - nt, 0, 0);
        static int64_t said = -1;   // once per pass size: the pass's last block
        if (t0 + nt == aq.nt && inp_attn->blk_run.h >= 0 && said != n_kv) {
            said = n_kv;
            LLAMA_LOG_WARN("%s: window layers attend in blocks of %lld queries: layer %d, queries [%lld, %lld) read %lld of %lld cells: [%lld, %lld) + [%lld, %lld), and %lld compressed rows%s\n",
                    __func__, (long long) b, il, (long long) t0, (long long) aq.nt, (long long) c.size(), (long long) n_kv, (long long) c.a0, (long long) c.a1, (long long) c.b0, (long long) c.b1,
                    (long long) (comp_k ? comp_k->ne[2] : 0), aq.r >= 0 ? "; every token range on its own card" : "");
        }
    }
    cb(res, "attn_out", il);

    return res;
}

ggml_tensor * llama_model_deepseek4::graph::build_attention(
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    return build_attention_impl(inp_dsv4, nullptr, cur, inp_pos, il);
}

ggml_tensor * llama_model_deepseek4::graph::build_attention(
        llm_graph_input_attn_k_iswa * inp_mtp,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    return build_attention_impl(nullptr, inp_mtp, cur, inp_pos, il);
}

ggml_tensor * llama_model_deepseek4::graph::build_attention_impl(
        llm_graph_input_dsv4 * inp_dsv4,
        llm_graph_input_attn_k_iswa * inp_mtp,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il,
        att_ranges * rg) const {
    GGML_ASSERT((inp_dsv4 == nullptr) != (inp_mtp == nullptr));

    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4 ? inp_dsv4->get_raw() : nullptr;

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t n_heads_group    = n_head / n_groups;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim      = n_heads_group*n_embd_head;
    const int64_t nt               = rg ? n_tokens : cur->ne[1];

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    const bool use_compress_rope = hparams.dsv4_compress_ratios[il] != 0;
    const float freq_base_l      = use_compress_rope ? hparams.dsv4_compress_rope_base : freq_base;
    const float freq_scale_l     = use_compress_rope ? freq_scale : 1.0f;
    const float ext_factor_l     = use_compress_rope ? ext_factor : 0.0f;
    const float attn_factor_l    = dsv4_rope_attn_factor(freq_scale_l, ext_factor_l);
    const float beta_fast_l      = use_compress_rope ? beta_fast : 0.0f;
    const float beta_slow_l      = use_compress_rope ? beta_slow : 0.0f;
    const int32_t n_ctx_orig_l   = use_compress_rope ? n_ctx_orig : 0;

    const int64_t ratio = hparams.dsv4_compress_ratios[il];
    GGML_ASSERT(inp_dsv4 || ratio == 0);

    // fork: a dense split pass (rg): what the layer's caches take from its normed input is a product per token, so every range makes its own on its card and only
    // the products come together on the layer's card (bl). All of one range's at once: each change of card is a split of the graph
    ggml_backend_t bl = rg ? ds_backend(model.dev_layer(il)) : nullptr;
    std::vector<std::pair<ggml_tensor * llama_layer::*, ggml_tensor *>> joined;
    if (rg) {
        joined.push_back({ &llama_layer::wkv, nullptr });
        if (ratio == DSV4_HCA_RATIO ? inp_dsv4->get_hca().state_pos != nullptr : ratio == DSV4_CSA_RATIO && inp_dsv4->get_csa().state_pos) {
            joined.push_back({ &llama_layer::attn_comp_wkv,   nullptr });
            joined.push_back({ &llama_layer::attn_comp_wgate, nullptr });
        }
        if (ratio == DSV4_CSA_RATIO && inp_dsv4->get_csa().state_pos) {
            joined.push_back({ &llama_layer::indexer_comp_wkv,   nullptr });
            joined.push_back({ &llama_layer::indexer_comp_wgate, nullptr });
        }
        std::vector<std::vector<ggml_tensor *>> part(joined.size());
        for (size_t r = 0; r < ds_r.size(); ++r) {
            ds_skip();
            for (size_t k = 0; k < joined.size(); ++k) {
                part[k].push_back(build_lora_mm(rg->layer[r].*joined[k].first, rg->cur[r]));
                ggml_build_forward_expand(gf, part[k].back());
            }
            ds_pin(ds_r[r].b);
        }
        for (size_t k = 0; k < joined.size(); ++k) { joined[k].second = ds_join(part[k], 1, bl); }
    }
    const auto of_input = [&](ggml_tensor * llama_layer::* w) {
        for (const auto & j : joined) { if (j.first == w) { return j.second; } }
        GGML_ASSERT(cur);
        return build_lora_mm(layer.*w, cur);
    };

    // the queries' side for the tokens with the normed layer input x at the positions pos: the whole pass (r < 0) or range r of a dense split pass, l its card's weights
    const auto queries_of = [&](const llama_layer & l, ggml_tensor * x, ggml_tensor * pos, int r) {
        const int64_t nt = x->ne[1];

        ggml_tensor * qr = build_lora_mm(l.wq_a, x);
        cb(qr, "qr", il);

        qr = build_norm(qr, l.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        cb(qr, "qr_norm", il);

        // the rows [t0, t0 + n) of the q latent and of the positions; the blocks of a cut pass view one copy of the positions on their card
        const auto pos_all = std::make_shared<ggml_tensor *>(nullptr);
        const auto qr_of = [=](int64_t t0, int64_t n) {
            return n == nt ? qr : ggml_view_2d(ctx0, qr, qr->ne[0], n, qr->nb[1], t0*qr->nb[1]);
        };
        const auto pos_of = [=](int64_t t0, int64_t n) {
            if (n == nt) {
                return pos;
            }
            if (!*pos_all) {
                *pos_all = ggml_cont(ctx0, pos);
            }
            return ggml_view_1d(ctx0, *pos_all, n, t0*(*pos_all)->nb[0]);
        };

        const llama_layer * lp = &l;
        att_queries aq;
        aq.nt    = nt;
        aq.r     = r;
        aq.layer = lp;
        aq.cur   = x;
        aq.qr    = qr;
        aq.pos   = pos;
        // not where the block's matrices run on the CPU and its attention on the card: every block would cross the link twice
        aq.cut = r >= 0 || cparams.op_offload || (l.wq_b->buffer && !ggml_backend_buffer_is_host(l.wq_b->buffer));
        aq.make = [=](int64_t t0, int64_t n) {
            ggml_tensor * q = build_lora_mm(lp->wq_b, qr_of(t0, n));
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n);
            q = ggml_rms_norm(ctx0, q, norm_rms_eps);
            cb(q, "q_norm", il);

            q = ggml_rope_ext(ctx0, q, pos_of(t0, n), nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
                    freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            q = ggml_rope_set_offset(q, n_embd_head_nope);
            cb(q, "q", il);
            return q;
        };
        aq.finish = [=](ggml_tensor * out, int64_t t0, int64_t n) {
            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n);
            out = ggml_rope_ext_back(ctx0, out, pos_of(t0, n), nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
                    freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            out = ggml_rope_set_offset(out, n_embd_head_nope);
            cb(out, "attn_derope", il);

            // ERNIE 5.5: mix the heads (the mix acts on the head axis, the inverse RoPE on the dim axis)
            if (lp->attn_vha) {
                out = build_head_mix(out, model.layers[il].attn_vha, il, r >= 0 ? ds_r[r].dev : nullptr);
            }

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = build_lora_mm(lp->wo_a, out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n);

            // ERNIE 5.5: sigmoid gate on the grouped low-rank output, from the normalized q latent
            if (lp->wqkv_gate) {
                ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(lp->wqkv_gate, qr_of(t0, n)));
                cb(gate, "attn_gate", il);
                oa = ggml_mul(ctx0, oa, gate);
            }

            out = build_lora_mm(lp->wo_b, oa);
            cb(out, "attn_out", il);
            return out;
        };
        return aq;
    };

    att_queries aq;
    if (!rg) {
        aq = queries_of(layer, cur, inp_pos, -1);
    }

    ggml_tensor * kv = of_input(&llama_layer::wkv);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt);
    cb(kv, "kv_norm", il);

    kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    kv = ggml_rope_set_offset(kv, n_embd_head_nope);
    cb(kv, "kv", il);

    ggml_tensor * hca_state_kv    = nullptr;
    ggml_tensor * hca_state_score = nullptr;
    ggml_tensor * hca_source_kv   = nullptr;
    ggml_tensor * hca_source_score = nullptr;
    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().state_pos) {
        hca_state_kv = of_input(&llama_layer::attn_comp_wkv);
        cb(hca_state_kv, "hca_state_kv", il);

        hca_state_score = of_input(&llama_layer::attn_comp_wgate);
        cb(hca_state_score, "hca_state_score", il);

        ggml_tensor * ape = layer.attn_comp_ape;

        ggml_tensor * ape_rows = ggml_get_rows(ctx0, ape, inp_dsv4->get_hca().state_pos);
        hca_state_score = ggml_add(ctx0, hca_state_score, ape_rows);
        cb(hca_state_score, "hca_state_score_ape", il);

    }

    if (ratio == DSV4_CSA_RATIO && inp_dsv4->get_csa().state_pos) {
        ggml_tensor * csa_state_kv = of_input(&llama_layer::attn_comp_wkv);
        cb(csa_state_kv, "csa_state_kv", il);

        ggml_tensor * csa_state_score = of_input(&llama_layer::attn_comp_wgate);
        cb(csa_state_score, "csa_state_score", il);

        ggml_tensor * csa_ape = layer.attn_comp_ape;

        ggml_tensor * csa_ape_rows = ggml_get_rows(ctx0, csa_ape, inp_dsv4->get_csa().state_pos);
        csa_state_score = ggml_add(ctx0, csa_state_score, csa_ape_rows);
        cb(csa_state_score, "csa_state_score_ape", il);

        GGML_ASSERT(inp_dsv4->get_csa().state_write_idxs);

        const auto * csa_state = inp_dsv4->mctx->get_csa_state();
        const dsv4_state_tensors csa_restored = dsv4_build_state_restore(
                ctx0, inp_dsv4->get_csa(), csa_state, il);
        ggml_tensor * csa_base_kv = dsv4_view_2d(
                ctx0, csa_restored.kv, csa_restored.kv->ne[0], csa_state->get_n_rows(), 0);
        ggml_tensor * csa_base_score = dsv4_view_2d(
                ctx0, csa_restored.score, csa_restored.score->ne[0], csa_state->get_n_rows(), 0);

        ggml_tensor * csa_source_kv = ggml_concat(ctx0, csa_base_kv, csa_state_kv, 1);
        ggml_tensor * csa_source_score = ggml_concat(ctx0, csa_base_score, csa_state_score, 1);

        ggml_tensor * kv_comp_csa_state = build_overlap_compressed_kv_from_state(
                csa_source_kv,
                csa_source_score,
                inp_dsv4->get_csa().state_read_idxs,
                inp_dsv4->get_csa().state_write_pos,
                layer.attn_comp_norm,
                DSV4_CSA_RATIO,
                n_embd_head,
                "csa_state_compress",
                il);

        if (inp_dsv4->get_csa().k_rot[il]) {
            kv_comp_csa_state = llama_mul_mat_hadamard(ctx0, kv_comp_csa_state, inp_dsv4->get_csa().k_rot[il]);
            cb(kv_comp_csa_state, "csa_state_compress_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_csa()->cpy_k(ctx0,
                    kv_comp_csa_state, inp_dsv4->get_csa().state_write_idxs, il));

        ggml_tensor * csa_snapshot_source_kv = ggml_concat(ctx0,
                csa_restored.kv, csa_state_kv, 1);
        ggml_tensor * csa_snapshot_source_score = ggml_concat(ctx0,
                csa_restored.score, csa_state_score, 1);

        const dsv4_state_tensors csa_snapshot = dsv4_build_state_snapshot(
                ctx0, inp_dsv4->get_csa(), csa_state, csa_snapshot_source_kv, csa_snapshot_source_score, il);
        if (csa_snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, csa_snapshot.kv);
        }
        if (csa_snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, csa_snapshot.score);
        }

        ggml_tensor * csa_persist_kv = ggml_get_rows(ctx0, csa_state_kv, inp_dsv4->get_csa().state_persist_src_idxs);
        ggml_tensor * csa_persist_score = ggml_get_rows(ctx0, csa_state_score, inp_dsv4->get_csa().state_persist_src_idxs);

        csa_state_kv = inp_dsv4->mctx->get_csa_state()->cpy_kv(ctx0,
                csa_persist_kv, inp_dsv4->get_csa().state_persist_dst_idxs, il);
        csa_state_score = inp_dsv4->mctx->get_csa_state()->cpy_score(ctx0,
                csa_persist_score, inp_dsv4->get_csa().state_persist_dst_idxs, il);

        ggml_build_forward_expand(gf, csa_state_kv);
        ggml_build_forward_expand(gf, csa_state_score);

        ggml_tensor * lid_state_kv = of_input(&llama_layer::indexer_comp_wkv);
        cb(lid_state_kv, "lid_state_kv", il);

        ggml_tensor * lid_state_score = of_input(&llama_layer::indexer_comp_wgate);
        cb(lid_state_score, "lid_state_score", il);

        ggml_tensor * lid_ape = layer.indexer_comp_ape;

        ggml_tensor * lid_ape_rows = ggml_get_rows(ctx0, lid_ape, inp_dsv4->get_lid().state_pos);
        lid_state_score = ggml_add(ctx0, lid_state_score, lid_ape_rows);
        cb(lid_state_score, "lid_state_score_ape", il);

        GGML_ASSERT(inp_dsv4->get_lid().state_write_idxs);

        const auto * lid_state = inp_dsv4->mctx->get_lid_state();
        const dsv4_state_tensors lid_restored = dsv4_build_state_restore(
                ctx0, inp_dsv4->get_lid(), lid_state, il);
        ggml_tensor * lid_base_kv = dsv4_view_2d(
                ctx0, lid_restored.kv, lid_restored.kv->ne[0], lid_state->get_n_rows(), 0);
        ggml_tensor * lid_base_score = dsv4_view_2d(
                ctx0, lid_restored.score, lid_restored.score->ne[0], lid_state->get_n_rows(), 0);

        ggml_tensor * lid_source_kv = ggml_concat(ctx0, lid_base_kv, lid_state_kv, 1);
        ggml_tensor * lid_source_score = ggml_concat(ctx0, lid_base_score, lid_state_score, 1);

        ggml_tensor * kv_comp_lid_state = build_overlap_compressed_kv_from_state(
                lid_source_kv,
                lid_source_score,
                inp_dsv4->get_lid().state_read_idxs,
                inp_dsv4->get_lid().state_write_pos,
                layer.indexer_comp_norm,
                DSV4_CSA_RATIO,
                hparams.indexer_head_size,
                "lid_state_compress",
                il);

        if (inp_dsv4->get_lid().k_rot[il]) {
            kv_comp_lid_state = llama_mul_mat_hadamard(ctx0, kv_comp_lid_state, inp_dsv4->get_lid().k_rot[il]);
            cb(kv_comp_lid_state, "lid_state_compress_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid()->cpy_k(ctx0,
                    kv_comp_lid_state, inp_dsv4->get_lid().state_write_idxs, il));

        ggml_tensor * lid_snapshot_source_kv = ggml_concat(ctx0,
                lid_restored.kv, lid_state_kv, 1);
        ggml_tensor * lid_snapshot_source_score = ggml_concat(ctx0,
                lid_restored.score, lid_state_score, 1);

        const dsv4_state_tensors lid_snapshot = dsv4_build_state_snapshot(
                ctx0, inp_dsv4->get_lid(), lid_state, lid_snapshot_source_kv, lid_snapshot_source_score, il);
        if (lid_snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, lid_snapshot.kv);
        }
        if (lid_snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, lid_snapshot.score);
        }

        ggml_tensor * lid_persist_kv = ggml_get_rows(ctx0, lid_state_kv, inp_dsv4->get_lid().state_persist_src_idxs);
        ggml_tensor * lid_persist_score = ggml_get_rows(ctx0, lid_state_score, inp_dsv4->get_lid().state_persist_src_idxs);

        lid_state_kv = inp_dsv4->mctx->get_lid_state()->cpy_kv(ctx0,
                lid_persist_kv, inp_dsv4->get_lid().state_persist_dst_idxs, il);
        lid_state_score = inp_dsv4->mctx->get_lid_state()->cpy_score(ctx0,
                lid_persist_score, inp_dsv4->get_lid().state_persist_dst_idxs, il);

        ggml_build_forward_expand(gf, lid_state_kv);
        ggml_build_forward_expand(gf, lid_state_score);
    }

    const llama_dsv4_comp_state * hca_state = nullptr;
    dsv4_state_tensors hca_restored = {};
    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().state_write_idxs) {
        GGML_ASSERT(hca_state_kv);
        GGML_ASSERT(hca_state_score);

        hca_state = inp_dsv4->mctx->get_hca_state();
        hca_restored = dsv4_build_state_restore(ctx0, inp_dsv4->get_hca(), hca_state, il);
        ggml_tensor * hca_base_kv = dsv4_view_2d(
                ctx0, hca_restored.kv, hca_restored.kv->ne[0], hca_state->get_n_rows(), 0);
        ggml_tensor * hca_base_score = dsv4_view_2d(
                ctx0, hca_restored.score, hca_restored.score->ne[0], hca_state->get_n_rows(), 0);

        hca_source_kv = ggml_concat(ctx0, hca_base_kv, hca_state_kv, 1);
        hca_source_score = ggml_concat(ctx0, hca_base_score, hca_state_score, 1);

        ggml_tensor * kv_comp_hca = build_hca_compressed_kv_from_state(
                hca_source_kv,
                hca_source_score,
                inp_dsv4->get_hca().state_read_idxs,
                inp_dsv4->get_hca().state_write_pos,
                layer.attn_comp_norm,
                n_embd_head,
                "hca_state_compress",
                il);

        if (inp_dsv4->get_hca().k_rot[il]) {
            kv_comp_hca = llama_mul_mat_hadamard(ctx0, kv_comp_hca, inp_dsv4->get_hca().k_rot[il]);
            cb(kv_comp_hca, "hca_state_compress_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_hca()->cpy_k(ctx0,
                    kv_comp_hca, inp_dsv4->get_hca().state_write_idxs, il));
    }

    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().state_pos) {
        GGML_ASSERT(hca_state_kv);
        GGML_ASSERT(hca_state_score);

        if (hca_state == nullptr) {
            hca_state = inp_dsv4->mctx->get_hca_state();
        }
        if (hca_restored.kv == nullptr) {
            hca_restored = dsv4_build_state_restore(ctx0, inp_dsv4->get_hca(), hca_state, il);
        }
        if (hca_source_kv == nullptr || hca_source_score == nullptr) {
            ggml_tensor * hca_base_kv = dsv4_view_2d(
                    ctx0, hca_restored.kv, hca_restored.kv->ne[0], hca_state->get_n_rows(), 0);
            ggml_tensor * hca_base_score = dsv4_view_2d(
                    ctx0, hca_restored.score, hca_restored.score->ne[0], hca_state->get_n_rows(), 0);

            hca_source_kv = ggml_concat(ctx0, hca_base_kv, hca_state_kv, 1);
            hca_source_score = ggml_concat(ctx0, hca_base_score, hca_state_score, 1);
        }

        ggml_tensor * hca_snapshot_source_kv = ggml_concat(ctx0,
                hca_restored.kv, hca_state_kv, 1);
        ggml_tensor * hca_snapshot_source_score = ggml_concat(ctx0,
                hca_restored.score, hca_state_score, 1);

        const dsv4_state_tensors hca_snapshot = dsv4_build_state_snapshot(
                ctx0, inp_dsv4->get_hca(), hca_state, hca_snapshot_source_kv, hca_snapshot_source_score, il);
        if (hca_snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, hca_snapshot.kv);
        }
        if (hca_snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, hca_snapshot.score);
        }

        ggml_tensor * hca_persist_kv = ggml_get_rows(ctx0, hca_state_kv, inp_dsv4->get_hca().state_persist_src_idxs);
        ggml_tensor * hca_persist_score = ggml_get_rows(ctx0, hca_state_score, inp_dsv4->get_hca().state_persist_src_idxs);

        hca_state_kv = inp_dsv4->mctx->get_hca_state()->cpy_kv(ctx0,
                hca_persist_kv, inp_dsv4->get_hca().state_persist_dst_idxs, il);
        hca_state_score = inp_dsv4->mctx->get_hca_state()->cpy_score(ctx0,
                hca_persist_score, inp_dsv4->get_hca().state_persist_dst_idxs, il);

        ggml_build_forward_expand(gf, hca_state_kv);
        ggml_build_forward_expand(gf, hca_state_score);
    }

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));
    if (inp_mtp) {
        ggml_tensor * out = build_attn(inp_mtp,
                nullptr, nullptr,
                aq.make(0, nt), kv, kv,
                nullptr, layer.attn_sinks, nullptr,
                kq_scale, il);
        cb(out, "attn_raw", il);
        return aq.finish(out, 0, nt);
    }
    const bool csa = ratio == DSV4_CSA_RATIO && inp_dsv4->get_csa().kq_mask && inp_dsv4->get_lid().kq_mask && inp_dsv4->get_lid().k_rot[il];

    ggml_tensor * comp_k    = nullptr;
    ggml_tensor * comp_mask = nullptr;
    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().kq_mask) {
        comp_mask = inp_dsv4->get_hca().kq_mask;
        comp_k    = dsv4_first_rows(ctx0, inp_dsv4->mctx->get_hca()->get_k(ctx0, il), comp_mask->ne[0]);
        cb(comp_k, "hca_comp_k", il);
    }

    // kv: the pass's rows to write between the queries and the attention, nullptr: written already
    const auto attention_of = [&](att_queries & a, ggml_tensor * rows) {
        if (csa) {
            a.cut = false;   // its attention gathers the window's and the selected cells of each query
            return build_csa_lid_attention(inp_dsv4, inp_attn, a, rows, kq_scale, il);
        }
        return build_window_attention(inp_attn, a, rows, comp_k, comp_mask && a.r >= 0 ? ds_rows(comp_mask, a.r) : comp_mask, a.layer->attn_sinks, 0, kq_scale, il);
    };
    if (!rg) {
        return attention_of(aq, kv);
    }

    // fork: the ranges of a dense split pass: the rows of all of them are in the caches first, then every range's queries attend on its card
    build_window_write(inp_attn, kv, il);
    ds_pin(bl);
    std::vector<ggml_backend_dev_t> cards;
    for (const auto & r : ds_r) { cards.push_back(r.dev); }
    for (size_t r : llama_dsplit_attn_order_fork(cards, inp_attn->mctx->get_k(ctx0, il))) {   // the range on the cache's own card last (see there)
        ds_skip();
        att_queries a = queries_of(rg->layer[r], rg->cur[r], ds_rows(inp_pos, r), (int) r);
        rg->out[r] = attention_of(a, nullptr);
        ds_pin(ds_r[r].b);
        ggml_build_forward_expand(gf, rg->out[r]);
    }
    return nullptr;
}

bool llama_model_deepseek4::graph::ds_here(const ggml_tensor * cache, size_t r) const {
    const ggml_tensor * mem = cache->view_src ? cache->view_src : cache;
    return mem->buffer && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mem->buffer)) == ds_r[r].dev;
}

std::vector<ggml_tensor *> llama_model_deepseek4::graph::build_attention_whole(
        const std::vector<ggml_tensor *> & cur,
        const std::function<ggml_tensor * (ggml_tensor *)> & build,
        int il) const {
    ggml_backend_t bl  = ds_backend(model.dev_layer(il));
    ggml_tensor *  all = ds_join(cur, 1, bl);
    ds_skip();
    ggml_tensor * att = build(all);
    ds_pin(bl);
    std::vector<ggml_tensor *> out;
    for (size_t r = 0; r < ds_r.size(); ++r) {
        ds_skip();
        out.push_back(ggml_cont(ctx0, ds_rows(att, r)));
        ds_pin(ds_r[r].b);
    }
    return out;
}

std::vector<ggml_tensor *> llama_model_deepseek4::graph::build_attention_ranges(
        llm_graph_input_dsv4 * inp_dsv4,
        const std::vector<llama_layer> & layer,
        const std::vector<ggml_tensor *> & cur,
        ggml_tensor * inp_pos,
        int il) const {
    if (!llama_attn_ranges_fork()) {
        return build_attention_whole(cur, [&](ggml_tensor * all) { return build_attention(inp_dsv4, all, inp_pos, il); }, il);
    }
    att_ranges rg = { layer, cur, std::vector<ggml_tensor *>(ds_r.size()) };
    build_attention_impl(inp_dsv4, nullptr, nullptr, inp_pos, il, &rg);
    return rg.out;
}

llama_model_deepseek4::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    ggml_tensor * cur;

    // fork (layer-major prompt, lm-half-fork.h): the layers [lm_lo, lm_hi) of a group, whole layers (the hash-routed layers read the token ids, which an FFN
    // half over a super-chunk of state rows does not carry); the state rows between groups: the hc-wide residual stack
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int  lm_phase  = llama_lm_phase_fork();
    const bool lm_win    = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    const bool lm_layers = lm_lo < lm_hi && lm_phase != 2;
    const int64_t hc = hparams.dsv4_hc_mult;

    // the routed experts' choice of layer il: the hash layers pick by token id (from the pass's token ids, also in an FFN half), the others by router
    auto hash_sel = [&](int il, ggml_backend_dev_t dev, ggml_tensor *& exp_probs_b) -> ggml_tensor * {
        const auto & layer = model.layers[il];
        exp_probs_b = dev ? llama_dsplit_mirror_fork(model, layer.ffn_exp_probs_b, dev) : layer.ffn_exp_probs_b;
        if (ubatch.has_embd()) {
            if (layer.ffn_exp_probs_b_vl) { exp_probs_b = layer.ffn_exp_probs_b_vl; }
            return nullptr;
        }
        if ((uint32_t) il < hparams.dsv4_hash_layer_count) {
            if (res->t_inp_tokens == nullptr) { build_inp_embd(model.tok_embd); }   // the token ids input (its embeddings are not used)
            exp_probs_b = nullptr;
            return ggml_get_rows(ctx0, dev ? llama_dsplit_mirror_fork(model, layer.ffn_gate_tid2eid, dev) : layer.ffn_gate_tid2eid, res->t_inp_tokens);
        }
        return nullptr;
    };

    // fork (layer-major): the FFN half of layer il on the hc stack after its attention (the state rows of an attention half)
    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        if ((uint32_t) il < hparams.dsv4_hash_layer_count) { GGML_ASSERT(ubatch.token && "layer-major: a hash layer's FFN half needs the token ids"); }
        const auto & layer = model.layers[il];
        // --moe lm-split (as ernie5-5.cpp): the FFN half over the cards by token range (hc mix and merge, norm, router, shared expert per range with its
        // copies), the routed experts for all tokens on the layer's home card
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * hs = lm_rows_input_fork(*this, n_embd*hc);
            const size_t NR = ds_r.size();
            size_t home = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { home = r; } }
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, layer, ds_r[r].dev)); }
            std::vector<ggml_tensor *> h(NR), post(NR), comb(NR), fin(NR), lg(NR), y(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * rows = ggml_cont(ctx0, ds_rows(hs, r));
                h[r] = ggml_reshape_3d(ctx0, rows, n_embd, hc, rows->ne[1]);
                hc_pre hp = build_hc_pre(h[r], L[r].hc_ffn_fn, L[r].hc_ffn_scale, L[r].hc_ffn_base, il);
                post[r] = hp.post; comb[r] = hp.comb;
                fin[r] = build_norm(hp.cur, L[r].ffn_norm, nullptr, LLM_NORM_RMS, il);
                lg[r]  = build_lora_mm(L[r].ffn_gate_inp, fin[r]);
                ds_pin(ds_r[r].b);
            }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = fin[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, fin[r], 1); }
            ggml_tensor * exp_probs_b = nullptr;
            ggml_tensor * sel = hash_sel(il, ds_r[home].dev, exp_probs_b);
            ds_pin(ds_r[home].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, fin[r], nullptr }); }
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, layer.ffn_gate_inp, ds_r[home].dev), layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                    exp_probs_b, n_expert, hparams.n_expert_used(), LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits, nullptr, sel);
            std::vector<ggml_tensor *> mo(NR);
            for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * sh = build_ffn(fin[r], L[r].ffn_up_shexp, nullptr, L[r].ffn_gate_shexp, nullptr, L[r].ffn_down_shexp, nullptr,
                        nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                ggml_tensor * o = build_cvec(build_hc_post(ggml_add(ctx0, mo[r], sh), h[r], post[r], comb[r], il), il);
                y[r] = ggml_reshape_2d(ctx0, o, n_embd*hc, o->ne[2]);
                ds_pin(ds_r[r].b);
            }
            ggml_tensor * out = ds_join(y, 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, n_embd*hc, [&](ggml_tensor * x, int64_t nt) {
            ggml_tensor * h = ggml_reshape_3d(ctx0, x, n_embd, hc, nt);
            const hc_pre hp = build_hc_pre(h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
            ggml_tensor * c = build_norm(hp.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * exp_probs_b = nullptr;
            ggml_tensor * sel = hash_sel(il, nullptr, exp_probs_b);
            if (sel && sel->ne[1] != nt) {   // a sub-chunk: its rows of the token ids' picks
                sel = ggml_view_2d(ctx0, sel, sel->ne[0], nt, sel->nb[1], (size_t) (x->view_offs / x->nb[1]) * sel->nb[1]);
            }
            ggml_tensor * moe_out = build_moe_ffn(c, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, exp_probs_b,
                    n_expert, hparams.n_expert_used(), LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, il, nullptr, nullptr, sel);
            ggml_tensor * sh = build_ffn(c, layer.ffn_up_shexp, nullptr, layer.ffn_gate_shexp, nullptr, layer.ffn_down_shexp, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            ggml_tensor * o = build_cvec(build_hc_post(ggml_add(ctx0, moe_out, sh), h, hp.post, hp.comb, il), il);
            return ggml_reshape_2d(ctx0, o, n_embd*hc, nt);
        });
        return;
    }

    // a later group: the stream from the state rows; the hash layers still read the pass's token ids (the embeddings themselves are not computed)
    bool lm_hash = false;
    for (int il = lm_lo; il < lm_hi; ++il) { lm_hash = lm_hash || (uint32_t) il < hparams.dsv4_hash_layer_count; }
    ggml_tensor * inp = lm_lo == 0 || (lm_hash && ubatch.token) ? build_inp_embd(model.tok_embd) : nullptr;
    ggml_tensor * inp_pos = lm_layers ? build_inp_pos() : nullptr;
    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;   // an unused input asserts in set_input
    llm_graph_input_dsv4 * inp_dsv4 = lm_layers ? build_inp_dsv4() : nullptr;
    if (inp_dsv4) {
        ggml_build_forward_expand(gf, inp_dsv4->get_raw()->self_attn_mask.raw);
    }

    ggml_tensor * inpL;
    if (lm_lo > 0) {
        inpL = ggml_reshape_3d(ctx0, lm_rows_input_fork(*this, n_embd*hc), n_embd, hc, n_tokens);
    } else {
        inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
        inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    }
    cb(inpL, "hc_init", -1);

    // fork: the layer inputs a draft reads (DSpark: layers 37-39), of only the pass's last rows when the draft sees no more than those
    // (llama_set_embeddings_layer_inp_last: its sliding window, 129 positions). The mean is taken of those rows alone, so a prompt pass of 16384 tokens holds
    // 3 x 129 rows (8 MiB) for the draft instead of 3 x 16384 (960 MiB of VRAM, kept to the end of the graph; it no longer fit beside the pool when the
    // draft switched them on after the pool was sized, 2026-10-28)
    auto layer_inp = [&](ggml_tensor * x) {
        const int64_t last = cparams.embeddings_layer_inp_last;
        if (last > 0 && x->ne[2] > last) {
            x = ggml_view_3d(ctx0, x, x->ne[0], x->ne[1], last, x->nb[1], x->nb[2], (size_t) (x->ne[2] - last) * x->nb[2]);
        }
        return build_hc_mean(x);
    };

    // ---- fork: dense split (token ranges, one per card; the shared kit in llama-graph.cpp, the reasoning in llama-dsplit-fork.cpp) ---------------------------
    // Everything of a DeepSeek-4 layer is per token except the compressors (CSA / HCA), which keep a running state over the tokens: the rows of the layer's
    // caches are made in one piece on the layer's own card, from products every range makes on its card. Per layer every card runs, for its token range and with
    // its own copy of the dense weights: the hyper-connection mix, the norm, the queries with their attention and its output matrices (over the cells its
    // tokens see and the compressed rows, copied from the layer's card: build_attention_ranges), the hyper-connection merge, the router and the shared expert.
    // The routed experts are shared by id range (build_moe_ffn in range mode). Until 2026-12-25 the whole attention block ran on the layer's card
    // (--moe attn-ranges=0) and the other card waited for it.
    bool ds_done = false;
    {
        bool ds_ok = !lm_win && !ubatch.has_embd() && !cparams.embeddings_nextn &&
                     std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
        if (!ds_ok && llama_dsplit_cur_fork() == 1) {   // planned as a split, built without ranges: say why (see ds_plan)
            static int n_log = 0;
            if (n_log++ < 4) {
                LLAMA_LOG_WARN("dense split: the planner chose it for this pass of %lld tokens, the graph is built without ranges: %s\n", (long long) n_tokens,
                        ubatch.has_embd() ? "the pass carries embeddings" : cparams.embeddings_nextn ? "the next-token embeddings are read out" : "a layer's input is read out (a draft)");
            }
        }
        if (ds_ok && ds_plan(64)) {
            const size_t NR = ds_r.size();
            std::vector<ggml_tensor *> x(NR), residual(NR), post(NR), comb(NR), cur_r(NR), ffn_in(NR), lg(NR), f(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, ds_rows(inpL, r)); ds_pin(ds_r[r].b); }
            for (int il = 0; il < n_layer; ++il) {
                std::vector<llama_layer> L;
                for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    residual[r] = x[r];
                    { hc_pre hp = build_hc_pre(x[r], L[r].hc_attn_fn, L[r].hc_attn_scale, L[r].hc_attn_base, il); cur_r[r] = hp.cur; post[r] = hp.post; comb[r] = hp.comb; }
                    cur_r[r] = build_norm(cur_r[r], L[r].attn_norm, nullptr, LLM_NORM_RMS, il);
                    ds_pin(ds_r[r].b);
                }
                const std::vector<ggml_tensor *> att = build_attention_ranges(inp_dsv4, L, cur_r, inp_pos, il);
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * h = build_hc_post(att[r], residual[r], post[r], comb[r], il);
                    residual[r] = h;
                    { hc_pre hp = build_hc_pre(h, L[r].hc_ffn_fn, L[r].hc_ffn_scale, L[r].hc_ffn_base, il); cur_r[r] = hp.cur; post[r] = hp.post; comb[r] = hp.comb; }
                    ffn_in[r] = build_norm(cur_r[r], L[r].ffn_norm, nullptr, LLM_NORM_RMS, il);
                    lg[r] = build_lora_mm(L[r].ffn_gate_inp, ffn_in[r]);
                    ds_pin(ds_r[r].b);
                }
                const auto & layer = model.layers[il];
                ggml_backend_dev_t dlast = ds_r[llama_ds_xr_fork(ds_r)].dev;
                // router logits per range on its card; the selection runs on the expert card's range for all tokens
                ds_skip();
                ggml_tensor * logits = lg[0], * call = ffn_in[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, ffn_in[r], 1); }
                ggml_tensor * selected_experts = nullptr;
                ggml_tensor * exp_probs_b = llama_dsplit_mirror_fork(model, layer.ffn_exp_probs_b, dlast);
                if ((uint32_t) il < hparams.dsv4_hash_layer_count) {
                    selected_experts = ggml_get_rows(ctx0, llama_dsplit_mirror_fork(model, layer.ffn_gate_tid2eid, dlast), res->t_inp_tokens);
                    exp_probs_b = nullptr;
                }
                ds_pin(ds_r[llama_ds_xr_fork(ds_r)].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, ffn_in[r], nullptr }); }
                build_moe_ffn(call, llama_dsplit_mirror_fork(model, layer.ffn_gate_inp, dlast),
                        layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, exp_probs_b,
                        n_expert, hparams.n_expert_used(), LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits,
                        nullptr, selected_experts);
                std::vector<ggml_tensor *> mo(NR);
                for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                moe_ranges.clear();
                ds_skip();
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * sh = build_ffn(ffn_in[r], L[r].ffn_up_shexp, nullptr, L[r].ffn_gate_shexp, nullptr,
                            L[r].ffn_down_shexp, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                    x[r] = build_cvec(build_hc_post(ggml_add(ctx0, mo[r], sh), residual[r], post[r], comb[r], il), il);
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, x[r]);
                }
            }
            // the ranges back together (the hyper-connection stack is [n_embd, hc, tokens]) on the output card; the tail below takes the output rows
            inpL = ds_join(x, 2, ds_backend(model.dev_output()));
            ds_done = true;
        }
    }

    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = layer_inp(inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * residual = inpL;
        const hc_pre attn_hc = build_hc_pre(inpL,
                model.layers[il].hc_attn_fn,
                model.layers[il].hc_attn_scale,
                model.layers[il].hc_attn_base,
                il);
        cur = attn_hc.cur;
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(inp_dsv4, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
        cb(inpL, "hc_attn_post", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk
            continue;
        }

        residual = inpL;
        const hc_pre ffn_hc = build_hc_pre(inpL,
                model.layers[il].hc_ffn_fn,
                model.layers[il].hc_ffn_scale,
                model.layers[il].hc_ffn_base,
                il);
        cur = ffn_hc.cur;
        cb(cur, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, ffn_hc.post);
        ggml_build_forward_expand(gf, ffn_hc.comb);

        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & layer = model.layers[il];
        ggml_tensor * selected_experts = nullptr;
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;

        // may apply exp_probs_b_vl is input is from mtmd
        ASSERT_EMBD_OR_TOKEN(ubatch);
        const bool is_media = ubatch.has_embd();
        if (is_media) {
            if (layer.ffn_exp_probs_b_vl) {
                exp_probs_b = layer.ffn_exp_probs_b_vl;
            }
        } else if ((uint32_t) il < hparams.dsv4_hash_layer_count) {
            selected_experts = ggml_get_rows(ctx0, layer.ffn_gate_tid2eid, res->t_inp_tokens);
            exp_probs_b = nullptr;
        }

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                nullptr,
                nullptr,
                selected_experts);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_last", il);
    }

    if (lm_hi < n_layer || lm_phase == 1) {   // fork (layer-major): a group before the head (or an attention half): the hc stack rows are its output
        ggml_tensor * st = ggml_reshape_2d(ctx0, ggml_cont(ctx0, inpL), n_embd*hc, n_tokens);
        ggml_set_output(st);
        cb(st, "lm_state_out", -1);
        res->t_embd = st;
        ggml_build_forward_expand(gf, st);
        return;
    }

    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = layer_inp(inpL);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;

    ggml_tensor * h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;   // one row a token: the device copy of the rows takes no 3D stack
    cb(h_nextn, "h_nextn", -1);
    res->t_h_nextn = h_nextn;

    if (inp_out_ids) {
        inpL = ggml_reshape_3d(ctx0, flat_out, n_embd, hc, n_outputs);
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}


llama_model_deepseek4::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "DEEPSEEK4 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "DEEPSEEK4 MTP currently only supports a single MTP block");
    GGML_ASSERT(cparams.nextn_layer_offset >= 0 &&
            cparams.nextn_layer_offset < (int) hparams.n_layer_nextn &&
            "nextn_layer_offset out of range [0, n_layer_nextn)");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "DEEPSEEK4 MTP hidden width mismatch");

    const int il = hparams.n_layer() + cparams.nextn_layer_offset;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h_state = ggml_reshape_3d(ctx0, inp->h, n_embd, hc, n_tokens);
    cb(h_state, "mtp_h_state", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    ggml_tensor * h_norm = build_norm(h_state, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens);
    e_norm = ggml_repeat_4d(ctx0, e_norm, n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * inpL = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(inpL, "mtp_eh_proj", il);

    ggml_tensor * residual = inpL;
    hc_pre attn_hc = build_hc_pre(inpL,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            il);
    ggml_tensor * cur = attn_hc.cur;
    cb(cur, "mtp_hc_attn_pre", il);

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    cur = build_attention(inp_attn, cur, inp_pos, il);

    inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
    cb(inpL, "mtp_hc_attn_post", il);

    residual = inpL;
    hc_pre ffn_hc = build_hc_pre(inpL,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            il);
    cur = ffn_hc.cur;
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_ffn_norm", il);

    GGML_ASSERT((uint32_t) il >= hparams.dsv4_hash_layer_count && "DEEPSEEK4 MTP does not support hash-routed MTP blocks");
    ggml_tensor * moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, hparams.n_expert_used(),
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il);
    cb(moe_out, "mtp_ffn_moe_out", il);

    ggml_tensor * ffn_shexp = build_ffn(cur,
            layer.ffn_up_shexp, nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(ffn_shexp, "mtp_ffn_shexp", il);

    cur = ggml_add(ctx0, moe_out, ffn_shexp);
    cb(cur, "mtp_ffn_out", il);

    inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
    inpL = build_cvec(inpL, il);
    cb(inpL, "mtp_l_out", il);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
    ggml_tensor * h_nextn = ggml_get_rows(ctx0, flat, inp_out_ids);
    cb(h_nextn, "h_nextn", -1);
    res->t_h_nextn = h_nextn;

    inpL = ggml_reshape_3d(ctx0, h_nextn, n_embd, hc, n_outputs);

    const bool own_hc = layer.nextn.hc_head_fn && layer.nextn.hc_head_scale && layer.nextn.hc_head_base;
    cur = own_hc ? build_hc_head(inpL, layer.nextn.hc_head_fn, layer.nextn.hc_head_scale, layer.nextn.hc_head_base) :
                   build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "mtp_hc_head", -1);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm ? layer.nextn.shared_head_norm : model.output_norm;
    GGML_ASSERT(head_norm_w && "DEEPSEEK4 MTP missing shared head norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "mtp_shared_head_norm", -1);
    res->t_embd = cur;

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "DEEPSEEK4 MTP missing LM head");
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
