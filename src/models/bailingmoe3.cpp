#include "models.h"
#include "bailingmoe3-mrope.h"
#include "../llama-dsplit-fork.h"
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

#include <algorithm>
#include <array>

// fork (llama-graph.cpp, llama-dsplit-fork.cpp): the dense split, as kimi-k31.cpp
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);
ggml_tensor * llama_ds_k_on_card_fork(ggml_context * ctx, ggml_tensor * k, ggml_backend_dev_t dev);

class llm_graph_input_bailingmoe3_mrope : public llm_graph_input_i {
public:
    llm_graph_input_bailingmoe3_mrope(const std::array<int, GGML_MROPE_SECTIONS> & sections, const llama_cparams & cparams, int n) :
        freq_base(cparams.rope_freq_base), data(n) {
        for (int i = 0; i < n; ++i) {
            data[i] = bailingmoe3_mrope_factor(i, sections, freq_base, n);
            if (cparams.yarn_ext_factor != 0.0f) {
                data[i] /= bailingmoe3_mrope_yarn_scale(bailingmoe3_mrope_pair(i, sections), n, cparams.n_ctx_orig_yarn, freq_base,
                        cparams.rope_freq_scale, cparams.yarn_ext_factor, cparams.yarn_beta_fast, cparams.yarn_beta_slow);
            }
        }
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        ggml_backend_tensor_set(factors, data.data(), 0, data.size()*sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.cparams.rope_freq_base == freq_base;
    }

    ggml_tensor * factors = nullptr; // F32 [n_rot/2]

    const float freq_base;
    std::vector<float> data;
};

// nullptr for the text-only models, which have no sections
ggml_tensor * bailingmoe3_build_mrope_factors(ggml_context * ctx, llm_graph_result * res, const llama_hparams & hparams,
        const llama_cparams & cparams) {
    if (!hparams.use_mrope()) {
        return nullptr;
    }
    const auto & sec = hparams.rope_sections;
    GGML_ASSERT(sec[1] == sec[2] && sec[3] == 0 && 2*(sec[0] + sec[1] + sec[2]) == (int) hparams.n_rot());

    auto inp = std::make_unique<llm_graph_input_bailingmoe3_mrope>(sec, cparams, hparams.n_rot()/2);
    inp->factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_rot()/2);
    ggml_set_input(inp->factors);
    ggml_tensor * factors = inp->factors;
    res->add_input(std::move(inp));
    return factors;
}

ggml_tensor * bailingmoe3_build_mrope(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, ggml_tensor * factors,
        const llama_hparams & hparams, const llama_rope_params & rp) {
    GGML_ASSERT(!rp.factors);
    int sections[GGML_MROPE_SECTIONS];
    std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);
    // The factors already include YaRN's frequency scaling. Keep its magnitude scaling here.
    const bool yarn = rp.ext_factor != 0.0f;
    const float attn_factor = yarn ? rp.attn_factor * (1.0f + 0.1f * std::log(1.0f / rp.freq_scale)) : rp.attn_factor;
    return ggml_rope_multi(ctx, bailingmoe3_mrope_slots(ctx, cur, hparams.rope_sections), pos, factors, rp.n_rot, sections, rp.type,
            rp.n_ctx_orig, rp.freq_base, yarn ? 1.0f : rp.freq_scale, 0.0f, attn_factor, rp.beta_fast, rp.beta_slow);
}

static ggml_tensor * bailingmoe3_build_indexer_rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos,
        ggml_tensor * factors, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (!factors) {
        return ggml_rope_ext(ctx, x, ggml_view_1d(ctx, pos, x->ne[2], 0), nullptr,
                rp.n_rot, LLAMA_ROPE_TYPE_NORM, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // The indexer weights stay in adjacent-pair order. Reorder the leading channels only after pooling and normalization.
    ggml_tensor * leading = ggml_view_3d(ctx, x, rp.n_rot, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
    leading = ggml_reshape_4d(ctx, ggml_cont(ctx, leading), 2, rp.n_rot/2, x->ne[1], x->ne[2]);
    leading = ggml_cont_3d(ctx, ggml_permute(ctx, leading, 1, 0, 2, 3), rp.n_rot, x->ne[1], x->ne[2]);
    leading = bailingmoe3_build_mrope(ctx, leading, pos, factors, hparams, rp);
    if (x->ne[0] == rp.n_rot) {
        return leading;
    }
    ggml_tensor * trailing = ggml_view_3d(ctx, x, x->ne[0] - rp.n_rot, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], rp.n_rot*ggml_element_size(x));
    return ggml_concat(ctx, leading, trailing, 0);
}

void llama_model_bailingmoe3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,         hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,       hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,           hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,            hparams.n_lora_q, false);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,                  hparams.ssm_d_conv);
    ml.get_key(LLM_KV_KDA_HEAD_DIM,                     hparams.n_embd_head_kda);
    if (!ml.get_key(LLM_KV_KDA_SAFE_GATE, hparams.kda_safe_gate, false)) {
        hparams.kda_safe_gate = true;
    }
    ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,             hparams.kda_gate_lower_bound);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,              hparams.n_expert_shared);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,        hparams.n_layer_dense_lead);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,             hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,              hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,               hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,           hparams.swiglu_clamp_exp,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,         hparams.swiglu_clamp_shexp, hparams.n_layer_all, false);

    if (hparams.n_ff_shexp == 0) {
        hparams.n_ff_shexp = hparams.n_ff_exp() * std::max(1u, hparams.n_expert_shared);
    }

    GGML_ASSERT(hparams.kda_safe_gate);
    GGML_ASSERT(hparams.kda_gate_lower_bound < 0.0f);

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = hparams.n_head_kv(il) == 0;
    }

    // DSA indexer with k-pool compression on the full-attention layers (Ling 3.3), absent in Ling 3.0 to 3.2
    if (ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL, hparams.indexer_kpool, false) && hparams.indexer_kpool > 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        hparams.indexer_n_head);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        hparams.indexer_head_size);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,             hparams.indexer_top_k);
        hparams.indexer_kpool_select_tail = true;
        hparams.indexer_kpool_by_order = true;
        hparams.expert_weights_norm_eps = 1e-20f;
        ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,             hparams.f_norm_eps, false);
        if (hparams.indexer_kpool <= 1 || hparams.indexer_top_k == 0 || hparams.indexer_top_k % hparams.indexer_kpool != 0 ||
                hparams.n_rot() == 0 || hparams.n_rot() % 2 != 0 || hparams.n_rot() > hparams.indexer_head_size ||
                hparams.indexer_head_size % 2 != 0 || hparams.indexer_n_head == 0 || hparams.n_lora_q == 0) {
            throw std::runtime_error("invalid BailingMoE V3 CSA dimensions");
        }
        std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 1);
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1536 && hparams.n_expert == 128 ? LLM_TYPE_7_9B_A1_3B : LLM_TYPE_UNKNOWN; break;
        case 42: type = hparams.n_embd == 2560 && hparams.n_expert == 512 ? LLM_TYPE_124B_A5_1B : LLM_TYPE_UNKNOWN; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_bailingmoe3::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    const int64_t head_dim = hparams.n_embd_head_kda;
    const int64_t d_inner = head_dim * n_head;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t kv_lora_rank = hparams.n_lora_kv;
    const int64_t q_lora_rank  = hparams.n_lora_q;
    const int64_t qk_rope_head_dim = hparams.n_rot();
    const int64_t qk_head_dim = hparams.n_embd_head_k_mla();
    const int64_t v_head_dim = hparams.n_embd_head_v_mla();

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), { n_embd }, trunk_flags);

        if (hparams.is_recr(il)) {
            layer.ssm_q_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_Q, "weight", il), { d_conv, 1, d_inner, 1 }, trunk_flags);
            layer.ssm_k_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_K, "weight", il), { d_conv, 1, d_inner, 1 }, trunk_flags);
            layer.ssm_v_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_V, "weight", il), { d_conv, 1, d_inner, 1 }, trunk_flags);

            create_tensor_qkv(layer, il, n_embd, d_inner, d_inner, d_inner, trunk_flags);
            layer.ssm_f_a = create_tensor(tn(LLM_TENSOR_SSM_F_A, "weight", il), { n_embd, d_inner }, trunk_flags);
            layer.ssm_beta = create_tensor(tn(LLM_TENSOR_SSM_BETA, "weight", il), { n_embd, n_head }, trunk_flags);
            layer.ssm_a = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, il), { 1, n_head }, trunk_flags);
            layer.ssm_dt_b = create_tensor(tn(LLM_TENSOR_SSM_DT, "bias", il), { d_inner }, trunk_flags);
            layer.ssm_g_a = create_tensor(tn(LLM_TENSOR_SSM_G_A, "weight", il), { n_embd, d_inner }, trunk_flags);
            layer.ssm_o_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", il), { head_dim }, trunk_flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { d_inner, n_embd }, trunk_flags);
        } else {
            if (q_lora_rank > 0) {
                layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", il), { n_embd, q_lora_rank }, trunk_flags);
                layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", il), { q_lora_rank }, trunk_flags);
                layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", il), { q_lora_rank, n_head * qk_head_dim }, trunk_flags);
            } else {
                layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", il), { n_embd, n_head * qk_head_dim }, trunk_flags);
            }
            layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", il), { n_embd, kv_lora_rank + qk_rope_head_dim }, trunk_flags);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", il), { kv_lora_rank }, trunk_flags);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", il), { qk_head_dim - qk_rope_head_dim, kv_lora_rank, n_head }, trunk_flags);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", il), { kv_lora_rank, v_head_dim, n_head }, trunk_flags);
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, n_head }, trunk_flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_head * v_head_dim, n_embd }, trunk_flags);

            if (hparams.indexer_kpool > 0) {
                const int64_t n_idx_head = hparams.indexer_n_head;
                const int64_t idx_dim    = hparams.indexer_head_size;

                layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", il), { idx_dim }, trunk_flags);
                layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   il), { idx_dim }, trunk_flags);
                layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", il), { n_embd, n_idx_head }, trunk_flags);
                layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", il), { n_embd, idx_dim }, trunk_flags);
                layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", il), { q_lora_rank, n_idx_head * idx_dim }, trunk_flags);

                layer.indexer_kpool_gate = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_GATE, "weight", il), { n_embd, idx_dim }, trunk_flags);
                layer.indexer_kpool_ape  = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_APE,  "weight", il), { idx_dim, hparams.indexer_kpool }, trunk_flags);
            }
        }

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", il), { n_embd }, trunk_flags);
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, n_ff }, trunk_flags);
            layer.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", il), { n_embd, n_ff }, trunk_flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { n_ff, n_embd }, trunk_flags);
        } else {
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", il), { n_embd, n_expert }, trunk_flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", il), { n_expert }, trunk_flags);
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, trunk_flags);
            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, trunk_flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { hparams.n_ff_exp(), n_embd, n_expert }, trunk_flags);
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", il), { n_embd, hparams.n_ff_shexp }, trunk_flags);
            layer.ffn_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", il), { n_embd, hparams.n_ff_shexp }, trunk_flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", il), { hparams.n_ff_shexp, n_embd }, trunk_flags);
        }
    }

    for (int il = n_layer; il < n_layer_all; ++il) {
        auto & layer = layers[il];
        const int flags = mtp_flags;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), { n_embd }, flags);
        if (q_lora_rank > 0) {
            layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", il), { n_embd, q_lora_rank }, flags);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", il), { q_lora_rank }, flags);
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", il), { q_lora_rank, n_head * qk_head_dim }, flags);
        } else {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", il), { n_embd, n_head * qk_head_dim }, flags);
        }
        layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", il), { n_embd, kv_lora_rank + qk_rope_head_dim }, flags);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", il), { kv_lora_rank }, flags);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", il), { qk_head_dim - qk_rope_head_dim, kv_lora_rank, n_head }, flags);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", il), { kv_lora_rank, v_head_dim, n_head }, flags);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, n_head }, flags);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_head * v_head_dim, n_embd }, flags);
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", il), { n_embd }, flags);
        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", il), { n_expert }, flags);
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, flags);
        layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { hparams.n_ff_exp(), n_embd, n_expert }, flags);
        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", il), { n_embd, hparams.n_ff_shexp }, flags);
        layer.ffn_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", il), { n_embd, hparams.n_ff_shexp }, flags);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", il), { hparams.n_ff_shexp, n_embd }, flags);
        layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);
        layer.nextn.enorm = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM, "weight", il), { n_embd }, flags);
        layer.nextn.hnorm = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM, "weight", il), { n_embd }, flags);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_LAYER_OUT_NORM, "weight", il), { n_embd }, flags);
    }
}

llama_memory_i * llama_model_bailingmoe3::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    // the dense MTP head uses a plain attention KV cache instead of the hybrid memory
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        memory_layers layers;
        layers.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };

        return create_memory_attn(params, cparams, layers);
    }

    if (hparams.indexer_kpool == 0) {
        return llama_model_base::create_memory(params, cparams);
    }

    llama_memory_hybrid_idx::layer_filter_cb filter_attn = [&](uint32_t il) {
        return il < hparams.n_layer() && !hparams.is_recr(il);
    };
    llama_memory_hybrid_idx::layer_filter_cb filter_idx  = filter_attn;
    llama_memory_hybrid_idx::layer_filter_cb filter_recr = [&](uint32_t il) {
        return il < hparams.n_layer() && hparams.is_recr(il);
    };

    return new llama_memory_hybrid_idx(
        /* model             */ *this,
        /* no_alloc          */ params.no_alloc,
        /* attn_type_k       */ params.type_k,
        /* attn_type_v       */ params.type_v,
        /* attn_v_trans      */ !cparams.flash_attn,
        /* attn_kv_size      */ cparams.n_ctx_seq,
        /* attn_n_swa        */ hparams.n_swa,
        /* attn_swa_type     */ hparams.swa_type,
        /* recurrent_type_r  */ GGML_TYPE_F32,
        /* recurrent_type_s  */ GGML_TYPE_F32,
        /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
        /* n_seq_max         */ cparams.n_seq_max,
        /* n_rs_seq          */ cparams.n_rs_seq,
        /* rs_replay         */ cparams.rs_replay,
        /* offload           */ cparams.offload_kqv,
        /* unified           */ cparams.kv_unified,
        /* filter_attn       */ std::move(filter_attn),
        /* filter_recr       */ std::move(filter_recr),
        /* filter_idx        */ std::move(filter_idx));
}

std::unique_ptr<llm_graph_context> llama_model_bailingmoe3::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_bailingmoe3::graph::build_causal_conv1d(
        llm_graph_input_rs * inp_rs, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
        int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w,
        int64_t d_conv, int64_t head_dim, int64_t n_head, int64_t n_seq_tokens, int64_t n_seqs, int il) {
    const int64_t d_inner = head_dim * n_head;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t total_state_size = 3 * conv_state_size;

    ggml_tensor * x_proj = build_lora_mm(proj_w, x);
    x_proj = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp_rs, conv_states_all, x_proj, d_conv - 1, d_inner, il, conv_state_all, qkv);
    } else {
        ggml_tensor * conv_state = ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
                (d_conv - 1) * ggml_element_size(conv_state_all),
                total_state_size * ggml_element_size(conv_state_all),
                qkv * conv_state_size * ggml_element_size(conv_state_all));

        conv_x = ggml_concat(ctx0, conv_state, ggml_transpose(ctx0, x_proj), 0);

        build_conv_state_store(inp_rs, conv_states_all, conv_x, d_conv - 1,
                ggml_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * out = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    out = ggml_silu(ctx0, out);
    out = ggml_reshape_2d(ctx0, out, d_inner, n_tokens);
    return ggml_reshape_4d(ctx0, out, head_dim, n_head, n_seq_tokens, n_seqs);
}

ggml_tensor * llama_model_bailingmoe3::build_mla_q(const llm_graph_context & g, ggml_tensor * x, const llama_layer & layer,
        const std::function<ggml_tensor *(ggml_tensor *)> & rope, int il, ggml_tensor ** q_cmpr) {
    const int64_t n_head = g.hparams.n_head(il);
    const int64_t n_rot  = g.hparams.n_rot(il);
    const int64_t n_qk   = g.hparams.n_embd_head_k_mla();
    const int64_t n_nope = n_qk - n_rot;

    ggml_tensor * q;
    if (layer.wq_a) {
        q = g.build_lora_mm(layer.wq_a, x);
        g.cb(q, "q_a", il);
        q = g.build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        g.cb(q, "q_a_norm", il);
        if (q_cmpr) {
            *q_cmpr = q;
        }
        q = g.build_lora_mm(layer.wq_b, q);
        g.cb(q, "q_b", il);
    } else {
        q = g.build_lora_mm(layer.wq, x);
    }

    const size_t stride = ggml_row_size(q->type, n_qk);
    ggml_tensor * q_nope = ggml_view_3d(g.ctx0, q, n_nope, n_head, g.n_tokens, stride, stride * n_head, 0);
    ggml_tensor * q_pe   = ggml_view_3d(g.ctx0, q, n_rot,  n_head, g.n_tokens, stride, stride * n_head,
            ggml_row_size(q->type, n_nope));

    q_nope = ggml_permute(g.ctx0, q_nope, 0, 2, 1, 3);
    q_nope = g.build_lora_mm(layer.wk_b, q_nope);
    q_nope = ggml_permute(g.ctx0, q_nope, 0, 2, 1, 3);

    return ggml_concat(g.ctx0, q_nope, rope(q_pe), 0);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_bailingmoe3::build_mla_kv(const llm_graph_context & g, ggml_tensor * x,
        const llama_layer & layer, const std::function<ggml_tensor *(ggml_tensor *)> & rope, int il) {
    const int64_t rank  = g.hparams.n_lora_kv;
    const int64_t n_rot = g.hparams.n_rot(il);

    ggml_tensor * kv_all = g.build_lora_mm(layer.wkv_a_mqa, x);
    const size_t stride = kv_all->nb[1];

    ggml_tensor * kv   = ggml_view_2d(g.ctx0, kv_all, rank, g.n_tokens, stride, 0);
    ggml_tensor * k_pe = ggml_view_3d(g.ctx0, kv_all, n_rot, 1, g.n_tokens, stride, stride, ggml_row_size(kv_all->type, rank));

    kv = g.build_norm(kv, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(g.ctx0, kv, rank, 1, g.n_tokens);
    return { ggml_concat(g.ctx0, kv, rope(k_pe), 0), kv };
}

ggml_tensor * llama_model_bailingmoe3::build_mla_out(const llm_graph_context & g, const llama_layer & layer, ggml_tensor * x,
        ggml_tensor * attn, int il) {
    const int64_t n_head = g.hparams.n_head(il);
    const int64_t n_v    = g.hparams.n_embd_head_v_mla();

    ggml_tensor * gate = g.build_lora_mm(layer.wqkv_gate, x);
    gate = ggml_sigmoid(g.ctx0, ggml_reshape_3d(g.ctx0, gate, 1, n_head, g.n_tokens));
    attn = ggml_reshape_3d(g.ctx0, attn, n_v, n_head, g.n_tokens);
    attn = ggml_mul(g.ctx0, attn, gate);
    return g.build_lora_mm(layer.wo, ggml_reshape_2d(g.ctx0, attn, n_v * n_head, g.n_tokens));
}

ggml_tensor * llama_model_bailingmoe3::build_moe(const llm_graph_context & g, const llama_layer & layer, ggml_tensor * x, int il) {
    ggml_tensor * moe = g.build_moe_ffn(x,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            g.n_expert, g.n_expert_used,
            LLM_FFN_SILU,
            g.hparams.expert_weights_norm,
            g.hparams.expert_weights_scale,
            (llama_expert_gating_func_type) g.hparams.expert_gating_func,
            il);
    ggml_tensor * shared = g.build_ffn(x,
            layer.ffn_up_shexp, nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    return ggml_add(g.ctx0, moe, shared);
}

llama_model_bailingmoe3::graph::graph(const llm_graph_params & params) :
    llama_model_glm5_next::graph(params, no_build{}) {
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid_k();
    auto * inp_rs = inp->get_recr();
    auto * inp_attn = inp->get_attn();

    // set only for models with an indexer
    const llama_memory_hybrid_idx_context * mctx_hyb = nullptr;
    llama_model_glm5_next::llm_graph_input_kpool * inp_kpool = nullptr;
    if (hparams.indexer_kpool > 0) {
        mctx_hyb  = static_cast<const llama_memory_hybrid_idx_context *>(mctx);
        inp_kpool = build_inp_kpool(mctx_hyb, true);
    }

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * mrope_factors = bailingmoe3_build_mrope_factors(ctx0, res, hparams, cparams);
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t n_head = hparams.n_head();
    const int64_t head_dim = hparams.n_embd_head_kda;
    const int64_t d_inner = n_head * head_dim;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t kv_lora_rank = hparams.n_lora_kv;
    const float kq_scale = 1.0f / sqrtf((float) hparams.n_embd_head_k_mla());
    const bool keep_last_layer = cparams.embeddings_layer_inp[n_layer];

    GGML_ASSERT(n_seqs > 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // fork: dense split (token ranges, one per card; the shared kit in llama-graph.cpp). Every card computes its range of every layer with its own copies of the
    // dense weights. What crosses: the KDA layers' conv window and state, from range to range (the last range writes both to the memory), the rows of the caches,
    // the pooled keys, and what the routed experts read and give (build_moe_ffn with moe_ranges). Not in a pass short enough to be rolled back (n_rs_seq)
    bool ds_done = false;
    if (n_seqs == 1 && cparams.flash_attn && (!inp_kpool || cparams.fused_top_k_mask) &&
            (cparams.n_rs_seq == 0 || (cparams.rs_replay && n_seq_tokens > (int64_t) cparams.n_rs_seq + 1)) && ds_plan(4 * d_conv)) {
        ds_done = true;
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        const std::vector<ggml_tensor *> pos = ds_pos(inp_pos);
        std::vector<ggml_tensor *> x(NR), cr(NR);
        std::vector<int64_t> nr(NR);
        std::vector<ggml_backend_dev_t> cards;
        ds_skip();
        for (size_t r = 0; r < NR; ++r) {
            cards.push_back(ds_r[r].dev);
            nr[r] = ds_r[r].t1 - ds_r[r].t0;
            x[r]  = ggml_cont(ctx0, ds_rows(inpL, r));
            ds_pin(ds_r[r].b);
        }
        for (int il = 0; il < n_layer; ++il) {
            if (cparams.embeddings_layer_inp[il]) {   // a draft reads this layer's input
                res->t_layer_inp[il] = ds_join(x, 1, ds_backend(model.dev_layer(il)));
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }
            const auto & layer = model.layers[il];
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, layer, ds_r[r].dev)); }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                cr[r] = build_norm(x[r], L[r].attn_norm, nullptr, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }

            if (hparams.is_recr(il)) {
                const auto * mctx_cur = inp_rs->mctx;
                const auto   kv_head  = mctx_cur->get_head();
                ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
                ggml_tensor * states_all      = mctx_cur->get_s_l(il);
                ds_skip();
                ggml_tensor * conv_state_all = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);
                ggml_tensor * state = build_rs(inp_rs, states_all, hparams.n_embd_s(), n_seqs);
                state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);
                // replay layout: the pending inputs the rollback kept, for the first range; nothing pending: not read
                const bool rep0 = cparams.rs_replay && !inp_rs->rs_plain;
                ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr;
                if (rep0) {
                    const int64_t n_pend = (int64_t) cparams.n_rs_seq + 1;
                    const auto pend = [&](ggml_tensor * rows, int64_t a, int64_t n) {
                        return ggml_reshape_4d(ctx0, build_rs(inp_rs, rows, rows->ne[0], n_seqs, nullptr, true), a, n_head, n, n_seqs);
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
                        ggml_tensor * prev = tail[q] ? tail[q] : cparams.rs_replay ?
                                ggml_cont(ctx0, ggml_transpose(ctx0, ggml_get_rows(ctx0, ggml_view_3d(ctx0, conv_state_all, d_inner, n_hist, n_seqs,
                                    d_inner * es_s, conv_state_all->nb[1], q * n_hist * d_inner * es_s), inp_rs->rep_cols_r))) :
                                ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
                                (d_conv - 1) * es_s, n_embd_r_total * es_s, q * conv_state_size * es_s);
                        ggml_tensor * x3 = ggml_reshape_3d(ctx0, build_lora_mm(W, cr[r]), d_inner, n, n_seqs);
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
                        ggml_tensor * X = ggml_silu(ctx0, ggml_ssm_conv(ctx0, cx, ggml_reshape_2d(ctx0, Cw, d_conv, d_inner)));
                        qkv[q] = ggml_reshape_4d(ctx0, X, head_dim, n_head, n, n_seqs);
                    }
                    ggml_tensor * gate = ggml_add(ctx0, build_lora_mm(Lr.ssm_f_a, cr[r]), Lr.ssm_dt_b);
                    gate = ggml_mul(ctx0, ggml_reshape_3d(ctx0, gate, head_dim, n_head, n), ggml_reshape_3d(ctx0, Lr.ssm_a, 1, n_head, 1));
                    gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, gate), hparams.kda_gate_lower_bound);
                    gate = ggml_reshape_4d(ctx0, gate, head_dim, n_head, n, n_seqs);
                    ggml_tensor * beta = ggml_sigmoid(ctx0, ggml_reshape_4d(ctx0, build_lora_mm(Lr.ssm_beta, cr[r]), 1, n_head, n, n_seqs));
                    ggml_tensor * Qc = build_gdn_l2_norm(ctx0, qkv[0], hparams.f_norm_rms_eps);
                    ggml_tensor * Kc = build_gdn_l2_norm(ctx0, qkv[1], hparams.f_norm_rms_eps);
                    std::pair<ggml_tensor *, ggml_tensor *> os;
                    if (!(rep0 && r == 0)) {
                        os = build_delta_net(Qc, Kc, qkv[2], gate, beta, state);
                    } else {   // the kept tokens first, as the one-card op does (keep off: all tokens commit)
                        ggml_tensor * o = ggml_gated_delta_net_ext(ctx0, Qc, Kc, qkv[2], gate, beta, state, pk, pv, pgb, inp_rs->rep_n, false);
                        const size_t rh = ggml_row_size(o->type, head_dim), rt = rh * n_head * n;
                        os.first  = ggml_view_4d(ctx0, o, head_dim, n_head, n, n_seqs, rh, rh * n_head, rt, 0);
                        os.second = ggml_view_4d(ctx0, o, head_dim, head_dim, n_head, n_seqs, rh, rh * head_dim, rh * head_dim * n_head, rt * n_seqs);
                    }
                    ggml_tensor * out       = ggml_cont(ctx0, os.first);
                    ggml_tensor * new_state = ggml_cont(ctx0, os.second);
                    if (last) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_2d(ctx0, states_all, hparams.n_embd_s(), n_seqs,
                                states_all->nb[1], kv_head * hparams.n_embd_s() * ggml_element_size(states_all))));
                        for (ggml_tensor * s : conv_store) { if (s) { ggml_build_forward_expand(gf, s); } }   // behind the first range's read of the windows they overwrite
                    } else {
                        state = new_state;
                    }
                    ggml_tensor * out_gate = ggml_reshape_3d(ctx0, build_lora_mm(Lr.ssm_g_a, cr[r]), head_dim, n_head, n);
                    out = build_norm(ggml_reshape_3d(ctx0, out, head_dim, n_head, n), Lr.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
                    out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, out_gate));
                    cr[r] = build_lora_mm(Lr.wo, ggml_reshape_2d(ctx0, out, d_inner, n));
                    ds_pin(ds_r[r].b);
                }
            } else {
                // MLA: per range the projections, every range's rows into the cache, per range the selection and the attention
                const auto *  mla    = mctx_hyb ? mctx_hyb->get_attn() : inp_attn->mctx;
                const int64_t n_rot  = hparams.n_rot(il);
                const int64_t n_qk   = hparams.n_embd_head_k_mla();
                const int64_t n_nope = n_qk - n_rot;
                const int64_t n_v    = hparams.n_embd_head_v_mla();
                const auto    rp     = model.get_rope_params(cparams, il);
                ggml_tensor * k_rot  = nullptr;
                std::vector<ggml_tensor *> q(NR), k(NR), qr(NR), sel(NR), att(NR);
                for (size_t r = 0; r < NR; ++r) {
                    const auto rope = [&](ggml_tensor * t) {
                        return mrope_factors ? bailingmoe3_build_mrope(ctx0, t, pos[r], mrope_factors, hparams, rp) : build_rope(t, pos[r], il);
                    };
                    ds_skip();
                    qr[r] = L[r].wq_a ? build_norm(build_lora_mm(L[r].wq_a, cr[r]), L[r].attn_q_a_norm, nullptr, LLM_NORM_RMS, il) : nullptr;
                    ggml_tensor * qa = qr[r] ? build_lora_mm(L[r].wq_b, qr[r]) : build_lora_mm(L[r].wq, cr[r]);
                    const size_t row = ggml_row_size(qa->type, n_qk);
                    ggml_tensor * q_nope = ggml_view_3d(ctx0, qa, n_nope, n_head, nr[r], row, row * n_head, 0);
                    ggml_tensor * q_pe   = ggml_view_3d(ctx0, qa, n_rot,  n_head, nr[r], row, row * n_head, ggml_row_size(qa->type, n_nope));
                    q_nope = ggml_permute(ctx0, build_lora_mm(L[r].wk_b, ggml_permute(ctx0, q_nope, 0, 2, 1, 3)), 0, 2, 1, 3);
                    q[r] = ggml_concat(ctx0, q_nope, rope(q_pe), 0);
                    ggml_tensor * kv   = build_lora_mm(L[r].wkv_a_mqa, cr[r]);
                    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv, n_rot, 1, nr[r], kv->nb[1], kv->nb[1], ggml_row_size(kv->type, kv_lora_rank));
                    ggml_tensor * kc   = build_norm(ggml_view_2d(ctx0, kv, kv_lora_rank, nr[r], kv->nb[1], 0), L[r].attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
                    k[r] = ggml_concat(ctx0, ggml_reshape_3d(ctx0, kc, kv_lora_rank, 1, nr[r]), rope(k_pe), 0);
                    k_rot = build_attn_k_rotate(mla, &q[r], &k[r], il);
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, q[r]);
                    ggml_build_forward_expand(gf, k[r]);
                }
                ds_skip();
                for (size_t r = 0; r < NR; ++r) { ggml_build_forward_expand(gf, mla->cpy_k(ctx0, k[r], ds_rows(inp_attn->get_k_idxs(), r), il)); }
                ds_skip();
                if (inp_kpool) {
                    sel = build_kpool_select_ranges(cr, qr, L, layer, mctx_hyb, inp_kpool, il, pos, [&](ggml_tensor * t, ggml_tensor * p) {
                        return bailingmoe3_build_indexer_rope(ctx0, t, p, mrope_factors, hparams, rp);
                    });
                } else {
                    sel = ds_slice(inp_attn->self_attn_mask.raw);
                }
                for (size_t r : llama_dsplit_attn_order_fork(cards, mla->get_k(ctx0, il))) {   // the range on the cache's own card last (see there)
                    ds_skip();
                    ggml_tensor * mask = inp_kpool ? ggml_reshape_4d(ctx0, sel[r], sel[r]->ne[0], nr[r], 1, 1) : sel[r];
                    att[r] = build_attn_k_out(llama_ds_k_on_card_fork(ctx0, mla->get_k(ctx0, il), ds_r[r].dev), q[r], k_rot, mask, nullptr, nullptr, nullptr,
                            L[r].wv_b, kv_lora_rank, inp_kpool ? kpool_n_sel(inp_kpool) : 0, kq_scale, il);
                    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_reshape_3d(ctx0, build_lora_mm(L[r].wqkv_gate, cr[r]), 1, n_head, nr[r]));
                    att[r] = ggml_mul(ctx0, ggml_reshape_3d(ctx0, att[r], n_v, n_head, nr[r]), gate);
                    att[r] = build_lora_mm(L[r].wo, ggml_reshape_2d(ctx0, att[r], n_v * n_head, nr[r]));
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, att[r]);
                }
                cr = att;
            }

            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                x[r]  = ggml_add(ctx0, cr[r], x[r]);
                cr[r] = build_norm(x[r], L[r].ffn_norm, nullptr, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }
            if ((uint32_t) il < hparams.n_layer_dense_lead) {
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    cr[r] = build_ffn(cr[r], L[r].ffn_up, nullptr, L[r].ffn_gate, nullptr, L[r].ffn_down, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                    ds_pin(ds_r[r].b);
                }
            } else {
                // the router's logits per range on its card, the selection for all tokens on the expert card
                std::vector<ggml_tensor *> lg(NR);
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    lg[r] = build_lora_mm(L[r].ffn_gate_inp, cr[r]);
                    ds_pin(ds_r[r].b);
                }
                ds_skip();
                ggml_tensor * logits = lg[0], * all = cr[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); all = ggml_concat(ctx0, all, cr[r], 1); }
                ds_pin(ds_r[xr].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, cr[r], nullptr }); }
                build_moe_ffn(all, nullptr, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, llama_dsplit_mirror_fork(model, layer.ffn_exp_probs_b, ds_r[xr].dev),
                        n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
                std::vector<ggml_tensor *> mo(NR);
                for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                moe_ranges.clear();
                ds_skip();   // the router's selection follows its input; the expert chains are pinned inside
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    cr[r] = ggml_add(ctx0, mo[r], build_ffn(cr[r], L[r].ffn_up_shexp, nullptr, L[r].ffn_gate_shexp, nullptr, L[r].ffn_down_shexp, nullptr,
                            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il));
                    ds_pin(ds_r[r].b);
                }
            }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                x[r] = build_cvec(ggml_add(ctx0, cr[r], x[r]), il);
                ds_pin(ds_r[r].b);
                ggml_build_forward_expand(gf, x[r]);
            }
        }
        inpL = ds_join(x, 1, ds_backend(model.dev_output()));
    }

    for (int il = 0; il < n_layer && !ds_done; ++il) {
        res->t_layer_inp[il] = inpL;

        const auto & layer = model.layers[il];
        ggml_tensor * inpSA = inpL;
        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recr(il)) {
            const auto * mctx_cur = inp_rs->mctx;
            ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
            ggml_tensor * conv_state_all = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);

            ggml_tensor * q = build_causal_conv1d(
                    inp_rs, conv_states_all, conv_state_all, 0, cur, layer.wq, layer.ssm_q_conv,
                    d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
            ggml_tensor * k = build_causal_conv1d(
                    inp_rs, conv_states_all, conv_state_all, 1, cur, layer.wk, layer.ssm_k_conv,
                    d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
            ggml_tensor * v = build_causal_conv1d(
                    inp_rs, conv_states_all, conv_state_all, 2, cur, layer.wv, layer.ssm_v_conv,
                    d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);

            ggml_tensor * gate = build_lora_mm(layer.ssm_f_a, cur);
            gate = ggml_add(ctx0, gate, layer.ssm_dt_b);
            gate = ggml_reshape_3d(ctx0, gate, head_dim, n_head, n_tokens);
            ggml_tensor * a = ggml_reshape_3d(ctx0, layer.ssm_a, 1, n_head, 1);
            gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_mul(ctx0, gate, a)), hparams.kda_gate_lower_bound);
            gate = ggml_reshape_4d(ctx0, gate, head_dim, n_head, n_seq_tokens, n_seqs);
            cb(gate, "kda_gate", il);

            ggml_tensor * beta = build_lora_mm(layer.ssm_beta, cur);
            beta = ggml_sigmoid(ctx0, ggml_reshape_4d(ctx0, beta, 1, n_head, n_seq_tokens, n_seqs));

            q = build_gdn_l2_norm(ctx0, q, hparams.f_norm_rms_eps);
            k = build_gdn_l2_norm(ctx0, k, hparams.f_norm_rms_eps);

            ggml_tensor * states_all = mctx_cur->get_s_l(il);
            ggml_tensor * state = build_rs(inp_rs, states_all, hparams.n_embd_s(), n_seqs);
            state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);

            ggml_tensor * out = build_recurrent_attn(
                    inp_rs, states_all, q, k, v, gate, beta, state, il);

            ggml_tensor * out_gate = build_lora_mm(layer.ssm_g_a, cur);
            out_gate = ggml_reshape_3d(ctx0, out_gate, head_dim, n_head, n_tokens);
            out = ggml_reshape_3d(ctx0, out, head_dim, n_head, n_tokens);
            out = build_norm(out, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
            out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, out_gate));
            cur = build_lora_mm(layer.wo, ggml_reshape_2d(ctx0, out, d_inner, n_tokens));
            cb(cur, "kda_out", il);
        } else {
            ggml_tensor * attn_input = cur;
            const auto rp = model.get_rope_params(cparams, il);
            const auto rope = [&](ggml_tensor * x) {
                return mrope_factors ? bailingmoe3_build_mrope(ctx0, x, inp_pos, mrope_factors, hparams, rp) : build_rope(x, inp_pos, il);
            };
            ggml_tensor * q_cmpr = nullptr;
            ggml_tensor * q = build_mla_q(*this, cur, layer, rope, il, &q_cmpr);
            auto [k, kv] = build_mla_kv(*this, cur, layer, rope, il);

            if (inp_kpool) {
                // the cells the indexer keeps replace the kq_mask, split into the streams of the K view
                const auto * mctx_mla = mctx_hyb->get_attn();
                auto rope = [&](ggml_tensor * x, ggml_tensor * pos) {
                    return bailingmoe3_build_indexer_rope(ctx0, x, pos, mrope_factors, hparams, model.get_rope_params(cparams, il));
                };
                ggml_tensor * sel = build_kpool_select(attn_input, q_cmpr, layer, mctx_hyb, inp_kpool, il, nullptr, nullptr, inp_pos, rope);

                ggml_tensor * k_rot = build_attn_k_rotate(mctx_mla, &q, &k, il);
                ggml_build_forward_expand(gf, q);
                ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, k, inp_attn->get_k_idxs(), il));

                ggml_tensor * k_all = mctx_mla->get_k(ctx0, il);
                const int64_t n_stream = k_all->ne[3];
                GGML_ASSERT(sel->ne[0] == k_all->ne[2] && sel->ne[1] % n_stream == 0);
                sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
                cb(sel, "kq_mask_dsa", il);

                cur = build_attn_k_out(k_all, q, k_rot, sel, nullptr, nullptr, nullptr, layer.wv_b, kv_lora_rank, kpool_n_sel(inp_kpool), kq_scale, il);
            } else {
                cur = build_attn(inp_attn, nullptr, nullptr,
                        q, k, kv, nullptr, nullptr, layer.wv_b, kq_scale, il);
            }

            cur = build_mla_out(*this, layer, attn_input, cur, il);
            cb(cur, "mla_out", il);
        }

        if (il == n_layer - 1 && !keep_last_layer && crop_before_nextn(inp_out_ids)) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up, nullptr,
                    layer.ffn_gate, nullptr,
                    layer.ffn_down, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            cur = build_moe(*this, layer, cur, il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        inpL = cur;
    }

    res->t_layer_inp[n_layer] = inpL;
    if ((keep_last_layer || ds_done) && crop_before_nextn(inp_out_ids)) {
        inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_bailingmoe3::graph_mtp::graph_mtp(const llm_graph_params & params) :
    llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "BailingMoE3 MTP requires one NextN layer");

    const int il = hparams.n_layer() + cparams.nextn_layer_offset;
    GGML_ASSERT(cparams.nextn_layer_offset >= 0 &&
                cparams.nextn_layer_offset < (int) hparams.n_layer_nextn &&
                "nextn_layer_offset out of range");
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.nextn.shared_head_norm && "MTP block missing final norm");

    const float kq_scale = 1.0f / sqrtf((float) hparams.n_embd_head_k_mla());

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);
    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * tok_embd = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, inp->tokens) : inp->embd;
    ggml_tensor * h_norm = build_norm(inp->h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0));
    cb(cur, "mtp_eh_proj", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * mrope_factors = bailingmoe3_build_mrope_factors(ctx0, res, hparams, cparams);
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    auto * inp_attn = build_attn_inp_k();

    ggml_tensor * inpSA = cur;
    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * attn_input = cur;

    const auto rp = model.get_rope_params(cparams, il);
    const auto rope = [&](ggml_tensor * x) {
        return mrope_factors ? bailingmoe3_build_mrope(ctx0, x, inp_pos, mrope_factors, hparams, rp) : build_rope(x, inp_pos, il);
    };
    ggml_tensor * q = build_mla_q(*this, cur, layer, rope, il);
    auto [k, kv] = build_mla_kv(*this, cur, layer, rope, il);
    cur = build_attn(inp_attn, nullptr, nullptr, q, k, kv, nullptr, nullptr, layer.wv_b, kq_scale, il);
    cur = build_mla_out(*this, layer, attn_input, cur, il);

    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
    cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cur = ggml_add(ctx0, build_moe(*this, layer, cur, il), ffn_inp);
    cur = build_norm(cur, layer.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
