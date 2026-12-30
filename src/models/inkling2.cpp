#include "models.h"
#include "lm-half-fork.h"
#include "../llama-dsplit-fork.h"
#include <algorithm>

// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as ergo.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);
ggml_tensor * llama_ds_conv_tail_fork(ggml_context * ctx, ggml_tensor * x, ggml_tensor * joined, int64_t cols);   // llama-dsplit-fork.cpp
std::vector<ggml_tensor *> llama_ds_attn_rel_fork(const llm_graph_context & g, llm_graph_input_mem_hybrid_iswa_rel * inp, const std::vector<ggml_tensor *> & q,
        const std::vector<ggml_tensor *> & k, const std::vector<ggml_tensor *> & v, const std::vector<ggml_tensor *> & tables, const std::vector<ggml_tensor *> & sinks,
        float kq_scale, int il);   // llama-graph.cpp

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

llama_model::memory_layers llama_model_inkling2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, ggml_nelements(list.back()) / n_embd), 1e-6f);   // its own tokens (a range)
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    // fork: raw block stacks, one rms_norm over all states and the weighted sum as mul_mat(states^T, scores), [n_embd, n_queries, n_tokens]; not
    // upstream's normalized stacks (mix_stack, #32948) and scores-first product (#32855): the CUDA depth-mix fusion (mix-fork.cu) matches this form
    // the tokens of cur, not the batch's: the dense split mixes one card's token range (bug-log 23: Inkling two cards, reshape_3d nelements assert at the
    // first range graph, 4896 tokens cut 3105 + 1791)
    const int64_t n_tokens = ggml_nelements(cur) / n_embd;
    // the longest prefix of blocks already stacked, then one concat per block after it
    ggml_tensor * stack = nullptr;
    size_t have = blocks.size();
    for (; have > 0; --have) {
        auto it = stacks.find(std::vector<ggml_tensor *>(blocks.begin(), blocks.begin() + have));
        if (it != stacks.end()) {
            stack = it->second;
            break;
        }
    }
    for (size_t n = have; n < blocks.size(); ++n) {
        ggml_tensor * block = ggml_reshape_3d(ctx0, blocks[n], n_embd, 1, n_tokens);
        stack = stack ? ggml_concat(ctx0, block, stack, 1) : block;
        stacks[std::vector<ggml_tensor *>(blocks.begin(), blocks.begin() + n + 1)] = stack;
    }

    ggml_tensor * states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    if (stack) {
        states = ggml_concat(ctx0, stack, states, 1);
    }
    states = ggml_rms_norm(ctx0, states, 1e-6f);

    // one token needs no copy of the queries
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset,
        ggml_tensor ** tail) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_tokens     = cur->ne[1];   // of the pass or of one card's token range
    const int64_t n_seq_tokens = n_tokens/n_seqs;

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = tail && *tail ? *tail : ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    if (state) {   // a range before the last stores nothing: the next one reads its window
        build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));
    } else {
        *tail = llama_ds_conv_tail_fork(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs), x, n_conv - 1);
    }

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    ggml_build_forward_expand(gf, out);   // right after its state store, so the store, concat and conv are adjacent (one fused CUDA kernel)
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        if (n_seq_tokens == 1) {
            // one token a sequence: each lag's window is one column of x, read in place as [1, C/heads, heads, seqs]; taps, residual and
            // scale stay in that frame, so the backend runs them as one elementwise chain instead of a cont + mul + add per lag
            const int64_t cph = n_channels/n_heads;
            auto frame = [&](ggml_tensor * t) { return ggml_reshape_4d(ctx0, t, 1, cph, n_heads, n_seqs); };
            ggml_tensor * acc = frame(out);
            for (int64_t lag = 0; lag < n_conv; ++lag) {
                ggml_tensor * tap    = ggml_view_4d(ctx0, dynamic, 1, 1, n_heads, n_seqs, dynamic->nb[1], dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
                ggml_tensor * window = ggml_view_4d(ctx0, x, 1, cph, n_heads, n_seqs, x->nb[1], cph*x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);
                acc = ggml_add(ctx0, acc, ggml_mul(ctx0, window, tap));
            }
            acc = ggml_scale(ctx0, ggml_add(ctx0, frame(cur), acc), 1.0f/sqrtf(2*n_conv + 1));
            return ggml_reshape_2d(ctx0, acc, n_channels, n_tokens);
        }

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    // fork: two rms_norms and a concat, not upstream's one rms_norm over [cur; message] (#32948): the message is a strided view (see build_layer), which a
    // reshape cannot take, and the CUDA controller fusion (ctrl-fork.cu) matches this form
    ggml_tensor * gate = ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs(bool layers, bool head, bool embd) {
    ggml_tensor * inp_pos = nullptr;
    if (layers) {
        inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
        recr = inp->get_recr();
        inp_pos = build_inp_pos();
    }
    if (head) {
        inp_out_ids = build_inp_out_ids();
    }

    ggml_tensor * cur = nullptr;
    if (embd) {
        cur = build_inp_embd(model.tok_embd);

        // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
        if (ubatch.token) {
            cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
        }
    }

    if (layers) {
        // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
        tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
        tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
        tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
        ggml_build_forward_expand(gf, tau);
    }

    return cur;
}

// fork (layer-major): the name of X_k's carried rows (the store keeps the pointer: one string per k for the process)
static const char * inkling2_x_name(int k) {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (int i = -1; i <= LLAMA_MAX_LAYERS; ++i) { v.push_back("ink_x" + std::to_string(i)); }
        return v;
    }();
    GGML_ASSERT(k >= -1 && k < LLAMA_MAX_LAYERS);
    return names[(size_t) (k + 1)].c_str();
}

void llama_model_inkling2::graph::build_walk(const std::vector<visit_plan> & plan, const std::vector<int> & head_blocks, int head_in) {
    const int V = (int) plan.size();
    int lo = 0, hi = V;
    llama_lm_window_fork(V, lo, hi);
    const bool head = hi >= V;

    // a later layer-major group: the state rows come in as the embd rows (no token ids, so no norm): llama-context passes a non-hc model's stream through ubatch.embd
    ggml_tensor * embd = build_inputs(hi > lo, head, true);

    // the readers of every X_k: the visits that read it (input, block mixes, bank) and the head (reader V)
    std::map<int, std::vector<int>> readers;
    for (int v = 0; v < V; ++v) {
        const auto & p = plan[(size_t) v];
        readers[p.in].push_back(v);
        for (int k : p.blocks) { readers[k].push_back(v); }
        if (p.bank_out != -2) {
            for (int k : p.bank) { readers[k].push_back(v); }
            readers[p.bank_out].push_back(v);
        }
    }
    readers[head_in].push_back(V);
    for (int k : head_blocks) { readers[k].push_back(V); }

    // X_k in this graph: computed here, the state rows (the stream after the visit before the window), else carried rows of an earlier group
    const size_t row_b = (size_t) n_embd * sizeof(float);
    std::map<int, ggml_tensor *> X;
    X[lo - 1] = embd;   // the embeddings (lo 0) or the state rows (the stream after visit lo - 1)
    auto get_x = [&](int k) -> ggml_tensor * {
        auto it = X.find(k);
        if (it != X.end()) { return it->second; }
        ggml_tensor * t = lm_carry_input_fork(*this, inkling2_x_name(k), row_b, GGML_TYPE_F32, n_embd);
        X[k] = t;
        return t;
    };

    // ---- fork: dense split (token ranges, one per card, any number of cards; the shared kit in llama-graph.cpp) --------------------------------------------
    // Per visit, for each card's token range with its copies of the dense weights: the depth mixes, the loop controllers, the input norms, the FFN norm and
    // the router, the attention block (attn_ranges) and the FFN's output conv (the short convs take their window from the range before); the routed experts are shared by id range (build_moe_ffn in range mode). Not in a layer-major window, for a
    // draft's layer read-outs or several sequences in one pass.
    const bool ds_ok = hi > lo && ubatch.n_seqs == 1 && cparams.flash_attn && inp->self_rel_pos &&
            std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
    // the last range alone stores the convs' history: with rollback states it holds every token a rollback can return to
    if (ds_ok && ds_plan(std::max<int64_t>(4 * hparams.n_shortconv_l_cache, (int64_t) cparams.n_rs_seq + hparams.n_shortconv_l_cache))) {
        const std::vector<ggml_tensor *> taus = ds_slice(tau);
        std::map<int64_t, std::vector<ggml_tensor *>> zeros;   // the zero sinks, by head count, one a card
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        std::map<int, std::vector<ggml_tensor *>> XR;   // X_k per range: computed here, or a value from before the window (embeddings, state rows, carried rows) cut
        auto xr_of = [&](int k) -> const std::vector<ggml_tensor *> & {
            auto it = XR.find(k);
            if (it != XR.end()) { return it->second; }
            ggml_tensor * t = get_x(k);
            std::vector<ggml_tensor *> e(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); e[r] = ggml_cont(ctx0, ds_rows(t, r)); ds_pin(ds_r[r].b); }
            return XR[k] = e;
        };
        for (int v = lo; v < hi; ++v) {
            const auto & p = plan[(size_t) v];
            const int il = p.slot;
            const auto & layer = model.layers[il];
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, layer, ds_r[r].dev)); }
            const bool    is_swa       = hparams.is_swa(il);
            const int64_t n_embd_k_gqa = hparams.n_embd_head_k(il)*hparams.n_head_kv(il);
            const bool    block_start  = p.phys % hparams.attn_res_block_size == 0;

            ds_skip();
            ggml_tensor * state   = recr->mctx->get_r_l(il);
            ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
            history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);
            ds_skip();   // the memory reads run where the memory is

            // per range: the attention inputs (as build_layer)
            std::vector<ggml_tensor *> cur(NR), msg(NR), ins[3] = { std::vector<ggml_tensor *>(NR), std::vector<ggml_tensor *>(NR), std::vector<ggml_tensor *>(NR) };
            std::vector<std::vector<ggml_tensor *>> blocks(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                cur[r] = xr_of(p.in)[r];
                for (int k : p.blocks) { blocks[r].push_back(xr_of(k)[r]); }
                msg[r] = nullptr;
                if (p.bank_out != -2) {
                    std::vector<ggml_tensor *> bank;
                    for (int k : p.bank) { bank.push_back(xr_of(k)[r]); }
                    msg[r] = mix(bank, xr_of(p.bank_out)[r], p.loop->msg_query);
                }
                auto message = [&](int ctrl) { return ggml_view_2d(ctx0, msg[r], n_embd, nr, msg[r]->nb[2], ctrl*msg[r]->nb[1]); };
                ggml_tensor * in3[3] = { cur[r], cur[r], cur[r] };
                if (L[r].attn_res_query) {
                    ggml_tensor * mixed = mix(blocks[r], cur[r], L[r].attn_res_query);
                    if (is_swa && mixed->ne[1] == 1) {
                        // one query: the mix output is already [n_embd, nr], no copy (upstream cf23f7b4b8)
                        in3[0] = in3[1] = in3[2] = ggml_reshape_2d(ctx0, mixed, n_embd, nr);
                    } else {
                        for (int j = 0; j < 3; ++j) {
                            in3[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, nr, mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[1]));
                        }
                    }
                }
                if (msg[r]) {
                    for (int j = 0; j < 3; ++j) { in3[j] = control(in3[j], message(LOOP_CTRL_Q + j), *p.loop, LOOP_CTRL_Q + j); }
                }
                if (is_swa && msg[r]) {
                    for (int j = 0; j < 3; ++j) { in3[j] = build_norm(in3[j], L[r].attn_norm, nullptr, LLM_NORM_RMS, il); }
                } else if (is_swa) {
                    in3[0] = build_norm(in3[0], L[r].attn_norm, nullptr, LLM_NORM_RMS, il);
                    in3[1] = in3[2] = in3[0];
                } else {
                    in3[0] = build_norm(in3[0], L[r].attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
                    in3[1] = build_norm(in3[1], L[r].attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
                    in3[2] = build_norm(in3[2], L[r].attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
                }
                for (int j = 0; j < 3; ++j) { ins[j][r] = in3[j]; }
                ds_pin(ds_r[r].b);
            }
            const std::vector<ggml_tensor *> att = attn_ranges(il, L, ins, state, history, taus, zeros[hparams.n_head(il)]);

            // per range: the residual (a block start banks the input and restarts the stream), the FFN's depth mix, controller, norm and router
            std::vector<ggml_tensor *> ffn_inp(NR), fx(NR), lg(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                ggml_tensor * a = att[r];
                if (block_start) {
                    blocks[r].push_back(cur[r]);
                    ffn_inp[r] = a;
                } else {
                    ffn_inp[r] = ggml_add(ctx0, cur[r], a);
                }
                ggml_tensor * c = ggml_reshape_2d(ctx0, mix(blocks[r], ffn_inp[r], L[r].ffn_res_query), n_embd, nr);
                if (msg[r]) {
                    c = control(c, ggml_view_2d(ctx0, msg[r], n_embd, nr, msg[r]->nb[2], LOOP_CTRL_FFN*msg[r]->nb[1]), *p.loop, LOOP_CTRL_FFN);
                }
                fx[r] = build_norm(c, L[r].ffn_norm, nullptr, LLM_NORM_RMS, il);
                lg[r] = build_lora_mm(L[r].ffn_gate_inp, fx[r]);
                ds_pin(ds_r[r].b);
            }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = fx[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, fx[r], 1); }
            ds_pin(ds_r[xr].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, fx[r], nullptr }); }
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, layer.ffn_gate_inp, ds_r[xr].dev), nullptr, nullptr, layer.ffn_down_exps,
                    llama_dsplit_mirror_fork(model, layer.ffn_exp_probs_b, ds_r[xr].dev), hparams.n_expert, hparams.n_expert_used(il),
                    LLM_FFN_SITU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, il, logits, layer.ffn_gate_up_exps);
            std::vector<ggml_tensor *> mo(NR);
            for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            // the FFN's output conv, its window from range to range, and the residual
            std::vector<ggml_tensor *> out(NR);
            ggml_tensor * tail = nullptr;
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                out[r] = ggml_add(ctx0, ffn_inp[r], convolve(mo[r], L[r].ffn_post_conv, nullptr, r + 1 == NR ? state : nullptr, history, recr, 2*n_embd_k_gqa + n_embd, &tail));
                ds_pin(ds_r[r].b);
                ggml_build_forward_expand(gf, out[r]);
            }
            XR[v] = out;
        }
        if (!head) {   // a layer-major group: the values later groups read, the ranges joined, as carried rows; the state rows last (as below)
            ggml_backend_t bs = ds_backend(model.dev_layer(plan[(size_t) (hi - 1)].slot));
            for (const auto & kv : XR) {
                const int k = kv.first;
                if (!(k >= lo && k < hi)) { continue; }
                bool later = false;
                for (int r : readers[k]) { if (r >= hi && !(k == hi - 1 && r == hi)) { later = true; } }
                if (later) { lm_carry_output_fork(*this, inkling2_x_name(k), row_b, ds_join(kv.second, 1, bs)); }
            }
            ggml_tensor * st = ds_join(XR.at(hi - 1), 1, bs);
            ggml_set_output(st);
            cb(st, "lm_state_out", -1);
            res->t_embd = st;
            ggml_build_forward_expand(gf, st);
            return;
        }
        // the ranges back together for the head, on the output card
        ggml_backend_t bo = ds_backend(model.dev_output());
        std::vector<ggml_tensor *> hb;
        for (int k : head_blocks) { hb.push_back(ds_join(xr_of(k), 1, bo)); }
        build_output(ds_join(xr_of(head_in), 1, bo), hb);
        return;
    }

    for (int v = lo; v < hi && v < V; ++v) {
        const auto & p = plan[(size_t) v];
        ggml_tensor * cur = get_x(p.in);
        std::vector<ggml_tensor *> blocks;
        for (int k : p.blocks) { blocks.push_back(get_x(k)); }
        ggml_tensor * messages = nullptr;
        if (p.bank_out != -2) {
            std::vector<ggml_tensor *> bank;
            for (int k : p.bank) { bank.push_back(get_x(k)); }
            messages = mix(bank, get_x(p.bank_out), p.loop->msg_query);
        }
        // DSpark target features: the partial block at the layer input, by visit
        res->t_layer_inp[v] = cur;
        X[v] = build_layer(p.slot, p.phys, cur, blocks, messages, messages ? p.loop : nullptr);
    }

    if (!head) {
        // a group before the head: every value computed here that a later group reads goes out as carried rows (the next group's first visit reads
        // X_(hi-1) as its state rows), then the state rows
        for (const auto & kv : X) {
            const int k = kv.first;
            if (!((k >= lo && k < hi) || (k == -1 && lo == 0))) { continue; }
            bool later = false;
            for (int r : readers[k]) { if (r >= hi && !(k == hi - 1 && r == hi)) { later = true; } }
            if (later) { lm_carry_output_fork(*this, inkling2_x_name(k), row_b, kv.second); }
        }
        ggml_tensor * st = X.at(hi - 1);
        ggml_set_output(st);
        cb(st, "lm_state_out", -1);
        res->t_embd = st;
        ggml_build_forward_expand(gf, st);
        return;
    }

    std::vector<ggml_tensor *> blocks;
    for (int k : head_blocks) { blocks.push_back(get_x(k)); }
    build_output(get_x(head_in), blocks);
}

// attn_core over the token ranges of a dense split: every range on its card with its copies of the weights (L), the conv windows from range to range (the last
// range stores them), the attention over the whole cache (llama_ds_attn_rel_fork). in[q, k, v][range]; zeros: the zero sinks of this head count, made here once
std::vector<ggml_tensor *> llama_model_inkling2::graph::attn_ranges(int il, const std::vector<llama_layer> & L, const std::vector<ggml_tensor *> (& in)[3], ggml_tensor * state,
        ggml_tensor * history, const std::vector<ggml_tensor *> & taus, std::vector<ggml_tensor *> & zeros) {
    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;
    const size_t  NR           = ds_r.size();
    std::vector<ggml_tensor *> q(NR), k(NR), v(NR), table(NR);
    ggml_tensor * tail_k = nullptr, * tail_v = nullptr, * tail_o = nullptr;
    const bool made = !zeros.empty();
    for (size_t r = 0; r < NR; ++r) {
        ds_skip();
        const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
        ggml_tensor * store = r + 1 == NR ? state : nullptr;
        q[r] = build_lora_mm(L[r].wq, in[0][r]);
        k[r] = convolve(build_lora_mm(L[r].wk, in[1][r]), L[r].attn_k_conv, is_swa ? nullptr : build_lora_mm(L[r].attn_k_conv_proj, in[1][r]), store, history, recr, 0, &tail_k);
        v[r] = convolve(build_lora_mm(L[r].wv, in[2][r]), L[r].attn_v_conv, is_swa ? nullptr : build_lora_mm(L[r].attn_v_conv_proj, in[2][r]), store, history, recr, n_embd_k_gqa, &tail_v);
        ggml_tensor * rel = build_lora_mm(L[r].attn_rel, in[0][r]);
        q[r] = clip(ggml_reshape_3d(ctx0, q[r], n_embd_head, n_head,    nr), L[r].attn_q_clip, hparams.f_qk_clip);
        k[r] = clip(ggml_reshape_3d(ctx0, k[r], n_embd_head, n_head_kv, nr), nullptr,          hparams.f_qk_clip);
        v[r] = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, v[r], n_embd_head, n_head_kv, nr), hparams.f_norm_rms_eps);
        rel  = clip(ggml_reshape_3d(ctx0, rel, hparams.n_relative, n_head, nr), L[r].attn_rel_clip, hparams.f_relative_clip);
        if (!is_swa) {
            q[r] = ggml_mul(ctx0, q[r], taus[r]);
            rel  = ggml_mul(ctx0, rel,  taus[r]);
        }
        ggml_tensor * sinks = ggml_reshape_3d(ctx0, build_lora_mm(L[r].attn_sink_proj, in[0][r]), 1, n_head, nr);
        ggml_build_forward_expand(gf, rel);   // PAD, MUL_MAT and SUB consecutive, as in attn_core
        ggml_build_forward_expand(gf, sinks);
        table[r] = ggml_sub(ctx0, ggml_mul_mat(ctx0, ggml_pad(ctx0, L[r].attn_rel_bias, 0, 1, 0, 0), rel), sinks);
        ggml_build_forward_expand(gf, table[r]);
        if (!made) { zeros.push_back(ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f)); }
        ds_pin(ds_r[r].b);
    }
    std::vector<ggml_tensor *> att = llama_ds_attn_rel_fork(*this, inp, q, k, v, table, zeros, 1.0f/sqrtf(n_embd_head), il);
    for (size_t r = 0; r < NR; ++r) {
        ds_skip();
        att[r] = ggml_mul(ctx0, att[r], ggml_sigmoid(ctx0, build_lora_mm(L[r].wqkv_gate, in[0][r])));
        att[r] = convolve(build_lora_mm(L[r].wo, att[r]), L[r].attn_post_conv, nullptr, r + 1 == NR ? state : nullptr, history, recr, 2*n_embd_k_gqa, &tail_o);
        cb(att[r], "attn_out", il);
        ds_pin(ds_r[r].b);
    }
    return att;
}

// the attention block of cache slot il on its normed inputs (q, k, v): projections, the short convs (their history in the recurrent state), relative-position
// attention, gate, output projection and its conv, for all tokens of the pass (a dense split: attn_ranges)
ggml_tensor * llama_model_inkling2::graph::attn_core(int il, ggml_tensor * const inputs[3], ggml_tensor * state, ggml_tensor * history) {
    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;
    ggml_tensor * cur = nullptr;

    ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);
    ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,
            is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
    ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,
            is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
    ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);

    Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
    Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
    Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
    Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

    if (!is_swa) {
        Qcur = ggml_mul(ctx0, Qcur, tau);
        Rcur = ggml_mul(ctx0, Rcur, tau);
    }

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);
    cb(Rcur, "Rcur", il);

    ggml_tensor * rel_pos = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;


    ggml_tensor * sinks = ggml_reshape_3d(ctx0, build_lora_mm(layer.attn_sink_proj, inputs[0]), 1, n_head, n_tokens);

    // Rcur and the sinks first, so that the PAD, MUL_MAT and SUB below are consecutive and backends can fuse them (upstream #33726)
    ggml_build_forward_expand(gf, Rcur);
    ggml_build_forward_expand(gf, sinks);

    ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

    // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
    table = ggml_sub(ctx0, table, sinks);
    ggml_build_forward_expand(gf, table);

    // fork: the bias is gathered by distance inside build_attn, one block of queries at a time

    // one zero tensor per head count for the whole graph
    ggml_tensor *& zero = zero_sinks[n_head];
    if (!zero) {
        zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
    }
    sinks = zero;

    cur = build_attn(inp,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, table, rel_pos, sinks, 1.0f/sqrtf(n_embd_head), il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inputs[0])));
    cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
    cb(cur, "attn_out", il);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]);   // rows contiguous: rms_norm and mul read it in place
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        if (is_swa && mixed->ne[1] == 1) {
            // one query: the mix output is already [n_embd, n_tokens], no copy (upstream cf23f7b4b8)
            inputs[0] = inputs[1] = inputs[2] = ggml_reshape_2d(ctx0, mixed, n_embd, n_tokens);
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[1]));
            }
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    cur = attn_core(il, inputs, state, history);

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    ggml_build_forward_expand(gf, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    // the walk (build_walk): visit il is layer il, its input the visit before, a block starts at every attn_res.block_size-th layer
    std::vector<visit_plan> plan((size_t) n_layer);
    std::vector<int> blocks;
    for (int il = 0; il < n_layer; ++il) {
        auto & p = plan[(size_t) il];
        p.slot = il; p.phys = il; p.in = il - 1; p.blocks = blocks;
        if (il % hparams.attn_res_block_size == 0) { blocks.push_back(il - 1); }
    }
    build_walk(plan, blocks, n_layer - 1);
}
