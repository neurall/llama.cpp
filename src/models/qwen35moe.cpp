#include "../llama-liveopt-fork.h"
#include "models.h"
#include "../llama-dsplit-fork.h"
#include "llama-memory-recurrent.h"
#include "lm-half-fork.h"   // fork: layer-major FFN half
#include "llama-fork.h"   // llama_moe_get_opt
bool llama_lm_split_fork();   // fork: --moe lm-split (llama-graph.cpp)

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)

// fork (llama-graph.cpp), declared here so that no shared header changes: the index in ds_r of the expert card's range (where it sits in token order
// is ds_plan's choice: the first)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);

void llama_model_qwen35moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_122B_A10B; break;
        case 60: type = LLM_TYPE_397B_A17B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (ml.load_mtp && nf.trunk != 0 && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // MTP block looks like a full-attention Qwen3.5 decoder block with MoE FFN.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, mtp_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, mtp_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, mtp_flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, mtp_flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab_out }, mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

llama_memory_i * llama_model_qwen35moe::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    // the dense MTP head uses a plain attention KV cache instead of the hybrid memory
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        memory_layers layers;
        layers.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };

        return create_memory_attn(params, cparams, layers);
    }

    return llama_model_base::create_memory(params, cparams);
}

std::unique_ptr<llm_graph_context> llama_model_qwen35moe::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35moe::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // fork (layer-major prompt, lm-half-fork.h, as ergo.cpp): the layers [lm_lo, lm_hi) of a group; with the FFN halves each layer's attention (lm_phase 1,
    // chunk by chunk with the memory) and its FFN (lm_phase 2, over a super-chunk, no memory); the head alone last
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int lm_phase = llama_lm_phase_fork();
    const bool lm_win = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    // the FFN half of layer il on the residual after its attention: post norm, the MoE FFN, the residual, the control vector
    auto ffn_half = [&](ggml_tensor * ffn_residual, int il) {
        ggml_tensor * pn = build_norm(ffn_residual, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(pn, "attn_post_norm", il);
        ggml_tensor * c = build_layer_ffn(pn, il);
        cb(c, "ffn_out", il);
        c = ggml_add(ctx0, c, ffn_residual);
        cb(c, "post_moe", il);
        c = build_cvec(c, il);
        cb(c, "l_out", il);
        return c;
    };
    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split (as ergo.cpp): the layer's FFN half over the cards, each card a token range of the super-chunk with its copies of the dense weights
        // (post-attention norm, router, shared expert and its gate), the routed experts for all tokens on the layer's home card (the walk holds the layer there)
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * h = lm_rows_input_fork(*this, n_embd);
            const size_t NR = ds_r.size();
            size_t home = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { home = r; } }
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            std::vector<ggml_tensor *> resid(NR), pn(NR), x(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                resid[r] = ggml_cont(ctx0, ds_rows(h, r));
                pn[r]    = build_norm(resid[r], L[r].attn_post_norm, nullptr, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }
            if (model.layers[il].ffn_gate_inp != nullptr) {
                std::vector<ggml_tensor *> lg(NR);
                for (size_t r = 0; r < NR; ++r) { ds_skip(); lg[r] = build_lora_mm(L[r].ffn_gate_inp, pn[r]); ds_pin(ds_r[r].b); }
                ds_skip();
                ggml_tensor * logits = lg[0], * call = pn[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, pn[r], 1); }
                ds_pin(ds_r[home].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, pn[r], nullptr }); }
                build_moe_ffn(call, llama_dsplit_mirror_fork(model, model.layers[il].ffn_gate_inp, ds_r[home].dev),
                        model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr,
                        n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                        logits, model.layers[il].ffn_gate_up_exps);
                std::vector<ggml_tensor *> mo(NR);
                for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                moe_ranges.clear();
                ds_skip();
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * f = mo[r];
                    if (L[r].ffn_up_shexp != nullptr) {
                        ggml_tensor * sh = build_ffn(pn[r], L[r].ffn_up_shexp, NULL, L[r].ffn_gate_shexp, NULL,
                                L[r].ffn_down_shexp, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                        sh = ggml_mul(ctx0, sh, ggml_sigmoid(ctx0, build_lora_mm(L[r].ffn_gate_inp_shexp, pn[r])));
                        f = ggml_add(ctx0, f, sh);
                    }
                    x[r] = build_cvec(ggml_add(ctx0, f, resid[r]), il);
                    ds_pin(ds_r[r].b);
                }
            } else {
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * f = build_ffn(pn[r], L[r].ffn_up, NULL, L[r].ffn_gate, NULL, L[r].ffn_down, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                    x[r] = build_cvec(ggml_add(ctx0, f, resid[r]), il);
                    ds_pin(ds_r[r].b);
                }
            }
            ggml_tensor * out = ds_join(x, 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, n_embd, [&](ggml_tensor * x, int64_t nt) { GGML_UNUSED(nt); return ffn_half(x, il); });
        return;
    }

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    // a head-only group reads no memory and no positions (an unread input asserts in set_input)
    auto * inp = lm_lo < lm_hi ? build_inp_mem_hybrid() : nullptr;

    ggml_tensor * inp_pos     = lm_lo < lm_hi ? build_inp_pos() : nullptr;
    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;

    // ---- fork: dense split (token ranges, one per card, any number of cards; the shared kit in llama-graph.cpp) ---------------------------------------------------------------
    // Every card computes its token range of every layer: norms, the linear-attention block (conv window and recurrent state handed from range to range, the
    // last range writes both to the memory), the full-attention projections and attention over the KV cache (ds_attn_kv), the shared expert and the router
    // logits; the experts are shared by id range (build_moe_ffn range mode). Qwen3.5 differences from Qwen3-Next: separate beta / alpha projections, the
    // key heads are repeated by tiling (head h reads key head h mod n_k, not interleaved), multi-section rope (ds_pos). One sequence per batch, no rolling
    // recurrent-state snapshots (n_rs_seq == 0); otherwise one card.
    // rollback snapshots for a draft run in ranges in the replay layout (cparams.rs_replay, as Qwen4) for a pass that commits all its tokens: more tokens
    // than a rollback can take back (rs_replay_keep in delta-net-base.cpp); a short verify pass keeps its inputs pending and runs on one card
    const bool ds_rep = cparams.rs_replay;
    bool ds_ok = !lm_win && !cparams.embeddings_nextn_masked && cparams.flash_attn && ubatch.n_seqs == 1 &&
                 (cparams.n_rs_seq == 0 || (ds_rep && (int64_t) ubatch.n_seq_tokens > (int64_t) cparams.n_rs_seq + 1));
    for (int il = 0; il < n_layer && ds_ok; ++il) { ds_ok = !hparams.is_recr(il) || model.layers[il].wqkv != nullptr; }
    if (ds_ok && ds_plan(16)) {
        const size_t NR = ds_r.size();
        std::vector<ggml_tensor *> x(NR), cr(NR);
        {
            auto sl = ds_slice(inpL);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, sl[r]); ds_pin(ds_r[r].b); }
        }
        const auto pos_r = ds_pos(inp_pos);
        for (int il = 0; il < n_layer; ++il) {
            if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {   // a draft reads this layer's input (as muse-glimmer.cpp)
                res->t_layer_inp[il] = ds_join(x, 1, ds_backend(model.dev_layer(il)));
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            for (size_t r = 0; r < NR; ++r) { ds_skip(); cr[r] = build_norm(x[r], L[r].attn_norm, nullptr, LLM_NORM_RMS, il); ds_pin(ds_r[r].b); }

            if (hparams.is_recr(il)) {
                auto * inp_rs = inp->get_recr();
                const auto * mctx_cur = inp_rs->mctx;
                const auto   kv_head  = mctx_cur->get_head();
                const int64_t d_inner     = hparams.ssm_d_inner;
                const int64_t head_k_dim  = hparams.ssm_d_state;
                const int64_t num_k_heads = hparams.ssm_n_group;
                const int64_t num_v_heads = hparams.ssm_dt_rank;
                const int64_t head_v_dim  = d_inner / num_v_heads;
                ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
                ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);
                const int64_t k_conv   = model.layers[il].ssm_conv1d->ne[0];
                const int64_t channels = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;
                ds_skip();
                // replay layout: a conv row is [window | pending] with the channels first; the first range starts from the window behind the kept
                // pending tokens (rep_cols_r), time first as the ranges read it, and the last range commits its last k-1 columns as the window
                ggml_tensor * conv_mem = nullptr;
                if (ds_rep) {
                    const int64_t n_hist = k_conv - 1 + (int64_t) cparams.n_rs_seq + 1;
                    ggml_tensor * rows = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], 1);
                    GGML_ASSERT(rows->ne[0] == channels * n_hist && inp_rs->rep_cols_r && inp_rs->rep_cols_r->ne[0] == k_conv - 1);
                    ggml_tensor * hist = ggml_reshape_3d(ctx0, rows, channels, n_hist, 1);
                    conv_mem = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, hist, inp_rs->rep_cols_r), channels, k_conv - 1))),
                                               k_conv - 1, channels, 1);
                } else {
                    conv_mem = ggml_reshape_3d(ctx0, build_rs(inp_rs, conv_states_all, hparams.n_embd_r(), 1), k_conv - 1, channels, 1);
                }
                ggml_tensor * state    = ggml_reshape_4d(ctx0, build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), 1), head_v_dim, head_v_dim, num_v_heads, 1);
                // replay layout: the pending inputs the rollback kept (k, v, gates then betas), read as copies like build_recurrent_attn_replay
                ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr;
                if (ds_rep) {
                    const int64_t n_pend = (int64_t) cparams.n_rs_seq + 1;
                    const auto pend = [&](ggml_tensor * rows, int64_t a, int64_t h, int64_t n) {
                        return ggml_reshape_4d(ctx0, build_rs(inp_rs, rows, rows->ne[0], 1, nullptr, true), a, h, n, 1);
                    };
                    pk  = pend(mctx_cur->get_spk_l(il),  head_k_dim, num_k_heads, n_pend);
                    pv  = pend(mctx_cur->get_spv_l(il),  head_v_dim, num_v_heads, n_pend);
                    pgb = pend(mctx_cur->get_spgb_l(il), 1,          num_v_heads, 2 * n_pend);
                }
                ds_skip();   // the memory reads run where the memory is
                ggml_tensor * tail = nullptr;
                for (size_t r = 0; r < NR; ++r) {
                    const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                    const bool last = r + 1 == NR;
                    const llama_layer & Lr = L[r];
                    ds_skip();
                    ggml_tensor * qkv_mixed = ggml_reshape_3d(ctx0, build_lora_mm(Lr.wqkv, cr[r]), channels, nr, 1);
                    ggml_tensor * z         = build_lora_mm(Lr.wqkv_gate, cr[r]);
                    ggml_tensor * beta  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, build_lora_mm(Lr.ssm_beta, cr[r])), 1, num_v_heads, nr, 1);
                    ggml_tensor * alpha = ggml_reshape_3d(ctx0, build_lora_mm(Lr.ssm_alpha, cr[r]), num_v_heads, nr, 1);
                    ggml_tensor * gate  = ggml_reshape_4d(ctx0, ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, Lr.ssm_dt)), Lr.ssm_a), 1, num_v_heads, nr, 1);
                    // conv over [the previous k-1 inputs | this range]: the memory for the first range, the previous range's tail for the others
                    ggml_tensor * conv_in = ggml_concat(ctx0, tail ? tail : conv_mem, ggml_transpose(ctx0, qkv_mixed), 0);   // [k-1 + nr, channels, 1]
                    ggml_tensor * win = llama_ds_conv_tail_fork(ctx0, qkv_mixed, conv_in, k_conv - 1);
                    ggml_tensor * conv_store = nullptr;
                    if (last && ds_rep) {   // [channels, k-1] at the row start: the window; the pending part stays (nothing kept after a long pass)
                        conv_store = ggml_cpy(ctx0, ggml_transpose(ctx0, win), ggml_view_2d(ctx0, conv_states_all, channels, k_conv - 1, ggml_row_size(conv_states_all->type, channels),
                                (size_t) kv_head * conv_states_all->nb[1]));
                    } else if (last) {
                        const size_t row = ggml_row_size(conv_states_all->type, (k_conv - 1) * channels);
                        conv_store = ggml_cpy(ctx0, win, ggml_view_2d(ctx0, conv_states_all, (k_conv - 1) * channels, 1, conv_states_all->nb[1], kv_head * row));
                    } else {
                        tail = win;
                    }
                    if (conv_store && !llama_ds_conv_apart_fork()) { ggml_build_forward_expand(gf, conv_store); conv_store = nullptr; }
                    ggml_tensor * conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_in, Lr.ssm_conv1d));
                    const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
                    const size_t  nb1     = ggml_row_size(conv->type, qkv_dim);
                    ggml_tensor * qc = ggml_view_4d(ctx0, conv, head_k_dim, num_k_heads, nr, 1, ggml_row_size(conv->type, head_k_dim), nb1, nb1 * nr, 0);
                    ggml_tensor * kc = ggml_view_4d(ctx0, conv, head_k_dim, num_k_heads, nr, 1, ggml_row_size(conv->type, head_k_dim), nb1, nb1 * nr,
                                                    head_k_dim * num_k_heads * ggml_element_size(conv));
                    ggml_tensor * vc = ggml_view_4d(ctx0, conv, head_v_dim, num_v_heads, nr, 1, ggml_row_size(conv->type, head_v_dim), nb1, nb1 * nr,
                                                    ggml_row_size(conv->type, 2 * head_k_dim * num_k_heads));
                    qc = build_gdn_l2_norm(ctx0, qc, hparams.f_norm_rms_eps);
                    kc = build_gdn_l2_norm(ctx0, kc, hparams.f_norm_rms_eps);
                    // the op reads the keys by key head, as on the one-card path: repeated, its slow kernel ran (83 ms more a pass of 4096 tokens, Qwen3.8 27B, 2026-12-26).
                    // --moe split-key-repeat=1: repeated, as before
                    if (num_k_heads != num_v_heads && !ds_rep && llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-key-repeat"); return e && atoi(e) != 0; })) {
                        qc = ggml_repeat_4d(ctx0, qc, head_k_dim, num_v_heads, nr, 1);
                        kc = ggml_repeat_4d(ctx0, kc, head_k_dim, num_v_heads, nr, 1);
                    }
                    std::pair<ggml_tensor *, ggml_tensor *> os;
                    if (!(ds_rep && r == 0 && !inp_rs->rs_plain)) {   // nothing pending: the fast kernel
                        os = build_delta_net(qc, kc, vc, gate, beta, state);
                    } else {   // the first range replays the kept tokens first, as the one-card op does (keep off: all tokens commit)
                        ggml_tensor * res = ggml_gated_delta_net_ext(ctx0, qc, kc, vc, gate, beta, state, pk, pv, pgb, inp_rs->rep_n, false);
                        os.first  = ggml_view_4d(ctx0, res, head_v_dim, num_v_heads, nr, 1, ggml_row_size(res->type, head_v_dim),
                                                 ggml_row_size(res->type, head_v_dim * num_v_heads), ggml_row_size(res->type, head_v_dim * num_v_heads * nr), 0);
                        os.second = ggml_view_4d(ctx0, res, head_v_dim, head_v_dim, num_v_heads, 1, ggml_row_size(res->type, head_v_dim),
                                                 ggml_row_size(res->type, head_v_dim * head_v_dim), ggml_row_size(res->type, head_v_dim * head_v_dim * num_v_heads),
                                                 ggml_row_size(res->type, head_v_dim * num_v_heads * nr));
                    }
                    ggml_tensor * new_state = ggml_cont(ctx0, os.second);
                    if (last) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), 1, ssm_states_all->nb[1],
                                kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
                        if (conv_store) { ggml_build_forward_expand(gf, conv_store); }   // behind the first range's read of the window it overwrites
                    } else {
                        state = new_state;   // the next range continues from here
                    }
                    ggml_tensor * o = build_norm_gated(ggml_cont(ctx0, os.first), Lr.ssm_norm, ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, nr, 1), il);
                    cr[r] = ggml_reshape_2d(ctx0, build_lora_mm(Lr.ssm_out, ggml_reshape_3d(ctx0, o, head_v_dim * num_v_heads, nr, 1)), n_embd, nr);
                    ds_pin(ds_r[r].b);
                }
            } else {
                const int64_t n_embd_head = hparams.n_embd_head_v();
                std::vector<ggml_tensor *> q(NR), k(NR), v(NR), g(NR);
                for (size_t r = 0; r < NR; ++r) {
                    const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                    ds_skip();
                    auto [Qf, Kc, Vc] = build_qkv(L[r], cr[r], n_embd_head * 2, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
                    Qf = ggml_reshape_4d(ctx0, Qf, n_embd_head * 2, n_head, nr, 1);
                    ggml_tensor * Qc = ggml_view_4d(ctx0, Qf, n_embd_head, n_head, nr, 1, Qf->nb[1], Qf->nb[2], Qf->nb[3], 0);
                    g[r] = ggml_view_4d(ctx0, Qf, n_embd_head, n_head, nr, 1, Qf->nb[1], Qf->nb[2], Qf->nb[3], n_embd_head * ggml_element_size(Qf));
                    Kc = build_norm(ggml_reshape_3d(ctx0, Kc, n_embd_head, n_head_kv, nr), L[r].attn_k_norm, nullptr, LLM_NORM_RMS, il);
                    v[r] = ggml_reshape_3d(ctx0, Vc, n_embd_head, n_head_kv, nr);
                    Qc = build_norm(Qc, L[r].attn_q_norm, nullptr, LLM_NORM_RMS, il);
                    q[r] = build_rope(Qc, pos_r[r], il);
                    k[r] = build_rope(Kc, pos_r[r], il);
                    ds_pin(ds_r[r].b);
                }
                const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
                auto att = ds_attn_kv(inp->get_attn(), q, k, v, {}, kq_scale, il);
                for (size_t r = 0; r < NR; ++r) {
                    const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                    ds_skip();
                    ggml_tensor * gt = ggml_sigmoid(ctx0, ggml_cont_2d(ctx0, g[r], n_embd_head * n_head, nr));
                    cr[r] = build_lora_mm(L[r].wo, ggml_mul(ctx0, att[r], gt));
                    ds_pin(ds_r[r].b);
                }
            }

            std::vector<ggml_tensor *> resid(NR), pn(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                resid[r] = ggml_add(ctx0, cr[r], x[r]);
                pn[r]    = build_norm(resid[r], L[r].attn_post_norm, nullptr, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }
            if (model.layers[il].ffn_gate_inp != nullptr) {
                std::vector<ggml_tensor *> lg(NR);
                for (size_t r = 0; r < NR; ++r) { ds_skip(); lg[r] = build_lora_mm(L[r].ffn_gate_inp, pn[r]); ds_pin(ds_r[r].b); }
                ds_skip();
                ggml_tensor * logits = lg[0], * call = pn[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, pn[r], 1); }
                ds_pin(ds_r[llama_ds_xr_fork(ds_r)].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, pn[r], nullptr }); }
                build_moe_ffn(call, llama_dsplit_mirror_fork(model, model.layers[il].ffn_gate_inp, ds_r[llama_ds_xr_fork(ds_r)].dev),
                        model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr,
                        n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                        logits, model.layers[il].ffn_gate_up_exps);
                std::vector<ggml_tensor *> mo(NR);
                for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                moe_ranges.clear();
                ds_skip();
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * f = mo[r];
                    if (L[r].ffn_up_shexp != nullptr) {
                        ggml_tensor * sh = build_ffn(pn[r], L[r].ffn_up_shexp, NULL, L[r].ffn_gate_shexp, NULL,
                                L[r].ffn_down_shexp, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                        sh = ggml_mul(ctx0, sh, ggml_sigmoid(ctx0, build_lora_mm(L[r].ffn_gate_inp_shexp, pn[r])));
                        f = ggml_add(ctx0, f, sh);
                    }
                    x[r] = build_cvec(ggml_add(ctx0, f, resid[r]), il);
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, x[r]);
                }
            } else {
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * f = build_ffn(pn[r], L[r].ffn_up, NULL, L[r].ffn_gate, NULL, L[r].ffn_down, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                    x[r] = build_cvec(ggml_add(ctx0, f, resid[r]), il);
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, x[r]);
                }
            }
        }
        inpL = ds_join(x, 1, ds_backend(model.dev_output()));
        // the output rows are taken here (the layer loop below, which crops at its last layer, does not run with the split): without this nothing read out_ids, the scheduler
        // never allocated that input and set_input asserted (Qwen3.6, 4.7 GiB squeeze, 2026-10-18), and the logits would have been those of the first rows, not the output rows
        if (crop_before_nextn(inp_out_ids)) {
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
    }

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = lm_lo; il < lm_hi && ds_r.empty(); ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        const bool crop_last = il == n_layer - 1 && !lm_win && crop_before_nextn(inp_out_ids);   // fork: a layer-major head group crops below

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            if (crop_last) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, crop_last ? inp_out_ids : nullptr, il);
        }

        if (crop_last) {
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk
            inpL = cur;
            continue;
        }

        // post norm, MoE FFN, residual (the tensor before the post norm), control vector
        inpL = ffn_half(cur, il);
    }
    if (lm_hi < n_layer || lm_phase == 1) {   // fork (layer-major): a group before the head: the residual stream is its output, no norm and head
        ggml_set_output(inpL);
        cb(inpL, "lm_state_out", -1);
        res->t_embd = inpL;
        ggml_build_forward_expand(gf, inpL);
        return;
    }
    cur = inpL;
    if (lm_win && inp_out_ids) {   // fork (layer-major): the head group crops what the last layer would have
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    // post-norm hidden state feeds both the LM head and the MTP seed below
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (!lm_win && crop_after_nextn(inp_out_ids)) {   // fork: a layer-major head group cropped above
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35moe::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35moe::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    cb(normalized, "gated_norm", layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);
    cb(gated_silu, "gated_silu", layer);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        ggml_tensor *             inp_out_ids,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // fork: a dense layer (Qwen3.5 without experts, whose two-card split this graph builds)
    if (model.layers[il].ffn_gate_inp == nullptr) {
        return build_ffn(cur, model.layers[il].ffn_up, NULL, model.layers[il].ffn_gate, NULL, model.layers[il].ffn_down, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // Add shared experts if present - following Qwen3Next reference implementation
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // Apply shared expert gating as in the reference implementation
        // The shared expert has its own gate that is sigmoided
        // Note: ffn_gate_inp_shexp is the shared expert gate (outputs 1 value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        // Apply sigmoid to the gate
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);


        // Apply the gate to the shared expert output
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 MoE
llama_model_qwen35moe::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35MOE MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35MOE MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj    && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm      && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm      && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.ffn_gate_inp     && "MTP block missing ffn_gate_inp");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    // MoE FFN — routed experts plus gated shared expert (mirrors qwen35moe).
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps);
    cb(moe_out, "mtp_ffn_moe_out", il);

    if (layer.ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                layer.ffn_up_shexp,   nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "mtp_ffn_shexp", il);

        ggml_tensor * shared_gate = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "mtp_shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "mtp_ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
    } else {
        cur = moe_out;
    }
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35MOE MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn= cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "QWEN35MOE MTP: missing LM head (nextn.shared_head_head or model.output)");
    if (model.d2t) {
        GGML_ASSERT(head_w->ne[1] == model.d2t->ne[0] && "QWEN MTP: selected LM head output dimension must match d2t draft vocabulary size");
    }
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

        ggml_tensor * logits = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_full, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_full, n_outputs);
        cb(cur, "result_output_d2t", -1);
    }

    res->t_logits = cur;
}
