#include "models.h"
#include "models-fork.h"
#include "../llama-dsplit-fork.h"
#include <algorithm>
#include "lm-half-fork.h"   // fork: layer-major FFN half

// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as mimo2.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);

void llama_model_ergo::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm);

    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    if (hparams.n_layer_dense_lead > hparams.n_layer()) {
        throw std::runtime_error("ergo: leading_dense_block_count exceeds the layer count");
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);

    // full attention layers are NoPE
    hparams.rope_pattern = hparams.is_swa_impl;
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

void llama_model_ergo::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    const int64_t n_ff_shexp = hparams.n_ff_shexp;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm        = create_tensor(tn(LLM_TENSOR_ATTN_NORM,        "weight", i), {n_embd}, 0);
        layer.attn_post_norm   = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM,   "weight", i), {n_embd}, 0);
        layer.attn_resid_scale = create_tensor(tn(LLM_TENSOR_ATTN_RESID_SCALE, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);
        layer.ffn_post_norm   = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,   "weight", i), {n_embd}, 0);
        layer.ffn_resid_scale = create_tensor(tn(LLM_TENSOR_FFN_RESID_SCALE, "weight", i), {n_embd}, 0);

        if ((uint32_t) i < hparams.n_layer_dense_lead) {
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        } else {
            const int64_t n_ff_exp = hparams.n_ff_exp(i);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);

            layer.ffn_up_exps       = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,       "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,     "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            layer.ffn_post_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_EXP_NORM, "weight", i), {n_embd, n_expert}, 0);

            layer.ffn_up_shexp        = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,        "weight", i), {n_embd, n_ff_shexp}, 0);
            layer.ffn_down_shexp      = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,      "weight", i), {n_ff_shexp, n_embd}, 0);
            layer.ffn_post_shexp_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_SHEXP_NORM, "weight", i), {n_embd}, 0);
        }
    }
}

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
bool llama_lm_split_fork();                                    // fork: --moe lm-split (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)

std::unique_ptr<llm_graph_context> llama_model_ergo::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_ergo::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // the FFN half of layer il on the residual after its attention (ffn_inp): l_out
    auto ffn = [&](ggml_tensor * ffn_inp, int il) {
        const auto & layer = model.layers[il];
        ggml_tensor * c = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(c, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            c = build_ffn(c,
                    layer.ffn_up,   NULL, NULL,
                    NULL,           NULL, NULL,
                    layer.ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
            cb(c, "ffn_out", il);
        } else {
            ggml_tensor * moe_out = build_moe_ffn(c,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    nullptr,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_RELU_SQR,
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    nullptr, nullptr, nullptr,
                    layer.ffn_post_exp_norm, hparams.f_norm_rms_eps);
            cb(moe_out, "ffn_moe_out", il);

            ggml_tensor * shexp_out = build_ffn(c,
                    layer.ffn_up_shexp,   NULL, NULL,
                    NULL,                 NULL, NULL,
                    layer.ffn_down_shexp, NULL, NULL,
                    NULL,
                    LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
            shexp_out = build_norm(shexp_out, layer.ffn_post_shexp_norm, NULL, LLM_NORM_RMS, il);
            cb(shexp_out, "ffn_shexp_out", il);

            c = ggml_add(ctx0, moe_out, shexp_out);
            cb(c, "ffn_out", il);
        }

        c = build_norm(c, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(c, "ffn_post_norm", il);

        c = ggml_add(ctx0, c, ggml_mul(ctx0, ffn_inp, layer.ffn_resid_scale));

        c = build_cvec(c, il);
        cb(c, "l_out", il);
        return c;
    };

    // fork (dense split): the FFN half of layer il over the token ranges ds_r (ds_plan), each range's rows ffn_inp[r] on its card with that card's copies of the
    // dense weights; the routed experts run for all tokens on range xr's card (the full split: the expert card; the layer-major split: the layer's home card, where
    // the walk holds the layer). One code for both paths (user 2026-12-05: the layer-major dense split variant). Returns each range's l_out rows.
    auto ds_ffn = [&](const std::vector<ggml_tensor *> & ffn_inp, int il, size_t xr) {
        const size_t NR = ds_r.size();
        std::vector<llama_layer> L;
        for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
        std::vector<ggml_tensor *> pn(NR), f(NR), x(NR);
        for (size_t r = 0; r < NR; ++r) { ds_skip(); pn[r] = build_norm(ffn_inp[r], L[r].ffn_norm, NULL, LLM_NORM_RMS, il); ds_pin(ds_r[r].b); }
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                f[r] = build_ffn(pn[r], L[r].ffn_up, NULL, NULL, NULL, NULL, NULL, L[r].ffn_down, NULL, NULL, NULL, LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
                ds_pin(ds_r[r].b);
            }
        } else {
            // router logits per range on its card; the selection runs on the expert card's range for all tokens (the logits cross, not the hidden state)
            std::vector<ggml_tensor *> lg(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); lg[r] = build_lora_mm(L[r].ffn_gate_inp, pn[r]); ds_pin(ds_r[r].b); }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = pn[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, pn[r], 1); }
            ds_pin(ds_r[xr].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, pn[r], nullptr }); }
            const auto & ml = model.layers[il];
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, ml.ffn_gate_inp, ds_r[xr].dev), ml.ffn_up_exps, nullptr, ml.ffn_down_exps,
                    llama_dsplit_mirror_fork(model, ml.ffn_exp_probs_b, ds_r[xr].dev), n_expert, n_expert_used, LLM_FFN_RELU_SQR,
                    hparams.expert_weights_norm, hparams.expert_weights_scale, (llama_expert_gating_func_type) hparams.expert_gating_func, il,
                    logits, nullptr, nullptr, llama_dsplit_mirror_fork(model, ml.ffn_post_exp_norm, ds_r[xr].dev), hparams.f_norm_rms_eps);
            for (size_t r = 0; r < NR; ++r) { f[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * sh = build_ffn(pn[r], L[r].ffn_up_shexp, NULL, NULL, NULL, NULL, NULL, L[r].ffn_down_shexp, NULL, NULL, NULL,
                        LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
                f[r] = ggml_add(ctx0, f[r], build_norm(sh, L[r].ffn_post_shexp_norm, NULL, LLM_NORM_RMS, il));
                ds_pin(ds_r[r].b);
            }
        }
        for (size_t r = 0; r < NR; ++r) {
            ds_skip();
            ggml_tensor * c = build_norm(f[r], L[r].ffn_post_norm, NULL, LLM_NORM_RMS, il);
            x[r] = build_cvec(ggml_add(ctx0, c, ggml_mul(ctx0, ffn_inp[r], L[r].ffn_resid_scale)), il);
            ds_pin(ds_r[r].b);
            ggml_build_forward_expand(gf, x[r]);
        }
        return x;
    };

    // fork (layer-major prompt, lm-half-fork.h, as MiMo): the layers [lm_lo, lm_hi) of a group; with the FFN halves each layer's attention (lm_phase 1,
    // chunk by chunk with the memory) and its FFN (lm_phase 2, over a super-chunk, no memory); the head alone last. A later group's input is the residual
    // stream through the embd rows
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int lm_phase = llama_lm_phase_fork();
    const bool lm_win = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split=1 (research, user 2026-12-05): the layer's FFN half over both cards: each card a token range of the super-chunk (its dense weights'
        // copies), the routed experts on the layer's home card for all tokens (the walk holds the layer there: no second upload). No sub-chunks here: the
        // ranges split the super-chunk instead
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * h = lm_rows_input_fork(*this, n_embd);
            const size_t NR = ds_r.size();
            size_t home = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { home = r; } }
            std::vector<ggml_tensor *> xin(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); xin[r] = ggml_cont(ctx0, ds_rows(h, r)); ds_pin(ds_r[r].b); }
            ggml_tensor * out = ds_join(ds_ffn(xin, il, home), 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, n_embd, [&](ggml_tensor * x, int64_t nt) {
            GGML_UNUSED(nt);
            return ffn(x, il);
        });
        return;
    }

    inpL = build_inp_embd(model.tok_embd);

    // a head-only group reads no positions and no attention inputs (an unread input asserts in set_input)
    ggml_tensor * inp_pos = lm_lo < lm_hi ? build_inp_pos() : nullptr;

    auto * inp_attn = lm_lo < lm_hi ? build_attn_inp_kv_iswa() : nullptr;

    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    // ---- fork: dense split (token ranges, one per card; the shared kit in llama-graph.cpp, as mimo2.cpp) -----------------------------------------------------
    // Every card computes its token range of every layer with its own copy of the dense weights (norms, q/k/v/o, the residual scales, the leading dense FFNs,
    // the shared expert, the router); the attention writes each range's K / V and attends over the whole cache (ds_attn_kv); the routed experts are shared by
    // id range (build_moe_ffn in range mode, the per-expert post norm included). Not with a DFlash / DSpark draft (it reads layer inputs) or a layer-major window.
    bool ds_done = false;
    {
        const bool ds_ok = cparams.flash_attn && !lm_win &&
                std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
        if (ds_ok && ds_plan(64)) {
            const size_t NR = ds_r.size();
            std::vector<ggml_tensor *> x(NR), q(NR), k(NR), v(NR), ffn_inp(NR);
            const auto pos_r = ds_pos(inp_pos);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, ds_rows(inpL, r)); ds_pin(ds_r[r].b); }
            for (int il = 0; il < n_layer; ++il) {
                std::vector<llama_layer> L;
                for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * c = build_norm(x[r], L[r].attn_norm, NULL, LLM_NORM_RMS, il);
                    auto [Q, K, V] = build_qkv(L[r], c, n_embd_head, n_head, n_head_kv, il);
                    Q = build_norm(Q, L[r].attn_q_norm, NULL, LLM_NORM_RMS, il);
                    K = build_norm(K, L[r].attn_k_norm, NULL, LLM_NORM_RMS, il);
                    q[r] = build_rope(Q, pos_r[r], il);
                    k[r] = build_rope(K, pos_r[r], il);
                    v[r] = ggml_cont(ctx0, V);
                    ds_pin(ds_r[r].b);
                }
                const auto att = ds_attn_kv(inp_attn, q, k, v, {}, kq_scale, il);
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * a = build_norm(build_lora_mm(L[r].wo, att[r], L[r].wo_s), L[r].attn_post_norm, NULL, LLM_NORM_RMS, il);
                    ffn_inp[r] = ggml_add(ctx0, a, ggml_mul(ctx0, x[r], L[r].attn_resid_scale));
                    ds_pin(ds_r[r].b);
                }
                x = ds_ffn(ffn_inp, il, llama_ds_xr_fork(ds_r));
            }
            // the ranges back together for the output head, on the output card; the output rows are taken here
            inpL = ds_join(x, 1, ds_backend(model.dev_output()));
            if (inp_out_ids) { inpL = ggml_get_rows(ctx0, inpL, inp_out_ids); }
            ds_done = true;
        }
    }

    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        const auto & layer = model.layers[il];

        // the layer inputs a DFlash / DSpark draft reads (its GGUF's target_layers; Ergo-DSpark: 1, 16, 31, 46, 61)
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = inpL;
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);

            cur = build_attn(inp_attn,
                    layer.wo, NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }

        if (il == n_layer - 1 && inp_out_ids && !lm_win) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // the branch gate is merged into the post norm weight
        cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, ggml_mul(ctx0, inpSA, layer.attn_resid_scale));
        cb(ffn_inp, "ffn_inp", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk
            inpL = ffn_inp;
            continue;
        }

        cur = ffn(ffn_inp, il);

        inpL = cur;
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

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
