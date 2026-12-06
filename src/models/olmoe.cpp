#include "models.h"
#include "../llama-dsplit-fork.h"
#include <algorithm>

// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as ergo.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)

void llama_model_olmoe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 16: type = LLM_TYPE_A1_7B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_olmoe::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);

        if (n_expert == 0) {
            throw std::runtime_error("n_expert must be > 0");
        }
        if (n_expert_used == 0) {
            throw std::runtime_error("n_expert_used must be > 0");
        }

        // MoE branch
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff,   n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff,   n_embd, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff,   n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_olmoe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_olmoe::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    // fork (layer-major prompt): the layers [lm_lo, lm_hi) of a group; a later group's input is the residual stream through the embd rows (no embedding scale here)
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);

    ggml_tensor * inp_out_ids = lm_hi == n_layer ? build_inp_out_ids() : nullptr;

    // ---- fork: dense split (token ranges, one per card, any number of cards; the shared kit in llama-graph.cpp, as ergo.cpp) ------------------------------
    // Every card computes its token range of every layer of the window with its copies of the dense weights (norms, q/k/v/o, q/k norms, router); the attention
    // writes each range's K / V and attends over the whole cache (ds_attn_kv); the routed experts are shared by id range (build_moe_ffn in range mode). Inside a
    // layer-major window too (lm + dense split): the state rows are cut into the ranges and joined again for the next group.
    bool ds_done = false;
    if (cparams.flash_attn && lm_lo < lm_hi && std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; }) &&
            ds_plan(64)) {
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        std::vector<ggml_tensor *> x(NR), q(NR), k(NR), v(NR), ffn_inp(NR), fx(NR), lg(NR);
        const auto pos_r = ds_pos(inp_pos);
        for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, ds_rows(inpL, r)); ds_pin(ds_r[r].b); }
        for (int il = lm_lo; il < lm_hi; ++il) {
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                ggml_tensor * c = build_norm(x[r], L[r].attn_norm, NULL, LLM_NORM_RMS, il);
                auto [Q, K, V] = build_qkv(L[r], c, n_embd_head, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
                Q = build_norm(Q, L[r].attn_q_norm, NULL, LLM_NORM_RMS, il);
                K = build_norm(K, L[r].attn_k_norm, NULL, LLM_NORM_RMS, il);
                q[r] = build_rope(ggml_reshape_3d(ctx0, Q, n_embd_head, n_head,    nr), pos_r[r], il);
                k[r] = build_rope(ggml_reshape_3d(ctx0, K, n_embd_head, n_head_kv, nr), pos_r[r], il);
                v[r] = ggml_cont(ctx0, ggml_reshape_3d(ctx0, V, n_embd_head, n_head_kv, nr));
                ds_pin(ds_r[r].b);
            }
            const auto att = ds_attn_kv(inp_attn, q, k, v, {}, 1.0f/sqrtf(float(n_embd_head)), il);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ffn_inp[r] = ggml_add(ctx0, build_lora_mm(L[r].wo, att[r], L[r].wo_s), x[r]);
                fx[r] = build_norm(ffn_inp[r], L[r].ffn_norm, NULL, LLM_NORM_RMS, il);
                lg[r] = build_lora_mm(L[r].ffn_gate_inp, fx[r]);
                ds_pin(ds_r[r].b);
            }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = fx[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, fx[r], 1); }
            ds_pin(ds_r[xr].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, fx[r], nullptr }); }
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, model.layers[il].ffn_gate_inp, ds_r[xr].dev), model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr, n_expert, n_expert_used, LLM_FFN_SILU, false,
                    hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il, logits);
            std::vector<ggml_tensor *> mo(NR);
            for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                x[r] = build_cvec(ggml_add(ctx0, mo[r], ffn_inp[r]), il);
                ds_pin(ds_r[r].b);
                ggml_build_forward_expand(gf, x[r]);
            }
        }
        // the ranges back together: on the output card for the head (the output rows taken here), else on the last layer's card as the state rows
        inpL = ds_join(x, 1, ds_backend(lm_hi == n_layer ? model.dev_output() : model.dev_layer(lm_hi - 1)));
        if (inp_out_ids) { inpL = ggml_get_rows(ctx0, inpL, inp_out_ids); }
        ds_done = true;
    }

    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head,
                    n_embd_head, n_head_kv,
                    n_embd_head, n_head_kv,
                    il, false);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, NULL, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // MoE branch
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, false,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                il);
        cb(cur, "ffn_moe_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    if (lm_hi < n_layer) {   // a group before the last: the residual stream after layer lm_hi - 1 is its output, no norm and head
        ggml_set_output(inpL);
        cb(inpL, "lm_state_out", -1);
        res->t_embd = inpL;
        return;
    }

    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
