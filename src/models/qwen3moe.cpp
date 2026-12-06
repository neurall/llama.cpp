#include "models.h"
#include "../llama-dsplit-fork.h"
#include "lm-half-fork.h"   // fork: layer-major FFN half
#include <algorithm>

bool llama_lm_split_fork();                                    // fork: --moe lm-split (llama-graph.cpp)
void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)
// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as ergo.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);

void llama_model_qwen3moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 48: type = LLM_TYPE_30B_A3B; break;
        case 94: type = LLM_TYPE_235B_A22B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen3moe::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);

        if (n_expert == 0) {
            throw std::runtime_error("n_expert must be > 0 for QWEN3MOE");
        }
        if (n_expert_used == 0) {
            throw std::runtime_error("n_expert_used must be > 0 for QWEN3MOE");
        }

        // MoE branch
        const int64_t n_ff_exp = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen3moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_qwen3moe::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // fork (layer-major prompt, lm-half-fork.h, as qwen35moe.cpp): the layers [lm_lo, lm_hi) of a group; with the FFN halves each layer's attention (lm_phase 1,
    // chunk by chunk with the memory) and its FFN (lm_phase 2, over a super-chunk, no memory); the head alone last
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int  lm_phase = llama_lm_phase_fork();
    const bool lm_win   = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    // the FFN half of layer il on the residual after its attention: norm, the MoE FFN, the residual, the control vector
    auto ffn_half = [&](ggml_tensor * ffn_inp, int il) {
        ggml_tensor * c = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(c, "ffn_norm", il);
        c = build_moe_ffn(c, model.layers[il].ffn_gate_inp, model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps,
                nullptr, n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
        cb(c, "ffn_moe_out", il);
        c = build_cvec(ggml_add(ctx0, c, ffn_inp), il);
        cb(c, "l_out", il);
        return c;
    };
    // the MoE FFN over the cards' token ranges (norm and router per range with its copies; the experts by id range on the expert card), then the residual
    auto ffn_ranges = [&](const std::vector<ggml_tensor *> & fin, int il, size_t xr) {
        const size_t NR = ds_r.size();
        std::vector<llama_layer> L;
        for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
        std::vector<ggml_tensor *> fx(NR), lg(NR), out(NR);
        for (size_t r = 0; r < NR; ++r) {
            ds_skip();
            fx[r] = build_norm(fin[r], L[r].ffn_norm, NULL, LLM_NORM_RMS, il);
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
                model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr, n_expert, n_expert_used, LLM_FFN_SILU, true,
                hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il, logits);
        std::vector<ggml_tensor *> mo(NR);
        for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
        moe_ranges.clear();
        for (size_t r = 0; r < NR; ++r) {
            ds_skip();
            out[r] = build_cvec(ggml_add(ctx0, mo[r], fin[r]), il);
            ds_pin(ds_r[r].b);
            ggml_build_forward_expand(gf, out[r]);
        }
        return out;
    };

    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split: the layer's FFN half over the cards by token range, the routed experts on the layer's home card
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * h = lm_rows_input_fork(*this, n_embd);
            const size_t NR = ds_r.size();
            size_t home = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { home = r; } }
            std::vector<ggml_tensor *> fin(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); fin[r] = ggml_cont(ctx0, ds_rows(h, r)); ds_pin(ds_r[r].b); }
            ggml_tensor * out = ds_join(ffn_ranges(fin, il, home), 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, n_embd, [&](ggml_tensor * x, int64_t nt) { GGML_UNUSED(nt); return ffn_half(x, il); });
        return;
    }

    inpL = build_inp_embd(model.tok_embd);   // a later group: the state rows come in as the embd rows

    // a head-only group reads no memory and no positions (an unread input asserts in set_input)
    ggml_tensor * inp_pos = lm_lo < lm_hi ? build_inp_pos() : nullptr;
    auto * inp_attn = lm_lo < lm_hi ? build_attn_inp_kv() : nullptr;
    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;

    // ---- fork: dense split (token ranges, one per card, any number of cards; the shared kit in llama-graph.cpp, as olmoe.cpp) ------------------------------
    // Every card computes its token range of every layer of the window with its copies of the dense weights (norms, q/k/v/o, q/k norms, router); the attention
    // writes each range's K / V and attends over the whole cache (ds_attn_kv); the routed experts are shared by id range. Inside a whole-layer window too.
    bool ds_done = false;
    if (cparams.flash_attn && lm_lo < lm_hi && lm_phase == 0 &&
            std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; }) && ds_plan(64)) {
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        std::vector<ggml_tensor *> x(NR), q(NR), k(NR), v(NR), fin(NR);
        const auto pos_r = ds_pos(inp_pos);
        for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, ds_rows(inpL, r)); ds_pin(ds_r[r].b); }
        for (int il = lm_lo; il < lm_hi; ++il) {
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
                ggml_tensor * c = build_norm(x[r], L[r].attn_norm, NULL, LLM_NORM_RMS, il);
                auto [Q, K, V] = build_qkv(L[r], c, n_embd_head, n_head, n_head_kv, il);
                Q = build_norm(Q, L[r].attn_q_norm, NULL, LLM_NORM_RMS, il);
                K = build_norm(K, L[r].attn_k_norm, NULL, LLM_NORM_RMS, il);
                q[r] = build_rope(ggml_reshape_3d(ctx0, Q, n_embd_head, n_head,    nr), pos_r[r], il);
                k[r] = build_rope(ggml_reshape_3d(ctx0, K, n_embd_head, n_head_kv, nr), pos_r[r], il);
                v[r] = ggml_cont(ctx0, ggml_reshape_3d(ctx0, V, n_embd_head, n_head_kv, nr));
                ds_pin(ds_r[r].b);
            }
            const auto att = ds_attn_kv(inp_attn, q, k, v, {}, kq_scale, il);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * o = build_lora_mm(L[r].wo, att[r], L[r].wo_s);
                if (L[r].wo_b) { o = ggml_add(ctx0, o, L[r].wo_b); }
                fin[r] = ggml_add(ctx0, o, x[r]);
                ds_pin(ds_r[r].b);
            }
            x = ffn_ranges(fin, il, xr);
        }
        // the ranges back together: on the output card for the head (the output rows taken here), else on the last layer's card as the state rows
        inpL = ds_join(x, 1, ds_backend(lm_hi == n_layer ? model.dev_output() : model.dev_layer(lm_hi - 1)));
        if (inp_out_ids) { inpL = ggml_get_rows(ctx0, inpL, inp_out_ids); }
        ds_done = true;
    }

    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk
            inpL = ffn_inp;
            continue;
        }

        // MoE branch, residual, control vector
        inpL = ffn_half(ffn_inp, il);
    }
    if (lm_hi < n_layer || lm_phase == 1) {   // fork (layer-major): a group before the head: the residual stream is its output, no norm and head
        ggml_set_output(inpL);
        cb(inpL, "lm_state_out", -1);
        res->t_embd = inpL;
        ggml_build_forward_expand(gf, inpL);
        return;
    }
    cur = inpL;
    if (lm_lo == n_layer && inp_out_ids) {   // fork (layer-major): a head-only group crops the output rows here
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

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
