#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "../llama-dsplit-fork.h"
#include "lm-half-fork.h"   // fork: layer-major FFN half

void   llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
int    llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    // fork (layer-major prompt, lm-half-fork.h): the layers [lm_lo, lm_hi) of a group, or one half of a layer (lm_phase 1 attention, 2 FFN); a head-only group and
    // an FFN half read no memory (an unread input asserts in set_input)
    int lm_lo = 0, lm_hi = n_layer;
    if (!draft) { llama_lm_window_fork(n_layer, lm_lo, lm_hi); }
    const int lm_phase = draft ? 0 : llama_lm_phase_fork();
    auto * inp = draft || (lm_lo < lm_hi && lm_phase != 2) ? build_inp_mem_hybrid() : nullptr;
    auto * ids = draft || (lm_hi == n_layer && lm_phase == 0) ? build_inp_out_ids() : nullptr;
    auto * x = draft ? build_mtp(inp, ids) : build_trunk(inp);
    if (draft && crop_before_nextn(ids)) { ids = nullptr; }   // build_mtp took the rows
    if (x == nullptr) { return; }   // a group before the head: its state rows are the output
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    const int64_t n_stream = hparams.dsv4_hc_mult;
    // the streams of n tokens: F32 [n_stream, n_embd*n]
    auto read = [&](ggml_tensor * streams, ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, streams->ne[1]/n_embd), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * streams, ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, streams->ne[1]);
        return ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };
    auto spread = [&](ggml_tensor * x) {
        return ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, ggml_nelements(x)), n_stream, ggml_nelements(x), 1, 1);
    };
    auto dense = [&](const llama_layer & l, ggml_tensor * cur, int il) {
        return build_ffn(cur,
                l.ffn_up,   nullptr,
                nullptr,    nullptr,
                l.ffn_down, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    };

    // fork (layer-major): the state rows of a token are its streams and, behind them, the experts' input, which is read before the attention writes the streams
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int  lm_phase = llama_lm_phase_fork();
    const bool lm_win   = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    const int64_t w_st  = n_embd*n_stream;
    auto rows_streams = [&](ggml_tensor * rows) {
        auto * v = ggml_cont(ctx0, ggml_view_2d(ctx0, rows, w_st, rows->ne[1], rows->nb[1], 0));
        return ggml_reshape_2d(ctx0, v, n_stream, n_embd*rows->ne[1]);
    };
    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        const auto & l = model.layers[il];
        lm_ffn_half_fork(*this, w_st + n_embd, [&](ggml_tensor * rows, int64_t nt) {
            if (!l.ffn_norm) { return ggml_cont(ctx0, rows); }
            auto * st  = rows_streams(rows);
            auto * mi  = ggml_cont(ctx0, ggml_view_2d(ctx0, rows, n_embd, nt, rows->nb[1], w_st*rows->nb[0]));
            auto * cur = read(st, l.hc_ffn_read, l.ffn_norm, il);
            cur = l.hc_moe_read ? build_moe(cur, mi, il) : dense(l, cur, il);
            st  = write(st, l.hc_ffn_mix, l.hc_ffn_write, cur);
            return ggml_concat(ctx0, ggml_reshape_2d(ctx0, st, w_st, nt), mi, 0);
        });
        return nullptr;
    }

    ggml_tensor * x = lm_lo > 0 ? lm_rows_input_fork(*this, w_st + n_embd) : build_inp_embd(model.tok_embd);

    // ---- fork: dense split (token ranges, one per card; the shared kit in llama-graph.cpp) ----
    // Per token, so per range on its card with its copies of the dense weights: stream reads and mixes, projections, router, latent projections, shared
    // expert. Handed from range to range: the conv window and the recurrent state of the GDN layers, the last range writes both to the memory. Attention: every
    // range writes its K, V and indexer keys, then scores and attends over the whole cache with its rows of the mask. The routed experts are shared by id range.
    // The replay layout (rollback for a draft) runs in ranges only for a pass that commits all its tokens (rs_replay_keep in delta-net-base.cpp)
    const bool ds_rep = cparams.rs_replay;
    const bool ds_ok  = !lm_win && cparams.flash_attn && ubatch.n_seqs == 1 &&
                        (cparams.n_rs_seq == 0 || (ds_rep && (int64_t) ubatch.n_seq_tokens > (int64_t) cparams.n_rs_seq + 1));
    if (ds_ok && ds_plan(64)) {
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        const auto n_of = [&](size_t r) { return ds_r[r].t1 - ds_r[r].t0; };
        std::vector<ggml_backend_dev_t> rdev;
        for (const auto & rr : ds_r) { rdev.push_back(rr.dev); }
        std::vector<ggml_tensor *> st(NR), cr(NR), mi(NR, nullptr);
        for (size_t r = 0; r < NR; ++r) { ds_skip(); st[r] = spread(ggml_cont(ctx0, ds_rows(x, r))); ds_pin(ds_r[r].b); }

        for (int il = 0; il < n_layer; ++il) {
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                cr[r] = read(st[r], L[r].hc_attn_read, L[r].attn_norm, il);
                mi[r] = L[r].hc_moe_read ? read(st[r], L[r].hc_moe_read, L[r].ffn_pre_exp_norm, il) : nullptr;
                ds_pin(ds_r[r].b);
            }

            if (hparams.is_recr(il)) {
                auto * inp_rs = inp->get_recr();
                const auto * mc = inp_rs->mctx;
                const int64_t h = hparams.ssm_n_group;
                const int64_t d = hparams.ssm_d_state;
                const int64_t v = hparams.ssm_d_inner/h;
                const int64_t n_hh = hparams.ssm_householder_count;
                const int64_t n_conv   = hparams.ssm_d_conv - 1;
                const int64_t channels = h*(d + n_hh*(d + v));
                ggml_tensor * conv_all  = mc->get_r_l(il);
                ggml_tensor * state_all = mc->get_s_l(il);
                ds_skip();
                ggml_tensor * tail = nullptr;   // [n_conv, channels, 1]: the inputs before the range
                ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr;
                if (ds_rep) {
                    const int64_t n_hist = n_conv + (int64_t) cparams.n_rs_seq + 1;
                    const int64_t n_pend = ((int64_t) cparams.n_rs_seq + 1)*n_hh;
                    GGML_ASSERT(conv_all->ne[0] == channels*n_hist && inp_rs->rep_cols_r && inp_rs->rep_cols_r->ne[0] == n_conv);
                    ggml_tensor * hist = ggml_reshape_3d(ctx0, build_rs(inp_rs, conv_all, conv_all->ne[0], 1), channels, n_hist, 1);
                    ggml_tensor * win  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, hist, inp_rs->rep_cols_r), channels, n_conv);
                    tail = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, win)), n_conv, channels, 1);
                    const auto pend = [&](ggml_tensor * rows, int64_t a, int64_t n) {
                        return ggml_reshape_4d(ctx0, build_rs(inp_rs, rows, rows->ne[0], 1, nullptr, true), a, h, n, 1);
                    };
                    pk  = pend(mc->get_spk_l(il),  d, n_pend);
                    pv  = pend(mc->get_spv_l(il),  d, n_pend);
                    pgb = pend(mc->get_spgb_l(il), 1, 2*n_pend);
                } else {
                    tail = ggml_reshape_3d(ctx0, build_rs(inp_rs, conv_all, hparams.n_embd_r(), 1), n_conv, channels, 1);
                }
                ggml_tensor * state = ggml_reshape_4d(ctx0, build_rs(inp_rs, state_all, hparams.n_embd_s(), 1), d, d, h, 1);
                ds_skip();   // the memory reads run where the memory is
                for (size_t r = 0; r < NR; ++r) {
                    const int64_t nr = n_of(r);
                    const auto & l = L[r];
                    ds_skip();
                    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, cr[r]), build_lora_mm(l.wk, cr[r]), 0);
                    qkv = ggml_reshape_3d(ctx0, ggml_concat(ctx0, qkv, build_lora_mm(l.wv, cr[r]), 0), channels, nr, 1);
                    auto * conv = ggml_concat(ctx0, tail, ggml_transpose(ctx0, qkv), 0);
                    auto * win  = ggml_view_2d(ctx0, conv, n_conv, channels, conv->nb[1], nr*conv->nb[0]);
                    if (r + 1 < NR) {
                        tail = ggml_reshape_3d(ctx0, ggml_cont(ctx0, win), n_conv, channels, 1);
                    } else {   // replay layout: channels first, the window at the row's start; nothing stays pending after a long pass
                        const size_t off = (size_t) mc->get_head()*conv_all->nb[1];
                        ggml_build_forward_expand(gf, ds_rep
                            ? ggml_cpy(ctx0, ggml_transpose(ctx0, win), ggml_view_2d(ctx0, conv_all, channels, n_conv, ggml_row_size(conv_all->type, channels), off))
                            : ggml_cpy(ctx0, ggml_reshape_1d(ctx0, ggml_cont(ctx0, win), n_conv*channels), ggml_view_1d(ctx0, conv_all, n_conv*channels, off)));
                    }
                    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
                    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
                        return ggml_view_4d(ctx0, mixed, width, h, steps, nr,
                                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
                    };
                    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1),    1e-6f);
                    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, n_hh), 1e-6f);
                    auto * value = ggml_pad(ctx0, part(h*d*(1 + n_hh), v, n_hh), d - v, 0, 0, 0);
                    auto * beta  = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, cr[r]));
                    auto * g     = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, cr[r]), l.ssm_dt_b));
                    g = ggml_mul(ctx0, g, l.ssm_a);
                    if (hparams.ssm_decay_min < 0.0f) {
                        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
                    }
                    // decay on the first update, read on the last one (build_gdp)
                    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, n_hh - 1, 0, 0, 0);
                    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, nr), 0, n_hh - 1, 0, 0);
                    q     = ggml_reshape_4d(ctx0, q,     d, h, nr*n_hh, 1);
                    k     = ggml_reshape_4d(ctx0, k,     d, h, nr*n_hh, 1);
                    value = ggml_reshape_4d(ctx0, value, d, h, nr*n_hh, 1);
                    g     = ggml_reshape_4d(ctx0, g,     1, h, nr*n_hh, 1);
                    beta  = ggml_reshape_4d(ctx0, beta,  1, h, nr*n_hh, 1);
                    // the first range replays the kept tokens first, as the one-card op does (keep off: all tokens commit)
                    const bool rep = ds_rep && r == 0 && !inp_rs->rs_plain;   // nothing pending: the fast kernel
                    auto * res_g = ggml_gated_delta_net_ext(ctx0, q, k, value, g, beta, state, rep ? pk : nullptr, rep ? pv : nullptr, rep ? pgb : nullptr,
                            rep ? inp_rs->rep_n : nullptr, false);
                    const size_t rb = ggml_row_size(res_g->type, d);
                    auto * new_state = ggml_cont(ctx0, ggml_view_4d(ctx0, res_g, d, d, h, 1, rb, rb*d, rb*d*h, rb*h*nr*n_hh));
                    if (r + 1 < NR) {
                        state = new_state;
                    } else {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_1d(ctx0, state_all, hparams.n_embd_s(), (size_t) mc->get_head()*state_all->nb[1])));
                    }
                    auto * out = ggml_view_3d(ctx0, res_g, v, h, nr, rb, rb*h*n_hh, rb*h*(n_hh - 1));
                    out = ggml_cont_2d(ctx0, out, v*h, nr);
                    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, cr[r])));
                    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, nr), hparams.f_norm_rms_eps);
                    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, nr), l.ssm_norm);
                    cr[r] = build_lora_mm(l.wo, out);
                    ds_pin(ds_r[r].b);
                }
            } else {
                auto * ia = inp->get_attn();
                const auto * mc  = ia->mctx;
                const auto * idx = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
                const int64_t dim   = hparams.indexer_head_size;
                const int64_t heads = hparams.indexer_n_head;
                const bool sparse   = idx->get_n_kv() > hparams.indexer_top_k;
                ggml_tensor * k_rot = ia->self_k_rot[il], * v_rot = ia->self_v_rot[il];
                std::vector<ggml_tensor *> q(NR), k(NR), v(NR), ik(NR), iq(NR), iw(NR), att(NR);
                for (size_t r = 0; r < NR; ++r) {
                    const int64_t nr = n_of(r);
                    const auto & l = L[r];
                    ds_skip();
                    q[r] = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cr[r]), n_embd_head_k, n_head, nr);
                    k[r] = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cr[r]), n_embd_head_k, hparams.n_head_kv(il), nr);
                    v[r] = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cr[r]), n_embd_head_v, hparams.n_head_kv(il), nr);
                    if (k_rot) { q[r] = llama_mul_mat_hadamard(ctx0, q[r], k_rot); k[r] = llama_mul_mat_hadamard(ctx0, k[r], k_rot); }
                    if (v_rot) { v[r] = llama_mul_mat_hadamard(ctx0, v[r], v_rot); }
                    if (ggml_tensor * s = mc->get_k_scale(il)) { k[r] = ggml_div(ctx0, k[r], s); }
                    if (ggml_tensor * s = mc->get_v_scale(il)) { v[r] = ggml_div(ctx0, v[r], s); }
                    ik[r] = build_norm(build_lora_mm(l.indexer_attn_k, cr[r]), l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
                    ik[r] = ggml_reshape_3d(ctx0, ik[r], dim, 1, nr);
                    if (sparse) {
                        iq[r] = build_norm(cr[r], l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
                        iq[r] = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, iq[r]), dim, heads, nr, 1);
                        iw[r] = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, cr[r]), 1.0f/sqrtf(float(dim*heads)));
                        iw[r] = ggml_reshape_4d(ctx0, iw[r], heads, nr, 1, 1);
                    }
                    ds_pin(ds_r[r].b);
                }
                // every range's rows into the caches before anything reads them; the writes run where the caches are
                ds_skip();
                for (size_t r = 0; r < NR; ++r) {
                    ggml_build_forward_expand(gf, idx->cpy_k(ctx0, ik[r], ds_rows(ia->get_k_idxs(), r), il));
                    ggml_build_forward_expand(gf, mc->cpy_k(ctx0, k[r], ds_rows(ia->get_k_idxs(), r), il));
                    ggml_build_forward_expand(gf, mc->cpy_v(ctx0, v[r], ds_rows(ia->get_v_idxs(), r), il));
                }
                for (size_t r : llama_dsplit_attn_order_fork(rdev, mc->get_k(ctx0, il))) {   // the range on the cache's own card last (see there)
                    ds_skip();
                    auto * mask = ds_rows(ia->self_attn_mask.raw, r);
                    if (sparse) {
                        auto * scores = ggml_lightning_indexer(ctx0, iq[r], idx->get_k(ctx0, il), iw[r],
                                mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
                        mask = build_top_k_mask(mask, ggml_top_k(ctx0, scores, hparams.indexer_top_k), il);
                    }
                    att[r] = build_attn_mha(q[r], mc->get_k(ctx0, il), mc->get_v(ctx0, il), mask, nullptr, nullptr, nullptr, nullptr, nullptr, sparse ? hparams.indexer_top_k : 0,
                            1.0f/sqrtf(n_embd_head_k), il, mc->get_k_scale(il), mc->get_v_scale(il));
                    if (v_rot) { att[r] = llama_mul_mat_hadamard(ctx0, att[r], v_rot); }
                    ds_pin(ds_r[r].b);
                }
                for (size_t r = 0; r < NR; ++r) { ds_skip(); cr[r] = build_lora_mm(L[r].wo, att[r]); ds_pin(ds_r[r].b); }
            }

            const auto & l0 = model.layers[il];
            const bool moe  = l0.ffn_norm && l0.hc_moe_read;
            std::vector<ggml_tensor *> lg(NR), la(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                st[r] = write(st[r], L[r].hc_attn_mix, L[r].hc_attn_write, cr[r]);
                if (l0.ffn_norm) { cr[r] = read(st[r], L[r].hc_ffn_read, L[r].ffn_norm, il); }
                if (moe) {
                    lg[r] = build_lora_mm(L[r].ffn_gate_inp,    mi[r]);
                    la[r] = build_lora_mm(L[r].ffn_latent_down, mi[r]);
                }
                ds_pin(ds_r[r].b);
            }
            if (moe) {
                // the selection runs on the expert card for all tokens; every card's expert chain takes the latent rows from the ranges (moe_ranges)
                ds_skip();
                ggml_tensor * logits = lg[0], * latent = la[0];
                for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); latent = ggml_concat(ctx0, latent, la[r], 1); }
                ds_pin(ds_r[xr].b);
                moe_ranges.clear();
                for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, la[r], nullptr }); }
                build_moe_ffn(latent,
                        llama_dsplit_mirror_fork(model, l0.ffn_gate_inp, ds_r[xr].dev),
                        l0.ffn_up_exps,
                        nullptr,
                        l0.ffn_down_exps,
                        llama_dsplit_mirror_fork(model, l0.ffn_exp_probs_b, ds_r[xr].dev),
                        hparams.n_expert, hparams.n_expert_used(il),
                        LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                        hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func,
                        il, logits);
                for (size_t r = 0; r < NR; ++r) { la[r] = moe_ranges[r].out; }
                moe_ranges.clear();
            }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                if (l0.ffn_norm) {
                    ggml_tensor * f = nullptr;
                    if (moe) {
                        auto * routed = build_norm(la[r], L[r].ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
                        auto * shared = build_ffn(cr[r],
                                L[r].ffn_up_shexp,   nullptr,
                                nullptr,             nullptr,
                                L[r].ffn_down_shexp, nullptr,
                                nullptr,
                                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                        f = ggml_add(ctx0, shared, build_lora_mm(L[r].ffn_latent_up, routed));
                    } else {
                        f = dense(L[r], cr[r], il);
                    }
                    st[r] = write(st[r], L[r].hc_ffn_mix, L[r].hc_ffn_write, f);
                }
                ds_pin(ds_r[r].b);
                ggml_build_forward_expand(gf, st[r]);
            }
        }
        return read(ds_join(st, 1, ds_backend(model.dev_output())), model.hc_head_read, model.output_norm, -1);
    }

    auto * streams = lm_lo > 0 ? rows_streams(x) : spread(x);
    ggml_tensor * shortcut = nullptr;
    for (int il = lm_lo; il < lm_hi; ++il) {
        const auto & l = model.layers[il];
        auto * cur = read(streams, l.hc_attn_read, l.attn_norm, il);
        shortcut   = l.hc_moe_read ? read(streams, l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        streams = write(streams, l.hc_attn_mix, l.hc_attn_write, cur);
        if (lm_phase == 1) { continue; }   // fork (layer-major): the attention half: its FFN half runs over the super-chunk
        if (l.ffn_norm) {
            cur = read(streams, l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = dense(l, cur, il);
            }
            streams = write(streams, l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    if (lm_hi < n_layer || lm_phase == 1) {   // fork (layer-major): a group before the head: the state rows are its output
        auto * rows = ggml_reshape_2d(ctx0, streams, w_st, n_tokens);
        rows = shortcut ? ggml_concat(ctx0, rows, shortcut, 0) : ggml_pad(ctx0, rows, n_embd, 0, 0, 0);
        ggml_set_output(rows);
        cb(rows, "lm_state_out", -1);
        res->t_embd = rows;
        ggml_build_forward_expand(gf, rows);
        return nullptr;
    }
    return read(streams, model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    if (crop_before_nextn(ids)) {   // a catch-up of thousands of rows only fills the KV: the experts run for the output rows alone
        residual = ggml_get_rows(ctx0, residual, ids);
        x        = ggml_get_rows(ctx0, x, ids);
    }
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * top_k = build_indexer_top_k(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, nullptr, top_k);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
