#include "models.h"
#include "../llama-msa-gather-fork.h"
#include "lm-half-fork.h"   // fork: layer-major FFN half
bool llama_lm_split_fork();   // fork: --moe lm-split (llama-graph.cpp)
void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)
#include "llama-kv-cache-msa.h"
#include "../llama-dsplit-fork.h"
#include <algorithm>

// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as mimo2.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);   // llama-dsplit-fork.cpp
ggml_tensor * llama_ds_k_on_card_fork(ggml_context * ctx, ggml_tensor * k, ggml_backend_dev_t dev);   // llama-graph.cpp
#include <cmath>
#include <map>
#include <vector>
#include <cstdint>

// MiniMax-M3: MiniMax-M2 style GQA (per-head QK-norm, partial rotary) with
// DeepSeek-V3 leading-dense + routed/shared experts (sigmoid gating, routed scaling),
// swigluoai activation, and MiniMax Sparse Attention (MSA). MTP is not in released model weights.
// MSA blocks are defined over token positions. The graph translates between position space (block
// selection) and cell space (K/V/indexer storage) via per-ubatch pos<->cell maps populated from llama_kv_cells

void llama_model_minimax_m3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,    hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,    hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,         hparams.indexer_top_k);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,    hparams.indexer_block_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS,  hparams.indexer_local_blocks);

    // BC for MiniMax-M3 GGUFs without indexer_types metadata: leading dense layers have no indexer
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        // fork: or the file carries that layer's indexer (MiniMax M3.1 Flash: indexer weights on all 60 layers, no indexer_types key; 12 tensors were left over)
        hparams.is_indexer_full_impl[il] = il >= hparams.n_layer_dense_lead || ml.get_tensor_meta(format("blk.%u.indexer.k_proj.weight", il).c_str()) != nullptr;
    }
    ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);

    msa_p = {
        /*.blk          =*/ (int) hparams.indexer_block_size,
        /*.topk_blocks  =*/ (int) hparams.indexer_top_k,
        /*.local        =*/ (int) hparams.indexer_local_blocks,
    };

    GGML_ASSERT(hparams.indexer_block_size > 0); // avoid div by zero

    switch (hparams.n_layer()) {
        case 60: type = LLM_TYPE_428B_A23B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_minimax_m3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_ff_exp        = hparams.n_ff_exp();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        // per-head QK-norm: a single head_dim vector applied to every head
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (i < (int) hparams.n_layer_dense_lead) {
            // leading dense layers
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        } else {
            // routed experts
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd, n_ff_exp, n_expert}, 0);

            // shared expert
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {        n_ff_exp * n_expert_shared, n_embd}, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
        }

        if (hparams.is_indexer_full(i)) {
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", i), {n_embd, hparams.indexer_n_head * hparams.indexer_head_size}, 0);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", i), {n_embd, hparams.indexer_head_size}, 0);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", i), {hparams.indexer_head_size}, 0);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {hparams.indexer_head_size}, 0);
        }
    }
}

llama_memory_i * llama_model_minimax_m3::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    // only sparse (MSA) layers carry an indexer key cache
    llama_kv_cache::layer_filter_cb filter_idx =
        [&](int32_t il) { return (uint32_t) il < hparams.n_layer() && hparams.is_indexer_full(il); };

    return new llama_kv_cache_msa(
            *this,
            params.no_alloc,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            cparams.offload_kqv,
            cparams.kv_unified,
            cparams.n_ctx_seq,
            cparams.n_seq_max,
            hparams.n_swa,
            hparams.swa_type,
            nullptr,
            filter_idx,
            nullptr);
}

std::unique_ptr<llm_graph_context> llama_model_minimax_m3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

class llm_graph_input_msa : public llm_graph_input_i {
public:
    llm_graph_input_msa(const llama_kv_cache_msa_context * mctx, int blk, int local) :
        mctx(mctx), blk(blk), local(local) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (pos_slot_i) { mctx->set_input_pos_slot(pos_slot_i, ubatch); }
        if (pos_slot_f) { mctx->set_input_pos_slot(pos_slot_f, ubatch); }
        if (cell_blk)   { mctx->set_input_cell_pos(cell_blk, ubatch, blk); }
        if (pos_mask)   { mctx->set_input_pos_mask(pos_mask, ubatch); }

        // local-force bias over position blocks
        if (bias && ubatch->pos) {
            const int64_t n_tokens = ubatch->n_tokens;
            const int64_t nblk     = bias->ne[0];
            std::vector<float> data((size_t) nblk * n_tokens, 0.0f);
            for (int64_t i = 0; i < n_tokens; ++i) {
                const int64_t L = ubatch->pos[i] / blk;
                for (int l = 0; l < local && L - l >= 0; ++l) {
                    if (L - l < nblk) {
                        data[(size_t) i * nblk + (L - l)] = 1e30f;
                    }
                }
            }
            ggml_backend_tensor_set(bias, data.data(), 0, data.size() * sizeof(float));
        }
    }

    // valid as long as the tensor dims still match the new ubatch/cache window and the
    // ubatch is in the same regime (decode graphs have pos_slot_f, batch graphs cell_blk)
    bool can_reuse(const llm_graph_params & params) override {
        const auto * mctx_new = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

        this->mctx = mctx_new;

        const int64_t n_ps = GGML_PAD((int64_t) mctx_new->get_n_pos(), blk);
        const int64_t ns   = params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;

        const bool decode = params.ubatch.n_tokens == ns;   // one token per stream

        bool res = true;

        res &= bias->ne[0] * blk == n_ps;
        res &= bias->ne[1]       == params.ubatch.n_tokens;

        res &= pos_mask->ne[0] == n_ps;
        res &= pos_mask->ne[1] == params.ubatch.n_tokens;

        res &= pos_slot_i->ne[0] == n_ps;
        res &= pos_slot_i->ne[1] == ns;

        res &= decode == (pos_slot_f != nullptr);
        res &= decode == (cell_blk   == nullptr);

        if (pos_slot_f) {
            res &= pos_slot_f->ne[0] == n_ps;
            res &= pos_slot_f->ne[1] == ns;
        }

        if (cell_blk) {
            res &= cell_blk->ne[0] == (int64_t) mctx_new->get_base()->get_n_kv();
            res &= cell_blk->ne[1] == ns;
        }

        return res;
    }

    ggml_tensor * bias       = nullptr; // F32 [nblk, n_tokens] local-force bias (position blocks)
    ggml_tensor * pos_mask   = nullptr; // F32 [n_ps, n_tokens] 0/-inf visibility, by position
    ggml_tensor * pos_slot_i = nullptr; // I32 [n_ps, ns]       pos -> cell (get_rows index)
    ggml_tensor * pos_slot_f = nullptr; // F32 [n_ps, ns]       pos -> cell (gatherable values, decode)
    ggml_tensor * cell_blk   = nullptr; // I32 [n_kv, ns]       cell -> position block (batch)

    const llama_kv_cache_msa_context * mctx;

    int blk;
    int local;
};

// One FA call for all GQA groups (and at multi-stream decode, all streams) by mapping them onto the FA sequence dim (ne[3])
ggml_tensor * llama_model_minimax_m3::graph::build_attn_msa_fa(
        ggml_tensor * q_cur,   // [D, HQ, T]
        ggml_tensor * k,       // [D, n_keys, 1, C]
        ggml_tensor * v,       // [D, n_keys, 1, C]
        ggml_tensor * mask,    // [n_keys, R, 1, C] f16, contiguous
        int64_t Gp, float kq_scale, int il) const {

    const int64_t D  = q_cur->ne[0];
    const int64_t HQ = q_cur->ne[1];
    const int64_t T  = q_cur->ne[2];
    const int64_t C  = k->ne[3];
    const int64_t R  = HQ*T/(Gp*C);
    GGML_ASSERT(Gp*C*R == HQ*T);
    GGML_ASSERT(mask->type == GGML_TYPE_F16);

    // [D, HQ, T] -> [D, Gp, C, R] -> [D, R, Gp, C]
    // batch  (C=HKV,   R=T): channel = group
    // decode (C=HKV*ns, R=1): channel = (group, stream), group innermost
    ggml_tensor * q = ggml_reshape_4d(ctx0, q_cur, D, Gp, C, R);
    q = ggml_permute(ctx0, q, 0, 2, 3, 1);

    ggml_tensor * o = ggml_flash_attn_ext(ctx0, q, k, v, mask, kq_scale,
                                          hparams.f_max_alibi_bias, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    cb(o, "msa_fattn", il);

    // [D, Gp, R, C] -> [D, Gp, C, R] -> [n_embd, T]
    o = ggml_permute(ctx0, o, 0, 1, 3, 2);
    if (!ggml_is_contiguous(o)) {
        o = ggml_cont(ctx0, o);   // no-op layout at decode (R == 1), copy at batch
    }
    return ggml_reshape_2d(ctx0, o, D*HQ, T);
}

llama_model_minimax_m3::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const auto & mm = static_cast<const llama_model_minimax_m3 &>(model);

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    // partial rotary: head_dim != n_rot, so don't assert n_embd_head == n_rot

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // fork (layer-major prompt, lm-half-fork.h): the layers [lm_lo, lm_hi) of a group; with --moe lm-experts each layer in two halves, its attention
    // (lm_phase 1, chunk by chunk with the memory) and its FFN (lm_phase 2, over a super-chunk, no memory). The state rows between the graphs: the stream
    // (a whole layer's output, or after the attention half its residual sum, the FFN half's input)
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int  lm_phase = llama_lm_phase_fork();
    const bool lm_win   = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    const bool lm_layers = lm_lo < lm_hi && lm_phase != 2;   // the window runs attention: the memory, the positions and the MSA inputs

    // the FFN half of layer il on its input ffn_inp (the residual after the attention): norm, leading dense FFN or routed + shared experts, the residual add
    auto ffn_half = [&](ggml_tensor * ffn_inp, int il) -> ggml_tensor * {
        ggml_tensor * c = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(c, "ffn_norm", il);
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            c = build_ffn(c, model.layers[il].ffn_up, NULL, model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL, NULL, LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
        } else {
            ggml_tensor * moe_out = build_moe_ffn(c, model.layers[il].ffn_gate_inp, model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps, model.layers[il].ffn_exp_probs_b, n_expert, n_expert_used, LLM_FFN_SWIGLU_OAI_MOE,
                    hparams.expert_weights_norm, hparams.expert_weights_scale, (llama_expert_gating_func_type) hparams.expert_gating_func, il);
            ggml_tensor * sh = build_ffn(c, model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_down_shexp, NULL, NULL, LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
            c = ggml_add(ctx0, moe_out, sh);
        }
        c = build_cvec(ggml_add(ctx0, c, ffn_inp), il);
        cb(c, "l_out", il);
        return c;
    };

    // the FFN half of layer il over the token ranges of the cards (the dense split and --moe lm-split): per range on its card with its copies, the norm, the
    // router, the shared expert and the leading dense FFN; the routed experts for all tokens in range mode on range xr's card. Returns each range's l_out rows
    auto ffn_ranges = [&](const std::vector<ggml_tensor *> & ffn_inp, int il, size_t xr) {
        const size_t NR = ds_r.size();
        std::vector<llama_layer> L;
        for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
        std::vector<ggml_tensor *> pn(NR), f(NR), lg(NR), x(NR);
        const bool dense = (uint32_t) il < hparams.n_layer_dense_lead;
        for (size_t r = 0; r < NR; ++r) {
            ds_skip();
            pn[r] = build_norm(ffn_inp[r], L[r].ffn_norm, NULL, LLM_NORM_RMS, il);
            if (dense) {
                f[r] = build_ffn(pn[r], L[r].ffn_up, NULL, L[r].ffn_gate, NULL, L[r].ffn_down, NULL,
                        NULL, LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
            } else {
                lg[r] = build_lora_mm(L[r].ffn_gate_inp, pn[r]);
            }
            ds_pin(ds_r[r].b);
        }
        if (!dense) {
            ds_skip();
            ggml_tensor * logits = lg[0], * call = pn[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, pn[r], 1); }
            ds_pin(ds_r[xr].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, pn[r], nullptr }); }
            const auto & ml = model.layers[il];
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, ml.ffn_gate_inp, ds_r[xr].dev), ml.ffn_up_exps, ml.ffn_gate_exps, ml.ffn_down_exps,
                    llama_dsplit_mirror_fork(model, ml.ffn_exp_probs_b, ds_r[xr].dev), n_expert, n_expert_used, LLM_FFN_SWIGLU_OAI_MOE,
                    hparams.expert_weights_norm, hparams.expert_weights_scale, (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
            std::vector<ggml_tensor *> mo(NR);
            for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * sh = build_ffn(pn[r], L[r].ffn_up_shexp, NULL, L[r].ffn_gate_shexp, NULL,
                        L[r].ffn_down_shexp, NULL, NULL, LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
                f[r] = ggml_add(ctx0, mo[r], sh);
                ds_pin(ds_r[r].b);
            }
        }
        for (size_t r = 0; r < NR; ++r) {
            ds_skip();
            x[r] = build_cvec(ggml_add(ctx0, f[r], ffn_inp[r]), il);
            ds_pin(ds_r[r].b);
            ggml_build_forward_expand(gf, x[r]);
        }
        return x;
    };

    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split (as ergo.cpp): the FFN half over the cards by token range, the routed experts on the layer's home card (the walk holds it there)
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * h = lm_rows_input_fork(*this, n_embd);
            const size_t NR = ds_r.size();
            size_t home = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { home = r; } }
            std::vector<ggml_tensor *> xin(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); xin[r] = ggml_cont(ctx0, ds_rows(h, r)); ds_pin(ds_r[r].b); }
            ggml_tensor * out = ds_join(ffn_ranges(xin, il, home), 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, n_embd, [&](ggml_tensor * x, int64_t nt) { GGML_UNUSED(nt); return ffn_half(x, il); });
        return;
    }

    inpL = build_inp_embd(model.tok_embd);   // a later group: the state rows come in as the embd rows (only the FFN halves and wider states use embd_state)

    ggml_tensor * inp_pos = lm_layers ? build_inp_pos() : nullptr;

    // ==========================================
    // TODO: avoid such kind of complexity in the model graphs

    // MSA calls ggml_flash_attn_ext directly and assumes the non-transposed V layout that
    // llama.cpp only provides when flash attention is enabled. Block selection is anchored
    // to absolute KV cache slots, which equal positions only for append-only per-stream
    // caches either a single sequence, or multiple sequences with kv_unified == false (each
    // stream then has its own slot space). A unified cache with multiple sequences
    // interleaves slots and would silently break block anchoring so it falls back to dense.
    const bool fa_on       = cparams.flash_attn;
    const bool streams_ok  = cparams.n_seq_max == 1 || !cparams.kv_unified;
    const bool msa_enabled = fa_on && streams_ok;

    auto * inp_attn = lm_layers ? build_attn_inp_kv_msa(msa_enabled) : nullptr;

    static bool warned_no_fa = false;
    if (!fa_on && !warned_no_fa) {
        LLAMA_LOG_WARN("%s: flash attention disabled; MSA requires it -> running DENSE attention "
                       "(output may be degraded). Enable flash attention for MSA.\n", __func__);
        warned_no_fa = true;
    }
    static bool warned_unified = false;
    if (fa_on && !streams_ok && !warned_unified) {
        LLAMA_LOG_WARN("%s: unified KV cache with n_seq_max > 1; MSA needs per-sequence streams "
                       "-> running DENSE attention. Output may be degraded. Drop --kv-unified to enable MSA.\n", __func__);
        warned_unified = true;
    }
    // ==========================================

    // hoisted per-graph MSA state (shared by every sparse layer)
    llm_graph_input_msa * msa = nullptr;
    ggml_tensor * msa_kqm = nullptr;
    std::map<int, ggml_tensor *> msa_mf;   // F32 copy of the FA mask for the final mask add, once for all layers; a token range's card makes its own rows: sent over, they waited for the first card's attention
    int64_t n_kv = 0, n_ps = 0, nblk = 0, ns = 1, n_tps = 0;
    bool msa_decode = false;           // gather (1 token per stream) vs mask
    const int     blk = mm.msa_p.blk;
    const int64_t Hd  = hparams.indexer_n_head;   // one indexer head per GQA group

    if (msa_enabled && lm_layers) {
        const auto * mctx_msa = static_cast<const llama_kv_cache_msa_context *>(mctx);

        msa_kqm = inp_attn->self_attn_mask.raw;
        n_kv  = msa_kqm->ne[0];
        n_tps = msa_kqm->ne[1];        // tokens per stream
        ns    = msa_kqm->ne[3];        // streams in this ubatch
        GGML_ASSERT(msa_kqm->type == GGML_TYPE_F16 && "MSA requires the FA (f16) mask");
        GGML_ASSERT(n_tps*ns == n_tokens);

        // the position axis covers every position currently in the cache and is padded to whole blocks
        n_ps = GGML_PAD((int64_t) mctx_msa->get_n_pos(), blk);
        nblk = n_ps / blk;
        msa_decode = n_tps == 1;

        auto inp = std::make_unique<llm_graph_input_msa>(mctx_msa, blk, mm.msa_p.local);

        inp->bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, nblk, n_tokens);  // stream-grouped tokens
        ggml_set_input(inp->bias);

        inp->pos_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_ps, n_tokens);
        ggml_set_input(inp->pos_mask);

        inp->pos_slot_i = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_ps, ns);
        ggml_set_input(inp->pos_slot_i);

        if (msa_decode) {
            inp->pos_slot_f = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_ps, ns);
            ggml_set_input(inp->pos_slot_f);
        } else {
            inp->cell_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, ns);
            ggml_set_input(inp->cell_blk);
        }

        msa = (llm_graph_input_msa *) res->add_input(std::move(inp));
    }

    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;   // an unused input asserts in set_input

    const bool extract_last = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    // the attention block of layer il on the residual x (norm, projections, MSA or dense attention, output projection): one code for both paths
    struct att_in { ggml_tensor * q, * k, * v, * iq, * ik; };
    // the projections of these tokens with the weights of l; iq / ik only of an MSA layer
    auto attn_project = [&](ggml_tensor * x, const llama_layer & l, ggml_tensor * pos, int il) -> att_in {
        ggml_tensor * cur = build_norm(x, l.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        auto [Qcur, Kcur, Vcur] = build_qkv(l, cur,
                n_embd_head, n_head, n_head_kv, il);

        // per-head QK RMSNorm (weights already include Gemma's +1)
        Qcur = build_norm(Qcur, l.attn_q_norm, NULL, LLM_NORM_RMS, il);
        cb(Qcur, "Qcur_normed", il);
        Kcur = build_norm(Kcur, l.attn_k_norm, NULL, LLM_NORM_RMS, il);
        cb(Kcur, "Kcur_normed", il);

        // partial rotary: only the first n_rot dims are rotated
        Qcur = build_rope(Qcur, pos, il);
        Kcur = build_rope(Kcur, pos, il);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        if (!(msa_enabled && hparams.is_indexer_full(il))) { return { Qcur, Kcur, Vcur, nullptr, nullptr }; }

            const int64_t n_idx_dim = hparams.indexer_head_size;   // 128

            // Index Branch, project, norm, partial RoPE, cache
            ggml_tensor * iq = build_lora_mm(l.index_q_proj, cur);
            ggml_tensor * ik = build_lora_mm(l.index_k_proj, cur);
            iq = ggml_reshape_3d(ctx0, iq, n_idx_dim, Hd, cur->ne[1]);
            ik = ggml_reshape_3d(ctx0, ik, n_idx_dim, 1,  cur->ne[1]);
            iq = build_norm(iq, l.index_q_norm, NULL, LLM_NORM_RMS, il);  // +1 baked
            ik = build_norm(ik, l.index_k_norm, NULL, LLM_NORM_RMS, il);
            iq = build_rope(iq, pos, il);
            ik = build_rope(ik, pos, il);

        const auto * mctx_msa_l = static_cast<const llama_kv_cache_msa_context *>(mctx);
        build_attn_k_rotate(mctx_msa_l->get_idx(), &iq, &ik, il);   // fork: a quantized indexer cache stores rotated rows (both were plain, rotation trace)
        if (inp_attn->self_k_rot[il]) {
            Qcur = llama_mul_mat_hadamard(ctx0, Qcur, inp_attn->self_k_rot[il]);
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot[il]);
        }
        if (inp_attn->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot[il]);
        }
        return { Qcur, Kcur, Vcur, iq, ik };
    };
    // an MSA layer's rows into the caches; r: the token range (ds_r) they are of, -1: the whole pass
    auto msa_store = [&](const att_in & p, int il, int r) {
        const auto * mctx_msa_l = static_cast<const llama_kv_cache_msa_context *>(mctx);
        const auto rows = [&](ggml_tensor * t) { return r >= 0 ? ds_rows(t, r) : t; };
        ggml_build_forward_expand(gf, mctx_msa_l->get_idx()->cpy_k(ctx0, p.ik, rows(inp_attn->get_k_idxs_idx()), il));
        ggml_build_forward_expand(gf, p.q);
        ggml_build_forward_expand(gf, p.k);
        ggml_build_forward_expand(gf, p.v);
        ggml_build_forward_expand(gf, mctx_msa_l->get_base()->cpy_k(ctx0, p.k, rows(inp_attn->get_k_idxs()), il));
        ggml_build_forward_expand(gf, mctx_msa_l->get_base()->cpy_v(ctx0, p.v, rows(inp_attn->get_v_idxs()), il));
    };
    // an MSA layer's block choice and attention over the whole cache, before the output projection
    auto msa_attend = [&](const att_in & p, int il, int r) -> ggml_tensor * {
        const auto * mctx_msa_l = static_cast<const llama_kv_cache_msa_context *>(mctx);
        const auto * mctx_cur = mctx_msa_l->get_base();
        ggml_tensor * ik_kv = mctx_msa_l->get_idx()->get_k(ctx0, il);
        ggml_tensor * Qcur  = p.q;
        ggml_tensor * iq    = p.iq;
        ggml_tensor * cur   = nullptr;
        const int64_t n_idx_dim = hparams.indexer_head_size;   // 128
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        if (r >= 0) {   // the cache may be on the other card
            k     = llama_ds_k_on_card_fork(ctx0, k,     ds_r[r].dev);
            v     = llama_ds_k_on_card_fork(ctx0, v,     ds_r[r].dev);
            ik_kv = llama_ds_k_on_card_fork(ctx0, ik_kv, ds_r[r].dev);
        }
        const int64_t t0  = r >= 0 ? ds_r[r].t0 : 0;                        // a range's first token
        const int64_t n_q = r >= 0 ? ds_r[r].t1 - ds_r[r].t0 : n_tps;       // and its tokens (one stream there); the whole pass: a stream's
        GGML_ASSERT(r < 0 || (ns == 1 && !msa_decode));
        GGML_ASSERT(!(v->nb[1] > v->nb[2]) && "MSA assumes v_trans=false (FA on)");

        const int64_t D   = k->ne[0];
        const int64_t HKV = k->ne[1];
        const int64_t Gp  = n_head/HKV;
        GGML_ASSERT(HKV == Hd && "MSA: one indexer head per GQA group");
        GGML_ASSERT(k->ne[3] == ns);
        const int K = mm.msa_p.topk_blocks < (int) nblk ? mm.msa_p.topk_blocks : (int) nblk;

        const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

        if (msa_decode) {
            // decode: batched over streams top-k + gather, one grouped FA
            // gather the indexer keys through the pos -> cell map
            ggml_tensor * ik3 = ggml_view_3d(ctx0, ik_kv, n_idx_dim, n_kv, ns,
                    ik_kv->nb[2], ik_kv->nb[3], 0);
            ggml_tensor * ikp = ggml_get_rows(ctx0, ik3, msa->pos_slot_i);   // [n_idx_dim, n_ps, ns]
            ggml_tensor * iq4 = ggml_reshape_4d(ctx0, iq, n_idx_dim, Hd, 1, ns);
            ggml_tensor * sc  = ggml_mul_mat(ctx0,
                    ggml_reshape_4d(ctx0, ikp, n_idx_dim, n_ps, 1, ns), iq4);
            // the reference computes the indexer scores in F32: https://github.com/huggingface/transformers/blob/0f53828e83f2212060233d2ea552cc76617b8712/src/transformers/models/minimax_m3_vl/modeling_minimax_m3_vl.py#L562
            ggml_prec_set_acc(sc, GGML_PREC_F32);
            // unmapped positions come out -inf, so they can never rank into the top-k
            sc = ggml_add(ctx0, sc,
                    ggml_reshape_4d(ctx0, msa->pos_mask, n_ps, 1, 1, ns));
            ggml_tensor * bs = ggml_pool_2d(ctx0, sc, GGML_OP_POOL_MAX, blk, 1, blk, 1, 0, 0);
            cb(bs, "msa_bs", il);

            ggml_tensor * bsf = ggml_add(ctx0, bs,
                    ggml_reshape_4d(ctx0, msa->bias, nblk, 1, 1, ns));
            ggml_tensor * idx = ggml_top_k(ctx0, bsf, K);   // position blocks

            // pos idx:  tj[t,k,h,s] = blk*idx[k,h,s] + t   (positions - mask gather)
            // cell idx: cs[t,k,h,s] = pos_slot[tj]         (pos -> cell translation)
            // row idx:  tr[t,k,h,s] = cs*HKV + h           (per-stream K/V gather)
            ggml_tensor * a = ggml_scale(ctx0, ggml_cast(ctx0, idx, GGML_TYPE_F32), (float) blk);
            a = ggml_reshape_4d(ctx0, a, 1, K, Hd, ns);
            ggml_tensor * tj = ggml_add(ctx0,
                    ggml_repeat_4d(ctx0, a, blk, K, Hd, ns),
                    ggml_reshape_3d(ctx0, ggml_arange(ctx0, 0.0f, (float) blk, 1.0f), blk, 1, 1));

            ggml_tensor * tokj = ggml_cast(ctx0, ggml_reshape_2d(ctx0, tj, (int64_t) blk*K*Hd, ns), GGML_TYPE_I32);

            ggml_tensor * cs = ggml_get_rows(ctx0,
                    ggml_reshape_3d(ctx0, msa->pos_slot_f, 1, n_ps, ns), tokj);   // [1, blk*K*Hd, ns]
            cs = ggml_reshape_4d(ctx0, cs, blk, K, Hd, ns);

            // the K/V of a cell are one row (its heads side by side) and the stride between cells is the cache's own (nb[2]): a cache whose cells
            // are strided rows (the growing record of --moe kv-tail) has no one stride over (head, cell), so a view merging the two read the wrong
            // rows (MiniMax M3.1: garbage with kv-token-major). The gather takes whole cells, then each group's own head of them.
            ggml_tensor * tokc = ggml_cast(ctx0, ggml_reshape_2d(ctx0, cs, (int64_t) blk*K*Hd, ns), GGML_TYPE_I32);
            auto gather_group_heads = [&](ggml_tensor * c) { return llama_msa_gather_group_heads_fork(ctx0, c, D, HKV, n_kv, ns, tokc, (int64_t) blk*K, Hd); };
            ggml_tensor * mp = ggml_reshape_3d(ctx0, msa->pos_mask, 1, n_ps, ns);

            ggml_tensor * kg = gather_group_heads(k);
            ggml_tensor * vg = gather_group_heads(v);
            ggml_tensor * mg = ggml_get_rows(ctx0, mp, tokj);

            // fold (group, stream) onto the FA channel dim
            const ggml_type kt = ggml_is_quantized(k->type) ? GGML_TYPE_F16 : k->type;
            const ggml_type vt = ggml_is_quantized(v->type) ? GGML_TYPE_F16 : v->type;
            ggml_tensor * kfa = ggml_reshape_4d(ctx0, kg, D, (int64_t) blk*K, 1, Hd*ns);
            ggml_tensor * vfa = ggml_reshape_4d(ctx0, vg, D, (int64_t) blk*K, 1, Hd*ns);
            if (kfa->type != kt) { kfa = ggml_cast(ctx0, kfa, kt); }
            if (vfa->type != vt) { vfa = ggml_cast(ctx0, vfa, vt); }
            // the FA mask must be F16
            ggml_tensor * mfa = ggml_cast(ctx0, ggml_reshape_4d(ctx0, mg, (int64_t) blk*K, 1, 1, Hd*ns), GGML_TYPE_F16);

            cur = build_attn_msa_fa(Qcur, kfa, vfa, mfa, Gp, kq_scale, il);
        } else {
            // batch: per-stream loop
            std::vector<ggml_tensor *> outs(ns);
            ggml_tensor *& mf = msa_mf[r];
            if (!mf) { mf = ggml_cast(ctx0, ggml_view_4d(ctx0, msa_kqm, n_kv, n_q, 1, ns, msa_kqm->nb[1], msa_kqm->nb[2], msa_kqm->nb[3], t0*msa_kqm->nb[1]), GGML_TYPE_F32); }
            for (int64_t st = 0; st < ns; ++st) {
                ggml_tensor * iq_s = ggml_view_3d(ctx0, iq, n_idx_dim, Hd, n_q,
                        iq->nb[1], iq->nb[2], st*n_tps*iq->nb[2]);
                ggml_tensor * ik_s = ggml_view_2d(ctx0, ik_kv, n_idx_dim, n_kv,
                        ik_kv->nb[2], st*ik_kv->nb[3]);
                ggml_tensor * psl_s = ggml_view_1d(ctx0, msa->pos_slot_i, n_ps,
                        st*msa->pos_slot_i->nb[1]);
                ggml_tensor * pm_s = ggml_view_3d(ctx0, msa->pos_mask, n_ps, 1, n_q,
                        msa->pos_mask->nb[1], msa->pos_mask->nb[1], (st*n_tps + t0)*msa->pos_mask->nb[1]);
                ggml_tensor * cb_s = ggml_view_1d(ctx0, msa->cell_blk, n_kv,
                        st*msa->cell_blk->nb[1]);
                ggml_tensor * mf_s = ggml_view_3d(ctx0, mf, n_kv, n_q, 1,
                        mf->nb[1], mf->nb[3], st*mf->nb[3]);
                ggml_tensor * bias_s = ggml_view_3d(ctx0, msa->bias, nblk, 1, n_q,
                        msa->bias->nb[1], msa->bias->nb[1], (st*n_tps + t0)*msa->bias->nb[1]);
                ggml_tensor * q_s = ggml_view_3d(ctx0, Qcur, D, n_head, n_q,
                        Qcur->nb[1], Qcur->nb[2], st*n_tps*Qcur->nb[2]);
                ggml_tensor * k_s = ggml_view_4d(ctx0, k, D, HKV, n_kv, 1,
                        k->nb[1], k->nb[2], k->nb[3], st*k->nb[3]);
                ggml_tensor * v_s = ggml_view_4d(ctx0, v, D, HKV, n_kv, 1,
                        v->nb[1], v->nb[2], v->nb[3], st*v->nb[3]);

                // block scores: the indexer keys are gathered through the pos -> cell map first
                // scores are unscaled, only the top-k ordering matters
                ggml_tensor * ikp = ggml_get_rows(ctx0, ik_s, psl_s);   // [n_idx_dim, n_ps]
                ggml_tensor * sc = ggml_mul_mat(ctx0, ikp,
                        ggml_reshape_2d(ctx0, iq_s, n_idx_dim, Hd*n_q));
                // the reference computes the indexer scores in F32: https://github.com/huggingface/transformers/blob/0f53828e83f2212060233d2ea552cc76617b8712/src/transformers/models/minimax_m3_vl/modeling_minimax_m3_vl.py#L562
                ggml_prec_set_acc(sc, GGML_PREC_F32);
                sc = ggml_reshape_3d(ctx0, sc, n_ps, Hd, n_q);
                // unmapped positions (holes, padding, empty cells) come out -inf
                sc = ggml_add(ctx0, sc, pm_s);
                ggml_tensor * bs = ggml_pool_2d(ctx0, sc, GGML_OP_POOL_MAX, blk, 1, blk, 1, 0, 0);
                cb(bs, "msa_bs", il);

                // bias the scores so locally-forced blocks always rank first
                ggml_tensor * bsf = ggml_add(ctx0, bs, bias_s);   // [nblk, Hd, n_q]
                cb(bsf, "msa_bsf", il);

                ggml_tensor * idx = ggml_top_k(ctx0, bsf, K);   // [K, Hd, n_q] i32

                ggml_tensor * ninf = ggml_cast(ctx0,
                        ggml_scale_bias(ctx0, bias_s, 0.0f, -1e30f),
                        GGML_TYPE_F16);                              // [nblk, 1, n_q]
                ninf = ggml_repeat_4d(ctx0, ninf, nblk, Hd, n_q, 1);
                ggml_tensor * zero = ggml_scale(ctx0,
                        ggml_cast(ctx0, idx, GGML_TYPE_F32), 0.0f);
                ggml_tensor * bm = ggml_set_rows(ctx0,
                        ggml_reshape_3d(ctx0, ninf, 1, nblk, Hd*n_q),
                        ggml_reshape_3d(ctx0, zero, 1, K,    Hd*n_q),
                        ggml_reshape_2d(ctx0, idx,     K,    Hd*n_q));
                bm = ggml_reshape_3d(ctx0, bm, nblk, Hd, n_q);
                bm = ggml_cont(ctx0, ggml_permute(ctx0, bm, 0, 2, 1, 3)); // [nblk, n_q, Hd]
                cb(bm, "msa_block_mask", il);

                // expand block -> cell granularity through the cell -> position block
                // map, then combine with the causal mask. empty cells are masked by the causal mask.
                ggml_tensor * bm2 = ggml_cont(ctx0, ggml_transpose(ctx0,
                        ggml_reshape_2d(ctx0, bm, nblk, n_q*Hd)));       // [n_q*Hd, nblk]
                ggml_tensor * bmc = ggml_get_rows(ctx0, bm2, cb_s);        // [n_q*Hd, n_kv] F32
                ggml_tensor * bmx = ggml_cont(ctx0, ggml_transpose(ctx0, bmc));
                bmx = ggml_reshape_3d(ctx0, bmx, n_kv, n_q, Hd);
                ggml_tensor * mask4 = ggml_add(ctx0, bmx, mf_s);
                mask4 = ggml_cast(ctx0,
                        ggml_reshape_4d(ctx0, mask4, n_kv, n_q, 1, Hd), GGML_TYPE_F16);
                cb(mask4, "msa_mask4", il);

                // cache views with groups on ne[3];
                ggml_tensor * kfa = ggml_permute(ctx0, k_s, 0, 3, 1, 2);
                ggml_tensor * vfa = ggml_permute(ctx0, v_s, 0, 3, 1, 2);

                outs[st] = build_attn_msa_fa(q_s, kfa, vfa, mask4, Gp, kq_scale, il);
            }
            cur = outs[0];
            for (int64_t st = 1; st < ns; ++st) {
                cur = ggml_concat(ctx0, cur, outs[st], 1);
            }
        }
        if (inp_attn->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp_attn->self_v_rot[il]);
        }
        cb(cur, "kqv_out", il);
        return cur;
    };
    auto attn_block = [&](ggml_tensor * inpL, int il) -> ggml_tensor * {
        const att_in p = attn_project(inpL, model.layers[il], inp_pos, il);
        if (!p.iq) {
            return build_attn(inp_attn, model.layers[il].wo, NULL, p.q, p.k, p.v, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        msa_store(p, il, -1);
        ggml_tensor * cur = msa_attend(p, il, -1);
        return model.layers[il].wo ? build_lora_mm(model.layers[il].wo, cur) : cur;
    };

    // ---- fork: dense split (token ranges, one per card; as deepseek4.cpp) --------------------------------------------------------------------------------
    // Per range, on its card with its own copies of the dense weights: the attention (every range's rows go into the caches first; the block choice and the
    // attention read the whole cache), the residual adds, the FFN norm, the router, the shared expert and the
    // leading dense FFNs. The routed experts are shared by id range (build_moe_ffn in range mode). Not when a layer's input is read out (a draft).
    bool ds_done = false;
    {
        const bool ds_ok = !lm_win && !ubatch.has_embd() && std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
        if (ds_ok && ds_plan(64)) {
            const size_t NR = ds_r.size();
            std::vector<ggml_tensor *> x(NR), ffn_inp(NR);
            for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, ds_rows(inpL, r)); ds_pin(ds_r[r].b); }
            const std::vector<ggml_tensor *> pos = ds_pos(inp_pos);
            std::vector<ggml_backend_dev_t> cards;
            for (const auto & rr : ds_r) { cards.push_back(rr.dev); }
            for (int il = 0; il < n_layer; ++il) {
                std::vector<llama_layer> L;
                std::vector<att_in> p;
                for (size_t r = 0; r < NR; ++r) {
                    L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev));
                    ds_skip();
                    p.push_back(attn_project(x[r], L[r], pos[r], il));
                    ds_pin(ds_r[r].b);
                    for (ggml_tensor * t : { p[r].q, p[r].k, p[r].v, p[r].iq, p[r].ik }) { if (t) { ggml_build_forward_expand(gf, t); } }
                }
                std::vector<ggml_tensor *> att(NR);
                if (p[0].iq) {
                    ds_skip();
                    for (size_t r = 0; r < NR; ++r) { msa_store(p[r], il, (int) r); }   // every range's rows, before anything reads them
                    ds_skip();
                    for (size_t r : llama_dsplit_attn_order_fork(cards, static_cast<const llama_kv_cache_msa_context *>(mctx)->get_base()->get_k(ctx0, il))) {
                        ds_skip();
                        att[r] = msa_attend(p[r], il, (int) r);
                        ds_pin(ds_r[r].b);
                        ggml_build_forward_expand(gf, att[r]);
                    }
                } else {
                    std::vector<ggml_tensor *> q, k, v;
                    for (const att_in & t : p) { q.push_back(t.q); k.push_back(t.k); v.push_back(t.v); }
                    att = ds_attn_kv(inp_attn, q, k, v, {}, 1.0f/sqrtf(float(n_embd_head)), il);
                }
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    if (L[r].wo) { att[r] = build_lora_mm(L[r].wo, att[r]); }
                    ffn_inp[r] = ggml_add(ctx0, att[r], x[r]);
                    ds_pin(ds_r[r].b);
                }
                x = ffn_ranges(ffn_inp, il, llama_ds_xr_fork(ds_r));
            }
            // the ranges back together on the output card; the output rows are taken here
            inpL = ds_join(x, 1, ds_backend(model.dev_output()));
            if (inp_out_ids) { inpL = ggml_get_rows(ctx0, inpL, inp_out_ids); }
            ds_done = true;
        }
    }

    if (lm_lo == n_layer && inp_out_ids) {   // fork (layer-major): a head-only group narrows the state rows to the output tokens
        inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
    }
    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = attn_block(inpL, il);

        if (il == n_layer - 1 && inp_out_ids && !extract_last) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk
            inpL = ffn_inp;
            continue;
        }

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            // leading dense FFN (swigluoai)
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            // routed experts (swigluoai MoE)
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    model.layers[il].ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SWIGLU_OAI_MOE, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
            cb(moe_out, "ffn_moe_out", il);

            // shared expert (swigluoai)
            ggml_tensor * ffn_shexp = build_ffn(cur,
                    model.layers[il].ffn_up_shexp,   NULL,
                    model.layers[il].ffn_gate_shexp, NULL,
                    model.layers[il].ffn_down_shexp, NULL,
                    NULL,
                    LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    if (lm_win && (lm_hi < n_layer || lm_phase == 1)) {   // fork (layer-major): a group before the head: the state rows out, no head
        ggml_set_output(inpL);
        cb(inpL, "lm_state_out", -1);
        res->t_embd = inpL;
        ggml_build_forward_expand(gf, inpL);
        return;
    }

    if (extract_last) {
        res->t_layer_inp[n_layer] = inpL;
        if (inp_out_ids) {
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
